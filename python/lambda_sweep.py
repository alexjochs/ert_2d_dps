"""Log-spaced λ sweep for each regularizer on a single MNIST digit.

Produces three figures in python/outputs/:
  - sweep_lcurves.png       — misfit vs regularizer-value L-curve (per method)
  - sweep_psnr.png          — PSNR vs λ (per method)
  - sweep_reconstructions.png — every reconstruction in a grid (rows = method,
                                cols = λ, sorted small → large)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ert2d import ert2d, param_pack_generator
from mnist import draw_sample
from regularizers import L1, TV, Tikhonov
from solvers import proximal_gradient_momentum


DATA_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"


def psnr(recon: np.ndarray, truth: np.ndarray, peak: float = 2.0) -> float:
    mse = float(((recon - truth) ** 2).mean())
    if mse == 0:
        return float("inf")
    return 10.0 * np.log10(peak * peak / mse)


@dataclass
class SweepConfig:
    name: str
    make_reg: callable                  # zero-arg → fresh regularizer instance
    lambdas: np.ndarray
    color: str


def run_sweep(digit: int = 2, seed: int = 0, n_iter: int = 500):
    img, label = draw_sample(digit=digit, rng=seed)
    cond_disb = 1.0 + img
    P = param_pack_generator((28, 28), 1.0, 10.0, 5.0, data_dir=DATA_DIR)
    y_truth, _ = ert2d(cond_disb, 1, P)

    # λ ranges hand-picked so each spans visibly-underregularized → visibly-overregularized.
    sweeps = [
        SweepConfig(
            name="Tikhonov",
            make_reg=lambda: Tikhonov(),
            lambdas=np.logspace(-7, -2, 8),
            color="tab:blue",
        ),
        SweepConfig(
            name="L1",
            make_reg=lambda: L1(),
            lambdas=np.logspace(-6, -1, 8),
            color="tab:orange",
        ),
        SweepConfig(
            name="TV",
            make_reg=lambda: TV(shape=(28, 28), n_iter=40),
            lambdas=np.logspace(-5, -1, 8),
            color="tab:green",
        ),
    ]

    all_results = {}
    for cfg in sweeps:
        print(f"\n========== {cfg.name} ==========")
        per_lam = []
        for lam in cfg.lambdas:
            print(f"  λ = {lam:.2e}")
            reg = cfg.make_reg()
            x_hat, hist = proximal_gradient_momentum(
                P, y_truth, reg, lam=lam,
                sigma_bg=1.0, n_iter=n_iter, eta=5.0, gamma=0.95,
                log_every=n_iter,           # only print final
                verbose=False,
            )
            recon = (1.0 + x_hat).reshape((28, 28), order='F')
            final_misfit = hist.misfit[-1]
            final_reg_value = reg.value(x_hat)
            ps = psnr(recon, cond_disb)
            print(f"      misfit={final_misfit:.3e}  R(x)={final_reg_value:.3e}  PSNR={ps:.2f} dB")
            per_lam.append({
                "lam": lam,
                "recon": recon,
                "misfit": final_misfit,
                "reg_value": final_reg_value,
                "psnr": ps,
            })
        all_results[cfg.name] = {"cfg": cfg, "runs": per_lam}

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # -------- L-curves ------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, bundle in all_results.items():
        cfg = bundle["cfg"]
        ms = [r["misfit"] for r in bundle["runs"]]
        rs = [r["reg_value"] for r in bundle["runs"]]
        ax.plot(ms, rs, "-o", label=name, color=cfg.color)
        for r in bundle["runs"]:
            ax.annotate(f"{r['lam']:.0e}", (r["misfit"], r["reg_value"]),
                        fontsize=7, alpha=0.6,
                        xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"data misfit  $\frac{1}{2}\|F(\sigma)-y\|^2$")
    ax.set_ylabel(r"$R(x)$")
    ax.set_title(f"L-curves — digit {label}")
    ax.legend(); ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "sweep_lcurves.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # -------- PSNR vs λ -----------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, bundle in all_results.items():
        cfg = bundle["cfg"]
        lams = [r["lam"] for r in bundle["runs"]]
        psnrs = [r["psnr"] for r in bundle["runs"]]
        ax.plot(lams, psnrs, "-o", label=name, color=cfg.color)
    ax.set_xscale("log")
    ax.set_xlabel(r"$\lambda$"); ax.set_ylabel("PSNR (dB)")
    ax.set_title(f"PSNR vs λ — digit {label}")
    ax.legend(); ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "sweep_psnr.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # -------- Reconstruction grid (rows=method, cols=λ) --------------------
    n_lam = max(len(b["runs"]) for b in all_results.values())
    fig, axes = plt.subplots(len(all_results) + 1, n_lam,
                             figsize=(2 * n_lam, 2 * (len(all_results) + 1)))
    # top row: ground truth in column 0, rest blank
    axes[0, 0].imshow(cond_disb, cmap="viridis", vmin=1, vmax=2)
    axes[0, 0].set_title(f"GT (digit {label})", fontsize=9)
    for c in range(n_lam):
        axes[0, c].axis("off")
        if c == 0:
            axes[0, 0].axis("off")
            axes[0, 0].imshow(cond_disb, cmap="viridis", vmin=1, vmax=2)

    for r, (name, bundle) in enumerate(all_results.items(), start=1):
        for c, run in enumerate(bundle["runs"]):
            ax = axes[r, c]
            ax.imshow(run["recon"], cmap="viridis", vmin=1, vmax=2)
            ax.set_title(f"{name} λ={run['lam']:.0e}\nPSNR {run['psnr']:.1f}", fontsize=8)
            ax.axis("off")
        for c in range(len(bundle["runs"]), n_lam):
            axes[r, c].axis("off")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "sweep_reconstructions.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    print(f"\nfigures saved to {OUT_DIR}")
    return all_results


if __name__ == "__main__":
    run_sweep(digit=2, seed=0, n_iter=500)
