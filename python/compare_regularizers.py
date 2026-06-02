"""Side-by-side comparison of Tikhonov, L1, and TV regularization on the
same MNIST digit. Saves a single summary figure + per-method reconstructions.
"""

from __future__ import annotations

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


def run_one_digit(
    digit: int = 2,
    seed: int = 0,
    n_iter: int = 1000,
    configs=None,
):
    img, label = draw_sample(digit=digit, rng=seed)
    cond_disb = 1.0 + img                                     # ground-truth conductivity

    P = param_pack_generator((28, 28), 1.0, 10.0, 5.0, data_dir=DATA_DIR)
    y_truth, _ = ert2d(cond_disb, 1, P)

    if configs is None:
        # Each entry: (name, regularizer instance, lambda).
        # λ was hand-tuned on a couple of digits; sweep later for serious work.
        configs = [
            ("Tikhonov", Tikhonov(),                    1e-6),  # matches MATLAB driver
            ("L1",       L1(),                          1e-4),
            ("TV",       TV(shape=(28, 28), n_iter=40), 5e-4),
        ]

    results = {}
    for name, reg, lam in configs:
        print(f"\n=== {name}   λ = {lam} ===")
        x_hat, hist = proximal_gradient_momentum(
            P, y_truth, reg, lam=lam,
            sigma_bg=1.0, n_iter=n_iter, eta=5.0, gamma=0.95,
            log_every=max(1, n_iter // 10),
        )
        recon = (1.0 + x_hat).reshape((28, 28), order='F')
        results[name] = {
            "recon": recon,
            "hist": hist,
            "lam": lam,
            "psnr": psnr(recon, cond_disb),
        }
        print(f"  → PSNR vs truth: {results[name]['psnr']:.2f} dB")

    # --- summary figure -----------------------------------------------------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, len(configs) + 1, figsize=(4 * (len(configs) + 1), 8))

    # row 0: ground truth + reconstructions
    axes[0, 0].imshow(cond_disb, cmap="viridis", vmin=1, vmax=2)
    axes[0, 0].set_title(f"ground truth (digit {label})")
    axes[0, 0].axis("off")
    for col, (name, _, lam) in enumerate(configs, start=1):
        ax = axes[0, col]
        im = ax.imshow(results[name]["recon"], cmap="viridis", vmin=1, vmax=2)
        ax.set_title(f"{name}   λ={lam:g}\nPSNR {results[name]['psnr']:.1f} dB")
        ax.axis("off")
    fig.colorbar(im, ax=axes[0, -1], fraction=0.046)

    # row 1: convergence
    axes[1, 0].axis("off")
    axes[1, 0].text(0.05, 0.5, "loss curves\n(per iter)", fontsize=12)
    for col, (name, _, _) in enumerate(configs, start=1):
        ax = axes[1, col]
        hist = results[name]["hist"]
        ax.plot(hist.loss, "-", label="total loss")
        ax.plot(hist.misfit, "-", label="misfit")
        ax.set_yscale("log"); ax.set_xlabel("iter"); ax.set_title(name)
        ax.legend(fontsize=8); ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    path = OUT_DIR / f"compare_digit{label}.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close("all")
    print(f"\nsaved {path}")

    return results


if __name__ == "__main__":
    run_one_digit(digit=2, seed=0, n_iter=1000)
