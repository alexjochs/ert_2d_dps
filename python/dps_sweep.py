"""Grid sweep over DPS inversion hyperparameters.

Same hygiene as gan_sweep.py:
  - timestamped dir outputs/sweeps/<YYYYMMDD_HHMMSS>_<label>/
  - sweep.json (axes + fixed config + ckpt + seed)
  - per-cell subdir: config.json, dps_batch_results.npz, run.log
  - summary.csv (one row/cell), heatmap.png (2D) or lineplot.png (1D)
  - all cells share one seed → same images + same trajectory RNG → apples-to-apples

Axes are named DPS knobs. Supported: zeta, eta, n_steps, n_samples, noise_std, shift.

Examples:
  python dps_sweep.py --axis1 zeta 30 100 200 300 --axis2 eta 0 0.5 1.0 \
      --per-class 2 --n-steps 300 --n-samples 10 --label zeta_eta
  python dps_sweep.py --axis1 n_samples 1 5 10 20 40 \
      --per-class 5 --n-steps 300 --label nsamples
  python dps_sweep.py --axis1 noise_std 0 0.01 0.03 0.1 --axis2 n_samples 10 40 \
      --per-class 5 --label noise_robustness
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import time
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from dps_batch_eval import main as run_batch, DEFAULT_CKPT


HERE = Path(__file__).resolve().parent
SWEEPS_DIR = HERE / "outputs" / "sweeps"

_INT_PARAMS = {"n_steps", "n_samples", "shift", "per_class"}


def _cast(name: str, v):
    return int(round(float(v))) if name in _INT_PARAMS else float(v)


def _slug(name: str, v) -> str:
    if name in _INT_PARAMS:
        return f"{name}{int(round(float(v)))}"
    return f"{name}{float(v):.1e}"


def run_sweep(axes: dict, fixed: dict, *, per_class: int, seed: int,
              n_workers: int, ckpt: Path, label: str):
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    sweep_dir = SWEEPS_DIR / f"{ts}_{label}"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    axis_names = list(axes.keys())
    axis_vals = [axes[n] for n in axis_names]
    cells = list(product(*axis_vals))
    print(f"sweep '{label}': {len(cells)} cells over {axis_names}  →  {sweep_dir}")

    (sweep_dir / "sweep.json").write_text(json.dumps({
        "label": label, "axes": {n: axes[n] for n in axis_names},
        "fixed": fixed, "per_class": per_class, "seed": seed,
        "ckpt": ckpt.name, "created_utc": ts,
    }, indent=2))

    rows = []
    t0 = time.time()
    for ci, combo in enumerate(cells):
        cell_params = {n: _cast(n, v) for n, v in zip(axis_names, combo)}
        cell_id = "_".join(_slug(n, v) for n, v in zip(axis_names, combo))
        cell_dir = sweep_dir / cell_id
        cell_dir.mkdir(exist_ok=True)
        call = {**fixed, **cell_params}

        print(f"  [{ci+1}/{len(cells)}] {cell_id} … ", end="", flush=True)
        buf = io.StringIO()
        ct = time.time()
        with contextlib.redirect_stdout(buf):
            res = run_batch(per_class=per_class, seed=seed, n_workers=n_workers,
                            ckpt=ckpt, out_dir=cell_dir, quiet=True, **call)
        (cell_dir / "run.log").write_text(buf.getvalue())
        (cell_dir / "config.json").write_text(json.dumps(
            {**call, "per_class": per_class, "seed": seed, "ckpt": ckpt.name,
             "result": res}, indent=2))
        row = {**cell_params, "mean_psnr": res["mean_psnr"],
               "median_psnr": res["median_psnr"], "std_psnr": res["std_psnr"],
               "acc": res["acc"], "n": res["n"], "sec": round(time.time() - ct, 1)}
        rows.append(row)
        print(f"PSNR={res['mean_psnr']:.2f}  acc={res['acc']:.3f}  "
              f"({time.time()-ct:.0f}s, total {(time.time()-t0)/60:.1f}min)")

    # ---- summary.csv ----
    import csv
    keys = axis_names + ["mean_psnr", "median_psnr", "std_psnr", "acc", "n", "sec"]
    with open(sweep_dir / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow(r)

    _plot(sweep_dir, axis_names, axes, rows)
    print(f"\nsweep done in {(time.time()-t0)/60:.1f} min → {sweep_dir}")
    return sweep_dir, rows


def _plot(sweep_dir, axis_names, axes, rows):
    if len(axis_names) == 1:
        a = axis_names[0]
        xs = [r[a] for r in rows]
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        ax[0].plot(xs, [r["mean_psnr"] for r in rows], "o-"); ax[0].set_ylabel("mean PSNR (dB)")
        ax[1].plot(xs, [r["acc"] for r in rows], "o-", color="tab:green"); ax[1].set_ylabel("classifier acc")
        for a_ in ax: a_.set_xlabel(a); a_.grid(True, alpha=0.3)
        fig.suptitle(f"DPS sweep: {a}")
        fig.tight_layout(); fig.savefig(sweep_dir / "lineplot.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        return
    a1, a2 = axis_names
    v1, v2 = axes[a1], axes[a2]
    P = np.full((len(v1), len(v2)), np.nan)
    A = np.full((len(v1), len(v2)), np.nan)
    for r in rows:
        i = v1.index(r[a1]); j = v2.index(r[a2])
        P[i, j] = r["mean_psnr"]; A[i, j] = r["acc"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for k, (M, ttl) in enumerate([(P, "mean PSNR (dB)"), (A, "classifier acc")]):
        im = ax[k].imshow(M, cmap="viridis", aspect="auto", origin="lower")
        ax[k].set_xticks(range(len(v2))); ax[k].set_xticklabels([f"{x:g}" for x in v2])
        ax[k].set_yticks(range(len(v1))); ax[k].set_yticklabels([f"{x:g}" for x in v1])
        ax[k].set_xlabel(a2); ax[k].set_ylabel(a1); ax[k].set_title(ttl)
        for i in range(len(v1)):
            for j in range(len(v2)):
                ax[k].text(j, i, f"{M[i,j]:.2f}", ha="center", va="center",
                           color="white", fontsize=8)
        fig.colorbar(im, ax=ax[k], fraction=0.046)
    fig.tight_layout(); fig.savefig(sweep_dir / "heatmap.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def _parse_axis(spec):
    if not spec:
        return None
    name, *vals = spec
    return name, [float(v) for v in vals]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--axis1", nargs="+", required=True, metavar="NAME V…",
                   help="e.g. --axis1 zeta 30 100 200 300")
    p.add_argument("--axis2", nargs="+", default=None, metavar="NAME V…")
    p.add_argument("--label", type=str, default="sweep")
    p.add_argument("--per-class", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-workers", type=int, default=8)
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    # fixed defaults (overridden if used as an axis)
    p.add_argument("--n-steps", type=int, default=300)
    p.add_argument("--zeta", type=float, default=100.0)
    p.add_argument("--eta", type=float, default=1.0)
    p.add_argument("--n-samples", type=int, default=10)
    p.add_argument("--noise-std", type=float, default=0.0)
    p.add_argument("--shift", type=int, default=0)
    args = p.parse_args()

    a1 = _parse_axis(args.axis1)
    a2 = _parse_axis(args.axis2)
    axes = {a1[0]: a1[1]}
    if a2:
        axes[a2[0]] = a2[1]

    fixed = {"n_steps": args.n_steps, "zeta": args.zeta, "eta": args.eta,
             "n_samples": args.n_samples, "noise_std": args.noise_std,
             "shift": args.shift}
    for n in axes:                 # axis params override the fixed defaults
        fixed.pop(n, None)

    run_sweep(axes, fixed, per_class=args.per_class, seed=args.seed,
              n_workers=args.n_workers, ckpt=args.ckpt, label=args.label)


if __name__ == "__main__":
    main()
