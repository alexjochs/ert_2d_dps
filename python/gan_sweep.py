"""Grid sweep over GAN-prior inversion hyperparameters.

Hygiene principles:
  - Each sweep gets a timestamped directory under outputs/sweeps/.
  - Each (lam, lr) cell gets its own subdir with:
      config.json     — exact parameters used (including ckpt name, seeds)
      results.npz     — raw psnrs, preds, true_labels, recons
      summary.png, examples.png
      run.log         — stdout captured to disk
  - Sweep-level summary:
      sweep.json      — the sweep spec (axes, baseline, paths to cells)
      summary.csv     — one row per cell (params + mean_psnr + acc)
      heatmap.png     — visual grid
  - All cells share the same `seed`, so the same images and same restart RNG
    seeds are used across cells — comparisons are apples-to-apples.

Run: python gan_sweep.py
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gan_batch_eval import main as run_batch


HERE = Path(__file__).resolve().parent
SWEEPS_DIR = HERE / "outputs" / "sweeps"
DEFAULT_CKPT = HERE / "checkpoints" / "wgan_mnist.pt"


def _slug(x: float) -> str:
    """Filesystem-safe slug that round-trips uniquely (e.g. 0.15 → '1.5e-01').

    Earlier version used `{x:.0e}` which rounded 0.15 → '2e-01' (collision with
    0.2) and 0.1 → '1e-01'. Switched to one significant digit after the leading
    digit so 0.10/0.15/0.20 → '1.0e-01'/'1.5e-01'/'2.0e-01' all distinct.
    """
    if x == 0:
        return "0"
    return f"{x:.1e}"


def run_sweep(
    lams: list[float],
    lrs: list[float],
    *,
    per_class: int = 5,
    seed: int = 0,
    n_iter: int = 500,
    n_restarts: int = 10,
    n_workers: int = 8,
    ckpt: Path = DEFAULT_CKPT,
    label: str = "lam_lr",
):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sweep_dir = SWEEPS_DIR / f"{timestamp}_{label}"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    # Save the sweep spec up front — if we crash mid-sweep we can still recover.
    spec = {
        "timestamp": timestamp,
        "label": label,
        "axes": {"lam": lams, "lr": lrs},
        "fixed": {
            "per_class": per_class, "seed": seed,
            "n_iter": n_iter, "n_restarts": n_restarts,
            "n_workers": n_workers, "ckpt": ckpt.name,
        },
    }
    with open(sweep_dir / "sweep.json", "w") as f:
        json.dump(spec, f, indent=2)

    cells = []
    t_sweep = time.time()
    total_cells = len(lams) * len(lrs)

    for i, lam in enumerate(lams):
        for j, lr in enumerate(lrs):
            cell_id = f"lam{_slug(lam)}_lr{_slug(lr)}"
            cell_dir = sweep_dir / cell_id
            cell_dir.mkdir(exist_ok=True)
            cell_idx = i * len(lrs) + j + 1
            print(f"\n{'='*70}\ncell {cell_idx}/{total_cells}: {cell_id}\n{'='*70}")
            t_cell = time.time()

            # Capture stdout to a per-cell log AND mirror to console.
            log_path = cell_dir / "run.log"
            with open(log_path, "w") as logf:
                tee = _Tee(logf)
                with contextlib.redirect_stdout(tee):
                    summary = run_batch(
                        per_class=per_class, seed=seed,
                        lam=lam, n_iter=n_iter, lr=lr,
                        n_restarts=n_restarts, n_workers=n_workers,
                        ckpt=ckpt, out_dir=cell_dir,
                    )
            cell_secs = time.time() - t_cell

            # Save the exact config so we can rerun a single cell faithfully.
            cell_config = {
                "lam": lam, "lr": lr,
                "per_class": per_class, "seed": seed,
                "n_iter": n_iter, "n_restarts": n_restarts,
                "n_workers": n_workers, "ckpt": str(ckpt),
                "elapsed_sec": cell_secs,
                "mean_psnr": summary["mean_psnr"],
                "std_psnr": summary["std_psnr"],
                "median_psnr": summary["median_psnr"],
                "acc": summary["acc"],
                "n": summary["n"],
            }
            with open(cell_dir / "config.json", "w") as f:
                json.dump(cell_config, f, indent=2)

            cells.append({"lam": lam, "lr": lr, "cell_id": cell_id, **cell_config})
            print(f"  → mean_psnr={summary['mean_psnr']:.2f}  acc={summary['acc']:.3f}  "
                  f"({cell_secs:.0f}s; sweep elapsed {time.time()-t_sweep:.0f}s)")

    # ---- sweep-level summary -------------------------------------------- #
    csv_path = sweep_dir / "summary.csv"
    with open(csv_path, "w") as f:
        f.write("lam,lr,mean_psnr,std_psnr,median_psnr,acc,n,elapsed_sec,cell_id\n")
        for c in cells:
            f.write(f"{c['lam']:g},{c['lr']:g},{c['mean_psnr']:.4f},"
                    f"{c['std_psnr']:.4f},{c['median_psnr']:.4f},{c['acc']:.4f},"
                    f"{c['n']},{c['elapsed_sec']:.1f},{c['cell_id']}\n")
    print(f"\nsaved sweep CSV → {csv_path}")

    _save_heatmaps(cells, lams, lrs, sweep_dir)
    print(f"\ntotal sweep time: {(time.time()-t_sweep)/60:.1f} min")
    print(f"sweep dir: {sweep_dir}")
    return sweep_dir, cells


def _save_heatmaps(cells, lams, lrs, sweep_dir):
    """Two heatmaps side by side: mean PSNR and classifier accuracy."""
    psnr_grid = np.full((len(lams), len(lrs)), np.nan)
    acc_grid = np.full((len(lams), len(lrs)), np.nan)
    by_key = {(c["lam"], c["lr"]): c for c in cells}
    for i, lam in enumerate(lams):
        for j, lr in enumerate(lrs):
            c = by_key.get((lam, lr))
            if c is None:
                continue
            psnr_grid[i, j] = c["mean_psnr"]
            acc_grid[i, j] = c["acc"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, grid, title, fmt in [
        (axes[0], psnr_grid, "mean PSNR (dB)", "{:.2f}"),
        (axes[1], acc_grid,  "classifier acc",  "{:.2f}"),
    ]:
        im = ax.imshow(grid, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(lrs))); ax.set_xticklabels([f"{x:g}" for x in lrs])
        ax.set_yticks(range(len(lams))); ax.set_yticklabels([_slug(x) for x in lams])
        ax.set_xlabel("lr"); ax.set_ylabel("lam")
        ax.set_title(title)
        for i in range(len(lams)):
            for j in range(len(lrs)):
                v = grid[i, j]
                if np.isnan(v):
                    continue
                ax.text(j, i, fmt.format(v), ha="center", va="center",
                        color="white" if v < (np.nanmin(grid) + np.nanmax(grid)) / 2 else "black",
                        fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(sweep_dir / "heatmap.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


class _Tee:
    """Write to a file *and* to the real stdout."""
    def __init__(self, fileobj):
        import sys
        self.fileobj = fileobj
        self.stdout = sys.__stdout__
    def write(self, s):
        self.fileobj.write(s); self.fileobj.flush()
        self.stdout.write(s); self.stdout.flush()
    def flush(self):
        self.fileobj.flush(); self.stdout.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--per-class", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-iter", type=int, default=500)
    p.add_argument("--n-restarts", type=int, default=10)
    p.add_argument("--n-workers", type=int, default=8)
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--label", type=str, default="lam_lr")
    p.add_argument("--lams", type=float, nargs="+",
                   default=[0.0, 1e-7, 1e-6, 1e-5])
    p.add_argument("--lrs", type=float, nargs="+",
                   default=[1e-2, 5e-2, 1e-1])
    args = p.parse_args()
    run_sweep(args.lams, args.lrs,
              per_class=args.per_class, seed=args.seed,
              n_iter=args.n_iter, n_restarts=args.n_restarts,
              n_workers=args.n_workers, ckpt=args.ckpt, label=args.label)
