"""1D sweep over n_restarts at the best (λ, lr) from the 2D sweeps.

Question: are we restart-limited or coverage-limited at n_restarts=10?
If accuracy keeps climbing as we add restarts, the latent landscape has
basins we're systematically missing with 10 random draws — more restarts
help. If it plateaus, the failure modes are deeper than basin coverage.

Output layout matches gan_sweep.py for consistency.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gan_batch_eval import main as run_batch
from gan_sweep import _Tee


HERE = Path(__file__).resolve().parent
SWEEPS_DIR = HERE / "outputs" / "sweeps"
DEFAULT_CKPT = HERE / "checkpoints" / "wgan_mnist.pt"


def main(
    n_restarts_list: list[int],
    lam: float = 1e-7,
    lr: float = 1e-1,
    per_class: int = 5,
    seed: int = 0,
    n_iter: int = 500,
    n_workers: int = 8,
    ckpt: Path = DEFAULT_CKPT,
    label: str = "nrestarts",
):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sweep_dir = SWEEPS_DIR / f"{timestamp}_{label}"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    spec = {
        "timestamp": timestamp, "label": label,
        "axes": {"n_restarts": n_restarts_list},
        "fixed": {
            "lam": lam, "lr": lr,
            "per_class": per_class, "seed": seed,
            "n_iter": n_iter, "n_workers": n_workers, "ckpt": ckpt.name,
        },
    }
    with open(sweep_dir / "sweep.json", "w") as f:
        json.dump(spec, f, indent=2)

    cells = []
    t_sweep = time.time()
    for i, nr in enumerate(n_restarts_list):
        cell_id = f"nrestarts{nr}"
        cell_dir = sweep_dir / cell_id
        cell_dir.mkdir(exist_ok=True)
        print(f"\n{'='*70}\ncell {i+1}/{len(n_restarts_list)}: {cell_id}\n{'='*70}")
        t_cell = time.time()

        with open(cell_dir / "run.log", "w") as logf:
            tee = _Tee(logf)
            with contextlib.redirect_stdout(tee):
                summary = run_batch(
                    per_class=per_class, seed=seed,
                    lam=lam, n_iter=n_iter, lr=lr,
                    n_restarts=nr, n_workers=n_workers,
                    ckpt=ckpt, out_dir=cell_dir,
                )
        cell_secs = time.time() - t_cell

        cell_config = {
            "n_restarts": nr, "lam": lam, "lr": lr,
            "per_class": per_class, "seed": seed,
            "n_iter": n_iter, "n_workers": n_workers, "ckpt": str(ckpt),
            "elapsed_sec": cell_secs,
            "mean_psnr": summary["mean_psnr"],
            "std_psnr": summary["std_psnr"],
            "median_psnr": summary["median_psnr"],
            "acc": summary["acc"],
            "n": summary["n"],
        }
        with open(cell_dir / "config.json", "w") as f:
            json.dump(cell_config, f, indent=2)
        cells.append({"cell_id": cell_id, **cell_config})
        print(f"  → mean_psnr={summary['mean_psnr']:.2f}  acc={summary['acc']:.3f}  "
              f"({cell_secs:.0f}s; sweep elapsed {time.time()-t_sweep:.0f}s)")

    # ---- sweep-level summary ---- #
    csv_path = sweep_dir / "summary.csv"
    with open(csv_path, "w") as f:
        f.write("n_restarts,mean_psnr,std_psnr,median_psnr,acc,n,elapsed_sec,cell_id\n")
        for c in cells:
            f.write(f"{c['n_restarts']},{c['mean_psnr']:.4f},{c['std_psnr']:.4f},"
                    f"{c['median_psnr']:.4f},{c['acc']:.4f},{c['n']},"
                    f"{c['elapsed_sec']:.1f},{c['cell_id']}\n")
    print(f"\nsaved sweep CSV → {csv_path}")

    # 1D plots
    nrs = [c["n_restarts"] for c in cells]
    psnrs = [c["mean_psnr"] for c in cells]
    accs = [c["acc"] for c in cells]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(nrs, psnrs, "o-", color="tab:red"); axes[0].set_xlabel("n_restarts")
    axes[0].set_ylabel("mean PSNR (dB)"); axes[0].grid(True, alpha=0.3)
    axes[0].set_title("Mean PSNR vs n_restarts")
    axes[1].plot(nrs, accs, "o-", color="tab:red"); axes[1].set_xlabel("n_restarts")
    axes[1].set_ylabel("classifier accuracy"); axes[1].grid(True, alpha=0.3)
    axes[1].set_title("Classifier accuracy vs n_restarts"); axes[1].set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(sweep_dir / "lineplot.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    print(f"\ntotal sweep time: {(time.time()-t_sweep)/60:.1f} min")
    print(f"sweep dir: {sweep_dir}")
    return sweep_dir, cells


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n-restarts", type=int, nargs="+", default=[10, 20, 30])
    p.add_argument("--lam", type=float, default=1e-7)
    p.add_argument("--lr", type=float, default=1e-1)
    p.add_argument("--per-class", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-iter", type=int, default=500)
    p.add_argument("--n-workers", type=int, default=8)
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    args = p.parse_args()
    main(args.n_restarts, lam=args.lam, lr=args.lr,
         per_class=args.per_class, seed=args.seed,
         n_iter=args.n_iter, n_workers=args.n_workers, ckpt=args.ckpt)
