"""Batch evaluation of the GAN-prior reconstruction (multiprocessing-parallel).

Bottleneck is the scipy forward solve (sparse LU per ert2d call) — pure CPU,
single-threaded. We parallelize across images with multiprocessing.Pool.
Generator runs on CPU inside each worker (tiny model, MPS overhead exceeds the
savings for batch=1 forward passes).

Outputs:
  - gan_batch_summary.png   — PSNR histogram + per-class accuracy bars
  - gan_batch_examples.png  — grid of (GT, recon) for a few samples
  - gan_batch_results.npz   — raw PSNRs, preds, recons for re-rendering
"""

from __future__ import annotations

import os

# Pin BLAS to a single thread BEFORE numpy/scipy import. With 8 worker processes,
# net throughput is much better single-thread-per-worker than 8 workers fighting
# over the same physical cores. Spawn workers re-import this module, so setting
# the env vars at the top runs before numpy in each worker too.
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from batch_eval import sample_indices, psnr
from classifier import load_classifier, predict
from ert2d import ert2d, param_pack_generator
from gan import load as load_gan
from gan_prior_inversion import gan_prior_inversion
from mnist import _load_mnist


DATA_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"
DEFAULT_CKPT = Path(__file__).resolve().parent / "checkpoints" / "wgan_mnist.pt"


# --------------------------------------------------------------------------- #
# Worker state (one per process). Loaded lazily on first use.
# --------------------------------------------------------------------------- #

_WORKER = {}


def _worker_init(ckpt_path: str):
    """Initializer for each pool worker — load model, params, classifier once."""
    torch.set_num_threads(1)

    device = torch.device("cpu")
    _WORKER["G"] = load_gan(Path(ckpt_path), device=device)
    _WORKER["clf"] = load_classifier(device=device)
    _WORKER["P"] = param_pack_generator((28, 28), 1.0, 10.0, 5.0, data_dir=DATA_DIR)


def _shift_image(img, dx, dy):
    """Integer pixel shift with zero fill (matches dps_inversion._shift_image)."""
    out = np.zeros_like(img); h, w = img.shape
    xs0, xs1 = max(0, dx), min(w, w + dx)
    ys0, ys1 = max(0, dy), min(h, h + dy)
    out[ys0:ys1, xs0:xs1] = img[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
    return out


def _process_one(args):
    """Run inversion + classification on a single image. Pickled across processes."""
    (img, true_lbl, lam, n_iter, lr, n_restarts, sigma_bg, rng_seed,
     noise_std, shift) = args
    G = _WORKER["G"]; clf = _WORKER["clf"]; P = _WORKER["P"]
    rng = np.random.default_rng(rng_seed)

    if shift:
        dx = int(rng.integers(-shift, shift + 1))
        dy = int(rng.integers(-shift, shift + 1))
        img = _shift_image(img, dx, dy)

    cond_disb = sigma_bg + img
    y_clean, _ = ert2d(cond_disb, 1, P)
    y_truth = y_clean.copy()
    if noise_std:
        sy = noise_std * float(np.sqrt((y_clean ** 2).mean()))
        y_truth = y_clean + rng.normal(0, sy, size=y_clean.shape)

    recon_img, _hist, info = gan_prior_inversion(
        P, y_truth, G,
        lam=lam, sigma_bg=sigma_bg,
        n_iter=n_iter, lr=lr,
        n_restarts=n_restarts, rng=rng_seed, verbose=False,
    )
    recon = sigma_bg + recon_img
    r_norm = np.clip(recon - sigma_bg, 0.0, 1.0)
    pred = int(predict(clf, r_norm)[0])
    p = psnr(recon, cond_disb)
    # Keep the per-restart recons so post-hoc selection rules (classifier-aware,
    # majority-vote, etc.) can be applied without re-running inversions.
    all_recons = sigma_bg + info["all_recons"]                # (n_restarts, 28, 28)
    return {
        "psnr": p, "pred": pred, "true": true_lbl,
        "recon": recon, "input": img,
        "all_misfits": info["all_misfits"],
        "all_recons": all_recons,
        "winner_idx": info["winner_idx"],
    }


# --------------------------------------------------------------------------- #

def main(
    per_class: int = 5,
    seed: int = 0,
    lam: float = 1e-6,
    n_iter: int = 500,
    lr: float = 5e-2,
    n_restarts: int = 1,
    n_workers: int = 8,
    ckpt: Path = DEFAULT_CKPT,
    sigma_bg: float = 1.0,
    noise_std: float = 0.0,
    shift: int = 0,
    out_dir: Path | None = None,
    quiet: bool = False,
):
    out_dir = Path(out_dir) if out_dir is not None else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    if not quiet:
        print(f"workers: {n_workers}   ckpt: {ckpt.name}   out: {out_dir}   "
              f"noise={noise_std} shift={shift}")

    selection = sample_indices(per_class, seed)
    data = _load_mnist()
    train_imgs = data["train_images"]

    tasks = []
    for idx, (true_lbl, img_idx) in enumerate(selection):
        img = train_imgs[img_idx]
        tasks.append((img, true_lbl, lam, n_iter, lr, n_restarts, sigma_bg,
                      seed + idx, noise_std, shift))

    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_workers, initializer=_worker_init, initargs=(str(ckpt),)) as pool:
        results = []
        for idx, r in enumerate(pool.imap_unordered(_process_one, tasks, chunksize=1)):
            results.append(r)
            if not quiet:
                elapsed = time.time() - t0
                eta = elapsed / (idx + 1) * (len(tasks) - idx - 1)
                mark = "✓" if r["pred"] == r["true"] else "✗"
                print(f"  [{idx+1:3d}/{len(tasks)}] true={r['true']} pred={r['pred']} {mark}  "
                      f"PSNR={r['psnr']:.2f}   ({elapsed:.0f}s, ETA {eta:.0f}s)")

    psnrs = np.asarray([r["psnr"] for r in results])
    preds = np.asarray([r["pred"] for r in results])
    true_labels = np.asarray([r["true"] for r in results])
    recons = np.stack([r["recon"] for r in results])
    inputs = np.stack([r["input"] for r in results])
    all_recons = np.stack([r["all_recons"] for r in results])      # (N, n_restarts, 28, 28)
    all_misfits = np.stack([r["all_misfits"] for r in results])    # (N, n_restarts)
    winner_idxs = np.asarray([r["winner_idx"] for r in results])

    acc = float((preds == true_labels).mean())
    if not quiet:
        print(f"\nGAN-prior:  mean PSNR = {psnrs.mean():.2f} ± {psnrs.std():.2f} dB   "
              f"classifier acc = {acc:.3f}   (N={len(tasks)})")

    np.savez(out_dir / "gan_batch_results.npz",
             psnrs=psnrs, preds=preds, true_labels=true_labels,
             recons=recons, inputs=inputs,
             all_recons=all_recons, all_misfits=all_misfits,
             winner_idxs=winner_idxs,
             lam=lam, n_iter=n_iter, lr=lr, n_restarts=n_restarts)
    print(f"saved raw → {out_dir}/gan_batch_results.npz")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(psnrs, bins=20, color="tab:red", alpha=0.8)
    axes[0].axvline(psnrs.mean(), color="black", linestyle="--",
                    label=f"mean {psnrs.mean():.2f}")
    axes[0].set_xlabel("PSNR (dB)"); axes[0].set_ylabel("count")
    axes[0].set_title(f"GAN-prior PSNR  (N={len(tasks)}, restarts={n_restarts})")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    per_class_acc = np.zeros(10); per_class_n = np.zeros(10)
    for t, p in zip(true_labels, preds):
        per_class_n[t] += 1
        per_class_acc[t] += int(p == t)
    per_class_acc /= np.maximum(per_class_n, 1)
    axes[1].bar(np.arange(10), per_class_acc, color="tab:red")
    axes[1].axhline(0.1, color="black", linestyle="--", linewidth=0.8, label="chance")
    axes[1].axhline(acc, color="black", linewidth=0.8, label=f"overall {acc:.2f}")
    axes[1].set_xticks(range(10)); axes[1].set_ylim(0, 1)
    axes[1].set_xlabel("true digit"); axes[1].set_ylabel("classifier accuracy")
    axes[1].set_title("Per-class digit recovery")
    axes[1].grid(True, axis="y", alpha=0.3); axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "gan_batch_summary.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_dir}/gan_batch_summary.png")

    n_show = min(10, len(tasks))
    pick = np.linspace(0, len(tasks) - 1, n_show).astype(int)
    fig, axes = plt.subplots(2, n_show, figsize=(2 * n_show, 4))
    for col, k in enumerate(pick):
        axes[0, col].imshow(sigma_bg + inputs[k], cmap="viridis", vmin=1, vmax=2)
        axes[0, col].set_title(f"GT={true_labels[k]}", fontsize=9); axes[0, col].axis("off")
        ok = "✓" if preds[k] == true_labels[k] else "✗"
        axes[1, col].imshow(recons[k], cmap="viridis", vmin=1, vmax=2)
        axes[1, col].set_title(f"pred={preds[k]} {ok}\nPSNR {psnrs[k]:.1f}", fontsize=8)
        axes[1, col].axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "gan_batch_examples.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_dir}/gan_batch_examples.png")

    return {
        "mean_psnr": float(psnrs.mean()),
        "std_psnr": float(psnrs.std()),
        "median_psnr": float(np.median(psnrs)),
        "acc": acc,
        "n": int(len(tasks)),
        "psnrs": psnrs, "preds": preds, "true_labels": true_labels,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--per-class", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lam", type=float, default=1e-6)
    p.add_argument("--n-iter", type=int, default=500)
    p.add_argument("--lr", type=float, default=5e-2)
    p.add_argument("--n-restarts", type=int, default=1)
    p.add_argument("--n-workers", type=int, default=8)
    p.add_argument("--noise-std", type=float, default=0.0)
    p.add_argument("--shift", type=int, default=0)
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    args = p.parse_args()
    main(per_class=args.per_class, seed=args.seed, lam=args.lam,
         n_iter=args.n_iter, lr=args.lr, n_restarts=args.n_restarts,
         n_workers=args.n_workers, noise_std=args.noise_std, shift=args.shift,
         ckpt=args.ckpt)
