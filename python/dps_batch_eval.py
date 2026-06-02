"""Batch evaluation of DPS reconstruction (multiprocessing-parallel).

Mirrors gan_batch_eval.py: the ERT forward solve (sparse LU per ert2d call) is
the CPU-bound bottleneck, so we parallelize across images with a process pool,
BLAS pinned to one thread per worker. Within each image the n_samples posterior
trajectories are batched through the diffusion U-Net (see dps_sample_batch), so
only the unavoidable ERT solves loop.

Supports the next-round stressors for sweeping:
  --noise-std S   add Gaussian noise to y, std = S · rms(y)   (S=0.01→SNR40dB …)
  --shift K       translate the digit by a random integer offset in [-K, K]

Outputs (mirrors the GAN's): dps_batch_results.npz, dps_batch_summary.png,
dps_batch_examples.png.
"""

from __future__ import annotations

import os

# Pin BLAS to one thread BEFORE numpy/scipy import (spawned workers re-import this
# module, so the env is set before numpy loads in every worker).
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
from diffusion import load as load_diffusion
from dps_inversion import dps_sample_batch, _shift_image
from mnist import _load_mnist


DATA_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"
DEFAULT_CKPT = Path(__file__).resolve().parent / "checkpoints" / "ddpm_mnist_step0160000.pt"


_WORKER = {}


def _worker_init(ckpt_path: str):
    torch.set_num_threads(1)
    device = torch.device("cpu")
    model, diff = load_diffusion(Path(ckpt_path), device=device)   # EMA weights
    _WORKER["model"] = model
    _WORKER["diff"] = diff
    _WORKER["clf"] = load_classifier(device=device)
    _WORKER["P"] = param_pack_generator((28, 28), 1.0, 10.0, 5.0, data_dir=DATA_DIR)


def _process_one(args):
    (img, true_lbl, n_steps, zeta, eta, n_samples, sigma_bg,
     noise_std, shift, rng_seed) = args
    model = _WORKER["model"]; diff = _WORKER["diff"]
    clf = _WORKER["clf"]; P = _WORKER["P"]
    rng = np.random.default_rng(rng_seed)

    if shift:
        dx = int(rng.integers(-shift, shift + 1))
        dy = int(rng.integers(-shift, shift + 1))
        img = _shift_image(img, dx, dy)

    cond_disb = sigma_bg + img
    y_clean, _ = ert2d(cond_disb, 1, P)
    y = y_clean.copy()
    if noise_std:
        sy = noise_std * float(np.sqrt((y_clean ** 2).mean()))
        y = y_clean + rng.normal(0, sy, size=y_clean.shape)

    recons, misfits, _hist, _pose = dps_sample_batch(
        model, diff, P, y, sigma_bg=sigma_bg, n_steps=n_steps,
        zeta=zeta, eta=eta, n_samples=n_samples, seed=rng_seed,
    )
    winner = int(misfits.argmin())
    recon = sigma_bg + recons[winner]
    pred = int(predict(clf, recons[winner])[0])
    # Classify every sample once so accuracy-vs-budget can be computed post hoc.
    all_preds = predict(clf, recons.astype(np.float32))
    return {
        "psnr": psnr(recon, cond_disb), "pred": pred, "true": true_lbl,
        "recon": recon, "input": img,
        "all_misfits": misfits, "all_recons": sigma_bg + recons,
        "all_preds": all_preds, "winner_idx": winner,
    }


def main(
    per_class: int = 2,
    seed: int = 0,
    n_steps: int = 300,
    zeta: float = 100.0,
    eta: float = 1.0,
    n_samples: int = 10,
    noise_std: float = 0.0,
    shift: int = 0,
    n_workers: int = 8,
    ckpt: Path = DEFAULT_CKPT,
    sigma_bg: float = 1.0,
    out_dir: Path | None = None,
    quiet: bool = False,
):
    out_dir = Path(out_dir) if out_dir is not None else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    if not quiet:
        print(f"workers={n_workers}  ckpt={ckpt.name}  n_steps={n_steps} zeta={zeta} "
              f"eta={eta} n_samples={n_samples} noise={noise_std} shift={shift}")

    selection = sample_indices(per_class, seed)
    train_imgs = _load_mnist()["train_images"]
    tasks = [(train_imgs[i], lbl, n_steps, zeta, eta, n_samples, sigma_bg,
              noise_std, shift, seed + k)
             for k, (lbl, i) in enumerate(selection)]

    t0 = time.time()
    ctx = mp.get_context("spawn")
    results = []
    with ctx.Pool(n_workers, initializer=_worker_init, initargs=(str(ckpt),)) as pool:
        for idx, r in enumerate(pool.imap_unordered(_process_one, tasks, chunksize=1)):
            results.append(r)
            if not quiet:
                el = time.time() - t0
                eta_s = el / (idx + 1) * (len(tasks) - idx - 1)
                mark = "✓" if r["pred"] == r["true"] else "✗"
                print(f"  [{idx+1:3d}/{len(tasks)}] true={r['true']} pred={r['pred']} "
                      f"{mark}  PSNR={r['psnr']:.2f}  ({el:.0f}s, ETA {eta_s:.0f}s)")

    psnrs = np.asarray([r["psnr"] for r in results])
    preds = np.asarray([r["pred"] for r in results])
    true_labels = np.asarray([r["true"] for r in results])
    recons = np.stack([r["recon"] for r in results])
    inputs = np.stack([r["input"] for r in results])
    all_recons = np.stack([r["all_recons"] for r in results])     # (N, B, 28, 28)
    all_misfits = np.stack([r["all_misfits"] for r in results])   # (N, B)
    all_preds = np.stack([r["all_preds"] for r in results])       # (N, B)
    winner_idxs = np.asarray([r["winner_idx"] for r in results])

    acc = float((preds == true_labels).mean())
    if not quiet:
        print(f"\nDPS:  mean PSNR = {psnrs.mean():.2f} ± {psnrs.std():.2f} dB   "
              f"acc = {acc:.3f}   (N={len(tasks)}, {time.time()-t0:.0f}s)")

    np.savez(out_dir / "dps_batch_results.npz",
             psnrs=psnrs, preds=preds, true_labels=true_labels,
             recons=recons, inputs=inputs, all_recons=all_recons,
             all_misfits=all_misfits, all_preds=all_preds, winner_idxs=winner_idxs,
             n_steps=n_steps, zeta=zeta, eta=eta, n_samples=n_samples,
             noise_std=noise_std, shift=shift)

    if not quiet:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].hist(psnrs, bins=20, color="tab:blue", alpha=0.8)
        axes[0].axvline(psnrs.mean(), color="black", ls="--", label=f"mean {psnrs.mean():.2f}")
        axes[0].set_xlabel("PSNR (dB)"); axes[0].set_ylabel("count"); axes[0].legend()
        axes[0].set_title(f"DPS PSNR (N={len(tasks)}, B={n_samples})")
        axes[0].grid(True, alpha=0.3)
        pca = np.zeros(10); pcn = np.zeros(10)
        for t, p in zip(true_labels, preds):
            pcn[t] += 1; pca[t] += int(p == t)
        pca /= np.maximum(pcn, 1)
        axes[1].bar(np.arange(10), pca, color="tab:blue")
        axes[1].axhline(acc, color="black", lw=0.8, label=f"overall {acc:.2f}")
        axes[1].set_xticks(range(10)); axes[1].set_ylim(0, 1); axes[1].legend()
        axes[1].set_xlabel("true digit"); axes[1].set_ylabel("classifier acc")
        axes[1].set_title("Per-class digit recovery"); axes[1].grid(True, axis="y", alpha=0.3)
        fig.tight_layout(); fig.savefig(out_dir / "dps_batch_summary.png", dpi=120,
                                        bbox_inches="tight"); plt.close(fig)

    return {
        "mean_psnr": float(psnrs.mean()), "std_psnr": float(psnrs.std()),
        "median_psnr": float(np.median(psnrs)), "acc": acc, "n": int(len(tasks)),
        "elapsed": float(time.time() - t0),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--per-class", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-steps", type=int, default=300)
    p.add_argument("--zeta", type=float, default=100.0)
    p.add_argument("--eta", type=float, default=1.0)
    p.add_argument("--n-samples", type=int, default=10)
    p.add_argument("--noise-std", type=float, default=0.0)
    p.add_argument("--shift", type=int, default=0)
    p.add_argument("--n-workers", type=int, default=8)
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    args = p.parse_args()
    main(per_class=args.per_class, seed=args.seed, n_steps=args.n_steps,
         zeta=args.zeta, eta=args.eta, n_samples=args.n_samples,
         noise_std=args.noise_std, shift=args.shift,
         n_workers=args.n_workers, ckpt=args.ckpt)
