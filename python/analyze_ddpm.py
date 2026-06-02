"""Diagnostic: compare DDPM samples vs real MNIST vs augmentation-degraded MNIST.

Tests the hypothesis that the rot/trans augmentation is diluting + blurring the
prior (thinner strokes, lower contrast, tilted/off-center digits).
"""
import numpy as np
import torch

from mnist import _load_mnist
from diffusion import load, ddim_sample, _affine_augment, _to_tensor


def stats(imgs01: np.ndarray, name: str):
    """imgs01: (N, 28, 28) in [0,1]. Print distribution summaries."""
    fg = imgs01 > 0.5                       # "ink" pixels
    mass = imgs01.sum(axis=(1, 2))          # total ink
    peak = imgs01.max(axis=(1, 2))          # brightest pixel
    on_frac = fg.mean(axis=(1, 2))          # fraction of frame inked
    # mean ink intensity (over inked pixels) -> contrast/boldness proxy
    ink_mean = np.array([im[m].mean() if m.any() else 0.0
                         for im, m in zip(imgs01, fg)])
    # sharpness: mean |gradient| (Sobel-ish via np.gradient)
    gy, gx = np.gradient(imgs01, axis=(1, 2))
    sharp = np.sqrt(gx**2 + gy**2).mean(axis=(1, 2))
    # tilt: orientation of principal axis from central moments (degrees)
    tilt = np.array([_orientation(im) for im in imgs01])
    # centroid offset from center (pixels)
    off = np.array([_centroid_offset(im) for im in imgs01])

    def s(a):
        return f"{a.mean():6.3f} ± {a.std():5.3f}"
    print(f"\n[{name}]  N={len(imgs01)}")
    print(f"  peak intensity   {s(peak)}   (real MNIST ~1.0, bold)")
    print(f"  ink mean (>0.5)  {s(ink_mean)}   boldness/contrast")
    print(f"  on-fraction      {s(on_frac)}   stroke coverage")
    print(f"  total mass       {s(mass)}")
    print(f"  sharpness |grad| {s(sharp)}   edge crispness")
    print(f"  |tilt| deg       {s(np.abs(tilt))}   spread of rotation")
    print(f"  centroid off px  {s(off)}   translation spread")


def _orientation(im):
    ys, xs = np.nonzero(im > 0.3)
    if len(xs) < 5:
        return 0.0
    w = im[ys, xs]
    cx = (xs * w).sum() / w.sum()
    cy = (ys * w).sum() / w.sum()
    mxx = (w * (xs - cx) ** 2).sum() / w.sum()
    myy = (w * (ys - cy) ** 2).sum() / w.sum()
    mxy = (w * (xs - cx) * (ys - cy)).sum() / w.sum()
    return 0.5 * np.degrees(np.arctan2(2 * mxy, mxx - myy))


def _centroid_offset(im):
    ys, xs = np.nonzero(im > 0.3)
    if len(xs) < 5:
        return 0.0
    w = im[ys, xs]
    cx = (xs * w).sum() / w.sum()
    cy = (ys * w).sum() / w.sum()
    return np.hypot(cx - 13.5, cy - 13.5)


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    data = _load_mnist()
    N = 512

    real = data["train_images"][:N].astype(np.float32)        # [0,1]
    stats(real, "REAL MNIST (clean, what we want)")

    # augmentation-degraded real (same recipe as training)
    rt = torch.from_numpy(real).unsqueeze(1)
    aug = _affine_augment(rt, max_rot_deg=10.0, max_trans_px=2.0)
    stats(aug.squeeze(1).numpy(), "REAL MNIST + train augmentation (rot10/trans2)")

    # DDPM samples from the val-loss-best checkpoint used for DPS
    ckpt = "checkpoints/ddpm_mnist_step0160000.pt"
    model, diff = load(ckpt)
    print(f"\nsampling {N} from {ckpt} ...")
    gen = ddim_sample(model, diff, N, steps=100, seed=0).cpu().numpy().squeeze(1)
    stats(gen, "DDPM SAMPLES (current model)")


if __name__ == "__main__":
    main()


def figure():
    """clean real | augmented real | DDPM — visual proof the model matches the
    *augmented* distribution, not clean MNIST."""
    import matplotlib.pyplot as plt
    torch.manual_seed(0); np.random.seed(0)
    data = _load_mnist()
    real = data["train_images"][:16].astype(np.float32)
    rt = torch.from_numpy(real).unsqueeze(1)
    aug = _affine_augment(rt, 10.0, 2.0).squeeze(1).numpy()
    model, diff = load("checkpoints/ddpm_mnist_step0160000.pt")
    gen = ddim_sample(model, diff, 16, steps=100, seed=1).cpu().numpy().squeeze(1)
    fig, axes = plt.subplots(3, 16, figsize=(16, 3.4))
    for j in range(16):
        for row, (im, lab) in enumerate([(real[j], "clean real"),
                                         (aug[j], "real+aug"),
                                         (gen[j], "DDPM")]):
            axes[row, j].imshow(im, cmap="gray", vmin=0, vmax=1)
            axes[row, j].axis("off")
            if j == 0:
                axes[row, j].set_ylabel(lab, rotation=0, ha="right",
                                        va="center", fontsize=11)
                axes[row, j].axis("on"); axes[row, j].set_xticks([]); axes[row, j].set_yticks([])
    fig.suptitle("clean MNIST  vs  MNIST+train-aug  vs  DDPM samples", fontsize=13)
    fig.tight_layout()
    fig.savefig("outputs/ddpm_vs_aug_vs_clean.png", dpi=110, bbox_inches="tight")
    print("saved outputs/ddpm_vs_aug_vs_clean.png")
