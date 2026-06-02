"""Continue WGAN-GP training from an existing checkpoint with data augmentation.

Loads `checkpoints/wgan_mnist.pt` (the 100-epoch baseline) and trains for an
additional `--epochs` epochs over augmented MNIST batches. The augmentation is
small random affine perturbations (rotation + translation) applied on-the-fly,
which effectively expands the training set and reduces the chance of the GAN
memorizing the 60k training images.

Logs per-step losses (d_loss, g_loss, gp, W-estimate) to CSV and produces a
loss-curve plot at the end. Saves the final generator+critic to a new
checkpoint path so we don't clobber the baseline.

Usage:
    python gan_continue.py --epochs 400
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from gan import Critic, Generator, gradient_penalty, _save_sample_grid
from mnist import _load_mnist
from vae import pick_device


HERE = Path(__file__).resolve().parent
CKPT_DIR = HERE / "checkpoints"
OUT_DIR = HERE / "outputs"
LOG_DIR = HERE / "logs"


def _affine_augment(
    x: torch.Tensor,
    max_rot_deg: float = 10.0,
    max_trans_px: float = 2.0,
) -> torch.Tensor:
    """Apply random rotation + translation to a batch of images.

    x: (B, 1, 28, 28). Returns same shape, with each sample independently
    rotated by U[-max_rot, max_rot] degrees and translated by integer-ish
    pixel offsets in U[-max_trans, max_trans]. Uses bilinear sampling.

    Background-fill is zero, which matches MNIST's black background.
    """
    b, _, h, w = x.shape
    device = x.device
    rot = (torch.rand(b, device=device) * 2 - 1) * (max_rot_deg * math.pi / 180.0)
    # affine_grid expects translations normalized to [-1, 1] across the image
    tx = (torch.rand(b, device=device) * 2 - 1) * (2 * max_trans_px / w)
    ty = (torch.rand(b, device=device) * 2 - 1) * (2 * max_trans_px / h)
    cos = torch.cos(rot)
    sin = torch.sin(rot)
    theta = torch.zeros(b, 2, 3, device=device)
    theta[:, 0, 0] = cos
    theta[:, 0, 1] = -sin
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin
    theta[:, 1, 1] = cos
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def _augmented_loader(images: np.ndarray, batch_size: int, device,
                      max_rot_deg: float, max_trans_px: float):
    """Infinite shuffling loader that augments each batch on-the-fly."""
    images = torch.from_numpy(images).float().unsqueeze(1)
    n = images.shape[0]
    while True:
        idx = torch.randperm(n)
        for i in range(0, n - batch_size + 1, batch_size):
            batch = images[idx[i : i + batch_size]].to(device)
            yield _affine_augment(batch, max_rot_deg, max_trans_px)


def continue_train(
    resume_ckpt: Path,
    out_ckpt: Path,
    log_path: Path,
    epochs: int = 400,
    batch_size: int = 128,
    lr: float = 1e-4,
    n_critic: int = 5,
    lambda_gp: float = 10.0,
    max_rot_deg: float = 10.0,
    max_trans_px: float = 2.0,
    log_every: int = 200,
    sample_every: int = 5000,
    ckpt_every: int = 25000,
):
    device = pick_device()
    print(f"device: {device}")

    payload = torch.load(resume_ckpt, map_location=device, weights_only=True)
    z_dim = payload["z_dim"]
    hidden = payload["hidden"]
    G = Generator(z_dim=z_dim, hidden=hidden).to(device)
    D = Critic(hidden=hidden).to(device)
    G.load_state_dict(payload["state_dict_G"])
    D.load_state_dict(payload["state_dict_D"])
    print(f"loaded G+D from {resume_ckpt}  (z_dim={z_dim}, hidden={hidden})")

    opt_G = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.0, 0.9))
    opt_D = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.0, 0.9))

    data = _load_mnist()
    train_imgs = data["train_images"]
    print(f"train images: {train_imgs.shape}  augment: rot±{max_rot_deg}°  trans±{max_trans_px}px")

    loader = _augmented_loader(train_imgs, batch_size, device, max_rot_deg, max_trans_px)
    steps_per_epoch = train_imgs.shape[0] // batch_size
    total_gen_steps = epochs * steps_per_epoch
    print(f"plan: +{epochs} epochs = {total_gen_steps} gen steps "
          f"(n_critic={n_critic}, batch={batch_size})")

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(log_path, "w", newline="")
    log_w = csv.writer(log_fh)
    log_w.writerow(["step", "d_loss", "g_loss", "gp", "w_dist", "wall_s"])

    t0 = time.time()
    running = {"d_loss": 0.0, "g_loss": 0.0, "gp": 0.0, "w_dist": 0.0, "n": 0}

    for step in range(1, total_gen_steps + 1):
        for _ in range(n_critic):
            x_real = next(loader)
            z = torch.randn(x_real.size(0), z_dim, device=device)
            with torch.no_grad():
                x_fake = G(z)
            d_real = D(x_real).mean()
            d_fake = D(x_fake).mean()
            gp = gradient_penalty(D, x_real, x_fake)
            d_loss = d_fake - d_real + lambda_gp * gp
            opt_D.zero_grad(set_to_none=True)
            d_loss.backward()
            opt_D.step()

        z = torch.randn(batch_size, z_dim, device=device)
        x_fake = G(z)
        g_loss = -D(x_fake).mean()
        opt_G.zero_grad(set_to_none=True)
        g_loss.backward()
        opt_G.step()

        d_l = float(d_loss.detach())
        g_l = float(g_loss.detach())
        gp_l = float(gp.detach())
        w_l = float((d_real - d_fake).detach())

        log_w.writerow([step, d_l, g_l, gp_l, w_l, f"{time.time()-t0:.2f}"])
        running["d_loss"] += d_l
        running["g_loss"] += g_l
        running["gp"] += gp_l
        running["w_dist"] += w_l
        running["n"] += 1

        if step % log_every == 0 or step == 1:
            n = max(1, running["n"])
            log_fh.flush()
            print(f"  step {step:7d}/{total_gen_steps}  "
                  f"d={running['d_loss']/n:+.3f}  g={running['g_loss']/n:+.3f}  "
                  f"gp={running['gp']/n:.3f}  W≈{running['w_dist']/n:+.3f}  "
                  f"({(time.time()-t0)/60:.1f}m)")
            running = {k: 0.0 for k in running}
            running["n"] = 0

        if sample_every and step % sample_every == 0:
            _save_sample_grid(G, z_dim, device,
                              OUT_DIR / f"gan_samples_aug_step{step:07d}.png", n=64)

        if ckpt_every and step % ckpt_every == 0:
            interim = out_ckpt.with_name(f"{out_ckpt.stem}_step{step:07d}.pt")
            torch.save({"z_dim": z_dim, "hidden": hidden,
                        "state_dict_G": G.state_dict(),
                        "state_dict_D": D.state_dict(),
                        "step": step}, interim)
            print(f"  saved interim checkpoint to {interim.name}")

    log_fh.close()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"z_dim": z_dim, "hidden": hidden,
                "state_dict_G": G.state_dict(),
                "state_dict_D": D.state_dict()}, out_ckpt)
    print(f"saved final checkpoint to {out_ckpt}")

    _save_sample_grid(G, z_dim, device, OUT_DIR / "gan_samples_aug500.png", n=64)
    print(f"saved samples to {OUT_DIR}/gan_samples_aug500.png")

    _plot_losses(log_path, OUT_DIR / "gan_continue_losses.png")
    print(f"saved loss plot to {OUT_DIR}/gan_continue_losses.png")

    return out_ckpt


def _plot_losses(log_csv: Path, save_path: Path, window: int = 200):
    rows = np.loadtxt(log_csv, delimiter=",", skiprows=1)
    if rows.ndim == 1:
        rows = rows[None, :]
    step = rows[:, 0]
    d_loss = rows[:, 1]
    g_loss = rows[:, 2]
    gp = rows[:, 3]
    w_dist = rows[:, 4]

    def smooth(x, k):
        if len(x) < k:
            return x
        c = np.convolve(x, np.ones(k) / k, mode="valid")
        pad = np.full(len(x) - len(c), np.nan)
        return np.concatenate([pad, c])

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    axes[0, 0].plot(step, d_loss, alpha=0.25, lw=0.5, color="tab:blue")
    axes[0, 0].plot(step, smooth(d_loss, window), lw=1.2, color="tab:blue")
    axes[0, 0].set_title("Critic (D) loss"); axes[0, 0].grid(True, alpha=0.3)
    axes[0, 1].plot(step, g_loss, alpha=0.25, lw=0.5, color="tab:orange")
    axes[0, 1].plot(step, smooth(g_loss, window), lw=1.2, color="tab:orange")
    axes[0, 1].set_title("Generator (G) loss"); axes[0, 1].grid(True, alpha=0.3)
    axes[1, 0].plot(step, gp, alpha=0.25, lw=0.5, color="tab:green")
    axes[1, 0].plot(step, smooth(gp, window), lw=1.2, color="tab:green")
    axes[1, 0].set_title("Gradient penalty (target ≈ 0)"); axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_xlabel("generator step")
    axes[1, 1].plot(step, w_dist, alpha=0.25, lw=0.5, color="tab:red")
    axes[1, 1].plot(step, smooth(w_dist, window), lw=1.2, color="tab:red")
    axes[1, 1].set_title("Wasserstein estimate (D(real) − D(fake))")
    axes[1, 1].grid(True, alpha=0.3); axes[1, 1].set_xlabel("generator step")
    fig.suptitle(f"GAN continued-training losses ({len(step)} steps)")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--resume-ckpt", type=Path,
                   default=CKPT_DIR / "wgan_mnist.pt")
    p.add_argument("--out-ckpt", type=Path,
                   default=CKPT_DIR / "wgan_mnist_aug500.pt")
    p.add_argument("--log-path", type=Path,
                   default=LOG_DIR / "gan_continue_losses.csv")
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--n-critic", type=int, default=5)
    p.add_argument("--lambda-gp", type=float, default=10.0)
    p.add_argument("--max-rot-deg", type=float, default=10.0)
    p.add_argument("--max-trans-px", type=float, default=2.0)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--sample-every", type=int, default=5000)
    p.add_argument("--ckpt-every", type=int, default=25000)
    args = p.parse_args()

    continue_train(
        resume_ckpt=args.resume_ckpt,
        out_ckpt=args.out_ckpt,
        log_path=args.log_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        n_critic=args.n_critic,
        lambda_gp=args.lambda_gp,
        max_rot_deg=args.max_rot_deg,
        max_trans_px=args.max_trans_px,
        log_every=args.log_every,
        sample_every=args.sample_every,
        ckpt_every=args.ckpt_every,
    )


if __name__ == "__main__":
    main()
