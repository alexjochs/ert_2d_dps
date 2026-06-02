"""WGAN-GP for MNIST — generator used as a CSGM-style prior.

Architecture mirrors ConvVAE for consistency:
  generator:  R^{z_dim} → fc → deconv → deconv → 1×28×28   (sigmoid output)
  critic:     1×28×28   → conv  → conv  → fc → scalar       (no BatchNorm)

Why these choices:
  * Sigmoid output (not tanh) keeps img ∈ [0, 1] so the inversion code can use
    σ = σ_bg + G(z) directly, same as the VAE prior.
  * Critic has no BatchNorm — WGAN-GP's gradient penalty assumes per-sample
    gradients, which BN breaks. LayerNorm or no-norm is correct.
  * Optimizer: Adam(lr=1e-4, β1=0.0, β2=0.9) — the Gulrajani et al. defaults.
  * n_critic = 5, λ_gp = 10 — also paper defaults.

Loss (Wasserstein with gradient penalty, Gulrajani et al. 2017):
    L_D =  E[D(G(z))] − E[D(x)] + λ_gp · E[(‖∇D(x̂)‖₂ − 1)²]   (minimize)
    L_G = -E[D(G(z))]                                          (minimize)
where x̂ = ε·x + (1−ε)·G(z), ε ~ U[0, 1].

Train with: python gan.py train [--epochs N] [--z-dim D]
Sample with: python gan.py sample
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mnist import _load_mnist
from vae import pick_device


HERE = Path(__file__).resolve().parent
CKPT_DIR = HERE / "checkpoints"
OUT_DIR = HERE / "outputs"
DEFAULT_CKPT = CKPT_DIR / "wgan_mnist.pt"


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #

class Generator(nn.Module):
    """z → 1×28×28 image in [0, 1]. Mirrors ConvVAE.decode."""

    def __init__(self, z_dim: int = 64, hidden: int = 64):
        super().__init__()
        self.z_dim = z_dim
        self.hidden = hidden
        self.fc1 = nn.Linear(z_dim, 256)
        self.fc2 = nn.Linear(256, hidden * 2 * 7 * 7)
        self.bn1 = nn.BatchNorm1d(256)
        self.bn2 = nn.BatchNorm1d(hidden * 2 * 7 * 7)
        self.deconv1 = nn.ConvTranspose2d(hidden * 2, hidden, 4, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(hidden)
        self.deconv2 = nn.ConvTranspose2d(hidden, 1, 4, stride=2, padding=1)

    def forward(self, z):
        h = F.relu(self.bn1(self.fc1(z)))
        h = F.relu(self.bn2(self.fc2(h)))
        h = h.view(-1, self.hidden * 2, 7, 7)
        h = F.relu(self.bn3(self.deconv1(h)))
        return torch.sigmoid(self.deconv2(h))

    # Alias used by inversion code (matches ConvVAE.decode signature).
    def decode(self, z):
        return self.forward(z)


class Critic(nn.Module):
    """1×28×28 → scalar. No BatchNorm (WGAN-GP requirement)."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(1, hidden, 4, stride=2, padding=1)          # 14
        self.conv2 = nn.Conv2d(hidden, hidden * 2, 4, stride=2, padding=1) # 7
        self.fc1 = nn.Linear(hidden * 2 * 7 * 7, 256)
        self.fc2 = nn.Linear(256, 1)

    def forward(self, x):
        h = F.leaky_relu(self.conv1(x), 0.2)
        h = F.leaky_relu(self.conv2(h), 0.2)
        h = h.flatten(1)
        h = F.leaky_relu(self.fc1(h), 0.2)
        return self.fc2(h).squeeze(1)


# --------------------------------------------------------------------------- #
# Gradient penalty
# --------------------------------------------------------------------------- #

def gradient_penalty(critic: Critic, x_real: torch.Tensor, x_fake: torch.Tensor) -> torch.Tensor:
    """E[(‖∇D(x̂)‖₂ − 1)²]   with x̂ = ε x_real + (1−ε) x_fake."""
    b = x_real.size(0)
    eps = torch.rand(b, 1, 1, 1, device=x_real.device)
    x_hat = (eps * x_real + (1.0 - eps) * x_fake).requires_grad_(True)
    d_hat = critic(x_hat)
    grads = torch.autograd.grad(
        outputs=d_hat,
        inputs=x_hat,
        grad_outputs=torch.ones_like(d_hat),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    grads = grads.view(b, -1)
    return ((grads.norm(2, dim=1) - 1.0) ** 2).mean()


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #

def _torch_loader(images: np.ndarray, batch_size: int, device):
    """Infinite shuffling loader over (N, 1, 28, 28) tensors."""
    images = torch.from_numpy(images).float().unsqueeze(1)
    n = images.shape[0]
    while True:
        idx = torch.randperm(n)
        for i in range(0, n - batch_size + 1, batch_size):
            yield images[idx[i : i + batch_size]].to(device)


def train(
    epochs: int = 50,
    z_dim: int = 64,
    hidden: int = 64,
    batch_size: int = 128,
    lr: float = 1e-4,
    n_critic: int = 5,
    lambda_gp: float = 10.0,
    max_steps: int | None = None,        # overrides epochs when set (for sanity-check)
    log_every: int = 100,
    sample_every: int = 1000,
    ckpt_every: int = 0,                 # 0 = only save at end; else save every N gen steps
    ckpt_path: Path = DEFAULT_CKPT,
):
    device = pick_device()
    print(f"device: {device}")

    data = _load_mnist()
    train_imgs = data["train_images"]
    print(f"train images: {train_imgs.shape}, dtype={train_imgs.dtype}, "
          f"range=[{train_imgs.min():.3f}, {train_imgs.max():.3f}]")

    G = Generator(z_dim=z_dim, hidden=hidden).to(device)
    D = Critic(hidden=hidden).to(device)

    opt_G = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.0, 0.9))
    opt_D = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.0, 0.9))

    loader = _torch_loader(train_imgs, batch_size, device)

    steps_per_epoch = train_imgs.shape[0] // batch_size
    total_gen_steps = max_steps if max_steps is not None else epochs * steps_per_epoch
    print(f"plan: {total_gen_steps} generator steps "
          f"(n_critic={n_critic}, batch={batch_size}, z_dim={z_dim})")

    t0 = time.time()
    running = {"d_loss": 0.0, "g_loss": 0.0, "gp": 0.0, "w_dist": 0.0, "n": 0}

    for step in range(1, total_gen_steps + 1):
        # ---- D update (n_critic times) ----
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

        running["d_loss"] += float(d_loss.detach())
        running["gp"] += float(gp.detach())
        running["w_dist"] += float((d_real - d_fake).detach())

        # ---- G update ----
        z = torch.randn(batch_size, z_dim, device=device)
        x_fake = G(z)
        g_loss = -D(x_fake).mean()

        opt_G.zero_grad(set_to_none=True)
        g_loss.backward()
        opt_G.step()

        running["g_loss"] += float(g_loss.detach())
        running["n"] += 1

        if step % log_every == 0 or step == 1:
            n = max(1, running["n"])
            print(f"  step {step:6d}/{total_gen_steps}  "
                  f"d={running['d_loss']/n:+.3f}  g={running['g_loss']/n:+.3f}  "
                  f"gp={running['gp']/n:.3f}  W≈{running['w_dist']/n:+.3f}  "
                  f"({(time.time() - t0):.1f}s)")
            running = {k: 0.0 for k in running}
            running["n"] = 0

        if sample_every and step % sample_every == 0:
            _save_sample_grid(G, z_dim, device, OUT_DIR / "gan_samples.png", n=64)

        if ckpt_every and step % ckpt_every == 0:
            CKPT_DIR.mkdir(parents=True, exist_ok=True)
            interim = ckpt_path.with_name(f"{ckpt_path.stem}_step{step:06d}.pt")
            torch.save({
                "z_dim": z_dim, "hidden": hidden,
                "state_dict_G": G.state_dict(),
                "state_dict_D": D.state_dict(),
                "step": step,
            }, interim)
            # Snapshot current samples next to the checkpoint for visual tracking.
            _save_sample_grid(
                G, z_dim, device,
                OUT_DIR / f"gan_samples_step{step:06d}.png", n=64,
            )

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        "z_dim": z_dim,
        "hidden": hidden,
        "state_dict_G": G.state_dict(),
        "state_dict_D": D.state_dict(),
    }, ckpt_path)
    print(f"saved checkpoint to {ckpt_path}")

    _save_sample_grid(G, z_dim, device, OUT_DIR / "gan_samples.png", n=64)
    print(f"saved samples to {OUT_DIR}/gan_samples.png")


# --------------------------------------------------------------------------- #
# Loading / sampling
# --------------------------------------------------------------------------- #

def load(ckpt_path: Path = DEFAULT_CKPT, device=None) -> Generator:
    """Load the generator only (sufficient for CSGM-style inversion)."""
    if device is None:
        device = pick_device()
    payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    G = Generator(z_dim=payload["z_dim"], hidden=payload["hidden"]).to(device)
    G.load_state_dict(payload["state_dict_G"])
    G.eval()
    return G


def _save_sample_grid(G: Generator, z_dim: int, device, save_path: Path, n: int = 64):
    import matplotlib.pyplot as plt
    G.eval()
    with torch.no_grad():
        z = torch.randn(n, z_dim, device=device)
        imgs = G(z).cpu().numpy().squeeze(1)
    G.train()
    g = int(np.ceil(np.sqrt(n)))
    fig, axes = plt.subplots(g, g, figsize=(g, g))
    for i, ax in enumerate(axes.flat):
        if i < n:
            ax.imshow(imgs[i], cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
    fig.tight_layout()
    save_path.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(save_path, dpi=110, bbox_inches="tight")
    import matplotlib.pyplot as _plt
    _plt.close(fig)


def sample_grid(model: Generator, n: int = 64, save_path: Path | None = None):
    device = next(model.parameters()).device
    _save_sample_grid(model, model.z_dim, device,
                      save_path or (OUT_DIR / "gan_samples.png"), n=n)


# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["train", "sample", "sanity"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--z-dim", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--n-critic", type=int, default=5)
    parser.add_argument("--lambda-gp", type=float, default=10.0)
    parser.add_argument("--max-steps", type=int, default=None,
                        help="hard cap on generator steps (overrides --epochs)")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--sample-every", type=int, default=1000)
    parser.add_argument("--ckpt-every", type=int, default=0,
                        help="save interim checkpoint+sample every N gen steps (0=off)")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    args = parser.parse_args()

    if args.cmd == "sanity":
        # Quick end-to-end smoke test: tiny model, few steps, save a grid.
        train(
            epochs=1, z_dim=32, hidden=32, batch_size=64,
            lr=args.lr, n_critic=args.n_critic, lambda_gp=args.lambda_gp,
            max_steps=50, log_every=10, sample_every=0,
            ckpt_path=CKPT_DIR / "wgan_sanity.pt",
        )
        return

    if args.cmd == "train":
        train(
            epochs=args.epochs, z_dim=args.z_dim, hidden=args.hidden,
            batch_size=args.batch_size, lr=args.lr,
            n_critic=args.n_critic, lambda_gp=args.lambda_gp,
            max_steps=args.max_steps,
            log_every=args.log_every, sample_every=args.sample_every,
            ckpt_every=args.ckpt_every,
            ckpt_path=args.ckpt,
        )
    elif args.cmd == "sample":
        G = load(args.ckpt)
        sample_grid(G, n=64, save_path=OUT_DIR / "gan_samples.png")
        print(f"saved samples to {OUT_DIR}/gan_samples.png")


if __name__ == "__main__":
    main()
