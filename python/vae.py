"""Small convolutional VAE for MNIST.

Architecture:
  encoder:  1×28×28  → conv → conv → fc → (μ, logσ²)   in R^{z_dim}
  decoder:  R^{z_dim} → fc → deconv → deconv → 1×28×28  with sigmoid output

The decoder output is in [0, 1] — matches the MNIST image range and is fed
directly into the ERT pipeline as the conductivity perturbation x.

Loss: binary cross-entropy reconstruction + β · KL divergence to N(0, I).

Train with: python vae.py train [--epochs N] [--z-dim D]
Sample with: python vae.py sample
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mnist import _load_mnist


HERE = Path(__file__).resolve().parent
CKPT_DIR = HERE / "checkpoints"
OUT_DIR = HERE / "outputs"
DEFAULT_CKPT = CKPT_DIR / "vae_mnist.pt"


def pick_device(prefer_mps: bool = True) -> torch.device:
    if prefer_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #

class ConvVAE(nn.Module):
    def __init__(self, z_dim: int = 20, hidden: int = 32):
        super().__init__()
        self.z_dim = z_dim
        self.hidden = hidden

        # encoder
        self.enc_conv1 = nn.Conv2d(1, hidden, 4, stride=2, padding=1)        # 14x14
        self.enc_conv2 = nn.Conv2d(hidden, hidden * 2, 4, stride=2, padding=1)  # 7x7
        self.enc_fc = nn.Linear(hidden * 2 * 7 * 7, 256)
        self.fc_mu = nn.Linear(256, z_dim)
        self.fc_logvar = nn.Linear(256, z_dim)

        # decoder
        self.dec_fc1 = nn.Linear(z_dim, 256)
        self.dec_fc2 = nn.Linear(256, hidden * 2 * 7 * 7)
        self.dec_conv1 = nn.ConvTranspose2d(hidden * 2, hidden, 4, stride=2, padding=1)
        self.dec_conv2 = nn.ConvTranspose2d(hidden, 1, 4, stride=2, padding=1)

    # ------ encoder ------------------------------------------------------- #
    def encode(self, x):
        h = F.relu(self.enc_conv1(x))
        h = F.relu(self.enc_conv2(h))
        h = h.flatten(1)
        h = F.relu(self.enc_fc(h))
        return self.fc_mu(h), self.fc_logvar(h)

    # ------ decoder ------------------------------------------------------- #
    def decode(self, z):
        h = F.relu(self.dec_fc1(z))
        h = F.relu(self.dec_fc2(h))
        h = h.view(-1, self.hidden * 2, 7, 7)
        h = F.relu(self.dec_conv1(h))
        return torch.sigmoid(self.dec_conv2(h))

    # ------ full forward -------------------------------------------------- #
    def forward(self, x):
        mu, logvar = self.encode(x)
        std = (0.5 * logvar).exp()
        z = mu + std * torch.randn_like(std)
        return self.decode(z), mu, logvar


def vae_loss(recon, target, mu, logvar, beta: float = 1.0):
    bce = F.binary_cross_entropy(recon, target, reduction="sum")
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return bce + beta * kld, bce, kld


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #

def _torch_loader(images: np.ndarray, batch_size: int, shuffle: bool, device):
    images = torch.from_numpy(images).float().unsqueeze(1)         # (N,1,28,28)
    n = images.shape[0]
    while True:
        idx = torch.randperm(n) if shuffle else torch.arange(n)
        for i in range(0, n, batch_size):
            yield images[idx[i : i + batch_size]].to(device)


def train(
    epochs: int = 20,
    z_dim: int = 20,
    hidden: int = 32,
    batch_size: int = 256,
    lr: float = 1e-3,
    beta: float = 1.0,
    ckpt_path: Path = DEFAULT_CKPT,
):
    device = pick_device()
    print(f"device: {device}")

    data = _load_mnist()
    train_imgs = data["train_images"]   # (60000, 28, 28), float in [0, 1]
    test_imgs = data["test_images"]

    model = ConvVAE(z_dim=z_dim, hidden=hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    train_loader = _torch_loader(train_imgs, batch_size, shuffle=True, device=device)
    steps_per_epoch = train_imgs.shape[0] // batch_size

    for epoch in range(1, epochs + 1):
        model.train()
        running = {"loss": 0.0, "bce": 0.0, "kld": 0.0}
        for _ in range(steps_per_epoch):
            xb = next(train_loader)
            opt.zero_grad()
            recon, mu, logvar = model(xb)
            loss, bce, kld = vae_loss(recon, xb, mu, logvar, beta=beta)
            loss.backward()
            opt.step()
            running["loss"] += loss.item()
            running["bce"] += bce.item()
            running["kld"] += kld.item()
        n = steps_per_epoch * batch_size
        print(f"  epoch {epoch:3d}  loss={running['loss']/n:.4f}  "
              f"bce={running['bce']/n:.4f}  kld={running['kld']/n:.4f}")

    # quick test-set eval
    model.eval()
    with torch.no_grad():
        xt = torch.from_numpy(test_imgs[:1024]).float().unsqueeze(1).to(device)
        recon, mu, logvar = model(xt)
        loss, bce, kld = vae_loss(recon, xt, mu, logvar, beta=beta)
        print(f"  test (1024 samples)  loss={loss.item()/1024:.4f}")

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        "z_dim": z_dim,
        "hidden": hidden,
        "state_dict": model.state_dict(),
    }, ckpt_path)
    print(f"saved checkpoint to {ckpt_path}")


# --------------------------------------------------------------------------- #
# Loading / sampling
# --------------------------------------------------------------------------- #

def load(ckpt_path: Path = DEFAULT_CKPT, device=None) -> ConvVAE:
    if device is None:
        device = pick_device()
    payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = ConvVAE(z_dim=payload["z_dim"], hidden=payload["hidden"]).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def sample_grid(model: ConvVAE, n: int = 64, save_path: Path | None = None):
    import matplotlib.pyplot as plt
    device = next(model.parameters()).device
    with torch.no_grad():
        z = torch.randn(n, model.z_dim, device=device)
        imgs = model.decode(z).cpu().numpy().squeeze(1)
    g = int(np.ceil(np.sqrt(n)))
    fig, axes = plt.subplots(g, g, figsize=(g, g))
    for i, ax in enumerate(axes.flat):
        if i < n:
            ax.imshow(imgs[i], cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
    fig.tight_layout()
    if save_path:
        save_path.parent.mkdir(exist_ok=True, parents=True)
        fig.savefig(save_path, dpi=110, bbox_inches="tight")
    return fig


def reconstruct_grid(model: ConvVAE, n: int = 8, save_path: Path | None = None):
    """Show test-set images alongside their VAE reconstructions."""
    import matplotlib.pyplot as plt
    data = _load_mnist()
    device = next(model.parameters()).device
    imgs = data["test_images"][:n]
    xt = torch.from_numpy(imgs).float().unsqueeze(1).to(device)
    with torch.no_grad():
        recon, _, _ = model(xt)
    recon = recon.cpu().numpy().squeeze(1)
    fig, axes = plt.subplots(2, n, figsize=(1.5 * n, 3))
    for i in range(n):
        axes[0, i].imshow(imgs[i], cmap="gray"); axes[0, i].axis("off")
        axes[1, i].imshow(recon[i], cmap="gray"); axes[1, i].axis("off")
    axes[0, 0].set_title("input", loc="left", fontsize=9)
    axes[1, 0].set_title("recon", loc="left", fontsize=9)
    fig.tight_layout()
    if save_path:
        save_path.parent.mkdir(exist_ok=True, parents=True)
        fig.savefig(save_path, dpi=110, bbox_inches="tight")
    return fig


# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["train", "sample"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--z-dim", type=int, default=20)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=1.0)
    args = parser.parse_args()

    if args.cmd == "train":
        train(epochs=args.epochs, z_dim=args.z_dim, hidden=args.hidden,
              batch_size=args.batch_size, lr=args.lr, beta=args.beta)
        model = load()
        sample_grid(model, n=64, save_path=OUT_DIR / "vae_samples.png")
        reconstruct_grid(model, n=8, save_path=OUT_DIR / "vae_reconstructions.png")
        print(f"saved samples to {OUT_DIR}/vae_samples.png")
    elif args.cmd == "sample":
        model = load()
        sample_grid(model, n=64, save_path=OUT_DIR / "vae_samples.png")
        reconstruct_grid(model, n=8, save_path=OUT_DIR / "vae_reconstructions.png")
        print(f"saved samples to {OUT_DIR}/vae_samples.png")


if __name__ == "__main__":
    main()
