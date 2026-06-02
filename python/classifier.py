"""Small MNIST classifier used to score reconstructions.

Usage:
    python classifier.py train
    python classifier.py eval     (re-runs test-set accuracy)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mnist import _load_mnist
from vae import pick_device


HERE = Path(__file__).resolve().parent
CKPT = HERE / "checkpoints" / "mnist_classifier.pt"


class LeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        h = F.relu(self.conv1(x))
        h = F.max_pool2d(h, 2)
        h = F.relu(self.conv2(h))
        h = F.max_pool2d(h, 2)
        h = h.flatten(1)
        h = F.relu(self.fc1(h))
        return self.fc2(h)


def train(epochs: int = 5, batch_size: int = 256, lr: float = 1e-3):
    device = pick_device()
    data = _load_mnist()
    Xtr = torch.from_numpy(data["train_images"]).float().unsqueeze(1).to(device)
    Ytr = torch.from_numpy(data["train_labels"].astype(np.int64)).to(device)
    Xte = torch.from_numpy(data["test_images"]).float().unsqueeze(1).to(device)
    Yte = torch.from_numpy(data["test_labels"].astype(np.int64)).to(device)
    model = LeNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = Xtr.shape[0]
    for ep in range(1, epochs + 1):
        model.train()
        idx = torch.randperm(n)
        running = 0.0
        for i in range(0, n, batch_size):
            sl = idx[i : i + batch_size]
            opt.zero_grad()
            logits = model(Xtr[sl])
            loss = F.cross_entropy(logits, Ytr[sl])
            loss.backward()
            opt.step()
            running += loss.item() * len(sl)
        model.eval()
        with torch.no_grad():
            pred = model(Xte).argmax(1)
            acc = (pred == Yte).float().mean().item()
        print(f"  epoch {ep}  train_loss={running/n:.4f}  test_acc={acc:.4f}")
    CKPT.parent.mkdir(exist_ok=True, parents=True)
    torch.save(model.state_dict(), CKPT)
    print(f"saved {CKPT}")


def load_classifier(device=None) -> LeNet:
    if device is None:
        device = pick_device()
    model = LeNet().to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device, weights_only=True))
    model.eval()
    return model


def predict(model: LeNet, images: np.ndarray) -> np.ndarray:
    """images: (N, 28, 28) or (28, 28) in [0, 1]. Returns predicted labels (N,)."""
    if images.ndim == 2:
        images = images[None]
    device = next(model.parameters()).device
    x = torch.from_numpy(images.astype(np.float32)).unsqueeze(1).to(device)
    with torch.no_grad():
        return model(x).argmax(1).cpu().numpy()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "eval"])
    args = p.parse_args()
    if args.cmd == "train":
        train()
    else:
        device = pick_device()
        model = load_classifier(device)
        data = _load_mnist()
        Xte = torch.from_numpy(data["test_images"]).float().unsqueeze(1).to(device)
        Yte = torch.from_numpy(data["test_labels"].astype(np.int64)).to(device)
        with torch.no_grad():
            pred = model(Xte).argmax(1)
            acc = (pred == Yte).float().mean().item()
        print(f"test acc = {acc:.4f}")
