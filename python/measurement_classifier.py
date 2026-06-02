"""Measurement-space classifier and no-optimization VAE baseline.

Two diagnostics:

  (a) 1-NN classifier over the forward-model outputs of K MNIST training
      samples per class. For a test measurement y_truth, predict the class
      of the nearest training measurement. This is the *upper bound* for any
      method that classifies from raw measurements alone.

  (b) Per-class prototype-init misfit, NO optimization. For each class c,
      take the mean of encoder(sample_c) over several samples, decode to a
      pixel image, run forward, and record the misfit. The class with the
      lowest no-optimization misfit is our 'naive VAE prototype' prediction.

If (a) >> our VAE-prior method, the bottleneck is our latent-space
optimization (it moves z out of the correct class basin).
If (b) ≈ (a), the VAE prototype already retrieves the class — no opt needed.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from classifier import load_classifier, predict
from ert2d import ert2d, param_pack_generator
from mnist import _load_mnist
from vae import load as load_vae, pick_device
from vae_prior_inversion import encode_image


DATA_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"


def build_training_measurements(P, per_class: int, seed: int = 0):
    """Forward K MNIST training samples per class. Returns (y_arr, labels)."""
    rng = np.random.default_rng(seed)
    data = _load_mnist()
    imgs, labels = data["train_images"], data["train_labels"]
    ys, ls, picks = [], [], []
    for d in range(10):
        idxs = rng.choice(np.flatnonzero(labels == d), size=per_class, replace=False)
        for i in idxs:
            y, _ = ert2d(1.0 + imgs[i], 1, P)
            ys.append(y); ls.append(d); picks.append(i)
    return np.stack(ys), np.asarray(ls), np.asarray(picks)


def build_test_set(P, per_class: int, seed: int = 0):
    """Disjoint test selection."""
    rng = np.random.default_rng(seed + 9999)
    data = _load_mnist()
    imgs, labels = data["train_images"], data["train_labels"]
    sel = []
    for d in range(10):
        idxs = rng.choice(np.flatnonzero(labels == d), size=per_class, replace=False)
        sel.extend([(d, int(i)) for i in idxs])
    rng.shuffle(sel)
    return sel


def class_prototype_z(model, per_class_samples: int = 8, seed: int = 0):
    """Per-class mean of encoder(sample) over K samples → (10, z_dim)."""
    rng = np.random.default_rng(seed)
    data = _load_mnist()
    imgs, labels = data["train_images"], data["train_labels"]
    protos = []
    for d in range(10):
        idxs = rng.choice(np.flatnonzero(labels == d), size=per_class_samples, replace=False)
        zs = np.stack([encode_image(model, imgs[i]) for i in idxs])
        protos.append(zs.mean(0))
    return np.stack(protos)


def decode_to_image(model, z) -> np.ndarray:
    """Decode a single z vector to a 28×28 image in [0, 1]."""
    import torch
    device = next(model.parameters()).device
    if z.ndim == 1:
        z = z[None]
    zt = torch.from_numpy(z.astype(np.float32)).to(device)
    with torch.no_grad():
        return model.decode(zt).cpu().numpy().reshape(28, 28)


def main(train_per_class: int = 30, test_per_class: int = 3, seed: int = 0):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    print(f"device: {device}")

    print("building param pack...")
    P = param_pack_generator((28, 28), 1.0, 10.0, 5.0, data_dir=DATA_DIR)

    print(f"forwarding training set ({train_per_class}/class)...")
    ytr, ltr, _ = build_training_measurements(P, train_per_class, seed=seed)

    print(f"forwarding {test_per_class}/class test set...")
    test_sel = build_test_set(P, test_per_class, seed=seed)
    data = _load_mnist()
    test_imgs = np.stack([data["train_images"][i] for _, i in test_sel])
    test_labels = np.asarray([t for t, _ in test_sel])
    yte = np.stack([ert2d(1.0 + img, 1, P)[0] for img in test_imgs])

    # --- 1-NN classifier in measurement space ---------------------------- #
    print("\n(1) 1-NN in measurement space:")
    diffs = yte[:, None, :] - ytr[None, :, :]
    D = np.linalg.norm(diffs, axis=-1)
    nn_pred = ltr[D.argmin(axis=1)]
    acc_1nn = (nn_pred == test_labels).mean()
    print(f"   accuracy = {acc_1nn:.3f}  (chance 0.1)")

    # --- Class-prototype in measurement space ---------------------------- #
    # mean measurement per class
    proto_y = np.stack([ytr[ltr == d].mean(0) for d in range(10)])
    proto_pred = np.array([
        int(np.argmin(np.linalg.norm(y[None] - proto_y, axis=-1))) for y in yte
    ])
    acc_proto_y = (proto_pred == test_labels).mean()
    print(f"\n(2) Class-mean-measurement nearest:")
    print(f"   accuracy = {acc_proto_y:.3f}")

    # --- VAE class-prototype z, NO OPTIMIZATION -------------------------- #
    print(f"\n(3) VAE class-prototype (no opt):")
    vae_model = load_vae(device=device)
    protos_z = class_prototype_z(vae_model, per_class_samples=8, seed=seed)
    # Forward each prototype's decoded image
    proto_imgs = np.stack([decode_to_image(vae_model, protos_z[d]) for d in range(10)])
    proto_ys = np.stack([ert2d(1.0 + img, 1, P)[0] for img in proto_imgs])

    vae_noopt_pred = []
    for y in yte:
        residuals = np.array([np.linalg.norm(y - py) for py in proto_ys])
        vae_noopt_pred.append(int(np.argmin(residuals)))
    vae_noopt_pred = np.asarray(vae_noopt_pred)
    acc_vae_noopt = (vae_noopt_pred == test_labels).mean()
    print(f"   accuracy = {acc_vae_noopt:.3f}")
    print(f"\n   (this is what argmin-misfit over class basins gives BEFORE optimization)")

    # --- Per-class confusion matrices ----------------------------------- #
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, name, preds, acc in zip(
        axes,
        ["1-NN measurement", "Class-mean measurement", "VAE prototype (no opt)"],
        [nn_pred, proto_pred, vae_noopt_pred],
        [acc_1nn, acc_proto_y, acc_vae_noopt],
    ):
        cm = np.zeros((10, 10), dtype=int)
        for t, p in zip(test_labels, preds):
            cm[t, p] += 1
        im = ax.imshow(cm, cmap="Blues")
        for i in range(10):
            for j in range(10):
                if cm[i, j]:
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() / 2 else "black",
                            fontsize=8)
        ax.set_xticks(range(10)); ax.set_yticks(range(10))
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.set_title(f"{name}\nacc = {acc:.2f}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "measurement_classifier.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"\nsaved {OUT_DIR}/measurement_classifier.png")

    return {
        "acc_1nn": acc_1nn,
        "acc_proto_y": acc_proto_y,
        "acc_vae_noopt": acc_vae_noopt,
    }


if __name__ == "__main__":
    main(train_per_class=30, test_per_class=3)
