"""Can the ERT measurements distinguish digit classes in principle?

Runs the forward model on N samples per digit class and measures:
  * Average within-class measurement distance ‖y_a − y_b‖ (same digit, different samples)
  * Average between-class measurement distance (different digits)
  * 2D PCA of measurement vectors, colored by class
  * Per-class confusion in measurement space (nearest-neighbor classifier accuracy)

If between-class distances are not noticeably larger than within-class, then
the data doesn't carry digit identity and no regularizer can recover it.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ert2d import ert2d, param_pack_generator
from mnist import _load_mnist


DATA_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"


def run(n_per_class: int = 10, seed: int = 0):
    rng = np.random.default_rng(seed)
    P = param_pack_generator((28, 28), 1.0, 10.0, 5.0, data_dir=DATA_DIR)

    data = _load_mnist()
    train_imgs = data["train_images"]
    train_labels = data["train_labels"]

    # For each class, sample n_per_class indices, run forward.
    samples = []          # list of (label, image)
    ys = []               # list of measurement vectors
    print(f"Running forward on {n_per_class * 10} samples...")
    for d in range(10):
        idxs = rng.choice(np.flatnonzero(train_labels == d), size=n_per_class, replace=False)
        for i in idxs:
            img = train_imgs[i]
            samples.append((d, img))
            cond_disb = 1.0 + img
            y, _ = ert2d(cond_disb, 1, P)
            ys.append(y)
            print(f"  digit {d}  idx {i}", end="\r")
    ys = np.stack(ys)                       # (N, 1900)
    labels = np.array([s[0] for s in samples])
    N = ys.shape[0]
    print(f"\ndone, {N} measurement vectors of length {ys.shape[1]}")

    # ----- pairwise distance matrix --------------------------------------- #
    # (N, N): ‖y_i − y_j‖
    diffs = ys[:, None, :] - ys[None, :, :]
    D = np.linalg.norm(diffs, axis=-1)
    same_class = labels[:, None] == labels[None, :]
    np.fill_diagonal(same_class, False)

    within = D[same_class]
    between = D[~same_class & ~np.eye(N, dtype=bool)]
    print(f"\nMean within-class ‖y_a − y_b‖  = {within.mean():.4f}  (median {np.median(within):.4f})")
    print(f"Mean between-class ‖y_a − y_b‖ = {between.mean():.4f}  (median {np.median(between):.4f})")
    print(f"Ratio between/within           = {between.mean()/within.mean():.3f}")

    # ----- 1-NN classifier accuracy in measurement space ------------------ #
    Dself = D + np.eye(N) * 1e30          # mask self
    nn = Dself.argmin(axis=1)
    nn_pred = labels[nn]
    acc = (nn_pred == labels).mean()
    print(f"\n1-NN accuracy in measurement space = {acc:.3f}  (chance = 0.1)")

    # ----- PCA in measurement space --------------------------------------- #
    yc = ys - ys.mean(0)
    # SVD
    U, S, Vt = np.linalg.svd(yc, full_matrices=False)
    proj = U[:, :2] * S[:2]               # (N, 2)
    print(f"\nTop 5 singular values: {S[:5]}")
    print(f"Variance explained by top 2 components: "
          f"{(S[:2]**2).sum()/(S**2).sum()*100:.1f}%")

    # ----- Confusion matrix (1-NN) --------------------------------------- #
    cm = np.zeros((10, 10), dtype=int)
    for true_lbl, pred_lbl in zip(labels, nn_pred):
        cm[true_lbl, pred_lbl] += 1

    # ----- Figures -------------------------------------------------------- #
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # (a) histograms within vs between
    ax = axes[0]
    bins = np.linspace(0, D.max(), 50)
    ax.hist(within, bins=bins, alpha=0.5, label="within-class", density=True)
    ax.hist(between, bins=bins, alpha=0.5, label="between-class", density=True)
    ax.set_xlabel("‖y_a − y_b‖"); ax.set_title("Measurement-space pairwise distance")
    ax.legend(); ax.grid(alpha=0.3)

    # (b) PCA
    ax = axes[1]
    cmap = plt.cm.tab10
    for d in range(10):
        m = labels == d
        ax.scatter(proj[m, 0], proj[m, 1], color=cmap(d), label=str(d), alpha=0.7, s=40)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.set_title(f"PCA of measurement vectors  (top-2 ev = "
                 f"{(S[:2]**2).sum()/(S**2).sum()*100:.0f}%)")
    ax.legend(loc="best", fontsize=8, ncol=2); ax.grid(alpha=0.3)

    # (c) confusion matrix
    ax = axes[2]
    im = ax.imshow(cm, cmap="Blues")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"1-NN in measurement space  (acc = {acc:.2f})")
    plt.colorbar(im, ax=ax, fraction=0.046)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "distinguishability.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"\nsaved {OUT_DIR}/distinguishability.png")

    return {
        "within_mean": within.mean(),
        "between_mean": between.mean(),
        "nn_accuracy": acc,
        "confusion": cm,
    }


if __name__ == "__main__":
    run(n_per_class=15, seed=0)
