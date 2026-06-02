"""MNIST sample loader (replaces Draw_A_Random_MNIST_Sample.m).

The conductivity perturbation we feed into the forward model is the raw MNIST
image (pixel values already in [0, 1]); the full ground-truth conductivity is
`sigma_background + image`.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.io import loadmat


DATA_DIR = Path(__file__).resolve().parent.parent
MNIST_PATH = DATA_DIR / "MNIST Data" / "mnist.mat"


@lru_cache(maxsize=1)
def _load_mnist():
    d = loadmat(MNIST_PATH, struct_as_record=False, squeeze_me=True)
    train = d["training"]
    test = d["test"]
    # images are stored (28, 28, N); move N to the front for easy indexing
    return {
        "train_images": np.transpose(train.images, (2, 0, 1)),
        "train_labels": train.labels,
        "test_images": np.transpose(test.images, (2, 0, 1)),
        "test_labels": test.labels,
    }


def draw_sample(
    index: int | None = None,
    digit: int | None = None,
    split: str = "train",
    rng: np.random.Generator | int | None = None,
) -> tuple[np.ndarray, int]:
    """Return (image, label).

    - If ``index`` is given, take that exact image.
    - Else if ``digit`` is given, draw a random image of that class.
    - Else, draw uniformly at random from the split.
    """
    data = _load_mnist()
    imgs = data[f"{split}_images"]
    labels = data[f"{split}_labels"]

    if isinstance(rng, (int, np.integer)) or rng is None:
        rng = np.random.default_rng(rng)

    if index is not None:
        i = int(index)
    elif digit is not None:
        candidates = np.flatnonzero(labels == int(digit))
        if candidates.size == 0:
            raise ValueError(f"no images of digit {digit} in {split} split")
        i = int(rng.choice(candidates))
    else:
        i = int(rng.integers(imgs.shape[0]))

    return imgs[i].astype(float), int(labels[i])


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    for ax, digit in zip(axes.flat, range(10)):
        img, label = draw_sample(digit=digit, rng=rng)
        ax.imshow(img, cmap="gray")
        ax.set_title(f"label = {label}")
        ax.axis("off")
    fig.tight_layout()
    out = Path(__file__).resolve().parent / "outputs" / "mnist_samples.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"saved {out}")
