"""Batch evaluation of all reconstruction methods across many MNIST digits.

For each method (Tikhonov / L1 / TV / VAE-prior) and each sampled MNIST image:
  * Run the reconstruction
  * Compute PSNR vs ground truth
  * Run the trained MNIST classifier on the reconstruction (clipped to [0, 1])
    and compare its predicted label to the true digit class

Outputs:
  - batch_summary.png      — aggregate bars (PSNR + classifier acc per method)
  - batch_perclass.png     — accuracy per digit class (heatmaps per method)
  - batch_examples.png     — grid of (input, recon-Tikhonov, recon-L1, recon-TV,
                              recon-VAE) for a few interesting examples
  - batch_results.npz      — raw results (PSNR, predicted label, recons) so
                              we can re-render without rerunning
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from classifier import load_classifier, predict
from ert2d import ert2d, param_pack_generator
from mnist import _load_mnist
from regularizers import L1, TV, Tikhonov
from solvers import proximal_gradient_momentum
from vae import load as load_vae, pick_device
from vae_prior_inversion import (
    vae_prior_inversion_class_pick,
    vae_prior_inversion_classcover,
)


DATA_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"


def psnr(recon: np.ndarray, truth: np.ndarray, peak: float = 2.0) -> float:
    mse = float(((recon - truth) ** 2).mean())
    return 10.0 * np.log10(peak * peak / mse) if mse > 0 else float("inf")


def sample_indices(per_class: int, seed: int):
    """Return a list of (true_label, training-set index) balanced across digits."""
    data = _load_mnist()
    labels = data["train_labels"]
    rng = np.random.default_rng(seed)
    selection = []
    for d in range(10):
        candidates = np.flatnonzero(labels == d)
        idxs = rng.choice(candidates, size=per_class, replace=False)
        for i in idxs:
            selection.append((d, int(i)))
    rng.shuffle(selection)
    return selection


def run_methods_on_image(
    img: np.ndarray,
    y_truth: np.ndarray,
    P,
    vae_model,
    *,
    classical_iters: int = 500,
    vae_iters: int = 50,         # anchored refinement converges fast
):
    cond_disb = 1.0 + img
    out = {}

    # --- classical methods (cheap) --------------------------------------- #
    classical_specs = [
        ("Tikhonov", Tikhonov(),                    1e-6),
        ("L1",       L1(),                          3e-5),
        ("TV",       TV(shape=(28, 28), n_iter=40), 5e-5),
    ]
    for name, reg, lam in classical_specs:
        x_hat, _ = proximal_gradient_momentum(
            P, y_truth, reg, lam=lam,
            sigma_bg=1.0, n_iter=classical_iters,
            verbose=False, log_every=classical_iters,
        )
        recon = (1.0 + x_hat).reshape((28, 28), order='F')
        out[name] = recon

    # --- VAE prior (classifier-pick + anchored refine) ------------------- #
    recon_img, info = vae_prior_inversion_class_pick(
        P, y_truth, vae_model,
        lam=5e-4, mu_anchor=1.0, sigma_bg=1.0,
        n_iter=vae_iters, lr=2e-2,
        train_per_class=30, seed=0, verbose=False,
    )
    out["VAE"] = 1.0 + recon_img
    out["_vae_info"] = info     # extra: predicted_class, nn_idx, misfit
    return out


def main(per_class: int = 5, seed: int = 0):
    """Run all methods on per_class * 10 samples (10 classes balanced)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    print(f"device: {device}")

    print("loading VAE + classifier checkpoints...")
    vae_model = load_vae(device=device)
    clf = load_classifier(device=device)

    print("building param pack...")
    P = param_pack_generator((28, 28), 1.0, 10.0, 5.0, data_dir=DATA_DIR)

    selection = sample_indices(per_class, seed)
    print(f"running on {len(selection)} images...")

    data = _load_mnist()
    train_imgs = data["train_images"]

    methods = ["Tikhonov", "L1", "TV", "VAE"]
    results = {m: {"psnr": [], "pred": [], "recon": []} for m in methods}
    vae_predicted_classes = []    # class picked by measurement-space 1-NN
    true_labels = []
    inputs = []

    t0 = time.time()
    for idx, (true_lbl, img_idx) in enumerate(selection):
        img = train_imgs[img_idx]
        inputs.append(img)
        true_labels.append(true_lbl)
        cond_disb = 1.0 + img
        y_truth, _ = ert2d(cond_disb, 1, P)
        recons = run_methods_on_image(img, y_truth, P, vae_model)
        vae_info = recons.pop("_vae_info")
        vae_predicted_classes.append(vae_info["predicted_class"])
        # classify (each recon is in [1, 2], shift to [0, 1] for the classifier)
        for m in methods:
            r = recons[m]
            r_norm = np.clip(r - 1.0, 0.0, 1.0)         # back to [0, 1]
            results[m]["psnr"].append(psnr(r, cond_disb))
            results[m]["pred"].append(int(predict(clf, r_norm)[0]))
            results[m]["recon"].append(r)
        elapsed = time.time() - t0
        eta = elapsed / (idx + 1) * (len(selection) - idx - 1)
        print(f"  [{idx+1:3d}/{len(selection)}] true={true_lbl}  "
              + "  ".join(f"{m}: PSNR={results[m]['psnr'][-1]:.1f}, pred={results[m]['pred'][-1]}"
                          for m in methods)
              + f"   (elapsed {elapsed:.0f}s, ETA {eta:.0f}s)")

    true_labels = np.asarray(true_labels)
    inputs = np.stack(inputs)
    vae_predicted_classes = np.asarray(vae_predicted_classes)

    # The class that the measurement-space 1-NN picked → seed for refinement
    seed_acc = (vae_predicted_classes == true_labels).mean()
    print(f"\nVAE classifier-pick accuracy (1-NN in measurement space):"
          f" {seed_acc:.3f}")

    # ---- aggregate metrics ---------------------------------------------- #
    summary = {}
    for m in methods:
        preds = np.asarray(results[m]["pred"])
        psnrs = np.asarray(results[m]["psnr"])
        acc = (preds == true_labels).mean()
        summary[m] = {"mean_psnr": psnrs.mean(), "std_psnr": psnrs.std(), "acc": acc,
                      "preds": preds, "psnrs": psnrs}
        print(f"\n{m}:  mean PSNR = {psnrs.mean():.2f} ± {psnrs.std():.2f} dB   "
              f"classifier acc = {acc:.3f}")

    # ---- save raw ------------------------------------------------------- #
    save_dict = {
        "true_labels": true_labels,
        "inputs": inputs,
        "vae_predicted_classes": vae_predicted_classes,
    }
    for m in methods:
        save_dict[f"{m}_psnr"] = np.asarray(results[m]["psnr"])
        save_dict[f"{m}_pred"] = np.asarray(results[m]["pred"])
        save_dict[f"{m}_recon"] = np.stack(results[m]["recon"])
    np.savez(OUT_DIR / "batch_results.npz", **save_dict)
    print(f"\nsaved raw → {OUT_DIR}/batch_results.npz")

    # ---- summary bars --------------------------------------------------- #
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    xs = np.arange(len(methods))
    psnrs = [summary[m]["mean_psnr"] for m in methods]
    stds = [summary[m]["std_psnr"] for m in methods]
    axes[0].bar(xs, psnrs, yerr=stds, capsize=6,
                color=["tab:blue", "tab:orange", "tab:green", "tab:red"])
    axes[0].set_xticks(xs); axes[0].set_xticklabels(methods)
    axes[0].set_ylabel("PSNR (dB)"); axes[0].set_title("Mean PSNR (± std)")
    axes[0].grid(True, axis="y", alpha=0.3)

    accs = [summary[m]["acc"] for m in methods] + [seed_acc]
    xs2 = np.arange(len(methods) + 1)
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]
    axes[1].bar(xs2, accs, color=colors)
    axes[1].axhline(0.1, color="black", linestyle="--", linewidth=0.8, label="chance")
    axes[1].set_xticks(xs2)
    axes[1].set_xticklabels(methods + ["VAE-pick\n(1-NN class)"])
    axes[1].set_ylabel("classifier accuracy on recon")
    axes[1].set_title(f"Digit-class recovery  (N = {len(selection)})")
    axes[1].set_ylim(0, 1); axes[1].grid(True, axis="y", alpha=0.3); axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "batch_summary.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {OUT_DIR}/batch_summary.png")

    # ---- per-class confusion ------------------------------------------- #
    titles = methods + ["VAE-pick"]
    preds_all = [results[m]["pred"] for m in methods] + [vae_predicted_classes.tolist()]
    accs_all  = [summary[m]["acc"] for m in methods] + [seed_acc]
    fig, axes = plt.subplots(1, len(titles), figsize=(5 * len(titles), 5))
    for ax, name, preds, acc in zip(axes, titles, preds_all, accs_all):
        cm = np.zeros((10, 10), dtype=int)
        for t, p in zip(true_labels, preds):
            cm[t, p] += 1
        im = ax.imshow(cm, cmap="Blues")
        for i in range(10):
            for j in range(10):
                if cm[i, j]:
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() / 2 else "black",
                            fontsize=7)
        ax.set_xticks(range(10)); ax.set_yticks(range(10))
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.set_title(f"{name}   acc={acc:.2f}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "batch_perclass.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {OUT_DIR}/batch_perclass.png")

    # ---- example grid (first 8 images) ---------------------------------- #
    n_show = min(8, len(selection))
    fig, axes = plt.subplots(n_show, 1 + len(methods),
                             figsize=(2 * (1 + len(methods)), 2 * n_show))
    for r in range(n_show):
        axes[r, 0].imshow(1.0 + inputs[r], cmap="viridis", vmin=1, vmax=2)
        axes[r, 0].set_title(f"GT={true_labels[r]}", fontsize=9)
        axes[r, 0].axis("off")
        for c, m in enumerate(methods, start=1):
            ax = axes[r, c]
            ax.imshow(results[m]["recon"][r], cmap="viridis", vmin=1, vmax=2)
            pred = results[m]["pred"][r]
            mark = "✓" if pred == true_labels[r] else "✗"
            ax.set_title(f"{m}  pred={pred} {mark}\nPSNR {results[m]['psnr'][r]:.1f}",
                         fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "batch_examples.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {OUT_DIR}/batch_examples.png")

    return summary


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--per-class", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    main(per_class=args.per_class, seed=args.seed)
