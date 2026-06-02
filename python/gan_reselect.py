"""Post-hoc classifier-aware selection rules over saved per-restart recons.

Loads `gan_batch_results.npz` (must have been written by the updated
gan_batch_eval.py that saves `all_recons` + `all_misfits`) and re-scores each
image's `n_restarts` candidates under several rules, then reports PSNR /
classifier-accuracy for each rule alongside the baseline (argmin misfit).

Rules implemented:
  - baseline           : winner = argmin(final_misfit)            [what was saved]
  - rule_A_threshold   : drop restarts with classifier_conf < τ, then argmin(misfit)
                         on what remains (falls back to baseline if all filtered)
  - rule_B_jointrank   : avg_rank(misfit_asc, conf_desc) per restart, pick lowest
  - rule_C_majority    : majority-vote predicted class across restarts,
                         then argmin(misfit) within the winning class
                         (ties broken by classifier confidence)

All rules are deterministic given the saved per-restart recons.

Important caveat for interpretation
-----------------------------------
We evaluate "classifier accuracy" using the same MNIST classifier (`classifier.py`)
that drives Rules A–C. That biases the accuracy metric upward for rules that use
the classifier. PSNR is unaffected and is the cleaner comparison.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from classifier import load_classifier


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"


def _psnr(recon, truth, peak=2.0):
    mse = float(((recon - truth) ** 2).mean())
    return 10.0 * np.log10(peak * peak / mse) if mse > 0 else float("inf")


def _classifier_probs(clf, recons_28: np.ndarray) -> np.ndarray:
    """Run classifier on (K, 28, 28) recons in [0, 1] → (K, 10) softmax probs.

    Recons coming from inversion are in conductivity space [1, 2]; caller is
    expected to clip to [0, 1] before passing in.
    """
    device = next(clf.parameters()).device
    x = torch.from_numpy(recons_28.astype(np.float32)).unsqueeze(1).to(device)
    with torch.no_grad():
        logits = clf(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
    return probs


# --------------------------------------------------------------------------- #
# Selection rules. Each takes per-image arrays and returns the chosen index.
# --------------------------------------------------------------------------- #

def baseline(misfits, probs):
    return int(np.argmin(misfits))


def rule_A_threshold(misfits, probs, tau: float = 0.8):
    """Filter to confident-classifier restarts, then argmin(misfit)."""
    conf = probs.max(axis=1)
    mask = conf >= tau
    if not mask.any():
        return baseline(misfits, probs)
    restricted = np.where(mask, misfits, np.inf)
    return int(np.argmin(restricted))


def rule_B_jointrank(misfits, probs):
    """Avg rank of (misfit_asc, conf_desc); lower-rank-sum wins."""
    conf = probs.max(axis=1)
    rank_misfit = np.argsort(np.argsort(misfits))                      # 0 = best
    rank_conf = np.argsort(np.argsort(-conf))                          # 0 = best
    score = rank_misfit + rank_conf
    return int(np.argmin(score))


def rule_C_majority(misfits, probs):
    """Majority-vote predicted class, then argmin(misfit) within that class.

    If multiple classes tie in vote count, pick the class with highest mean
    classifier confidence.
    """
    preds = probs.argmax(axis=1)                                       # (K,)
    conf = probs.max(axis=1)
    classes, counts = np.unique(preds, return_counts=True)
    top_count = counts.max()
    tied = classes[counts == top_count]
    if len(tied) == 1:
        winning_class = int(tied[0])
    else:
        mean_conf_per_class = [conf[preds == c].mean() for c in tied]
        winning_class = int(tied[int(np.argmax(mean_conf_per_class))])

    mask = preds == winning_class
    restricted = np.where(mask, misfits, np.inf)
    return int(np.argmin(restricted))


RULES = {
    "baseline (argmin misfit)": baseline,
    "Rule A (conf-threshold)":  rule_A_threshold,
    "Rule B (joint-rank)":      rule_B_jointrank,
    "Rule C (majority+misfit)": rule_C_majority,
}


# --------------------------------------------------------------------------- #

def main(npz_path: Path, sigma_bg: float = 1.0, save_dir: Path | None = None):
    save_dir = Path(save_dir) if save_dir is not None else npz_path.parent
    data = np.load(npz_path, allow_pickle=False)

    required = {"all_recons", "all_misfits", "true_labels", "inputs"}
    missing = required - set(data.files)
    if missing:
        raise SystemExit(
            f"npz at {npz_path} is missing keys {missing}. "
            f"Was it generated before per-restart saving was added to gan_batch_eval.py? "
            f"Re-run the batch to regenerate."
        )

    all_recons = data["all_recons"]      # (N, K, 28, 28) in conductivity-space [1, 2]
    all_misfits = data["all_misfits"]    # (N, K)
    true_labels = data["true_labels"]    # (N,)
    inputs = data["inputs"]              # (N, 28, 28)
    n_imgs, n_restarts = all_misfits.shape
    print(f"loaded {n_imgs} images × {n_restarts} restarts from {npz_path.name}")

    # Classifier probs for every (image, restart) recon. Shift back to [0, 1].
    clf = load_classifier()
    print(f"computing classifier probs on {n_imgs * n_restarts} recons...")
    flat = np.clip(all_recons - sigma_bg, 0.0, 1.0).reshape(-1, 28, 28)
    probs_flat = _classifier_probs(clf, flat)
    probs = probs_flat.reshape(n_imgs, n_restarts, 10)

    # Apply each rule, collect picks
    results = {}
    cond_disb_truth = sigma_bg + inputs                                # (N, 28, 28)
    for rule_name, rule_fn in RULES.items():
        picks = np.zeros(n_imgs, dtype=int)
        for i in range(n_imgs):
            picks[i] = rule_fn(all_misfits[i], probs[i])
        chosen_recons = np.stack([all_recons[i, picks[i]] for i in range(n_imgs)])
        chosen_preds = np.array([probs[i, picks[i]].argmax() for i in range(n_imgs)])
        psnrs = np.array([_psnr(chosen_recons[i], cond_disb_truth[i])
                          for i in range(n_imgs)])
        acc = float((chosen_preds == true_labels).mean())
        results[rule_name] = {
            "picks": picks, "preds": chosen_preds,
            "psnrs": psnrs, "acc": acc,
            "mean_psnr": float(psnrs.mean()), "std_psnr": float(psnrs.std()),
        }
        print(f"  {rule_name:30s}  PSNR={psnrs.mean():.2f}±{psnrs.std():.2f}  acc={acc:.3f}")

    # Save markdown summary + a comparison plot
    save_dir.mkdir(parents=True, exist_ok=True)
    md_path = save_dir / "reselect_summary.md"
    with open(md_path, "w") as f:
        f.write(f"# Reselection rules on {npz_path.name}\n\n")
        f.write(f"N = {n_imgs} images, K = {n_restarts} restarts each.\n\n")
        f.write("| Rule | Mean PSNR (dB) | Accuracy |\n|---|---|---|\n")
        for name, r in results.items():
            f.write(f"| {name} | {r['mean_psnr']:.2f} ± {r['std_psnr']:.2f} | {r['acc']:.3f} |\n")
        f.write("\n**Caveat:** Rules A–C use the same MNIST classifier that we evaluate "
                "with, so the accuracy column is biased upward for those rules. PSNR is "
                "the cleaner comparison.\n")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    names = list(results.keys())
    psnr_vals = [results[n]["mean_psnr"] for n in names]
    psnr_stds = [results[n]["std_psnr"] for n in names]
    acc_vals  = [results[n]["acc"] for n in names]
    xs = np.arange(len(names))
    axes[0].bar(xs, psnr_vals, yerr=psnr_stds, capsize=6, color="tab:red")
    axes[0].set_xticks(xs); axes[0].set_xticklabels(
        [n.split(" (")[0] for n in names], rotation=20, ha="right")
    axes[0].set_ylabel("PSNR (dB)"); axes[0].set_title("Mean PSNR by selection rule")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[1].bar(xs, acc_vals, color="tab:red")
    axes[1].set_xticks(xs); axes[1].set_xticklabels(
        [n.split(" (")[0] for n in names], rotation=20, ha="right")
    axes[1].set_ylabel("classifier accuracy"); axes[1].set_ylim(0, 1)
    axes[1].set_title("Accuracy by selection rule (biased — see note)")
    axes[1].axhline(0.1, color="black", linestyle="--", linewidth=0.8, label="chance")
    axes[1].grid(True, axis="y", alpha=0.3); axes[1].legend()
    fig.tight_layout()
    fig.savefig(save_dir / "reselect_comparison.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"\nsaved → {md_path}")
    print(f"saved → {save_dir}/reselect_comparison.png")

    # Save the raw per-rule picks + chosen-recon arrays for downstream analysis
    np.savez(
        save_dir / "reselect_picks.npz",
        true_labels=true_labels,
        **{f"{name.split(' ')[0]}_picks": r["picks"] for name, r in results.items()},
        **{f"{name.split(' ')[0]}_preds": r["preds"] for name, r in results.items()},
        **{f"{name.split(' ')[0]}_psnrs": r["psnrs"] for name, r in results.items()},
    )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("npz", type=Path,
                   help="path to gan_batch_results.npz produced by gan_batch_eval.py")
    p.add_argument("--save-dir", type=Path, default=None,
                   help="where to write outputs (default: same dir as the npz)")
    args = p.parse_args()
    main(args.npz, save_dir=args.save_dir)
