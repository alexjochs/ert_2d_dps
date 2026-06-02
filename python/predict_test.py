"""Predict the reconstruction for the competition test sample.

Unlike batch eval, this is a *single image* with many restarts. So instead of
parallelizing across images, we parallelize across restarts — each worker
does its share of the n_restarts independent optimizations.

Outputs (in outputs/test_prediction/):
  prediction.png        — winner recon + per-restart candidate grid + analysis
  prediction.npz        — winning recon, z, misfit, all_recons, all_misfits,
                          all classifier softmax probs
  prediction.md         — markdown report with the prediction + confidence stats
"""

from __future__ import annotations

import os

# pin BLAS to 1 thread per worker before numpy import
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.io import loadmat


HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent
DEFAULT_CKPT = HERE / "checkpoints" / "wgan_mnist.pt"
DEFAULT_TEST = DATA_DIR / "y_truth_measurement.mat"
OUT_DIR = HERE / "outputs" / "test_prediction"


_W = {}


def _worker_init(ckpt_path: str):
    torch.set_num_threads(1)
    from gan import load as load_gan
    from ert2d import param_pack_generator
    _W["G"] = load_gan(Path(ckpt_path), device=torch.device("cpu"))
    _W["P"] = param_pack_generator((28, 28), 1.0, 10.0, 5.0, data_dir=DATA_DIR)


def _worker_do_chunk(args):
    """Run a chunk of independent restarts. Each restart gets a unique seed."""
    from gan_prior_inversion import _single_restart
    restart_seeds, y_truth, lam, lr, n_iter, sigma_bg = args
    G = _W["G"]
    P = _W["P"]
    results = []
    for seed in restart_seeds:
        rng = np.random.default_rng(int(seed))
        recon, hist, z_final = _single_restart(
            G, P, y_truth, sigma_bg, lam, n_iter, lr, 1.0,
            rng=rng, log_every=10**9, verbose=False, restart_idx=int(seed),
        )
        results.append({
            "recon": recon, "misfit": hist.misfit[-1],
            "z": z_final, "seed": int(seed),
        })
    return results


def _classifier_probs(clf, recons_28: np.ndarray) -> np.ndarray:
    device = next(clf.parameters()).device
    x = torch.from_numpy(recons_28.astype(np.float32)).unsqueeze(1).to(device)
    with torch.no_grad():
        logits = clf(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
    return probs


def main(
    test_path: Path = DEFAULT_TEST,
    ckpt: Path = DEFAULT_CKPT,
    n_restarts: int = 100,
    lam: float = 1e-7,
    lr: float = 1e-1,
    n_iter: int = 500,
    n_workers: int = 8,
    sigma_bg: float = 1.0,
    out_dir: Path = OUT_DIR,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"test sample: {test_path}")
    print(f"ckpt:        {ckpt}")
    print(f"n_restarts:  {n_restarts}   n_workers: {n_workers}")

    y_truth = loadmat(test_path)["y_truth"].squeeze().astype(np.float64)
    print(f"y_truth: shape={y_truth.shape}, range=[{y_truth.min():.4f}, {y_truth.max():.4f}]")

    # Split restart indices across workers, distinct seeds per restart.
    base_seed = 1_000_000          # avoid overlap with batch-eval seeds
    all_seeds = np.arange(n_restarts) + base_seed
    chunks = np.array_split(all_seeds, n_workers)
    args_list = [(c.tolist(), y_truth, lam, lr, n_iter, sigma_bg) for c in chunks]

    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_workers, initializer=_worker_init, initargs=(str(ckpt),)) as pool:
        chunks_out = pool.map(_worker_do_chunk, args_list)

    results = [r for chunk in chunks_out for r in chunk]
    results.sort(key=lambda r: r["misfit"])
    elapsed = time.time() - t0
    print(f"\nran {n_restarts} restarts in {elapsed:.1f}s ({elapsed/n_restarts:.2f}s/restart)")

    all_recons = np.stack([r["recon"] for r in results])              # (K, 28, 28) in [0, 1]
    all_misfits = np.array([r["misfit"] for r in results])
    all_zs = np.stack([r["z"] for r in results])

    # Winner = lowest misfit
    winner_idx = 0  # already sorted
    winner_recon = all_recons[winner_idx]                              # in [0, 1]
    winner_misfit = all_misfits[winner_idx]
    winner_sigma = sigma_bg + winner_recon                             # in [1, 2]
    print(f"\nwinner: misfit={winner_misfit:.3e}  ‖z‖={np.linalg.norm(all_zs[winner_idx]):.3f}")

    # Classifier on every candidate
    from classifier import load_classifier
    clf = load_classifier(device=torch.device("cpu"))
    probs = _classifier_probs(clf, all_recons)                         # (K, 10)
    pred_digits = probs.argmax(axis=1)                                 # (K,)
    confidences = probs.max(axis=1)                                    # (K,)

    winner_pred = int(pred_digits[winner_idx])
    winner_conf = float(confidences[winner_idx])
    print(f"winner predicted digit: {winner_pred}   classifier confidence: {winner_conf:.3f}")

    # Voting statistics
    vote_counts = np.bincount(pred_digits, minlength=10)
    modal_digit = int(np.argmax(vote_counts))
    modal_share = float(vote_counts[modal_digit] / n_restarts)
    print(f"modal digit across restarts: {modal_digit}  ({vote_counts[modal_digit]}/{n_restarts} = {modal_share:.0%})")
    print("vote distribution:", "  ".join(f"{d}:{vote_counts[d]}" for d in range(10)))

    # Mean classifier confidence among restarts that picked the same digit as the winner
    same_as_winner = pred_digits == winner_pred
    mean_conf_winner_class = float(confidences[same_as_winner].mean())
    misfit_gap = float(all_misfits[1] - all_misfits[0])
    misfit_gap_rel = misfit_gap / all_misfits[0]

    # ---- save raw ---- #
    np.savez(out_dir / "prediction.npz",
             y_truth=y_truth,
             winner_recon=winner_recon, winner_sigma=winner_sigma,
             winner_z=all_zs[winner_idx],
             winner_misfit=winner_misfit, winner_pred=winner_pred, winner_conf=winner_conf,
             all_recons=all_recons, all_misfits=all_misfits, all_zs=all_zs,
             pred_digits=pred_digits, confidences=confidences, probs=probs,
             lam=lam, lr=lr, n_iter=n_iter, n_restarts=n_restarts)
    print(f"\nsaved {out_dir}/prediction.npz")

    # ---- figure ---- #
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(3, 5, height_ratios=[1.4, 1, 1], hspace=0.45, wspace=0.3)

    # Big winner panel (col 0-1, row 0)
    ax_win = fig.add_subplot(gs[0, :2])
    ax_win.imshow(winner_sigma, cmap="viridis", vmin=1, vmax=2)
    ax_win.set_title(f"PREDICTION (winner of {n_restarts} restarts)\n"
                     f"predicted digit = {winner_pred}   conf = {winner_conf:.2f}\n"
                     f"misfit = {winner_misfit:.3e}", fontsize=12)
    ax_win.axis("off")

    # Vote histogram (col 2-3, row 0)
    ax_vote = fig.add_subplot(gs[0, 2:4])
    bars = ax_vote.bar(range(10), vote_counts, color="tab:red", alpha=0.75)
    bars[winner_pred].set_color("tab:green")
    bars[winner_pred].set_alpha(1.0)
    ax_vote.set_xticks(range(10)); ax_vote.set_xlabel("predicted digit")
    ax_vote.set_ylabel("# of restarts")
    ax_vote.set_title(f"Across {n_restarts} restarts, what does the classifier say?\n"
                      f"(green = winner's prediction)")
    ax_vote.grid(True, axis="y", alpha=0.3)
    for d, c in enumerate(vote_counts):
        if c > 0:
            ax_vote.text(d, c + 0.5, f"{c}", ha="center", va="bottom", fontsize=8)

    # Misfit histogram (col 4, row 0)
    ax_mis = fig.add_subplot(gs[0, 4])
    ax_mis.hist(all_misfits, bins=25, color="tab:red", alpha=0.8)
    ax_mis.axvline(winner_misfit, color="tab:green", label=f"winner\n{winner_misfit:.2e}")
    ax_mis.set_xlabel("final misfit"); ax_mis.set_ylabel("# restarts")
    ax_mis.set_title("Misfit distribution"); ax_mis.legend(fontsize=8)
    ax_mis.grid(True, alpha=0.3)

    # Top-5 by misfit (row 1)
    for i in range(5):
        ax = fig.add_subplot(gs[1, i])
        ax.imshow(sigma_bg + all_recons[i], cmap="viridis", vmin=1, vmax=2)
        ax.set_title(f"rank {i+1}: digit={pred_digits[i]}  conf={confidences[i]:.2f}\n"
                     f"misfit={all_misfits[i]:.2e}", fontsize=9)
        ax.axis("off")

    # 10 random restart samples (row 2)
    rng = np.random.default_rng(0)
    pick = rng.choice(n_restarts, size=min(10, n_restarts), replace=False)
    for i, k in enumerate(pick[:5]):
        ax = fig.add_subplot(gs[2, i])
        ax.imshow(sigma_bg + all_recons[k], cmap="viridis", vmin=1, vmax=2)
        ax.set_title(f"sample restart\ndigit={pred_digits[k]}  conf={confidences[k]:.2f}",
                     fontsize=9)
        ax.axis("off")
    fig.suptitle(f"Test-sample prediction — {n_restarts} restarts, λ={lam:g}, lr={lr:g}",
                 fontsize=13)
    fig.savefig(out_dir / "prediction.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_dir}/prediction.png")

    # ---- markdown report ---- #
    with open(out_dir / "prediction.md", "w") as f:
        f.write("# Test-sample prediction\n\n")
        f.write(f"**Predicted digit: {winner_pred}**\n\n")
        f.write(f"## Run config\n")
        f.write(f"- n_restarts: {n_restarts}\n- λ: {lam}\n- lr: {lr}\n- n_iter: {n_iter}\n")
        f.write(f"- checkpoint: `{ckpt.name}`\n")
        f.write(f"- wall time: {elapsed:.1f}s\n\n")
        f.write(f"## Winner stats\n")
        f.write(f"- final misfit: {winner_misfit:.3e}\n")
        f.write(f"- classifier confidence on winner: {winner_conf:.3f}\n")
        f.write(f"- ‖z‖ at winner: {np.linalg.norm(all_zs[winner_idx]):.3f}\n")
        f.write(f"- gap to runner-up (next-best misfit): {misfit_gap:.3e} "
                f"({misfit_gap_rel*100:.1f}% of winner's misfit)\n\n")
        f.write(f"## Cross-restart agreement\n")
        f.write(f"- Modal predicted digit across all {n_restarts} restarts: **{modal_digit}** "
                f"({vote_counts[modal_digit]}/{n_restarts} = {modal_share:.0%})\n")
        f.write(f"- Modal == winner: **{'YES' if modal_digit == winner_pred else 'NO'}**\n")
        f.write(f"- Mean classifier confidence among restarts that agreed with winner: "
                f"{mean_conf_winner_class:.3f}\n\n")
        f.write(f"## Vote distribution\n\n| digit | votes | share |\n|---|---|---|\n")
        for d in range(10):
            f.write(f"| {d} | {vote_counts[d]} | {vote_counts[d]/n_restarts:.1%} |\n")
    print(f"saved {out_dir}/prediction.md")

    return {
        "winner_pred": winner_pred,
        "winner_conf": winner_conf,
        "winner_misfit": winner_misfit,
        "modal_digit": modal_digit,
        "modal_share": modal_share,
        "vote_counts": vote_counts.tolist(),
        "misfit_gap_rel": misfit_gap_rel,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", type=Path, default=DEFAULT_TEST)
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--n-restarts", type=int, default=100)
    p.add_argument("--lam", type=float, default=1e-7)
    p.add_argument("--lr", type=float, default=1e-1)
    p.add_argument("--n-iter", type=int, default=500)
    p.add_argument("--n-workers", type=int, default=8)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()
    main(test_path=args.test, ckpt=args.ckpt,
         n_restarts=args.n_restarts, lam=args.lam, lr=args.lr,
         n_iter=args.n_iter, n_workers=args.n_workers, out_dir=args.out_dir)
