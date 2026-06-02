"""Decisive head-to-head: DPS vs GAN-CSGM digit accuracy under measurement noise.

Both methods run at their own best config, on the SAME images / seed / noise
draws / candidate budget (20), across a range of noise levels. This answers the
question that justifies (or not) switching to diffusion for the noisy next round:
does DPS's noise-tolerant posterior sampling beat GAN-CSGM under noise?

  DPS : ddpm prior, zeta=30, eta=1.0, n_steps=300, B=20 samples (Stage-1 winner)
  GAN : aug500 generator, lam=1e-7, lr=1e-1, 500 iters, 20 restarts (EXPERIMENTS best)

Both priors are augmentation-trained, so the comparison is apples-to-apples.
Selection rule for both: argmin final misfit over the 20 candidates.

Output: outputs/compare_noise/{comparison.csv, comparison.png}
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import dps_batch_eval
import gan_batch_eval


HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "compare_noise"
DPS_CKPT = HERE / "checkpoints" / "ddpm_mnist_step0160000.pt"
GAN_CKPT = HERE / "checkpoints" / "wgan_mnist_aug500.pt"

NOISE_LEVELS = [0.0, 0.01, 0.03, 0.1]     # frac of rms(y) → SNR ∞/40/30/20 dB
PER_CLASS = 2                              # N=20
BUDGET = 20                                # candidates per image (both methods)
SEED = 0
WORKERS = 8


def _snr_db(nl):
    return float("inf") if nl == 0 else -20 * np.log10(nl)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for nl in NOISE_LEVELS:
        snr = _snr_db(nl)
        print(f"\n#### noise_std={nl}  (SNR {snr:.0f} dB) ####")

        print("  DPS …", flush=True)
        dres = dps_batch_eval.main(
            per_class=PER_CLASS, seed=SEED, n_steps=300, zeta=30.0, eta=1.0,
            n_samples=BUDGET, noise_std=nl, n_workers=WORKERS, ckpt=DPS_CKPT,
            out_dir=OUT / f"dps_n{nl:g}", quiet=True)
        print(f"    DPS  PSNR={dres['mean_psnr']:.2f}  acc={dres['acc']:.3f}  "
              f"({dres['elapsed']:.0f}s)")

        print("  GAN …", flush=True)
        gres = gan_batch_eval.main(
            per_class=PER_CLASS, seed=SEED, lam=1e-7, n_iter=500, lr=1e-1,
            n_restarts=BUDGET, noise_std=nl, n_workers=WORKERS, ckpt=GAN_CKPT,
            out_dir=OUT / f"gan_n{nl:g}", quiet=True)
        print(f"    GAN  PSNR={gres['mean_psnr']:.2f}  acc={gres['acc']:.3f}")

        rows.append({
            "noise_std": nl, "snr_db": snr,
            "dps_psnr": dres["mean_psnr"], "dps_acc": dres["acc"],
            "gan_psnr": gres["mean_psnr"], "gan_acc": gres["acc"],
        })

    with open(OUT / "comparison.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader()
        w.writerows(rows)

    x = list(range(len(NOISE_LEVELS)))
    xl = [f"{_snr_db(nl):.0f}dB" if nl else "clean" for nl in NOISE_LEVELS]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].plot(x, [r["dps_psnr"] for r in rows], "o-", label="DPS", color="tab:blue")
    ax[0].plot(x, [r["gan_psnr"] for r in rows], "s-", label="GAN", color="tab:red")
    ax[0].set_ylabel("mean PSNR (dB)"); ax[0].set_title("PSNR vs noise")
    ax[1].plot(x, [r["dps_acc"] for r in rows], "o-", label="DPS", color="tab:blue")
    ax[1].plot(x, [r["gan_acc"] for r in rows], "s-", label="GAN", color="tab:red")
    ax[1].set_ylabel("classifier accuracy"); ax[1].set_title("Digit accuracy vs noise")
    for a in ax:
        a.set_xticks(x); a.set_xticklabels(xl); a.set_xlabel("measurement SNR")
        a.grid(True, alpha=0.3); a.legend()
    fig.suptitle(f"DPS vs GAN-CSGM under noise  (N={PER_CLASS*10}, budget={BUDGET}, seed={SEED})")
    fig.tight_layout(); fig.savefig(OUT / "comparison.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    print("\n==== SUMMARY ====")
    print(f"{'SNR':>8} {'DPS_psnr':>9} {'DPS_acc':>8} {'GAN_psnr':>9} {'GAN_acc':>8}")
    for r in rows:
        s = "clean" if r["noise_std"] == 0 else f"{r['snr_db']:.0f}dB"
        print(f"{s:>8} {r['dps_psnr']:>9.2f} {r['dps_acc']:>8.3f} "
              f"{r['gan_psnr']:>9.2f} {r['gan_acc']:>8.3f}")
    print(f"\nsaved {OUT}/comparison.png and comparison.csv")


if __name__ == "__main__":
    main()
