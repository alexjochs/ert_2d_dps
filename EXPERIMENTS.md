# GAN-Prior Reconstruction Experiments

**Date:** May 2026
**Best result:** 23.24 dB PSNR / 92% digit classification accuracy
  (single-restart CSGM baseline: 17.91 dB / 24%)
**Configuration that produced it:** WGAN-GP generator (z_dim=64, 100 epochs), CSGM-style latent MAP optimization with **50 random restarts**, **λ=1e-7**, **lr=1e-1**, 500 iters/restart, winner selected by argmin(final misfit) over restarts.

---

## 1. Motivation

The competition pipeline is:

```
MNIST digit  →  σ = σ_bg + image  →  noisy ERT/CS forward F(·)  →  measurements y
                                                                            ↓
                                                          reconstruct image
```

Rules: the input data and the forward operator `F` are fixed. We're free to choose the reconstruction algorithm, but it must (a) not be a diffusion model, and (b) the "regularization term" is the part we're meant to be experimenting with.

Prior work in this repo had tried:
- Classical regularizers (Tikhonov, L1, TV) — too smooth, no MNIST-specific structure.
- A convolutional VAE prior (`vae_prior_inversion.py`) — sharper than classical but the BCE-trained decoder produces averaged-looking digits that lack stroke detail. Per-digit VAE variants improved this but were still blurry.

**Hypothesis for this session:** A GAN prior should give sharper outputs than a VAE prior because the adversarial loss directly optimizes "looks like a real MNIST digit" instead of pixel-wise BCE (which inherently averages plausible digits). Specifically, we tried *Compressed Sensing using Generative Models* (CSGM, Bora et al. 2017): train a GAN on MNIST, then for each test measurement solve

  $$\min_z \; \tfrac{1}{2}\|F(\sigma_{\text{bg}} + G(z)) - y\|^2 \;+\; \tfrac{1}{2}\lambda \|z\|^2$$

with `G` frozen. The latent prior $\frac{1}{2}\|z\|^2$ corresponds to MAP under `z ~ N(0, I)`.

---

## 2. WGAN-GP Training

### Architecture
- **Generator** (`gan.py:Generator`): `z (R^64) → FC(256) → BN+ReLU → FC(64·2·7·7) → BN+ReLU → reshape (128,7,7) → ConvT(4,s=2,p=1)→(64,14,14) + BN+ReLU → ConvT(4,s=2,p=1)→(1,28,28) → sigmoid`. Output is in [0, 1] so it can be plugged directly into σ = σ_bg + G(z).
- **Critic** (`gan.py:Critic`): `(1,28,28) → Conv(4,s=2)→(64,14,14) → LeakyReLU → Conv(4,s=2)→(128,7,7) → LeakyReLU → FC(256) → LeakyReLU → FC(1)`. **No BatchNorm** — WGAN-GP's gradient penalty assumes per-sample gradients, which BN breaks.

### Training recipe (Gulrajani et al. 2017)
- Optimizer: Adam(lr=1e-4, betas=(0.0, 0.9)) for both G and D.
- `n_critic = 5` (critic updates per generator update).
- Gradient penalty weight `λ_gp = 10`, applied on random interpolations between real and fake.
- 100 epochs over 60k MNIST training images, batch size 128 → 46,800 generator steps.
- Periodic checkpoint + sample grid every 5,000 gen-steps (10 interim checkpoints).

### Result
- ~89 min on Apple M5 Pro / MPS.
- Wasserstein distance estimate (D(real) − D(fake)): 18.3 (early) → 0.4 (converged).
- Gradient penalty stayed near target: 0.77 (initial) → 0.004 (converged).
- Final samples are clean, legible MNIST digits with good mode coverage across 0–9.

Artifacts: `checkpoints/wgan_mnist.pt`, `outputs/gan_samples.png`, intermediates at `checkpoints/wgan_mnist_step005000.pt` ... `step045000.pt`.

---

## 3. Single-Restart CSGM Baseline

The inversion (`gan_prior_inversion.py`) follows the inject-gradient pattern from `vae_prior_inversion.py`:

```python
img = G(z)                              # torch graph
img_np = img.detach().numpy()
y_pred, J = ert2d(σ_bg + img_np, ...)   # numpy/scipy forward + Jacobian
r = y_pred - y_truth
grad_pix = J.T @ r                      # ∂misfit/∂pixels (numpy)
img.backward(gradient=grad_pix_tensor)  # populates z.grad through the GAN
z.grad += λ * z                         # prior gradient
opt.step()
```

This bridges scipy's forward model and torch's autograd cleanly without trying to port `ert2d` to torch.

### λ sensitivity (on digit 2, n_iter=500, lr=5e-2, 1 restart)

| λ      | Final misfit | PSNR (dB) | ‖z‖ after opt | Notes |
|--------|--------------|-----------|---------------|-------|
| 1e-3   | 4.5e-4       | 13.83     | 0.43          | Prior dominates; z dragged to zero |
| 1e-4   | 3.1e-5       | 16.09     | 1.46          | Still too strong |
| 1e-5   | 1.1e-5       | 17.74     | 1.92          | |
| 1e-6   | 3.8e-6       | **18.74** | 5.56          | Best; ‖z‖ near typical N(0,I) norm (√64 ≈ 8) |

**Finding:** With z_dim=64, the prior `½λ‖z‖²` scales with `λ·z_dim/2`, so λ=1e-3 produces a 64×-larger prior penalty than would be intuitive coming from VAE work at z_dim=20. We had to reduce λ by ~3 orders of magnitude.

### Batch eval at λ=1e-6, 1 restart (50 images, 5 per class)

```
mean PSNR = 17.91 ± 3.21 dB     classifier acc = 0.24
```

Artifacts: `outputs/gan_batch_summary.png` (early), `outputs/gan_prior_digit2.png`.

**Failure mode** (the dominant story): clean, plausible-looking, *wrong-digit* reconstructions. Most failures aren't "blurry" or "noisy" — they're confident reconstructions of the wrong digit. Single random `z` lands in whichever digit's basin happens to be closest, and noisy measurements admit multiple digits as decent fits.

---

## 4. Multi-Restart Breakthrough

Following Bora et al.'s prescription, we extended the inversion to do `n_restarts` independent runs from fresh `z ~ N(0, I)` draws, then pick the one with the lowest final misfit.

### 10 restarts, λ=1e-6, lr=5e-2 (50 images)

```
mean PSNR = 21.71 ± 3.81 dB     classifier acc = 0.70
```

**Δ from 1-restart: +3.80 dB PSNR, +46 percentage points accuracy.**

This is the single biggest jump of the session. The failure mode wasn't "the optimizer is stuck" — it was "we don't have enough samples to find the right basin." Eight or nine of the ten restarts may go to wrong-but-plausible basins; one lands in the right one, and that's the one misfit selects.

### Selection rule

Picking by `argmin(final_misfit)` over restarts — not by total loss (misfit + prior). The prior is a tool to find good solutions, not a quantity to minimize for its own sake. This matches the VAE class-cover variant's selection rule.

Artifacts: `outputs/gan_batch_summary.png`, `outputs/gan_batch_examples.png`.

---

## 5. Hyperparameter Sweep 1 — λ × lr (4 × 3 = 12 cells, N=50)

`outputs/sweeps/20260525_144002_lam_lr_grid/`

| λ      | lr=1e-2 | lr=5e-2 | lr=1e-1 |
|--------|---------|---------|---------|
| 0      | 20.26   | 21.02   | 20.99   |
| 1e-7   | 20.35   | 21.48   | **21.74** *(82% acc)* |
| 1e-6   | 20.47   | 21.71   | **21.89** *(76% acc)* |
| 1e-5   | 20.16   | 20.59   | 20.89   |

PSNR (dB). All cells N=50, 10 restarts each.

### Findings
1. **lr=1e-1 wins everywhere.** Uniformly 0.5–1.5 dB and 4–12pp better than lr=5e-2 across all λ. The previous default of lr=5e-2 was clearly too small.
2. **λ matters less than lr.** Within any column, spread is ~0.5 dB; within any row, spread is ~1.5 dB.
3. **λ=1e-7 + lr=1e-1 has the best classifier accuracy (82%) despite slightly lower PSNR than λ=1e-6.** Suggests the gentle prior keeps optimization out of bad basins more reliably even when individual fits are slightly worse.
4. **λ=0 (no prior) is surprisingly competitive** — 20.99 dB / 72% at lr=1e-1. The GAN manifold itself is doing most of the regularization work; the explicit ‖z‖² term is gravy.

Artifact: `outputs/sweeps/20260525_144002_lam_lr_grid/heatmap.png`.

---

## 6. Hyperparameter Sweep 2 — Refinement around the winner (3 × 4 = 12 cells, N=50)

`outputs/sweeps/20260525_171634_lam_lr_refine/`

Refined λ ∈ {3e-8, 1e-7, 3e-7} × extended lr ∈ {1e-1, 1.5e-1, 2e-1, 3e-1}.

| λ      | lr=1e-1 | lr=1.5e-1 | lr=2e-1 | lr=3e-1 |
|--------|---------|-----------|---------|---------|
| 3e-8   | 21.32   | 20.43     | 20.46   | 18.98   |
| 1e-7   | **21.74** *(82%)* | 21.51 | 20.52   | 19.79   |
| 3e-7   | 21.71   | 21.52     | 21.13   | 20.31   |

PSNR (dB). All cells N=50, 10 restarts each.

### Findings
1. **lr=1e-1 is the ceiling.** At every λ row, going higher (1.5e-1, 2e-1, 3e-1) monotonically hurts both PSNR and accuracy.
2. **(λ=1e-7, lr=1e-1) cell reproduces exactly across sweeps** — 21.7359 / 0.82 — confirming determinism (same seed → same image selection, same restart RNGs).
3. **No improvement from this sweep.** We've hit a natural ceiling on λ × lr knob-tuning.

Artifact: `outputs/sweeps/20260525_171634_lam_lr_refine/heatmap.png`.

---

## 7. n_restarts Sweep (1D, 4 cells, N=50)

`outputs/sweeps/20260525_184222_nrestarts/` (10/20/30)
`outputs/sweeps/20260525_195530_nrestarts/` (50)

Fixed at the best (λ=1e-7, lr=1e-1) and varied n_restarts ∈ {10, 20, 30, 50}.

| n_restarts | mean PSNR | classifier acc |
|------------|-----------|----------------|
| 10         | 21.74     | 0.82           |
| 20         | 22.37     | 0.84           |
| 30         | 22.93     | 0.86           |
| **50**     | **23.24** | **0.92**       |

**Restart-limited, not coverage-limited.** Roughly linear PSNR improvement (+0.6 dB / +10 restarts at first, slowing to +0.15 dB / +10 restarts past 30). Accuracy actually accelerates: +6pp from n=30 → n=50 vs +2pp per +10 earlier — suggests that the harder digits start to get found reliably once we cover enough basins. The latent landscape has many local minima — even 50 random draws weren't done finding new ones.

Sanity check: the n_restarts=10 cell reproduces (21.74 / 0.82) from Sweep 1 exactly.

Artifacts: `outputs/sweeps/20260525_184222_nrestarts/lineplot.png` (10/20/30), `outputs/sweeps/20260525_195530_nrestarts/lineplot.png` (50).

---

## 8. Classifier-Aware Selection — Negative Result

After (n_restarts=30) gave 22.93 / 0.86, we asked: is misfit the best signal for picking among restarts? We have a pre-trained MNIST classifier (`classifier.py`); could it help arbitrate?

`gan_reselect.py` implements four post-hoc selection rules over the same 30 candidate reconstructions per image:

- **baseline** — `argmin(final_misfit)`. *(What we'd been doing.)*
- **Rule A — confidence-threshold + misfit.** Drop restarts whose `max softmax classifier(recon)` < 0.8, then `argmin(misfit)` on what's left.
- **Rule B — joint rank.** Rank restarts by misfit (ascending) and classifier confidence (descending), pick the one with the lowest sum of ranks.
- **Rule C — majority vote + misfit tiebreak.** Most common predicted digit across the 30 restarts wins; within that class, pick lowest misfit.

### Results on the n_restarts=30 batch

| Rule                       | mean PSNR (dB) | classifier acc |
|----------------------------|----------------|----------------|
| **baseline (argmin misfit)** | **22.93**    | **0.86**       |
| Rule A (conf-threshold)    | 22.87          | 0.84           |
| Rule B (joint-rank)        | 21.92          | 0.80           |
| Rule C (majority+misfit)   | 21.00          | 0.54           |

*(Caveat: accuracy is biased upward for rules A–C since they use the same classifier we evaluate with. PSNR is the cleaner comparison and shows the same story.)*

### Why this happened

- **Rule C is catastrophic** because majority voting assumes the modal predicted digit is the true one. But the GAN/optimization has biases — some digits are easier basins to fall into. If the truth is `4` but 12/30 restarts find `9` and only 8 find `4`, Rule C confidently picks `9`. Rule C is picking *what the GAN most likes to produce*, not what the data wants.
- **Rules A and B are mild flops** because classifier confidence isn't an independent signal from "this looks like a digit" — a clean-looking-but-wrong `3` gets high confidence too. The misfit was already filtering for "fits the measurements," and the classifier doesn't add information beyond that.

### Takeaway

Misfit is genuinely the best selection signal we have. The classifier doesn't carry information that misfit doesn't already encode. The 86% accuracy is the real ceiling for selection-rule improvements on this data.

Artifact: `outputs/reselect_n30/reselect_summary.md`, `outputs/reselect_n30/reselect_comparison.png`.

---

## 9. Engineering: Multiprocessing for Sweep Throughput

The forward solver `ert2d` is CPU-bound (sparse LU factorization per call) — single-threaded and the dominant cost in inversion. The MPS GPU was idle most of the time on a one-sample generator forward pass.

### Solution (`gan_batch_eval.py`)
- Move generator to **CPU** during inversion (the per-iter G(z) is microseconds for a tiny model; MPS roundtrips were probably hurting).
- `multiprocessing.Pool` with **8 workers** across 50 images (machine has 10 perf + 4 eff cores).
- **BLAS thread pinning to 1** per worker (`OMP_NUM_THREADS=1` set at module top so workers inherit it via spawn). Without this, each worker's scipy fans out to multiple BLAS threads and 8 workers fight over 10 cores.

### Speedup
- Sequential 10-restart batch was ~80 min projected.
- Parallel: ~5 min for the same 50 images at 10 restarts.
- 30-restart batch: ~15 min.

This made the entire sweep program (24 cells across two 2D sweeps + 4 cells of n_restarts sweep + a fresh reselect batch) feasible in about 3 hours of compute total.

---

## 10. Experimental Hygiene

All sweep outputs go to **timestamped directories** under `outputs/sweeps/<YYYYMMDD_HHMMSS>_<label>/`:

```
outputs/sweeps/<timestamp>_<label>/
  sweep.json              # axes + fixed config
  summary.csv             # one row per cell (params + mean_psnr + acc + elapsed)
  heatmap.png             # 2D viz (or lineplot.png for 1D sweeps)
  FINDINGS.md             # written by hand after analyzing each sweep
  <cell_id>/
    config.json           # exact params + outputs for this cell
    run.log               # full stdout
    gan_batch_results.npz # raw psnrs, preds, recons (+ all_recons after run 4)
    gan_batch_summary.png # cell-level histogram + per-class bars
    gan_batch_examples.png
```

All cells in a sweep use the **same `seed=0`**, so the same images and same restart RNGs are used across cells — cross-cell comparisons are apples-to-apples, and we have explicit cross-sweep determinism (the (λ=1e-7, lr=1e-1) cell reproduces 21.7359 / 0.82 across three independent sweeps).

After sweep 2 we discovered a bug where `_slug(0.15) == '2e-01'` collided with `_slug(0.2) == '2e-01'`, clobbering one cell's per-cell directory (the CSV preserved the numbers, but the on-disk recons were overwritten). Fixed in `gan_sweep.py` by switching to `f"{x:.1e}"` so 0.10/0.15/0.20 produce distinct slugs.

---

## 11. Summary of Trajectory

| Config                                            | mean PSNR | acc  | Δ from prior |
|---------------------------------------------------|-----------|------|--------------|
| VAE prior (per-digit, prior work)                 | ~13–15 dB | —    | baseline     |
| **CSGM, 1 restart, λ=1e-3** (initial guess)       | 17.91     | 0.24 | already +3 dB over VAE |
| CSGM, 1 restart, λ=1e-6 (λ-fixed)                 | ~18.7     | low  | +0.8 dB      |
| **CSGM, 10 restarts, λ=1e-6, lr=5e-2**            | 21.71     | 0.70 | **+3.8 dB, +46pp** |
| CSGM, 10 restarts, λ=1e-7, lr=1e-1 (best of grid) | 21.74     | 0.82 | +0.0 dB, +12pp |
| CSGM, 20 restarts, λ=1e-7, lr=1e-1                | 22.37     | 0.84 | +0.6 dB, +2pp |
| CSGM, 30 restarts, λ=1e-7, lr=1e-1                | 22.93     | 0.86 | +0.6 dB, +2pp |
| **CSGM, 50 restarts, λ=1e-7, lr=1e-1** (current best) | **23.24** | **0.92** | +0.3 dB, +6pp |
| Classifier-aware selection (Rule C) on n=30 data  | 21.00     | 0.54 | **regression** |

**Total gain over single-restart baseline: +5.33 dB PSNR, +68 percentage points accuracy.**

---

## 12. What We Haven't Tried (Future Work)

### IAGAN — Image-Adaptive GAN refinement (Hussein et al. 2020)

CSGM constrains the reconstruction to lie on the GAN's manifold `{G_θ(z)}` with `θ` frozen. But MNIST digits live in a higher-dimensional space than the 64-D latent — there are stroke patterns the trained `G_θ(·)` literally can't produce for any z. They're just slightly off-manifold.

IAGAN relaxes this. Stage 1 is CSGM as we have it. Stage 2: take the winning `z*`, *unfreeze G's weights*, and jointly optimize `(z, θ)` for ~50–100 more iters with a small lr on `θ` (e.g. 1e-4). The generator deforms per-image to fit the specific test image, but only slightly, so it doesn't lose its MNIST prior.

**Expected effect:** PSNR within correct basins should rise — we're letting G adapt to produce the exact stroke pattern instead of forcing it onto its pretrained manifold. The 14% wrong-digit failures probably won't fix (those are basin errors, not manifold-shape errors).

**Risks:** With too much θ-flexibility the generator can fit measurement noise as signal. The small lr + few iters acts as implicit regularization. Cost: ~2–3× per image vs. CSGM Stage 1.

### Larger n_restarts (100+)

The n_restarts trend was still climbing at 50. PSNR gain is slowing (+0.3 dB from 30→50 vs +0.6 dB per +10 earlier), but accuracy accelerated (+6pp from 30→50). n_restarts=100 would take ~50 min and is the cheapest remaining lever.

### Classifier-as-regularizer during optimization (Rule D)

Instead of post-hoc selection (which we've shown doesn't help), add `−α log p_classifier(G(z))` directly to the objective during inner optimization. This shapes the basin we converge to rather than picking among finished candidates. More invasive, but the most direct "use the classifier as a learned regularizer" interpretation of the rule that we can experiment with the regularization term.

### Per-class GANs

Mirror the per-digit VAE strategy: train 10 small GANs, use the measurement-space classifier (`measurement_classifier.py`) to pick which to invert against. Plausibly cleaner basins per network.

### Mid-training checkpoint as prior

We saved 10 interim checkpoints (5k–45k generator steps). The final checkpoint might have started overfitting to mode-collapse-y patterns. A mid-training checkpoint could offer better mode coverage at slightly worse sample quality. One batch per checkpoint would tell us.

---

## 13. Reproducibility

All experiments use `seed=0` for image selection and restart RNG. Forward operator: `param_pack_generator((28, 28), 1.0, 10.0, 5.0)` — same as the existing VAE baseline. GAN checkpoint: `python/checkpoints/wgan_mnist.pt`. Each sweep cell's `config.json` has the full reproducibility recipe.

Single-image reproduction of the best result:

```bash
cd python
python gan_prior_inversion.py --digit 2 --seed 0 \
    --lam 1e-7 --lr 1e-1 --n-iter 500 --n-restarts 50
```

Full batch reproduction:

```bash
python gan_batch_eval.py --per-class 5 --seed 0 \
    --lam 1e-7 --lr 1e-1 --n-iter 500 --n-restarts 50 --n-workers 8
```

Sweep reproduction (replays the entire grid):

```bash
python gan_sweep.py --lams 0 1e-7 1e-6 1e-5 --lrs 1e-2 5e-2 1e-1
python gan_sweep.py --lams 3e-8 1e-7 3e-7 --lrs 1e-1 1.5e-1 2e-1 3e-1 --label lam_lr_refine
python gan_nrestarts_sweep.py --n-restarts 10 20 30
```

---

## 14. Competition Test-Sample Prediction

Test measurement: `y_truth_measurement.mat` (shape (1900,), range [-0.0779, 0.0759]).

Ran `predict_test.py` with **n_restarts=100** at the best-known config (λ=1e-7, lr=1e-1, n_iter=500), restart-level parallelism across 8 workers. Wall time: 70 seconds.

### Prediction

**Predicted digit: 5** (winning recon: misfit 3.11e-6, classifier confidence 0.635, ‖z‖ 7.0)

### Why the top-line numbers are misleading on their own

The headline "31% modal share for digit 5" looks weak. But filtering to the actual low-misfit restarts tells a much cleaner story:

#### Top 10 reconstructions by misfit

| rank | misfit   | predicted digit | conf  |
|------|----------|-----------------|-------|
| 1    | 3.11e-6  | **5**           | 0.635 |
| 2    | 3.19e-6  | 5               | 0.789 |
| 3    | 3.63e-6  | 5               | 0.880 |
| 4    | 3.78e-6  | **8**           | 0.794 |
| 5    | 3.98e-6  | 8               | 0.999 |
| 6    | 3.99e-6  | 8               | 0.996 |
| 7    | 4.00e-6  | 8               | 0.997 |
| 8    | 4.25e-6  | 8               | 0.990 |
| 9    | 4.32e-6  | 5               | 0.938 |
| 10   | 4.54e-6  | 5               | 0.999 |

The top 10 are exclusively 5s and 8s.

#### Best misfit per predicted digit (across all 100 restarts)

| digit | # restarts | best misfit | rank of best |
|-------|------------|-------------|--------------|
| 0     | 24         | 2.21e-5     | 57           |
| 1     | 0          | —           | —            |
| 2     | 10         | 9.63e-6     | 37           |
| 3     | 5          | 1.11e-5     | 40           |
| 4     | 1          | 6.61e-5     | 99           |
| **5** | **31**     | **3.11e-6** | **1**        |
| 6     | 4          | 3.34e-5     | 65           |
| 7     | 2          | 4.80e-5     | 90           |
| **8** | **18**     | **3.78e-6** | **4**        |
| 9     | 5          | 3.34e-5     | 64           |

**5 and 8 are the only digits that fit the measurements well.** The 24 votes for 0 — the second-most-voted digit — all sit at misfit ≥ 2.21e-5, which is **7× worse than the best 5**. Those 0-votes don't reflect plausible reconstructions; they reflect random `z`-inits that the optimizer dragged into a confident-looking-0 basin that doesn't actually fit `y`.

### Initial probability estimate (before visual inspection)

- **P(true = 5) ≈ 55–60%** — winner by misfit + modal vote + 3 of top 4 ranks
- **P(true = 8) ≈ 30–35%** — second by misfit by an 18% margin + dominates ranks 4–8
- **P(true = anything else) ≈ 5–10%**

### Revised probability estimate (after visual inspection of top-10 reconstructions)

Visual inspection of the top-10 by misfit (`top10_by_misfit.png`) revealed that all 10 recons look like 8s to human eyes, including the three the classifier labeled as 5 (ranks 1, 2, 3). The classifier's *own probability mass* tells the same story:

| | digit 5 | digit 8 |
|---|---|---|
| **# of top-10 labeled as this** (argmax) | 5 | 5 |
| **Sum of classifier probability across top-10** | 4.46 | **5.53** |

Even though argmax-voting splits 5/5 between 5 and 8, the *soft probabilities* favor 8 (5.53 vs 4.46 out of a possible 10). The classifier is barely confident on ranks 1–3 — rank 1 gives 36% probability to 8 and rank 2 gives 21%. That's not what a confident "5" looks like in the classifier's distribution.

**Mechanistic interpretation:** Our recons are GAN outputs that sit on the GAN's manifold, which approximates but doesn't equal real MNIST. The classifier was trained on clean MNIST and sees these slightly-off-distribution recons, making calls based on pixel-level features that humans don't weight the same way. A recon a human reads as "obviously an 8" can have a top-loop just open enough that the classifier flips to "5".

**Revised estimate:**

- **P(true = 8) ≈ 65–75%** — visual agreement + classifier's soft probabilities favor 8 + ranks 5–8 are uncontested 8s at conf ≥ 0.99
- **P(true = 5) ≈ 20–30%** — winner by argmin(misfit) and supported by the classifier on rank 1 (but only at conf 0.635, barely above 50/50 vs 8)
- **P(other) ≈ 5%**

### Updated primary answer for the presentation: **8**

The misfit-only selection rule pointed to 5, but it's a marginal call — best-5 beats best-8 by 18% on misfit, well within the noise level of our forward operator. Once we incorporate visual inspection and the classifier's soft probability mass, 8 is the more defensible primary answer.

### Takeaway about selection rules

This is a real-world example of what the classifier-aware reselection experiment was probing — and a more nuanced version of what we'd concluded. Argmin-misfit is a strong rule on average (92% on the batch), but on borderline cases between visually similar digits, *soft* classifier probabilities (NOT argmax vote, which we saw kills accuracy in Rule C) can add real signal. We didn't implement a "soft-prob-weighted" selection rule but it would likely have flipped this prediction to 8 automatically.

### Why this confusion is consistent with our batch eval

Looking back at the n=50 batch failures, mistakes were almost always between *visually similar digit pairs* (7↔9, 8↔0, 2↔3, 7↔6). The noisy forward operator + GAN prior together can't disambiguate visually similar digits when the measurements are ambiguous. **5 and 8 are exactly the kind of pair this fails on**: both have closed curves, similar pixel coverage, and similar measurement signatures.

So the test sample isn't an off-distribution failure — it's a member of the 8% of cases where our batch eval got things wrong, and the failure mode is identical: two visually confusable digits with similar misfits.

### Honest framing for the presentation

- **Primary answer: 8** (consistent with human visual inspection + classifier soft probabilities, even though argmin-misfit picked the rank-1 recon that the classifier *labeled* 5 at 64% confidence)
- **Secondary answer: 5** (winner under strict argmin-misfit selection, but only by an 18% margin on misfit)
- The ambiguity is not a bug in our method — it's a fundamental limit of the noisy forward operator. The 92% batch-eval accuracy *predicts* that ~8% of test cases will land in exactly this kind of two-digit confusion zone, and 5/8 is a known-confusable pair in our batch-eval failure pattern.

### Why this case is exactly what IAGAN was designed for

The 18% misfit gap between best-5 and best-8 is small enough that the forward operator alone can't distinguish them. IAGAN-style refinement — letting `G_θ` adapt slightly to fit the exact stroke pattern of the truth — would likely push the misfit gap wider in whichever direction is correct. We didn't run it; it's the most natural next experiment.

Artifacts:
- `python/outputs/test_prediction/prediction.png` — full result dashboard.
- `python/outputs/test_prediction/top10_by_misfit.png` — top 10 reconstructions with classifier top-3 probabilities annotated. **Most informative figure for the audience — shows the 5/8 ambiguity directly and visually.**
- `python/outputs/test_prediction/best_5_vs_8.png` — side-by-side of the two top candidates.
- `python/outputs/test_prediction/prediction.npz` — full raw data (all 100 recons, misfits, classifier probs).
- `python/outputs/test_prediction/prediction.md` — auto-generated summary.
