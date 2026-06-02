# Diffusion Posterior Sampling (DPS) — Problem Setup

**Status:** prior model training kicked off (2026-05-30). Inversion (DPS sampler)
not yet implemented — this doc frames the problem and records the training
recipe so the inversion step is a clean follow-on.

This is the planned approach for the **next competition round**, in which the
organizers will incorporate **additional measurement noise and spatial shifts**.
The previous round (GAN-prior CSGM, see `EXPERIMENTS.md`) is frozen at 23.24 dB /
92% accuracy. Diffusion is now permitted (and expected) for this round.

---

## 1. Why diffusion, and why DPS specifically

The reconstruction problem is unchanged in structure:

```
MNIST digit  →  σ = σ_bg + image  →  noisy ERT forward F(·)  →  measurements y
                                                                       ↓
                                                            reconstruct image
```

What changes next round: **more noise on `y`, and spatial shifts of the digit.**
Both are exactly the regimes where CSGM struggles and DPS is designed to win:

| | GAN-prior CSGM (last round) | Diffusion Posterior Sampling (this round) |
|---|---|---|
| Prior | 64-D latent manifold `{G_θ(z)}` | full-dimensional learned score ∇ log p(x) |
| Noise handling | implicit — "trust lowest misfit" over 50 restarts | explicit — likelihood `½‖y−F(x̂₀)‖²/σ_y²` folds the noise level σ_y in directly |
| Mode coverage | basin lottery: 50 random z-inits, hope one lands right | posterior sampling explores modes by construction; draw K trajectories, select/average |
| Off-manifold digits | can't represent stroke patterns G_θ never learned | no manifold bottleneck |
| Shifts | needs the digit to live on the GAN manifold | shift-augmented prior covers translated digits |

**Hygiene principle (carried over from the GAN work):** the prior is trained
**once, measurement-agnostic.** The diffusion model below knows nothing about
`F`, σ_y, or the shifts. The forward operator and noise model enter **only** at
inversion time, in the DPS likelihood term. This is what makes the approach
robust to the round's changes — if the organizers tweak the noise again, we
re-tune the likelihood, not retrain the prior.

---

## 2. The two halves

### Half A — the prior (this commit): `python/diffusion.py`

An unconditional DDPM that learns p(x) over MNIST images x ∈ [−1, 1]
(img∈[0,1] ↔ x = 2·img − 1). ε-prediction U-Net, cosine β-schedule, T=1000,
EMA weights. Trained on **affine-augmented** MNIST (rot ±10°, trans ±2px) — the
same augmentation as the `aug500` GAN — so the prior already covers the spatial
shifts coming next round.

The model exposes the exact denoising formula the sampler needs:
`Diffusion.predict_x0(x_t, t, ε̂) = (x_t − √(1−ᾱ_t)·ε̂)/√ᾱ_t` (Tweedie's
estimate of the clean image, clamped to [−1, 1]).

### Half B — the inversion (next commit): DPS sampler

DPS (Chung et al. 2022, *Diffusion Posterior Sampling for General Noisy Inverse
Problems*) runs the reverse diffusion while nudging each step toward the
measurements. At each reverse step from `x_t`:

1. **Prior step.** Predict ε̂ = ε_θ(x_t, t); form the Tweedie clean estimate
   `x̂₀ = predict_x0(x_t, t, ε̂)`; take the ordinary DDPM/DDIM step to a
   provisional `x'_{t-1}`.
2. **Likelihood step.** Convert `img = (x̂₀+1)/2`, run the ERT forward
   `(y_pred, J) = ert2d(σ_bg + img, 2, P)`, residual `r = y_pred − y`, and pull
   `x_{t-1} = x'_{t-1} − ζ_t · ∇_{x_t} ½‖r‖²/σ_y²`.

   The gradient bridges scipy↔torch exactly as the GAN code does
   (`gan_prior_inversion._ert_grad_into_z`): `J.T @ r` is computed in numpy,
   reshaped `(28,28, order='F')`, and back-propagated through `x̂₀(x_t)` to land
   on `x_t`. The only new piece is that the chain runs through the score network
   instead of a frozen generator — `x̂₀` is a differentiable function of `x_t`.

Step size `ζ_t` follows the DPS default `ζ_t = ζ / ‖r‖` (normalize by residual
norm). One free knob, the noise weight, instead of CSGM's λ × lr × n_restarts.

---

## 3. The noise model (the part that changes)

DPS assumes a Gaussian measurement model `y = F(x) + n`, `n ~ N(0, σ_y² I)`,
giving the likelihood `−log p(y|x) = ½‖y − F(x)‖²/σ_y² + const`. Two things to
pin down once the round's data is in hand:

- **σ_y** — the measurement noise std. The previous round's `y` already had
  some noise baked into `F`; next round adds more. σ_y is the one number the
  likelihood needs. Estimate it from repeated forward evals or a stated SNR; if
  unknown, sweep it (it trades data-fit against prior-smoothness, like λ did).
- **Shifts** — handled on the prior side via augmentation (already done). If the
  shifts turn out larger than ±2px we widen `--max-trans-px` and retrain the
  prior; the sampler is unchanged.

Selection across K posterior samples will reuse the round's evaluation signal
(misfit, and optionally the existing classifier as a *soft* tie-breaker — note
`EXPERIMENTS.md §8/§14`: soft probabilities help on confusable pairs, argmax
voting hurts).

---

## 4. Training recipe (Half A, kicked off 2026-05-30)

**Train long, pick the best checkpoint by val loss.** The prior round was lost to
*under-training* the GAN (100 epochs; should have been 500+). A DDPM has no
mode-collapse failure mode from over-training, so longer is safe here — we run to
a wall-clock budget and select the best EMA checkpoint afterward rather than
assuming "more = better" or "last = best".

| | |
|---|---|
| Model | ε-pred U-Net, base=64, ch_mults (1,2,2), 2 res-blocks/level — 6.30M params |
| Schedule | cosine β, T=1000 (Nichol & Dhariwal 2021) |
| Data | 60k MNIST train, scaled to [−1,1], affine aug rot ±10° / trans ±2px on the fly |
| Optimizer | Adam(lr=2e-4), grad-norm clip 1.0 |
| EMA | decay 0.9999 (warmup-ramped); EMA copy is what we sample / invert with |
| Length | **wall-budget ~26 h** (cap 400k steps ≈ 850 epochs), batch 128 — ~2.6 it/s on Apple MPS (≈ 0.4 s/step → ~240k steps / ~26 h) |
| Validation | MNIST **test** split, loss on a FIXED (t, noise) draw → comparable across steps |
| Seed | 0 (torch + numpy + per-eval RNG) |
| Continuity | auto-restart wrapper (`run_diffusion_training.sh`) resumes from `_latest.pt` (model+EMA+optimizer+cumulative wall) on any crash → effectively continuous |
| Checkpoints | rolling resumable `ddpm_mnist_latest.pt` every 2k steps; kept milestones `ddpm_mnist_step*.pt` every 20k steps (~2.1 h) + DDIM sample grid |
| Tracked metrics | `python/logs/ddpm_ddpm_mnist.csv`: step, epoch, train_loss, **ema_val_loss**, **raw_val_loss**, **grad_norm**, wall_s |
| Live plots | `python/outputs/ddpm_loss_curve.png` (loss + grad norm) and `ddpm_samples.png` regenerated through the run |

**Artifacts:** `python/checkpoints/ddpm_mnist_latest.pt` (resumable, always current),
`ddpm_mnist_step*.pt` (kept milestones), `python/outputs/ddpm_samples.png` +
`ddpm_samples_step*.png` + `ddpm_loss_curve.png`,
`python/logs/ddpm_ddpm_mnist.csv`, `python/logs/ddpm_wrapper.out` (wrapper log).

Reproduce / run:
```bash
cd python
./run_diffusion_training.sh                 # continuous, ~26h budget, auto-restart
MAX_HOURS=12 ./run_diffusion_training.sh    # shorter budget
# or a single bounded run, manually resumable:
python diffusion.py train --max-steps 240000 --max-hours 26 --auto-resume \
    --base 64 --T 1000 --batch-size 128 --lr 2e-4 --ema-decay 0.9999 \
    --max-rot-deg 10 --max-trans-px 2 \
    --val-every 500 --sample-every 2000 --latest-every 2000 --ckpt-every 20000
# sanity smoke test (≈10s):  python diffusion.py sanity
# sample from a checkpoint:   python diffusion.py sample --ckpt checkpoints/ddpm_mnist_latest.pt
# stop:  pkill -f "diffusion.py train"   (wrapper resumes if still alive; kill it too to fully stop)
```

**Picking the final prior:** after the run, plot `ema_val_loss` vs step from the
CSV; take the milestone checkpoint at the val-loss minimum (ties → later step for
a touch more augmentation exposure). Cross-check by eye against that step's
`ddpm_samples_step*.png`.

---

## 6. First DPS results & failure modes (`dps_inversion.py`, 2026-05-31)

Prior used: `ddpm_mnist_step0160000.pt` (epoch 342, val-loss-best). Sampler is
DDIM reverse + ERT-likelihood guidance (gradient of the residual *norm* ‖r‖, so
DPS's 1/‖r‖ normalization is automatic), scipy↔torch bridge identical to
`gan_prior_inversion`. All tests on clean/known digits to characterize behavior.

**Tuning (clean digit 5):**
- **Guidance scale is the critical knob.** ζ=1 (naive) barely steers — the
  trajectory is essentially an unconditional prior draw (misfit stuck ~2.6e-2).
  Sweep: ζ=3→2.1e-2, ζ=30→6.4e-3, **ζ=100→4.3e-3 (sweet spot)**, ζ≥300 over-guides
  into solid blobs. Default set to ζ=100.
- **Stochastic sampling matters.** eta=1 (DDPM-like) beats deterministic DDIM
  (eta=0): misfit 2.3e-3 vs 3.4e-3, PSNR 16.7 vs 15.5. eta=0 gives broken /
  over-filled strokes. Default eta=1.
- **Step count saturates early.** 500 ≈ 1000 steps; 500 is the default.
- Single-sample clean PSNR ≈ 16–17 dB — *below* GAN single-restart (17.9). DPS's
  edge is not clean-data PSNR.

**Failure mode 1 — stroke distortion.** A single posterior sample is a plausible
digit with the right gross shape but wrong stroke detail (the ERT forward is
low-resolution / diffuse-sensitivity, so many stroke patterns fit y about
equally). The DPS analogue of the GAN's "plausible-but-imperfect".

**Failure mode 2 — multimodal posterior across digit *identities* (the big one).**
8 posterior samples of clean digit-5 measurements reconstruct *different digits*
(0/6, 5, S/C, 4, 9…), all at similar misfit (3–5e-3). The measurements simply
don't contain enough information to pin the digit. **This is the same wall the
GAN hit** (EXPERIMENTS.md §3, "confident wrong-digit reconstructions", the basin
lottery) — it's a property of the forward operator's ill-posedness, not the
prior. Implication: like the GAN's 50-restart strategy, DPS needs *many* samples
+ misfit selection, not a handful.

**Posterior mean is a metric trap.** Averaging the 8 samples scores 18.2 dB PSNR
(best single-number result) but is an unreadable blurry blob — it averages
conflicting digit hypotheses. **PSNR rewards the smooth average; it does not
measure "is this the right, legible digit."** Do not use posterior mean for digit
ID; use it only as an MMSE pixel estimate. Digit accuracy (classifier) is the
metric that matters, as in EXPERIMENTS.md.

**Noise robustness — real but partial.** Best-of-4 PSNR is nearly flat clean→SNR
20 dB (16.5 / 16.2 / 16.6 / 15.0 dB) and misfit correctly rises to the noise
floor rather than overfitting — the DPS soft-likelihood working as designed. BUT
at SNR 20 dB the selected sample flips identity (5 → 0): pixel-PSNR degrades
gracefully while *digit identity* does not. The graceful-PSNR story oversells it.

**Net takeaway.** The sampler is correct and noise-tolerant, but the
reconstruction bottleneck is forward-operator information content, not the prior
— identical to the GAN. The lever is the same: scale up posterior samples and
select by misfit. The open question is whether DPS's *noise-tolerant* sampling
gives it a digit-accuracy edge over GAN-CSGM *under noise* at matched sample
budget — that's the experiment worth running.

Artifacts: `outputs/dps_multisample.png` (identity multimodality — most
informative), `outputs/dps_noise.png`, `outputs/dps_clean_steps.png`.

## 7. Batch eval + parameter sweeps (2026-06-01)

Infra (mirrors the GAN's): `dps_batch_eval.py` (multiprocess across images, the B
posterior samples batched through the U-Net per step, `--noise-std`/`--shift`
injection, misfit selection, classifier accuracy) and `dps_sweep.py` (timestamped
dirs, per-cell config/npz/log, summary.csv, heatmaps). All cells seed=0.

**Stage 1 — zeta × eta (clean, N=20).** *This corrected the single-image tuning.*
At batch scale **zeta≈30 wins, not 100** (PSNR 21.9 vs 20.5; the single-digit-5
tuning that said 100 was misleading). eta=1 best for accuracy (0.80); eta=0.5 is
consistently *worst* (0.60) — the extremes beat the middle. **Operating point:
zeta=30, eta=1, n_steps=300.**

**Stage 2 — n_samples curve (clean, N=50, zeta=100/eta=1).** The key result: **DPS
scales with samples exactly like the GAN scaled with restarts.**

| budget | DPS acc | DPS PSNR | GAN acc (EXPERIMENTS §7) |
|--------|---------|----------|--------------------------|
| 1      | 0.34    | 18.9     | 0.24                     |
| 5      | 0.60    | 20.5     | —                        |
| 10     | 0.74    | 21.5     | 0.70–0.82                |
| 20     | **0.84**| **22.2** | 0.84                     |
| 40     | 0.80    | 22.0     | (50→0.92)                |

DPS single-sample already beats GAN single-restart (0.34 vs 0.24). At budget 20
they're **tied (0.84)**. DPS plateaus at ~20 (the 40 cell regressed slightly,
zeta=100 not the optimum); the GAN's 50-restart 0.92 is still the best clean
number. Takeaway: **clean-data accuracy is a wash** — both bottlenecked by the
same forward-operator ill-posedness, both fixed by sampling+selection.

**Stage 3 — noise robustness (N=30, B=20, zeta=100/eta=1).**

| noise | SNR | DPS acc | DPS PSNR |
|-------|-----|---------|----------|
| 0     | ∞   | 0.80    | 22.5     |
| 0.01  | 40dB| 0.87    | 21.8     |
| 0.03  | 30dB| 0.73    | 20.1     |
| 0.10  | 20dB| 0.47    | 17.4     |

Graceful degradation; mild noise (40dB) is essentially free.

**Stage 4 — the decision experiment: DPS vs GAN under noise.** First pass
(`compare_dps_gan_noise.py`, DPS at the clean-optimal zeta=30) showed the GAN
winning under noise — but that was a **confound**: zeta is effectively the σ_y
knob, and a clean-tuned zeta=30 lets the prior wander to wrong digits under noise.
The zeta×noise sweep resolves it. **Accuracy, zeta × noise (N=20, budget 20):**

| zeta | clean | 40dB | 30dB | 20dB |
|------|-------|------|------|------|
| 30   | 0.90  | 0.85 | 0.35 | 0.20 |
| **100** | 0.85 | **0.90** | **0.90** | **0.50** |
| 200  | 0.70  | 0.80 | 0.75 | 0.30 |
| **GAN** | 0.80 | 0.75 | 0.50 | 0.40 |

(zeta=30 column reproduces the first comparison — consistency check passes.)

**Conclusion — diffusion earns the switch for the noisy round.** With
noise-appropriate guidance, **DPS (zeta=100) beats GAN-CSGM at every noise level
on digit accuracy, and the gap widens under noise** (0.90 vs 0.50 at 30 dB). DPS
ζ=100 barely degrades clean→30 dB (0.85→0.90→0.90) where the GAN falls off
steadily. The first comparison's "GAN wins under noise" was purely a zeta-tuning
artifact. The GAN keeps only a ~0.3 dB PSNR edge on perfectly clean data; under
noise DPS matches/beats it on PSNR too.

**Operating recipe for next round:**
- **zeta = 100 is the robust default** — near-Pareto-optimal: only 0.05 below the
  clean-optimal zeta=30 on clean data, far better under any real noise. zeta scales
  with noise (30 clean → 100 noisy); zeta=200 over-guides and hurts.
- eta = 1, n_steps = 300, budget ≈ 20 samples, select by argmin misfit.
- Accuracy is the competition metric; on it DPS dominates. Use posterior mean only
  as an MMSE pixel estimate, never for digit ID (§6 metric trap).

Artifacts: `outputs/sweeps/*_zeta_noise/heatmap.png`,
`outputs/compare_noise/comparison.png` (confounded first pass),
`outputs/compare_noise/comparison_resolved.png` (**the money figure**).

## 8. Next steps

1. Watch `ddpm_samples_step*.png` / val loss; pick the best EMA checkpoint
   (latest unless samples degrade — mode collapse is not a DDPM failure mode but
   over-smoothing past convergence can be).
2. Implement the DPS sampler (`dps_inversion.py`) reusing `ert2d` and the
   scipy↔torch gradient bridge from `gan_prior_inversion.py`.
3. Calibrate σ_y / ζ on the current (pre-shift) `y_truth_measurement.mat` so we
   reproduce a known digit before the new noisy data arrives.
4. When the round's noisy+shifted data lands: set σ_y, draw K samples per
   measurement, select by misfit (+ soft-classifier tie-break), report.

## 9. Decoupling pose from the prior (2026-06-01)

**Diagnosis.** Comparing 512 DDPM samples (`step0160000`) against real MNIST and
against augmentation-degraded MNIST (`analyze_ddpm.py`, fig
`outputs/ddpm_vs_aug_vs_clean.png`): the samples match the *augmented* training
distribution to within sampling noise on every metric and are measurably softer
than clean MNIST — ink boldness 0.825 (clean 0.884), edge sharpness 0.087 (0.095),
centroid offset 1.70px (0.78). **The model is not under-trained or buggy; it
learned its target faithfully. The "thin/tilted/off-center" look is the on-the-fly
affine augmentation**, which (a) blurs every image via bilinear resampling and
(b) smears probability mass over a continuum of poses — a broader, less
informative prior in an already ill-posed problem, and it makes reconstructions
come out tilted, hurting the upright-trained classifier tie-break.

**Fix — pose is a property of the scene, not of "what a digit looks like."** Keep
the prior CLEAN/upright/sharp and move rotation+translation into the DPS forward
model as a differentiable affine warp:

```
y_pred = F(σ_bg + warp(x̂₀; θ)),   θ = (rot, tx, ty) per sample
```

`warp` is `grid_sample`, so the existing scipy↔torch bridge extends: inject
G = Jᵀr/‖r‖ on the *warped* image and autograd back-props to x̂₀ (→ x_t, through
the score net) **and** to θ. θ is estimated by gradient descent off that same
gradient — no extra forward solves. The reported reconstruction is the upright
canonical x̂₀ (what the classifier wants), and it handles *any* rotation, not just
±10°, with no prior retrain if the shifts turn out larger. (`dps_inversion.py`:
`_pose_warp`, `dps_sample_batch(estimate_pose=True)`; warp runs on CPU — MPS has
no `grid_sample` backward kernel — autograd carries grads back across the device
boundary.)

**Verification (`check_pose_grad.py`).** Pixel-path gradient matches finite
differences to 0.00% (proves the refactor is exactly equivalent to the old
forward on the no-pose path); pose-path gradient agrees to 6–10% (the residual is
`grid_sample`'s piecewise-linear FD error — a valid descent direction). Isolated
pose recovery on a fixed clean image recovers a known `(8.6°, 0.06, −0.05)` to
`(8.6°, 0.060, −0.050)`, misfit → 7e-5. End-to-end runs in both modes; the
default (no-pose) path is byte-equivalent (regression: digit-5 misfit 7.0e-3,
PSNR 16.3 unchanged). With the *augmented* prior, pose stays ~0 / under-recovers
(the prior explains the rotation itself) — which is precisely why the clean prior
is required.

**To run:**
```bash
cd python
CLEAN=1 ./run_diffusion_training.sh          # clean prior → ddpm_mnist_clean*.pt
# then, with the clean checkpoint:
python dps_inversion.py --digit 5 --rot-deg 8 --estimate-pose \
    --ckpt checkpoints/ddpm_mnist_clean_step*.pt --n-samples 20
```

**Open (needs the clean prior, can't be done before it trains):** sweep
`pose_lr` / `pose_warmup_frac` × `zeta`; then re-run `dps_batch_eval` / `dps_sweep`
to quantify the digit-accuracy gain vs the augmented prior under rotation+noise.
Defaults `pose_lr=0.3`, `warmup=0.2` (decayed) are a starting point, not tuned.
