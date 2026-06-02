"""Diffusion Posterior Sampling (DPS) for ERT reconstruction.

Reconstructs an MNIST conductivity image from ERT measurements y by sampling
from the posterior p(x | y), using the diffusion prior from `diffusion.py` and
the `ert2d` forward operator. Implements DPS (Chung et al. 2022) on a DDIM
reverse trajectory.

Per reverse step, from the current latent x_t:
  1. ε̂ = ε_θ(x_t, t);  x̂₀ = Tweedie denoise (diffusion.Diffusion.predict_x0).
  2. Likelihood: img = (x̂₀+1)/2, run (y_pred, J) = ert2d(σ_bg + img, 2, P),
     residual r = y_pred − y, and the gradient of the L2 *norm* ‖r‖ w.r.t. the
     pixels is (J.T @ r)/‖r‖ (the 1/‖r‖ is DPS's built-in residual normalization).
     Scale by ∂img/∂x̂₀ = 1/2, reshape column-major (ert2d's pixel order), and
     back-prop through x̂₀(x_t) to land on x_t.grad — the same inject-gradient
     bridge as gan_prior_inversion, now flowing through the score network.
  3. Unconditional DDIM step to x'_{t-1}, then data-consistency pull
     x_{t-1} = x'_{t-1} − ζ · x_t.grad.

The prior is frozen and measurement-agnostic; σ_y (measurement noise level) is
absorbed into the single guidance scale ζ. To probe the next round's harder
regime now, `--noise-std` adds Gaussian noise to y and `--shift` translates the
digit before the forward solve.

Usage:
  python dps_inversion.py --digit 5 --n-steps 300 --zeta 1.0
  python dps_inversion.py --digit 5 --noise-std 1e-3 --shift 2 --n-samples 4
"""

from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore", message=".*encountered in matmul.*",
                        category=RuntimeWarning)

from ert2d import ERTParams, ert2d, param_pack_generator
from diffusion import Diffusion, UNet, load as load_diffusion
from vae import pick_device


DATA_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"
DEFAULT_CKPT = Path(__file__).resolve().parent / "checkpoints" / "ddpm_mnist_step0160000.pt"


@dataclass
class DPSHistory:
    misfit: list = field(default_factory=list)   # ‖F(x̂₀) − y‖ over reverse steps
    t: list = field(default_factory=list)


def _likelihood_grad(x0: torch.Tensor, params: ERTParams, y: np.ndarray,
                     sigma_bg: float):
    """Inject ∂‖r‖/∂x̂₀ into x0's graph and return (residual_norm,).

    x0: (1,1,28,28) leaf-attached tensor in [−1,1] that is differentiable in
    x_t. Mirrors gan_prior_inversion._ert_grad_into_z: forward + Jacobian live in
    numpy; we hand a custom gradient back through x0 via backward(gradient=...).
    """
    img_np = ((x0.detach().cpu().numpy().astype(np.float64).reshape(28, 28) + 1.0)
              / 2.0)
    y_pred, J = ert2d(sigma_bg + img_np, 2, params)
    r = y_pred - y                                   # (M,)
    norm = float(np.sqrt(r @ r))
    if norm < 1e-12:
        return norm
    # ∂‖r‖/∂img = (J.T r)/‖r‖ ;  ∂img/∂x̂₀ = 1/2.  ert2d pixel order is column-major.
    grad_pix = (0.5 * (J.T @ r) / norm).reshape(28, 28, order="F").astype(np.float32)
    grad_tensor = torch.from_numpy(grad_pix).view(1, 1, 28, 28).to(x0.device)
    x0.backward(gradient=grad_tensor)
    return norm


def dps_sample(
    model: UNet,
    diff: Diffusion,
    params: ERTParams,
    y: np.ndarray,
    *,
    sigma_bg: float = 1.0,
    n_steps: int = 500,
    zeta: float = 100.0,
    eta: float = 1.0,
    seed: int = 0,
    verbose: bool = False,
    log_every: int = 50,
):
    """One posterior sample. Returns (recon_28x28 in [0,1], history, final_misfit).

    Defaults (zeta=100, eta=1, n_steps=500) were tuned on clean digit 5: zeta≈100
    is the guidance sweet spot (zeta=1 barely steers; >300 over-guides into
    blobs), and stochastic sampling (eta=1) beats deterministic DDIM, which
    produces broken/over-filled strokes.
    """
    device = diff.device
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(1, 1, 28, 28, generator=g).to(device)

    ts = torch.linspace(diff.T - 1, 0, n_steps).long().to(device)
    hist = DPSHistory()

    for i in range(n_steps):
        t = ts[i].expand(1)
        x = x.detach().requires_grad_(True)

        eps = model(x, t)
        x0 = diff.predict_x0(x, t, eps)              # [−1,1], differentiable in x

        norm = _likelihood_grad(x0, params, y, sigma_bg)   # fills x.grad
        guide = x.grad if x.grad is not None else torch.zeros_like(x)

        with torch.no_grad():
            ab_t = diff._gather(diff.alpha_bar, t)
            ab_prev = (diff._gather(diff.alpha_bar, ts[i + 1].expand(1))
                       if i < n_steps - 1 else torch.ones_like(ab_t))
            sigma = eta * (((1 - ab_prev) / (1 - ab_t)
                            * (1 - ab_t / ab_prev)).clamp(min=0).sqrt())
            noise = torch.randn(1, 1, 28, 28, generator=g).to(device) if eta > 0 else 0.0
            x_uncond = (ab_prev.sqrt() * x0.detach()
                        + (1 - ab_prev - sigma ** 2).clamp(min=0).sqrt() * eps.detach()
                        + sigma * noise)
            x = x_uncond - zeta * guide              # data-consistency pull

        hist.misfit.append(norm)
        hist.t.append(int(t.item()))
        if verbose and (i % log_every == 0 or i == n_steps - 1):
            print(f"  step {i:4d}  t={int(t.item()):4d}  misfit={norm:.3e}  "
                  f"||guide||={float(guide.norm()):.3e}")

    with torch.no_grad():
        recon = ((x0.detach() + 1) / 2).clamp(0, 1).cpu().numpy().reshape(28, 28)
    return recon, hist, hist.misfit[-1]


def dps_sample_batch(
    model: UNet,
    diff: Diffusion,
    params: ERTParams,
    y: np.ndarray,
    *,
    sigma_bg: float = 1.0,
    n_steps: int = 500,
    zeta: float = 100.0,
    eta: float = 1.0,
    seed: int = 0,
    n_samples: int = 10,
):
    """Run n_samples independent posterior trajectories AT ONCE.

    The diffusion network runs once per step on the whole (B,1,28,28) batch
    (cheap, batched), and only the unavoidable per-sample ERT forward+Jacobian
    solves are looped. Since one network fwd+bwd ≈ one ERT solve, batching the B
    network passes into one is ~B× cheaper on the network side than looping
    single samples. Returns:
      recon  (B, 28, 28) in [0,1]
      misfit (B,)          final ‖F(x̂₀)−y‖ per sample
      hist   (n_steps, B)  misfit per step (for diagnostics)
    """
    device = diff.device
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    B = n_samples

    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(B, 1, 28, 28, generator=g).to(device)
    ts = torch.linspace(diff.T - 1, 0, n_steps).long().to(device)
    hist = np.empty((n_steps, B), dtype=np.float64)
    norms = np.empty(B)

    for i in range(n_steps):
        t = ts[i].expand(B)
        x = x.detach().requires_grad_(True)
        eps = model(x, t)
        x0 = diff.predict_x0(x, t, eps)                      # (B,1,28,28), grad in x

        img = ((x0.detach().to("cpu").numpy().astype(np.float64).reshape(B, 28, 28)
                + 1.0) / 2.0)
        grad = np.zeros((B, 28, 28), dtype=np.float32)
        for b in range(B):
            y_pred, J = ert2d(sigma_bg + img[b], 2, params)
            r = y_pred - y
            nb = float(np.sqrt(r @ r)); norms[b] = nb
            if nb > 1e-12:
                grad[b] = (0.5 * (J.T @ r) / nb).reshape(28, 28, order="F")
        hist[i] = norms
        x0.backward(gradient=torch.from_numpy(grad).view(B, 1, 28, 28).to(device))
        guide = x.grad if x.grad is not None else torch.zeros_like(x)

        with torch.no_grad():
            ab_t = diff._gather(diff.alpha_bar, t)
            ab_prev = (diff._gather(diff.alpha_bar, ts[i + 1].expand(B))
                       if i < n_steps - 1 else torch.ones_like(ab_t))
            sigma = eta * (((1 - ab_prev) / (1 - ab_t)
                            * (1 - ab_t / ab_prev)).clamp(min=0).sqrt())
            noise = (torch.randn(B, 1, 28, 28, generator=g).to(device)
                     if eta > 0 else 0.0)
            x = (ab_prev.sqrt() * x0.detach()
                 + (1 - ab_prev - sigma ** 2).clamp(min=0).sqrt() * eps.detach()
                 + sigma * noise)
            x = x - zeta * guide

    recon = ((x0.detach() + 1) / 2).clamp(0, 1).to("cpu").numpy().reshape(B, 28, 28)
    return recon, norms.copy(), hist


def dps_inversion(
    model: UNet,
    diff: Diffusion,
    params: ERTParams,
    y: np.ndarray,
    *,
    sigma_bg: float = 1.0,
    n_steps: int = 500,
    zeta: float = 100.0,
    eta: float = 1.0,
    n_samples: int = 1,
    seed: int = 0,
    verbose: bool = True,
):
    """Draw n_samples posterior samples; select the one with lowest final misfit.

    Selection rule is argmin(final misfit) — the same rule the GAN-prior work
    settled on (EXPERIMENTS.md §4). Uses the batched core.
    """
    recons, misfits, hist = dps_sample_batch(
        model, diff, params, y, sigma_bg=sigma_bg, n_steps=n_steps,
        zeta=zeta, eta=eta, seed=seed, n_samples=n_samples,
    )
    winner = int(misfits.argmin())
    if verbose:
        for s in range(n_samples):
            print(f"  sample {s+1}/{n_samples}  final misfit = {misfits[s]:.3e}")
    win_hist = DPSHistory(misfit=list(hist[:, winner]), t=[])
    info = {
        "misfit": float(misfits[winner]),
        "all_misfits": misfits,
        "all_recons": recons,
        "winner_idx": winner,
    }
    return recons[winner], win_hist, info


# --------------------------------------------------------------------------- #

def _psnr(recon: np.ndarray, truth: np.ndarray, peak: float = 2.0) -> float:
    mse = float(((recon - truth) ** 2).mean())
    return 10.0 * np.log10(peak * peak / mse) if mse > 0 else float("inf")


def _shift_image(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Integer pixel shift with zero fill (simulates the next round's shifts)."""
    out = np.zeros_like(img)
    h, w = img.shape
    xs0, xs1 = max(0, dx), min(w, w + dx)
    ys0, ys1 = max(0, dy), min(h, h + dy)
    out[ys0:ys1, xs0:xs1] = img[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
    return out


def main():
    import matplotlib.pyplot as plt
    from mnist import draw_sample

    parser = argparse.ArgumentParser()
    parser.add_argument("--digit", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-steps", type=int, default=500)
    parser.add_argument("--zeta", type=float, default=100.0)
    parser.add_argument("--eta", type=float, default=1.0)
    parser.add_argument("--n-samples", type=int, default=1)
    parser.add_argument("--noise-std", type=float, default=0.0,
                        help="Gaussian noise std added to y (fraction of ‖y‖_rms)")
    parser.add_argument("--shift", type=int, default=0,
                        help="shift the digit by ±this many px (random direction)")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    args = parser.parse_args()

    device = pick_device()
    print(f"device: {device}")
    model, diff = load_diffusion(args.ckpt, device=device)   # EMA weights

    P = param_pack_generator((28, 28), 1.0, 10.0, 5.0, data_dir=DATA_DIR)
    img, label = draw_sample(digit=args.digit, rng=args.seed)

    rng = np.random.default_rng(args.seed)
    if args.shift:
        dx = int(rng.integers(-args.shift, args.shift + 1))
        dy = int(rng.integers(-args.shift, args.shift + 1))
        img = _shift_image(img, dx, dy)
        print(f"applied shift dx={dx}, dy={dy}")

    cond_disb = 1.0 + img
    y_clean, _ = ert2d(cond_disb, 1, P)
    y_truth = y_clean.copy()
    if args.noise_std:
        rms = float(np.sqrt((y_clean ** 2).mean()))
        sigma_y = args.noise_std * rms
        y_truth = y_clean + rng.normal(0, sigma_y, size=y_clean.shape)
        snr = 10 * np.log10((y_clean ** 2).mean() / sigma_y ** 2)
        print(f"added noise std={sigma_y:.3e} (SNR {snr:.1f} dB)")

    print(f"reconstructing digit {label}  (n_steps={args.n_steps}, zeta={args.zeta}, "
          f"eta={args.eta}, n_samples={args.n_samples})")
    recon_img, hist, info = dps_inversion(
        model, diff, P, y_truth, sigma_bg=1.0, n_steps=args.n_steps,
        zeta=args.zeta, eta=args.eta, n_samples=args.n_samples, seed=args.seed,
    )
    recon = 1.0 + recon_img
    psnr_val = _psnr(recon, cond_disb)
    print(f"\nfinal misfit = {info['misfit']:.3e}   PSNR = {psnr_val:.2f} dB")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(cond_disb, cmap="viridis", vmin=1, vmax=2)
    axes[0].set_title(f"GT (digit {label})"); axes[0].axis("off")
    axes[1].imshow(recon, cmap="viridis", vmin=1, vmax=2)
    axes[1].set_title(f"DPS recon  PSNR {psnr_val:.1f} dB"); axes[1].axis("off")
    axes[2].imshow(np.abs(recon - cond_disb), cmap="magma", vmin=0, vmax=1)
    axes[2].set_title("|error|"); axes[2].axis("off")
    axes[3].plot(hist.misfit)
    axes[3].set_yscale("log"); axes[3].set_xlabel("reverse step")
    axes[3].set_title("misfit ‖F(x̂₀)−y‖"); axes[3].grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    tag = f"digit{args.digit}" + (f"_n{args.noise_std:g}" if args.noise_std else "") \
        + (f"_s{args.shift}" if args.shift else "")
    out = OUT_DIR / f"dps_{tag}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
