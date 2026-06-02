"""GAN-prior ERT reconstruction — single random restart, no warm start.

Solves
    min_z  ½‖F(σ_bg + G(z)) − y_truth‖²  +  ½ λ ‖z‖²
where G is a trained WGAN-GP generator (see gan.py). Mirrors the
"inject-gradient" trick from vae_prior_inversion.py to bridge scipy's ert2d
and the torch generator.

Intentionally bare-bones: one random init, one optimization run. No multi-start,
no class cover, no anchoring. If results look bad we add complexity after
inspecting failure modes — not before.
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
from gan import Generator, load as load_gan
from vae import pick_device


DATA_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"
DEFAULT_CKPT = Path(__file__).resolve().parent / "checkpoints" / "wgan_mnist.pt"


@dataclass
class GANHistory:
    loss: list = field(default_factory=list)
    misfit: list = field(default_factory=list)
    prior: list = field(default_factory=list)


def _ert_grad_into_z(z, G, params, y_truth, sigma_bg):
    """Compute misfit and populate z.grad with ∂(½‖r‖²)/∂z via inject-gradient.

    The forward model (ert2d) and Jacobian J live in numpy. We get
    ∂misfit/∂pix = J.T @ r in numpy, then backprop that as a custom gradient
    through G(z) to land in z.grad. Same pattern as the VAE version.
    """
    img = G(z)                                              # (1, 1, 28, 28)
    img_np = img.detach().cpu().numpy().astype(np.float64).reshape(28, 28)
    y, J = ert2d(sigma_bg + img_np, 2, params)
    r = y - y_truth
    misfit_val = 0.5 * float(r @ r)
    grad_pix = (J.T @ r).reshape(28, 28, order='F').astype(np.float32)
    grad_tensor = torch.from_numpy(grad_pix).view(1, 1, 28, 28).to(z.device)
    img.backward(gradient=grad_tensor)
    return misfit_val, r


def _single_restart(
    G, params, y_truth, sigma_bg, lam, n_iter, lr, z_init_scale, rng,
    log_every, verbose, restart_idx,
):
    """One independent optimization run from a fresh random z."""
    device = next(G.parameters()).device
    z0 = (z_init_scale * rng.standard_normal(G.z_dim)).astype(np.float32)
    z = torch.from_numpy(z0).unsqueeze(0).to(device).requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)
    history = GANHistory()

    for i in range(n_iter):
        opt.zero_grad(set_to_none=True)
        misfit_val, _ = _ert_grad_into_z(z, G, params, y_truth, sigma_bg)
        z.grad.add_(lam * z.data)
        opt.step()

        prior_val = 0.5 * lam * float((z.detach() ** 2).sum())
        history.loss.append(misfit_val + prior_val)
        history.misfit.append(misfit_val)
        history.prior.append(prior_val)

        if verbose and ((i + 1) % log_every == 0 or i == 0):
            print(f"  r{restart_idx} it {i+1:4d}  misfit={misfit_val:.3e}  "
                  f"prior={prior_val:.3e}  ||z||={float(z.detach().norm()):.3f}")

    with torch.no_grad():
        recon = G(z).cpu().numpy().reshape(28, 28)
    return recon, history, z.detach().cpu().numpy().ravel()


def gan_prior_inversion(
    params: ERTParams,
    y_truth: np.ndarray,
    G: Generator,
    *,
    lam: float = 1e-6,
    sigma_bg: float = 1.0,
    n_iter: int = 500,
    lr: float = 5e-2,
    n_restarts: int = 1,
    z_init_scale: float = 1.0,
    log_every: int = 50,
    verbose: bool = True,
    rng=None,
):
    """Latent MAP under the GAN prior with N random restarts (winner by misfit).

    With n_restarts=1 this is the bare CSGM baseline. With n_restarts > 1, we
    run independent optimizations from fresh z ~ N(0, z_init_scale²·I) draws
    and return the one with lowest *final misfit* — same selection rule the
    VAE class-cover variant uses.

    Returns (recon_28x28, winner_history, info) where info has:
      'z'              winning z
      'misfit'         winning final misfit
      'all_misfits'    final misfit of each restart
      'all_recons'     stack of (n_restarts, 28, 28) reconstructions
      'winner_idx'     which restart won
    """
    rng = np.random.default_rng(rng)
    G.eval()
    for p in G.parameters():
        p.requires_grad_(False)

    recons = []
    histories = []
    zs = []
    misfits = []
    for r in range(n_restarts):
        recon, hist, z_final = _single_restart(
            G, params, y_truth, sigma_bg, lam, n_iter, lr, z_init_scale,
            rng=rng, log_every=log_every, verbose=verbose, restart_idx=r + 1,
        )
        recons.append(recon)
        histories.append(hist)
        zs.append(z_final)
        misfits.append(hist.misfit[-1])
        if verbose:
            print(f"  r{r+1} final misfit = {hist.misfit[-1]:.3e}")

    misfits = np.asarray(misfits)
    winner = int(np.argmin(misfits))
    info = {
        "z": zs[winner],
        "misfit": float(misfits[winner]),
        "all_misfits": misfits,
        "all_recons": np.stack(recons),
        "winner_idx": winner,
    }
    return recons[winner], histories[winner], info


# --------------------------------------------------------------------------- #

def _psnr(recon: np.ndarray, truth: np.ndarray, peak: float = 2.0) -> float:
    mse = float(((recon - truth) ** 2).mean())
    return 10.0 * np.log10(peak * peak / mse) if mse > 0 else float("inf")


def main():
    import matplotlib.pyplot as plt
    from mnist import draw_sample

    parser = argparse.ArgumentParser()
    parser.add_argument("--digit", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lam", type=float, default=1e-6)
    parser.add_argument("--lr", type=float, default=5e-2)
    parser.add_argument("--n-iter", type=int, default=500)
    parser.add_argument("--n-restarts", type=int, default=1)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    args = parser.parse_args()

    device = pick_device()
    print(f"device: {device}")
    G = load_gan(args.ckpt, device=device)

    P = param_pack_generator((28, 28), 1.0, 10.0, 5.0, data_dir=DATA_DIR)
    img, label = draw_sample(digit=args.digit, rng=args.seed)
    cond_disb = 1.0 + img
    y_truth, _ = ert2d(cond_disb, 1, P)

    recon_img, hist, info = gan_prior_inversion(
        P, y_truth, G,
        lam=args.lam, sigma_bg=1.0,
        n_iter=args.n_iter, lr=args.lr,
        n_restarts=args.n_restarts, rng=args.seed,
    )
    recon = 1.0 + recon_img
    psnr_val = _psnr(recon, cond_disb)
    print(f"\nfinal misfit = {info['misfit']:.3e}   PSNR = {psnr_val:.2f} dB")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(cond_disb, cmap="viridis", vmin=1, vmax=2)
    axes[0].set_title(f"GT (digit {label})"); axes[0].axis("off")
    axes[1].imshow(recon, cmap="viridis", vmin=1, vmax=2)
    axes[1].set_title(f"GAN-prior recon  PSNR {psnr_val:.1f} dB"); axes[1].axis("off")
    axes[2].plot(hist.loss, label="loss"); axes[2].plot(hist.misfit, label="misfit")
    axes[2].set_yscale("log"); axes[2].legend(); axes[2].set_xlabel("iter")
    axes[2].set_title("convergence"); axes[2].grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out = OUT_DIR / f"gan_prior_digit{args.digit}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
