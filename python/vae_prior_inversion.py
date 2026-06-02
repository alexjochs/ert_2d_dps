"""VAE-prior ERT reconstruction.

Solves
    min_z  ½‖F(σ_bg + decoder(z)) − y_truth‖²  +  λ · ½‖z‖²
in the VAE's latent space. The second term is the standard isotropic-Gaussian
prior on z (MAP under z ~ N(0, I) with σ_n² = 1/λ).

Bridging scipy and PyTorch
──────────────────────────
The forward model F and its Jacobian J live in numpy/scipy, but the decoder is
in PyTorch and we need ∂loss/∂z by autograd. We use the standard
"injected-gradient" trick:

    img = decoder(z)                 # has a torch grad graph w.r.t. z
    sigma_np  = sigma_bg + img.detach().cpu().numpy()
    y, J = ert2d(sigma_np)           # numpy land
    r = y - y_truth
    grad_pix = (J.T @ r).reshape(28, 28, order='F')    # ∂misfit/∂pix
    img.backward(gradient=grad_pix_as_tensor)          # populates z.grad

Index convention: ert2d's J columns are indexed by column-major (F-order)
flattening of the 28x28 image. The decoder outputs a (1, 1, 28, 28) torch
tensor where img[0, 0, i, j] is row i, col j. Reshaping the flat gradient
back to (28, 28) with order='F' keeps the (i, j) mapping consistent, so
img.backward(gradient=grad) is correct.

Positivity is automatic — the decoder ends in sigmoid, so img ∈ [0, 1] and
σ = σ_bg + img ∈ [σ_bg, σ_bg + 1].
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore", message=".*encountered in matmul.*",
                        category=RuntimeWarning)

from ert2d import ERTParams, ert2d
from vae import ConvVAE, load as load_vae, pick_device


DATA_DIR = Path(__file__).resolve().parent.parent


@dataclass
class VAEHistory:
    loss: list = field(default_factory=list)
    misfit: list = field(default_factory=list)
    prior: list = field(default_factory=list)


def _ert_grad_into_z(z, model, params, y_truth, sigma_bg):
    """Compute misfit and ∂(½‖r‖²)/∂z via the inject-gradient trick.

    Returns (misfit_value, residual). Side effect: populates z.grad.
    """
    img = model.decode(z)                                       # (1, 1, 28, 28)
    img_np = img.detach().cpu().numpy().astype(np.float64).reshape(28, 28)
    y, J = ert2d(sigma_bg + img_np, 2, params)
    r = y - y_truth
    misfit_val = 0.5 * float(r @ r)
    grad_pix = (J.T @ r).reshape(28, 28, order='F').astype(np.float32)
    grad_tensor = torch.from_numpy(grad_pix).view(1, 1, 28, 28).to(z.device)
    img.backward(gradient=grad_tensor)
    return misfit_val, r


def vae_prior_inversion(
    params: ERTParams,
    y_truth: np.ndarray,
    model: ConvVAE,
    lam: float = 1e-3,
    *,
    sigma_bg: float = 1.0,
    n_iter: int = 500,
    lr: float = 5e-2,
    n_restarts: int = 4,
    z_init_scale: float = 0.5,
    z_init: np.ndarray | None = None,        # if provided, used for restart 0
    lam_schedule: str = "constant",          # "constant" or "anneal"
    lam_anneal_factor: float = 30.0,         # start at lam * factor, decay to lam
    optimizer: str = "adam",                 # "adam" or "lbfgs"
    log_every: int = 50,
    verbose: bool = True,
    rng=None,
):
    """Latent-space MAP inversion with the VAE prior.

    Improvements over the bare version:
      * `lam_schedule="anneal"`  — start λ_eff = λ·factor, decay exponentially
                                   to λ over the iterations. Helps escape
                                   bad local minima (high λ encourages a
                                   "mean-digit-like" solution first, then
                                   refinement at low λ for sharpness).
      * `z_init` (optional)      — supply a warm-start (e.g. encoder-mean of
                                   a Tikhonov pre-reconstruction). Used only
                                   for restart 0; subsequent restarts use
                                   N(0, z_init_scale²·I).
      * `optimizer="lbfgs"`      — second-order alternative to Adam. Often
                                   converges faster on this small (z_dim ≈ 16)
                                   landscape but more expensive per step.
      * Restart selection scores by *final misfit only* (not loss including
        prior), since misfit is the data-driven part we care about.
    """
    rng = np.random.default_rng(rng)
    device = next(model.parameters()).device
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    best = {"misfit": np.inf, "x": None, "history": None, "z": None}

    for restart in range(n_restarts):
        if restart == 0 and z_init is not None:
            z0_np = z_init.astype(np.float32).reshape(-1)
        else:
            z0_np = (z_init_scale * rng.standard_normal(model.z_dim)).astype(np.float32)
        z = torch.from_numpy(z0_np).unsqueeze(0).to(device).requires_grad_(True)

        if optimizer == "adam":
            opt = torch.optim.Adam([z], lr=lr)
        elif optimizer == "lbfgs":
            opt = torch.optim.LBFGS(
                [z], lr=lr, max_iter=4, history_size=20,
                line_search_fn="strong_wolfe",
            )
        else:
            raise ValueError(f"unknown optimizer {optimizer}")

        history = VAEHistory()

        # λ schedule
        if lam_schedule == "anneal":
            lam_start = lam * lam_anneal_factor
            decay = (lam / lam_start) ** (1.0 / max(1, n_iter - 1))
        else:
            lam_start, decay = lam, 1.0

        for i in range(n_iter):
            lam_eff = lam_start * (decay ** i)

            if optimizer == "adam":
                opt.zero_grad(set_to_none=True)
                misfit_val, _ = _ert_grad_into_z(z, model, params, y_truth, sigma_bg)
                z.grad.add_(lam_eff * z.data)
                opt.step()
            else:  # LBFGS — needs a closure that re-evaluates
                # LBFGS in PyTorch expects loss.backward() inside the closure.
                # We can't backprop misfit through ert2d directly, so we wrap
                # the inject-gradient trick into a closure that returns a
                # *surrogate* scalar with the right gradient.
                def closure():
                    opt.zero_grad(set_to_none=True)
                    mv, _ = _ert_grad_into_z(z, model, params, y_truth, sigma_bg)
                    z.grad.add_(lam_eff * z.data)
                    surrogate = mv + 0.5 * lam_eff * float((z.detach() ** 2).sum())
                    return torch.tensor(surrogate, device=device)
                opt.step(closure)
                with torch.no_grad():
                    misfit_val, _ = _ert_grad_into_z(z, model, params, y_truth, sigma_bg)
                    z.grad = None

            prior_val = 0.5 * lam_eff * float((z.detach() ** 2).sum())
            total = misfit_val + prior_val
            history.loss.append(total)
            history.misfit.append(misfit_val)
            history.prior.append(prior_val)

            if verbose and ((i + 1) % log_every == 0 or i == 0):
                print(f"  r{restart+1} it {i+1:4d}  loss={total:.3e}  "
                      f"misfit={misfit_val:.3e}  λ_eff={lam_eff:.2e}  "
                      f"||z||={float(z.detach().norm()):.3f}")

        final_misfit = history.misfit[-1]
        if final_misfit < best["misfit"]:
            with torch.no_grad():
                final_img = model.decode(z).cpu().numpy().reshape(28, 28)
            best = {
                "misfit": final_misfit,
                "loss": history.loss[-1],
                "x": final_img,
                "history": history,
                "z": z.detach().cpu().numpy().ravel(),
            }
        if verbose:
            print(f"  r{restart+1} final misfit = {final_misfit:.3e}")

    return best["x"], best["history"], best


def encode_image(model: ConvVAE, img: np.ndarray) -> np.ndarray:
    """Return z = encoder_mean(img) as a numpy vector of length z_dim."""
    device = next(model.parameters()).device
    x = torch.from_numpy(img.astype(np.float32)).view(1, 1, 28, 28).to(device)
    with torch.no_grad():
        mu, _ = model.encode(x)
    return mu.cpu().numpy().ravel()


def warm_start_z(
    params: ERTParams,
    y_truth: np.ndarray,
    model: ConvVAE,
    sigma_bg: float = 1.0,
    n_iter_warmup: int = 300,
) -> np.ndarray:
    """Encode a fast Tikhonov pre-reconstruction for warm-start.

    WARNING — in practice this anchors all subsequent restarts to a single
    basin in the VAE latent space because the encoder maps any smooth blob
    to roughly the same z, regardless of the true digit. Use
    ``class_cover_inits`` instead for actual digit recovery.
    """
    from regularizers import Tikhonov
    from solvers import proximal_gradient_momentum
    x_hat, _ = proximal_gradient_momentum(
        params, y_truth, Tikhonov(), lam=1e-5,
        sigma_bg=sigma_bg, n_iter=n_iter_warmup,
        verbose=False, log_every=n_iter_warmup,
    )
    pix = np.clip(x_hat.reshape(28, 28, order='F'), 0.0, 1.0).astype(np.float32)
    return encode_image(model, pix)


def class_cover_inits(
    model: ConvVAE,
    n_per_class: int = 1,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a stack of latent initializations, one (or more) per digit class.

    Returns (z_inits, seed_classes) where
        z_inits:     (10*n_per_class, z_dim) latent vectors
        seed_classes: (10*n_per_class,) the digit class each init was drawn from

    Each init is the encoder mean of a random MNIST training sample of the
    target class. With n_per_class=1 → 10 restarts that span all digit basins.
    """
    from mnist import _load_mnist
    rng = np.random.default_rng(seed)
    data = _load_mnist()
    imgs = data["train_images"]
    labels = data["train_labels"]

    zs = []
    classes = []
    for d in range(10):
        idxs = rng.choice(np.flatnonzero(labels == d), size=n_per_class, replace=False)
        for i in idxs:
            zs.append(encode_image(model, imgs[i]))
            classes.append(d)
    return np.stack(zs).astype(np.float32), np.asarray(classes, dtype=int)


def vae_prior_inversion_anchored(
    params: ERTParams,
    y_truth: np.ndarray,
    model: ConvVAE,
    z_init: np.ndarray,
    *,
    lam: float = 5e-4,
    mu_anchor: float = 1.0,           # weight of ‖z − z_init‖² penalty
    sigma_bg: float = 1.0,
    n_iter: int = 50,
    lr: float = 2e-2,
    verbose: bool = False,
):
    """Single-init, anchored refinement of z near z_init.

    Adds μ‖z − z_init‖² to the objective so the optimizer cannot wander out
    of the local basin where z_init was picked (e.g., a specific MNIST class).
    """
    device = next(model.parameters()).device
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    z_init_t = torch.from_numpy(z_init.astype(np.float32)).to(device)
    z = z_init_t.clone().unsqueeze(0).requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)
    history = VAEHistory()

    for i in range(n_iter):
        opt.zero_grad(set_to_none=True)
        misfit_val, _ = _ert_grad_into_z(z, model, params, y_truth, sigma_bg)
        # gradients of the prior and anchor
        z.grad.add_(lam * z.data)
        z.grad.add_(mu_anchor * (z.data - z_init_t.unsqueeze(0)))
        opt.step()

        prior_val = 0.5 * lam * float((z.detach() ** 2).sum())
        anchor_val = 0.5 * mu_anchor * float(((z.detach() - z_init_t.unsqueeze(0)) ** 2).sum())
        history.loss.append(misfit_val + prior_val + anchor_val)
        history.misfit.append(misfit_val)
        history.prior.append(prior_val + anchor_val)
        if verbose and ((i + 1) % 10 == 0 or i == 0):
            print(f"  anchor iter {i+1:3d}  misfit={misfit_val:.3e}  "
                  f"anchor={anchor_val:.3e}  ||z-z0||={float((z.detach()-z_init_t).norm()):.3f}")

    with torch.no_grad():
        recon = model.decode(z).cpu().numpy().reshape(28, 28)
    return recon, history, history.misfit[-1]


# --------------------------------------------------------------------------- #
# Pre-computed training measurements for measurement-space classification.
# --------------------------------------------------------------------------- #

_TRAINING_CACHE: dict = {}


def get_training_measurements(params, per_class: int = 30, seed: int = 0):
    """Cache forward(MNIST_sample) over a balanced training set for class lookup.

    The same (params, per_class, seed) returns the same cached arrays —
    so calling this once before batch eval, then per-image lookups are O(N).
    """
    from mnist import _load_mnist
    key = (id(params), per_class, seed)
    if key in _TRAINING_CACHE:
        return _TRAINING_CACHE[key]
    rng = np.random.default_rng(seed)
    data = _load_mnist()
    imgs, labels = data["train_images"], data["train_labels"]
    ys = []; ls = []; img_list = []
    for d in range(10):
        idxs = rng.choice(np.flatnonzero(labels == d), size=per_class, replace=False)
        for i in idxs:
            y, _ = ert2d(1.0 + imgs[i], 1, params)
            ys.append(y); ls.append(d); img_list.append(imgs[i])
    pack = (np.stack(ys), np.asarray(ls), np.stack(img_list))
    _TRAINING_CACHE[key] = pack
    return pack


def vae_prior_inversion_class_pick(
    params,
    y_truth,
    model,
    *,
    lam: float = 5e-4,
    mu_anchor: float = 1.0,
    sigma_bg: float = 1.0,
    n_iter: int = 50,
    lr: float = 2e-2,
    train_per_class: int = 30,
    seed: int = 0,
    verbose: bool = False,
):
    """Classifier-pick + anchored refine.

      1. Use 1-NN in measurement space (over MNIST training samples) to predict
         the digit class of y_truth.
      2. Initialize z from the encoder of the nearest training sample.
      3. Run anchored refinement so z stays near that init (no class migration).

    Returns (recon_28x28, info) where info has 'predicted_class' and
    'nn_idx' (which training sample was the seed).
    """
    ytr, ltr, imgtr = get_training_measurements(params, per_class=train_per_class, seed=seed)
    dists = np.linalg.norm(ytr - y_truth[None, :], axis=1)
    nn_idx = int(np.argmin(dists))
    predicted_class = int(ltr[nn_idx])
    seed_img = imgtr[nn_idx]
    z_init = encode_image(model, seed_img)

    recon, hist, misfit = vae_prior_inversion_anchored(
        params, y_truth, model, z_init,
        lam=lam, mu_anchor=mu_anchor, sigma_bg=sigma_bg,
        n_iter=n_iter, lr=lr, verbose=verbose,
    )
    return recon, {
        "predicted_class": predicted_class,
        "nn_idx": nn_idx,
        "z_init": z_init,
        "history": hist,
        "misfit": misfit,
    }


def vae_prior_inversion_classcover(
    params: ERTParams,
    y_truth: np.ndarray,
    model: ConvVAE,
    *,
    lam: float = 5e-4,
    sigma_bg: float = 1.0,
    n_iter: int = 250,
    lr: float = 5e-2,
    n_per_class: int = 1,
    lam_schedule: str = "anneal",
    lam_anneal_factor: float = 20.0,
    seed: int = 0,
    verbose: bool = False,
):
    """Class-cover restarts: one init per digit class, pick lowest-misfit basin.

    Returns (best_recon_28x28, info_dict). info_dict has 'seed_class' (the
    digit class whose init won), 'per_class_misfit' (10-array of final misfits),
    and 'per_class_recons' for inspection.
    """
    z_inits, seed_classes = class_cover_inits(model, n_per_class=n_per_class, seed=seed)
    n_restarts = z_inits.shape[0]

    per_misfit = np.empty(n_restarts)
    per_recon = np.empty((n_restarts, 28, 28))
    per_history = []

    for r in range(n_restarts):
        # Run a single restart starting from this latent
        recon, hist, info = vae_prior_inversion(
            params, y_truth, model, lam=lam,
            sigma_bg=sigma_bg, n_iter=n_iter, lr=lr,
            n_restarts=1,                 # only this seed
            z_init=z_inits[r],
            z_init_scale=0.0,             # unused since z_init dominates
            lam_schedule=lam_schedule,
            lam_anneal_factor=lam_anneal_factor,
            verbose=False,
            rng=seed + r,
        )
        per_misfit[r] = info["misfit"]
        per_recon[r] = recon
        per_history.append(hist)
        if verbose:
            print(f"  seed-class {seed_classes[r]}  final misfit = {info['misfit']:.3e}")

    winner = int(np.argmin(per_misfit))
    return per_recon[winner], {
        "seed_class": int(seed_classes[winner]),
        "per_class_misfit": per_misfit,
        "per_class_recons": per_recon,
        "per_class_seed_classes": seed_classes,
        "winner_idx": winner,
    }


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    from ert2d import param_pack_generator
    from mnist import draw_sample

    OUT_DIR = Path(__file__).resolve().parent / "outputs"
    device = pick_device()
    print(f"device: {device}")

    model = load_vae(device=device)

    P = param_pack_generator((28, 28), 1.0, 10.0, 5.0, data_dir=DATA_DIR)
    img, label = draw_sample(digit=2, rng=0)
    cond_disb = 1.0 + img
    y_truth, _ = ert2d(cond_disb, 1, P)

    recon_img, hist, info = vae_prior_inversion(
        P, y_truth, model, lam=1e-3, sigma_bg=1.0,
        n_iter=400, lr=5e-2, n_restarts=4, z_init_scale=0.5, rng=0,
    )
    recon = 1.0 + recon_img
    mse = ((recon - cond_disb) ** 2).mean()
    psnr_val = 10.0 * np.log10(4.0 / mse) if mse > 0 else float("inf")
    print(f"\nfinal PSNR = {psnr_val:.2f} dB")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(cond_disb, cmap="viridis", vmin=1, vmax=2)
    axes[0].set_title(f"GT (digit {label})"); axes[0].axis("off")
    axes[1].imshow(recon, cmap="viridis", vmin=1, vmax=2)
    axes[1].set_title(f"VAE-prior recon  PSNR {psnr_val:.1f} dB"); axes[1].axis("off")
    axes[2].plot(hist.loss, label="loss"); axes[2].plot(hist.misfit, label="misfit")
    axes[2].set_yscale("log"); axes[2].legend(); axes[2].set_xlabel("iter")
    axes[2].set_title("convergence"); axes[2].grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "vae_prior_digit2.png", dpi=120, bbox_inches="tight")
    print(f"saved {OUT_DIR}/vae_prior_digit2.png")
