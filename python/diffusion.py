"""Unconditional DDPM diffusion prior for MNIST — the prior for Diffusion
Posterior Sampling (DPS, Chung et al. 2022).

This is the *measurement-agnostic* half of the next-round pipeline. Exactly like
the GAN (trained once on MNIST, then reused by CSGM at inversion time), this
model learns p(x) over MNIST digit images and knows nothing about the ERT
forward operator or the measurement noise. The inverse problem — sampling from
p(x | y) for a noisy measurement y — is solved separately in the DPS sampler,
which reuses this frozen score model plus the `ert2d` forward operator. See
DIFFUSION.md for the full problem framing.

Why a diffusion prior over the GAN prior:
  * DPS is built for *noisy* inverse problems. The next round adds extra noise +
    spatial shifts; DPS's likelihood step ½‖y − F(x̂₀)‖²/σ_y² folds the noise
    level in directly, instead of CSGM's "trust the lowest misfit" heuristic.
  * No 50-restart basin lottery: posterior sampling explores modes by
    construction (each reverse trajectory is a fresh posterior sample), so we
    can draw several and select / average rather than hoping one of 50 random
    z-inits lands in the right basin.
  * The score model is a full-dimensional prior, not a 64-D latent manifold, so
    it doesn't have CSGM's "stroke patterns G_θ literally can't produce" gap.

Design choices (DDPM, Ho et al. 2020 + Nichol & Dhariwal 2021):
  * ε-prediction U-Net, cosine β-schedule, T=1000.
  * Data scaled to [−1, 1] for the diffusion process (DDPM assumes roughly
    zero-mean symmetric data). img∈[0,1] ↔ x=2·img−1. The DPS sampler converts
    back via img=(x̂₀+1)/2 before σ = σ_bg + img. This convention is recorded
    in the checkpoint payload so the inversion code stays consistent.
  * EMA of the weights (decay 0.9999) — standard for DDPM sample quality; the
    EMA copy is what we checkpoint for sampling/inversion.
  * On-the-fly affine augmentation (rot ±10°, trans ±2px), via the inlined
    `_affine_augment` recipe. This anticipates the next round's spatial
    shifts so the prior already covers translated digits.

Hygiene:
  * Fixed seed for everything (torch + numpy + per-eval RNG).
  * Held-out validation: MNIST test split, val loss measured on a FIXED set of
    (t, noise) draws so the number is comparable across steps despite the
    Monte-Carlo nature of the loss.
  * Per-step train/val loss logged to a timestamped CSV; loss curve at the end.
  * Interim EMA checkpoints + DDIM sample grids every ckpt_every steps.

Train:  python diffusion.py train  [--epochs N] [--no-augment]
Sample: python diffusion.py sample [--ckpt path] [--ddim-steps 100]
Sanity: python diffusion.py sanity
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mnist import _load_mnist
from vae import pick_device


def _affine_augment(
    x: torch.Tensor,
    max_rot_deg: float = 10.0,
    max_trans_px: float = 2.0,
) -> torch.Tensor:
    """Apply random rotation + translation to a batch of images.

    x: (B, 1, 28, 28). Returns same shape, with each sample independently
    rotated by U[-max_rot, max_rot] degrees and translated by integer-ish
    pixel offsets in U[-max_trans, max_trans]. Uses bilinear sampling.

    Background-fill is zero, which matches MNIST's black background. (This is
    the aug500 augmentation recipe, previously shared with the GAN training.)
    """
    b, _, h, w = x.shape
    device = x.device
    rot = (torch.rand(b, device=device) * 2 - 1) * (max_rot_deg * math.pi / 180.0)
    # affine_grid expects translations normalized to [-1, 1] across the image
    tx = (torch.rand(b, device=device) * 2 - 1) * (2 * max_trans_px / w)
    ty = (torch.rand(b, device=device) * 2 - 1) * (2 * max_trans_px / h)
    cos = torch.cos(rot)
    sin = torch.sin(rot)
    theta = torch.zeros(b, 2, 3, device=device)
    theta[:, 0, 0] = cos
    theta[:, 0, 1] = -sin
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin
    theta[:, 1, 1] = cos
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


HERE = Path(__file__).resolve().parent
CKPT_DIR = HERE / "checkpoints"
OUT_DIR = HERE / "outputs"
LOG_DIR = HERE / "logs"
DEFAULT_CKPT = CKPT_DIR / "ddpm_mnist.pt"


# --------------------------------------------------------------------------- #
# Noise schedule (cosine, Nichol & Dhariwal 2021)
# --------------------------------------------------------------------------- #

def cosine_beta_schedule(T: int, s: float = 0.008) -> torch.Tensor:
    """β_t for a cosine ᾱ schedule. Returns shape (T,)."""
    steps = T + 1
    t = torch.linspace(0, T, steps) / T
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    alpha_bar = f / f[0]
    betas = 1 - alpha_bar[1:] / alpha_bar[:-1]
    return betas.clamp(1e-8, 0.999)


class Diffusion:
    """Holds the schedule tensors and the forward/reverse math.

    Precomputes everything the training step and the samplers need. Kept as a
    plain object (not an nn.Module) — the buffers are moved to `device` once.
    """

    def __init__(self, T: int = 1000, device=None):
        self.T = T
        self.device = device or torch.device("cpu")
        betas = cosine_beta_schedule(T).to(self.device)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        alpha_bar_prev = F.pad(alpha_bar[:-1], (1, 0), value=1.0)

        self.betas = betas
        self.alphas = alphas
        self.alpha_bar = alpha_bar
        self.alpha_bar_prev = alpha_bar_prev
        self.sqrt_alpha_bar = alpha_bar.sqrt()
        self.sqrt_one_minus_alpha_bar = (1.0 - alpha_bar).sqrt()
        # posterior q(x_{t-1} | x_t, x_0) variance
        self.posterior_var = betas * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)

    def _gather(self, vec: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """vec[t] reshaped to (B, 1, 1, 1) for broadcasting over images."""
        return vec.gather(0, t).view(-1, 1, 1, 1)

    def q_sample(self, x0, t, noise):
        """Forward diffuse: x_t = √ᾱ_t · x0 + √(1−ᾱ_t) · ε."""
        return (self._gather(self.sqrt_alpha_bar, t) * x0
                + self._gather(self.sqrt_one_minus_alpha_bar, t) * noise)

    def predict_x0(self, x_t, t, eps):
        """Tweedie estimate x̂₀ = (x_t − √(1−ᾱ_t)·ε̂) / √ᾱ_t.  Clamped to [−1,1].

        This is the quantity the DPS likelihood is evaluated at — exposed here
        so the inversion code shares the exact same denoising formula.
        """
        x0 = ((x_t - self._gather(self.sqrt_one_minus_alpha_bar, t) * eps)
              / self._gather(self.sqrt_alpha_bar, t))
        return x0.clamp(-1.0, 1.0)


# --------------------------------------------------------------------------- #
# U-Net (ε-prediction)
# --------------------------------------------------------------------------- #

def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of integer timesteps. t: (B,) → (B, dim)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000) * torch.arange(half, device=t.device).float() / max(half - 1, 1)
    )
    args = t.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, temb_dim: int, groups: int = 8):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb = nn.Linear(temb_dim, out_ch)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(F.silu(temb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x, temb=None):
        return self.op(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.op = nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1)

    def forward(self, x, temb=None):
        return self.op(x)


class UNet(nn.Module):
    """Small U-Net for 28×28 MNIST. Resolutions 28→14→7 with channel mults
    (1, 2, 2). ~2-3M params — comfortable on MPS.
    """

    def __init__(self, base: int = 64, ch_mults=(1, 2, 2), num_res: int = 2,
                 groups: int = 8):
        super().__init__()
        self.base = base
        self.ch_mults = tuple(ch_mults)
        self.num_res = num_res
        temb_dim = base * 4

        self.time_mlp = nn.Sequential(
            nn.Linear(base, temb_dim), nn.SiLU(), nn.Linear(temb_dim, temb_dim),
        )
        self.in_conv = nn.Conv2d(1, base, 3, padding=1)

        # ---- down path ----
        self.downs = nn.ModuleList()
        chans = [base]
        cur = base
        for i, mult in enumerate(ch_mults):
            out = base * mult
            for _ in range(num_res):
                self.downs.append(ResBlock(cur, out, temb_dim, groups))
                cur = out
                chans.append(cur)
            if i != len(ch_mults) - 1:
                self.downs.append(Downsample(cur))
                chans.append(cur)

        # ---- middle ----
        self.mid1 = ResBlock(cur, cur, temb_dim, groups)
        self.mid2 = ResBlock(cur, cur, temb_dim, groups)

        # ---- up path ----
        self.ups = nn.ModuleList()
        for i, mult in reversed(list(enumerate(ch_mults))):
            out = base * mult
            for _ in range(num_res + 1):
                self.ups.append(ResBlock(cur + chans.pop(), out, temb_dim, groups))
                cur = out
            if i != 0:
                self.ups.append(Upsample(cur))

        self.out_norm = nn.GroupNorm(groups, cur)
        self.out_conv = nn.Conv2d(cur, 1, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x, t):
        temb = self.time_mlp(timestep_embedding(t, self.base))
        h = self.in_conv(x)
        skips = [h]
        for m in self.downs:
            h = m(h, temb)
            if isinstance(m, ResBlock):
                skips.append(h)
            else:  # Downsample also pushes a skip to balance the up path
                skips.append(h)
        h = self.mid1(h, temb)
        h = self.mid2(h, temb)
        for m in self.ups:
            if isinstance(m, ResBlock):
                h = torch.cat([h, skips.pop()], dim=1)
                h = m(h, temb)
            else:
                h = m(h, temb)
        return self.out_conv(F.silu(self.out_norm(h)))


# --------------------------------------------------------------------------- #
# EMA
# --------------------------------------------------------------------------- #

class EMA:
    """Exponential moving average of model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.shadow = deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module, step: int):
        # ramp the decay early so the EMA isn't dominated by the noisy init
        d = min(self.decay, (1 + step) / (10 + step))
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(d).add_(p, alpha=1 - d)
        for s, p in zip(self.shadow.buffers(), model.buffers()):
            s.copy_(p)


# --------------------------------------------------------------------------- #
# Samplers (DDIM for fast grids / sampling)
# --------------------------------------------------------------------------- #

@torch.no_grad()
def ddim_sample(model: nn.Module, diff: Diffusion, n: int, steps: int = 100,
                eta: float = 0.0, seed: int | None = None) -> torch.Tensor:
    """Deterministic (eta=0) DDIM sampling. Returns n images in [0, 1]."""
    device = diff.device
    g = torch.Generator(device="cpu")
    if seed is not None:
        g.manual_seed(seed)
    x = torch.randn(n, 1, 28, 28, generator=g).to(device)

    ts = torch.linspace(diff.T - 1, 0, steps).long().to(device)
    was_training = model.training
    model.eval()
    for i in range(steps):
        t = ts[i].expand(n)
        eps = model(x, t)
        x0 = diff.predict_x0(x, t, eps)
        ab_t = diff._gather(diff.alpha_bar, t)
        if i < steps - 1:
            t_next = ts[i + 1].expand(n)
            ab_next = diff._gather(diff.alpha_bar, t_next)
        else:
            ab_next = torch.ones_like(ab_t)
        sigma = eta * ((1 - ab_next) / (1 - ab_t) * (1 - ab_t / ab_next)).clamp(min=0).sqrt()
        noise = torch.randn(n, 1, 28, 28, generator=g).to(device) if eta > 0 else 0.0
        x = (ab_next.sqrt() * x0
             + (1 - ab_next - sigma ** 2).clamp(min=0).sqrt() * eps
             + sigma * noise)
    if was_training:
        model.train()
    return ((x0 + 1) / 2).clamp(0, 1)


def _save_sample_grid(model, diff, save_path: Path, n: int = 64, steps: int = 100,
                      seed: int = 0):
    import matplotlib.pyplot as plt
    imgs = ddim_sample(model, diff, n, steps=steps, seed=seed).cpu().numpy().squeeze(1)
    g = int(np.ceil(np.sqrt(n)))
    fig, axes = plt.subplots(g, g, figsize=(g, g))
    for i, ax in enumerate(axes.flat):
        if i < n:
            ax.imshow(imgs[i], cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
    fig.tight_layout()
    save_path.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

def _to_tensor(images: np.ndarray) -> torch.Tensor:
    """(N, 28, 28) in [0,1] → (N, 1, 28, 28) in [−1, 1]."""
    t = torch.from_numpy(images).float().unsqueeze(1)
    return t * 2.0 - 1.0


def _train_loader(images: torch.Tensor, batch_size: int, device,
                  augment: bool, max_rot_deg: float, max_trans_px: float):
    """Infinite shuffling loader. Augmentation runs in [0,1] space (the
    zero-fill assumes a black background) then rescales to [−1, 1]."""
    n = images.shape[0]
    while True:
        idx = torch.randperm(n)
        for i in range(0, n - batch_size + 1, batch_size):
            batch = images[idx[i:i + batch_size]].to(device)
            if augment:
                in01 = (batch + 1.0) / 2.0
                in01 = _affine_augment(in01, max_rot_deg, max_trans_px)
                batch = in01 * 2.0 - 1.0
            yield batch


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #

def _loss_on(model, diff, x0, t, noise):
    x_t = diff.q_sample(x0, t, noise)
    eps_pred = model(x_t, t)
    return F.mse_loss(eps_pred, noise)


def train(
    epochs: int = 150,
    base: int = 64,
    T: int = 1000,
    batch_size: int = 128,
    lr: float = 2e-4,
    ema_decay: float = 0.9999,
    augment: bool = True,
    max_rot_deg: float = 10.0,
    max_trans_px: float = 2.0,
    max_steps: int | None = None,
    max_hours: float | None = None,
    seed: int = 0,
    log_every: int = 100,
    val_every: int = 500,
    sample_every: int = 2000,
    latest_every: int = 2000,
    ckpt_every: int = 20000,
    auto_resume: bool = False,
    ckpt_path: Path = DEFAULT_CKPT,
    log_path: Path | None = None,
):
    """Train the DDPM prior.

    Stops at whichever of `max_steps` / `max_hours` comes first. With
    `auto_resume`, picks up from `<ckpt_stem>_latest.pt` (model + EMA + optimizer
    + cumulative wall time), so a wrapper can restart it after a crash and the
    run is effectively continuous. The rolling `_latest.pt` is overwritten every
    `latest_every` steps (cheap crash insurance); kept milestone checkpoints land
    every `ckpt_every` steps.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = pick_device()
    print(f"device: {device}")

    data = _load_mnist()
    train_imgs = _to_tensor(data["train_images"])
    val_imgs = _to_tensor(data["test_images"]).to(device)
    print(f"train: {tuple(train_imgs.shape)}  val: {tuple(val_imgs.shape)}  "
          f"augment={augment} (rot±{max_rot_deg}°, trans±{max_trans_px}px)")

    diff = Diffusion(T=T, device=device)
    model = UNet(base=base).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"UNet params: {n_params/1e6:.2f}M  (base={base}, T={T})")
    ema = EMA(model, decay=ema_decay)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    loader = _train_loader(train_imgs, batch_size, device, augment,
                           max_rot_deg, max_trans_px)
    steps_per_epoch = train_imgs.shape[0] // batch_size
    total_steps = max_steps if max_steps is not None else epochs * steps_per_epoch

    # ---- resume from the rolling-latest checkpoint if asked ----
    latest_path = ckpt_path.with_name(f"{ckpt_path.stem}_latest.pt")
    start_step = 0
    wall_offset = 0.0
    if auto_resume and latest_path.exists():
        payload = torch.load(latest_path, map_location=device, weights_only=True)
        model.load_state_dict(payload["state_dict"])
        ema.shadow.load_state_dict(payload["ema_state_dict"])
        if "opt_state" in payload:
            opt.load_state_dict(payload["opt_state"])
        start_step = int(payload["step"])
        wall_offset = float(payload.get("wall_s", 0.0))
        print(f"resumed from {latest_path} at step {start_step} "
              f"(cumulative wall {wall_offset/3600:.2f}h)")
    print(f"plan: steps {start_step}->{total_steps} "
          f"({steps_per_epoch}/epoch, batch={batch_size})"
          + (f", wall budget {max_hours}h" if max_hours else ""))

    # Fixed validation draw so val loss is comparable across steps.
    val_gen = torch.Generator(device="cpu").manual_seed(1234)
    n_val = min(2000, val_imgs.shape[0])
    val_x0 = val_imgs[:n_val]
    val_t = torch.randint(0, T, (n_val,), generator=val_gen).to(device)
    val_noise = torch.randn(n_val, 1, 28, 28, generator=val_gen).to(device)

    if log_path is None:
        log_path = LOG_DIR / f"ddpm_{ckpt_path.stem}.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fresh = not (auto_resume and log_path.exists() and start_step > 0)
    log_fh = open(log_path, "w" if fresh else "a", newline="")
    log_w = csv.writer(log_fh)
    if fresh:
        log_w.writerow(["step", "epoch", "train_loss", "ema_val_loss",
                        "raw_val_loss", "grad_norm", "wall_s"])
        log_fh.flush()
    print(f"logging to {log_path}  (append={not fresh})")

    t0 = time.time()

    def _wall():
        return wall_offset + (time.time() - t0)

    running, rcount = 0.0, 0
    last_gnorm = 0.0
    step = start_step
    for step in range(start_step + 1, total_steps + 1):
        x0 = next(loader)
        t = torch.randint(0, T, (x0.size(0),), device=device)
        noise = torch.randn_like(x0)

        loss = _loss_on(model, diff, x0, t, noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        last_gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        ema.update(model, step)

        running += float(loss.detach()); rcount += 1

        if step % log_every == 0 or step == start_step + 1:
            avg = running / max(1, rcount)
            print(f"  step {step:7d}/{total_steps}  ep{step/steps_per_epoch:6.1f}  "
                  f"loss={avg:.4f}  gnorm={last_gnorm:.3f}  ({_wall()/3600:.2f}h)")
            running, rcount = 0.0, 0

        if step % val_every == 0 or step == start_step + 1:
            with torch.no_grad():
                ema_vloss = float(_loss_on(ema.shadow, diff, val_x0, val_t, val_noise))
                raw_vloss = float(_loss_on(model, diff, val_x0, val_t, val_noise))
            log_w.writerow([step, f"{step/steps_per_epoch:.2f}",
                            f"{float(loss.detach()):.5f}", f"{ema_vloss:.5f}",
                            f"{raw_vloss:.5f}", f"{last_gnorm:.4f}", f"{_wall():.1f}"])
            log_fh.flush()
            print(f"    [val] ema={ema_vloss:.4f}  raw={raw_vloss:.4f}")

        if sample_every and step % sample_every == 0:
            _save_sample_grid(ema.shadow, diff, OUT_DIR / "ddpm_samples.png")

        if latest_every and step % latest_every == 0:
            _save(latest_path, model, ema, diff, base, T, step, seed,
                  augment, max_rot_deg, max_trans_px, opt=opt, wall_s=_wall())

        if ckpt_every and step % ckpt_every == 0:
            _save(ckpt_path.with_name(f"{ckpt_path.stem}_step{step:07d}.pt"),
                  model, ema, diff, base, T, step, seed,
                  augment, max_rot_deg, max_trans_px, wall_s=_wall())
            _save_sample_grid(ema.shadow, diff,
                              OUT_DIR / f"ddpm_samples_step{step:07d}.png")
            _plot_loss_curve(log_path, OUT_DIR / "ddpm_loss_curve.png")

        if max_hours is not None and _wall() >= max_hours * 3600:
            print(f"reached wall budget {max_hours}h at step {step}; stopping.")
            break

    _save(ckpt_path, model, ema, diff, base, T, step, seed,
          augment, max_rot_deg, max_trans_px, wall_s=_wall())
    _save(latest_path, model, ema, diff, base, T, step, seed,
          augment, max_rot_deg, max_trans_px, opt=opt, wall_s=_wall())
    _save_sample_grid(ema.shadow, diff, OUT_DIR / "ddpm_samples.png")
    _plot_loss_curve(log_path, OUT_DIR / "ddpm_loss_curve.png")
    log_fh.close()
    print(f"saved checkpoint to {ckpt_path}  (step {step}, {_wall()/3600:.2f}h)")
    print(f"saved samples to {OUT_DIR}/ddpm_samples.png")


def _save(path, model, ema, diff, base, T, step, seed,
          augment, max_rot_deg, max_trans_px, opt=None, wall_s=0.0):
    """Save a checkpoint. Pass `opt` for a resumable checkpoint (includes the
    optimizer state + cumulative wall time); omit it for a lighter
    inference/milestone checkpoint (model + EMA only)."""
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "base": base, "T": T, "step": step, "seed": seed,
        "data_range": "[-1,1]",       # x = 2*img - 1; img = (x+1)/2
        "augment": augment, "max_rot_deg": max_rot_deg, "max_trans_px": max_trans_px,
        "ema_decay": ema.decay, "wall_s": wall_s,
        "state_dict": model.state_dict(),
        "ema_state_dict": ema.shadow.state_dict(),
    }
    if opt is not None:
        payload["opt_state"] = opt.state_dict()
    torch.save(payload, path)


def _plot_loss_curve(log_path: Path, out_png: Path):
    """Regenerate the loss + grad-norm curves from the CSV (called at
    milestones, so progress is visible without a finished run)."""
    import matplotlib.pyplot as plt
    try:
        with open(log_path) as fh:
            rows = list(csv.DictReader(fh))
    except FileNotFoundError:
        return
    if not rows:
        return
    steps = [float(r["step"]) for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(steps, [float(r["train_loss"]) for r in rows], label="train", alpha=0.5)
    ax[0].plot(steps, [float(r["ema_val_loss"]) for r in rows], label="EMA val", lw=2)
    ax[0].plot(steps, [float(r["raw_val_loss"]) for r in rows], label="raw val", alpha=0.6)
    ax[0].set_xlabel("step"); ax[0].set_ylabel("MSE(ε)"); ax[0].legend()
    ax[0].set_title("loss"); ax[0].grid(True, which="both", alpha=0.3)
    ax[1].plot(steps, [float(r["grad_norm"]) for r in rows], color="tab:red", alpha=0.7)
    ax[1].set_xlabel("step"); ax[1].set_ylabel("grad norm (pre-clip)")
    ax[1].set_title("grad norm"); ax[1].grid(True, alpha=0.3)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def load(ckpt_path: Path = DEFAULT_CKPT, device=None, use_ema: bool = True):
    """Load (model, diffusion). Returns the EMA weights by default — that's the
    copy the DPS sampler should use."""
    if device is None:
        device = pick_device()
    payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = UNet(base=payload["base"]).to(device)
    key = "ema_state_dict" if use_ema and "ema_state_dict" in payload else "state_dict"
    model.load_state_dict(payload[key])
    model.eval()
    diff = Diffusion(T=payload["T"], device=device)
    return model, diff


# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["train", "sample", "sanity"])
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--base", type=int, default=64)
    parser.add_argument("--T", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--ema-decay", type=float, default=0.9999)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--max-rot-deg", type=float, default=10.0)
    parser.add_argument("--max-trans-px", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-hours", type=float, default=None,
                        help="wall-clock budget; stops at min(max-steps, max-hours)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--val-every", type=int, default=500)
    parser.add_argument("--sample-every", type=int, default=2000)
    parser.add_argument("--latest-every", type=int, default=2000,
                        help="overwrite the resumable _latest.pt every N steps")
    parser.add_argument("--ckpt-every", type=int, default=20000,
                        help="kept milestone checkpoint + sample grid every N steps")
    parser.add_argument("--auto-resume", action="store_true",
                        help="continue from <ckpt>_latest.pt if it exists")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--ddim-steps", type=int, default=100)
    args = parser.parse_args()

    if args.cmd == "sanity":
        # Tiny end-to-end smoke test: small net, few steps, one sample grid.
        train(
            epochs=1, base=32, T=200, batch_size=64, lr=2e-4,
            augment=True, max_steps=50, seed=0,
            log_every=10, val_every=25, sample_every=0, ckpt_every=0,
            ckpt_path=CKPT_DIR / "ddpm_sanity.pt",
        )
        m, d = load(CKPT_DIR / "ddpm_sanity.pt")
        _save_sample_grid(m, d, OUT_DIR / "ddpm_sanity_samples.png", n=16, steps=50)
        print(f"sanity sample grid → {OUT_DIR}/ddpm_sanity_samples.png")
        return

    if args.cmd == "train":
        train(
            epochs=args.epochs, base=args.base, T=args.T,
            batch_size=args.batch_size, lr=args.lr, ema_decay=args.ema_decay,
            augment=not args.no_augment,
            max_rot_deg=args.max_rot_deg, max_trans_px=args.max_trans_px,
            max_steps=args.max_steps, max_hours=args.max_hours, seed=args.seed,
            log_every=args.log_every, val_every=args.val_every,
            sample_every=args.sample_every, latest_every=args.latest_every,
            ckpt_every=args.ckpt_every, auto_resume=args.auto_resume,
            ckpt_path=args.ckpt,
        )
    elif args.cmd == "sample":
        model, diff = load(args.ckpt)
        _save_sample_grid(model, diff, OUT_DIR / "ddpm_samples.png",
                          n=64, steps=args.ddim_steps)
        print(f"saved samples to {OUT_DIR}/ddpm_samples.png")


if __name__ == "__main__":
    main()
