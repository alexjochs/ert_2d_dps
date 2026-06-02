"""Python port of GradientDescentInversion.m.

Runs the Tikhonov-regularised gradient-descent-with-momentum reconstruction
of an MNIST-shaped conductivity perturbation against simulated ERT data.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

from ert2d import ert2d, param_pack_generator


DATA_DIR = Path(__file__).resolve().parent.parent


def plot_problem_setup(P, domain_dim_x, domain_dim_y, cond_disb, save_path=None):
    """Replicate the 'problem setup' figure from the MATLAB driver."""
    nodes = loadmat(DATA_DIR / "nodes.mat")["nodes"]
    dipole_configuration = loadmat(
        DATA_DIR / "dipole_configuration.mat"
    )["dipole_configuration"].astype(int)

    fig, ax = plt.subplots(figsize=(9, 5))
    extent = [-domain_dim_x / 2, domain_dim_x / 2, -domain_dim_y, 0]
    ax.imshow(cond_disb, extent=extent, origin="upper", aspect="equal",
              cmap="viridis")
    ax.set_xlim(-domain_dim_x / 2 - 1, domain_dim_x / 2 + 1)
    ax.set_ylim(-domain_dim_y - 0.5, 0.5)

    px = domain_dim_x * nodes[:, 0]
    py = domain_dim_y * nodes[:, 1]
    ax.scatter(px, py, c="white", edgecolors="black", s=30, zorder=3)
    for i, (x, y) in enumerate(zip(px, py), start=1):
        ax.text(x + 0.3 * np.sign(nodes[i - 1, 0] + 1e-9), y + 0.1,
                str(i), color=(0.3, 0.3, 0.3), fontsize=7)

    for i in range(dipole_configuration.shape[0]):
        a, b = dipole_configuration[i] - 1
        ax.plot([px[a], px[b]], [py[a], py[b]], color="yellow",
                linewidth=0.8, zorder=2)

    ax.set_xlabel("x (meters)")
    ax.set_ylabel("y (meters)")
    ax.set_title("Problem setup: sensors (dots) + dipoles (yellow lines)")
    if save_path:
        fig.savefig(save_path, dpi=110, bbox_inches="tight")
    return fig


def run_inversion(
    cond_disb: np.ndarray | None = None,
    *,
    domain_dim_x: float = 10.0,
    domain_dim_y: float = 5.0,
    domain_grid_size=(28, 28),
    sigma_background: float = 1.0,
    max_iter: int = 1000,
    eta: float = 5.0,
    gamma: float = 0.95,
    lam: float = 1e-6,
    plot_every: int = 20,
    save_dir: str | Path | None = None,
):
    """Solve the Tikhonov-regularised ERT inverse problem with momentum GD."""
    save_dir = Path(save_dir) if save_dir else None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    if cond_disb is None:
        cond = loadmat(DATA_DIR / "GroundTruthConductivity.mat")["cond"]
        cond_disb = 1.0 + cond
    cond_disb = np.asarray(cond_disb, dtype=float)

    P = param_pack_generator(domain_grid_size, sigma_background,
                              domain_dim_x, domain_dim_y, data_dir=DATA_DIR)

    if save_dir is not None:
        plot_problem_setup(P, domain_dim_x, domain_dim_y, cond_disb,
                           save_path=save_dir / "problem_setup.png")
        plt.close("all")

    # ------ forward truth ---------------------------------------------------
    y_truth, _ = ert2d(cond_disb, 1, P)

    # ------ initialise momentum GD ------------------------------------------
    m0, n0 = domain_grid_size
    x = np.zeros(m0 * n0)
    theta = np.zeros_like(x)
    loss_v = np.full(max_iter, np.nan)
    misfit_v = np.full(max_iter, np.nan)
    reg_v = np.full(max_iter, np.nan)

    for i in range(max_iter):
        sigma_current = (sigma_background + x).reshape((m0, n0), order='F')
        y, J = ert2d(sigma_current, 2, P)
        residual = y - y_truth

        misfit_v[i] = 0.5 * residual @ residual
        reg_v[i] = 0.5 * lam * (x @ x)
        loss_v[i] = misfit_v[i] + reg_v[i]

        grad = J.T @ residual + lam * x
        theta = gamma * theta + eta * grad
        x = x - theta
        # positivity safeguard on conductivity
        np.maximum(x, -sigma_background + 1e-6, out=x)

        if (i + 1) % plot_every == 0:
            print(f"  iter {i+1:4d}   loss = {loss_v[i]:.4e}   "
                  f"misfit = {misfit_v[i]:.4e}   ||x|| = {np.linalg.norm(x):.4f}")

    # ------ final figure ---------------------------------------------------
    recon = (sigma_background + x).reshape((m0, n0), order='F')
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    im0 = axes[0].imshow(cond_disb, cmap="viridis"); axes[0].set_title("ground truth"); fig.colorbar(im0, ax=axes[0], fraction=0.046)
    im1 = axes[1].imshow(recon, cmap="viridis");      axes[1].set_title(f"reconstruction (iter {max_iter})"); fig.colorbar(im1, ax=axes[1], fraction=0.046)
    axes[2].plot(np.log10(loss_v), "-")
    axes[2].set_xlabel("iteration"); axes[2].set_ylabel("log10(loss)")
    axes[2].set_title("Tikhonov-regularised loss"); axes[2].grid(True)
    for a in axes[:2]:
        a.set_aspect("equal")
    if save_dir is not None:
        fig.savefig(save_dir / "reconstruction.png", dpi=120, bbox_inches="tight")
    plt.close("all")

    return {
        "x": x,
        "recon": recon,
        "y_truth": y_truth,
        "loss": loss_v,
        "misfit": misfit_v,
        "reg": reg_v,
        "params": P,
    }


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent / "outputs"
    result = run_inversion(save_dir=out_dir)
    print(f"\nfinal loss = {result['loss'][-1]:.6e}")
    print(f"final misfit = {result['misfit'][-1]:.6e}")
    print(f"||x|| = {np.linalg.norm(result['x']):.4f}")
    print(f"recon range = [{result['recon'].min():.4f}, {result['recon'].max():.4f}]")
    print(f"figures saved to {out_dir}/")
