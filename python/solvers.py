"""Inverse-problem solvers for ERT reconstruction.

The forward operator F(σ) = ERT2D(σ).sens_data is *nonlinear* in σ, so the
overall problem

    min_x  ½‖F(σ_bg + x) − y_truth‖²  +  λ R(x)

is not a plain convex program. We provide two solvers.

──────────────────────────────────────────────────────────────────────────────
1. `proximal_gradient_momentum` — DEFAULT, used by compare_regularizers.py.

    Forward-backward splitting with heavy-ball (Polyak) momentum:

        θ_{k+1} = γ θ_k + η · J(x_k)ᵀ r(x_k)        (gradient of smooth misfit)
        x_{k+1} = prox_{η λ R}( x_k − θ_{k+1} )      (proximal step for R)

    where r(x) = F(σ_bg + x) − y_truth and J(x) is the Jacobian at x.
    Same structure as the MATLAB driver (one Jacobian per iter, simple
    momentum) but with the prox step replacing the smooth `+ λ x` term, so it
    handles non-smooth R (TV, L1) cleanly. Positivity is enforced post-hoc.

    Why this is the default:
      * Robust on ill-conditioned ERT — the small per-step move keeps us
        inside the trust region of the linearization implicitly.
      * One Jacobian per outer iter (the dominant cost), no nested loops.
      * Heavy-ball momentum gives the same effective acceleration as MATLAB.

──────────────────────────────────────────────────────────────────────────────
2. `gauss_newton_proximal` — kept for reference, currently fragile on this
    problem (no trust-region damping yet; full GN steps tend to leave the
    region where the linearization is accurate). Structure:

      Outer Gauss-Newton linearization → ½‖J_k δ − b_k‖² + λ R(δ) inner
      problem (b_k = J_k x_k − r_k), solved by FISTA, then damped step.

    Useful when J is well-conditioned. For pure ERT with the current scaling
    this needs Levenberg-Marquardt damping to be reliable; left as a follow-up.

──────────────────────────────────────────────────────────────────────────────
References for later reading:
  - Combettes & Pesquet, "Proximal splitting methods in signal processing",
    Springer 2011 (overview of forward-backward + variants).
  - Beck & Teboulle, "A Fast Iterative Shrinkage-Thresholding Algorithm", SIAM
    J. Imaging Sci. 2(1), 183-202, 2009.
  - Chambolle, "An Algorithm for Total Variation Minimization and
    Applications", J. Math. Imaging Vis. 20(1), 89-97, 2004 (TV prox).
  - Haber, Ascher & Oldenburg, "On optimization techniques for solving
    nonlinear inverse problems", Inverse Problems 16(5), 1263, 2000 (GN for
    geophysical inversion).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from ert2d import ERTParams, ert2d

# Numpy's matmul wrapper occasionally emits spurious "divide by zero / overflow
# encountered in matmul" warnings on macOS Accelerate when J contains denormal
# values (~1e-12). The result is still correct (we verified outputs are finite);
# the warnings are emitted because BLAS sets the FPE flag during the call.
warnings.filterwarnings("ignore", message=".*encountered in matmul.*",
                        category=RuntimeWarning)


# --------------------------------------------------------------------------- #
# Power iteration for σ_max(JᵀJ)
# --------------------------------------------------------------------------- #

def power_iteration(J: np.ndarray, n_iter: int = 15, rng=None) -> float:
    rng = np.random.default_rng(rng)
    v = rng.standard_normal(J.shape[1])
    v /= np.linalg.norm(v)
    for _ in range(n_iter):
        v = J.T @ (J @ v)
        nrm = np.linalg.norm(v)
        if nrm < 1e-30:
            return 0.0
        v /= nrm
    Jv = J @ v
    return float(Jv @ Jv)


# --------------------------------------------------------------------------- #
# FISTA inner solve
# --------------------------------------------------------------------------- #

def fista(
    J: np.ndarray,
    b: np.ndarray,
    reg,
    lam: float,
    L: float,
    x0: np.ndarray,
    n_iter: int = 200,
    tol: float = 1e-6,
):
    """min_x ½‖Jx − b‖² + λ R(x)  via FISTA. Returns final x and trace."""
    x_prev = x0.copy()
    z = x0.copy()
    t = 1.0
    losses = np.empty(n_iter)
    for k in range(n_iter):
        grad = J.T @ (J @ z - b)
        x = reg.prox(z - grad / L, lam / L)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        z = x + ((t - 1.0) / t_new) * (x - x_prev)
        misfit = J @ x - b
        losses[k] = 0.5 * misfit @ misfit + lam * reg.value(x)
        if k > 0 and abs(losses[k - 1] - losses[k]) < tol * max(1.0, abs(losses[k])):
            return x, losses[: k + 1]
        x_prev = x
        t = t_new
    return x, losses


# --------------------------------------------------------------------------- #
# Outer Gauss–Newton driver
# --------------------------------------------------------------------------- #

@dataclass
class InversionHistory:
    loss: list = field(default_factory=list)
    misfit: list = field(default_factory=list)
    reg: list = field(default_factory=list)


def proximal_gradient_momentum(
    params: ERTParams,
    y_truth: np.ndarray,
    reg,
    lam: float,
    *,
    sigma_bg: float = 1.0,
    n_iter: int = 1000,
    eta: float = 5.0,
    gamma: float = 0.95,
    x0: np.ndarray | None = None,
    enforce_positivity: bool = True,
    log_every: int = 50,
    callback: Callable | None = None,
    verbose: bool = True,
) -> tuple[np.ndarray, InversionHistory]:
    """Heavy-ball-momentum proximal gradient for the nonlinear ERT problem.

    Step: θ ← γθ + η Jᵀr;  x ← prox_{ηλR}(x − θ);  optional clip x ≥ −σ_bg+ε.
    Defaults match the original MATLAB driver (η=5, γ=0.95, 1000 iters).
    """
    m0, n0 = params.m0, params.n0
    npix = m0 * n0
    x = np.zeros(npix) if x0 is None else x0.flatten(order='F').copy()
    theta = np.zeros_like(x)
    history = InversionHistory()

    for i in range(n_iter):
        sigma = (sigma_bg + x).reshape((m0, n0), order='F')
        y, J = ert2d(sigma, 2, params)
        r = y - y_truth
        grad = J.T @ r
        theta = gamma * theta + eta * grad
        x = reg.prox(x - theta, eta * lam)
        if enforce_positivity:
            np.maximum(x, -sigma_bg + 1e-6, out=x)

        misfit_val = 0.5 * float(r @ r)
        reg_val = lam * reg.value(x)
        loss_val = misfit_val + reg_val
        history.loss.append(loss_val)
        history.misfit.append(misfit_val)
        history.reg.append(reg_val)

        if verbose and ((i + 1) % log_every == 0 or i == 0):
            print(f"  iter {i+1:4d}  loss={loss_val:.4e}  misfit={misfit_val:.4e}"
                  f"  R={reg.value(x):.4e}  ||x||={np.linalg.norm(x):.4f}")
        if callback is not None:
            callback(i, x, history)

    return x, history


@dataclass
class GNHistory:
    outer_loss: list = field(default_factory=list)
    outer_misfit: list = field(default_factory=list)
    outer_reg: list = field(default_factory=list)
    inner_iters: list = field(default_factory=list)
    step_size: list = field(default_factory=list)


def gauss_newton_proximal(
    params: ERTParams,
    y_truth: np.ndarray,
    reg,
    lam: float,
    *,
    sigma_bg: float = 1.0,
    n_outer: int = 30,
    n_inner: int = 200,
    inner_tol: float = 1e-6,
    x0: np.ndarray | None = None,
    bt_max: int = 8,            # backtracking max halvings
    callback: Callable | None = None,
    verbose: bool = True,
) -> tuple[np.ndarray, GNHistory]:
    """Outer GN + inner FISTA for min ½‖F(σ_bg+x) − y_truth‖² + λ R(x)."""
    m0, n0 = params.m0, params.n0
    npix = m0 * n0
    x = np.zeros(npix) if x0 is None else x0.flatten(order='F').copy()
    history = GNHistory()

    def nonlinear_loss(x_vec):
        sigma = (sigma_bg + x_vec).reshape((m0, n0), order='F')
        y, _ = ert2d(sigma, 1, params)
        r = y - y_truth
        return 0.5 * r @ r + lam * reg.value(x_vec), r

    loss_curr, r_curr = nonlinear_loss(x)

    for k in range(n_outer):
        # build Jacobian at current iterate
        sigma = (sigma_bg + x).reshape((m0, n0), order='F')
        y_k, J_k = ert2d(sigma, 2, params)
        r_k = y_k - y_truth

        # Lipschitz constant for FISTA
        L = power_iteration(J_k, n_iter=15)
        L = max(L, 1e-12) * 1.01  # small inflation for safety

        # Linearized inner problem: ½‖J δ − b‖² + λ R(δ),  b = J x − r
        b = J_k @ x - r_k
        x_star, inner_trace = fista(
            J_k, b, reg, lam, L, x0=x, n_iter=n_inner, tol=inner_tol,
        )

        # Damped step with backtracking on the *true* nonlinear loss
        d = x_star - x
        alpha = 1.0
        for _bt in range(bt_max):
            x_trial = x + alpha * d
            np.maximum(x_trial, -sigma_bg + 1e-6, out=x_trial)
            loss_trial, r_trial = nonlinear_loss(x_trial)
            if loss_trial < loss_curr - 1e-10 * alpha:
                break
            alpha *= 0.5
        else:
            # no decrease — take the tiny step and continue
            x_trial = x + alpha * d
            np.maximum(x_trial, -sigma_bg + 1e-6, out=x_trial)
            loss_trial, r_trial = nonlinear_loss(x_trial)

        x = x_trial
        loss_curr, r_curr = loss_trial, r_trial
        misfit_curr = 0.5 * r_curr @ r_curr
        reg_curr = lam * reg.value(x)

        history.outer_loss.append(loss_curr)
        history.outer_misfit.append(misfit_curr)
        history.outer_reg.append(reg_curr)
        history.inner_iters.append(len(inner_trace))
        history.step_size.append(alpha)

        if verbose:
            print(f"  GN {k+1:3d}  loss={loss_curr:.4e}  misfit={misfit_curr:.4e}"
                  f"  R={reg.value(x):.4e}  α={alpha:.3f}  inner={len(inner_trace)}")
        if callback is not None:
            callback(k, x, history)

    return x, history
