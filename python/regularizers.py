"""Regularizers (R) and their proximal operators.

Each regularizer exposes
    value(x)            -> scalar R(x)
    prox(z, tau)        -> argmin_x  ½‖x − z‖² + tau · R(x)

The FISTA inner solver in solvers.py uses prox(·, λ/L), where λ is the
regularization weight and L is the Lipschitz constant of the smooth part.

For TV, "prox" is Chambolle (1999)'s dual projected-gradient algorithm — the
isotropic-TV prox has no closed form, but the dual converges in a few dozen
iterations with stepsize τ ≤ 1/8 (2D).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# --------------------------------------------------------------------------- #
# Discrete 2D gradient (forward differences, zero Neumann at the far edges).
# Image x has shape (m, n). gradient(x) → (m, n, 2): channel 0 = ∂x in the
# row direction (vertical), channel 1 = ∂x in the column direction (horizontal).
# divergence is the negative adjoint (so that <∇x, p> = -<x, div p>).
# --------------------------------------------------------------------------- #

def gradient2d(x: np.ndarray) -> np.ndarray:
    g = np.zeros((*x.shape, 2), dtype=x.dtype)
    g[:-1, :, 0] = x[1:, :] - x[:-1, :]   # forward diff along rows (y)
    g[:, :-1, 1] = x[:, 1:] - x[:, :-1]   # forward diff along cols (x)
    return g


def divergence2d(p: np.ndarray) -> np.ndarray:
    # adjoint of -gradient2d under Euclidean inner products
    d = np.zeros(p.shape[:2], dtype=p.dtype)
    py = p[..., 0]; px = p[..., 1]
    d[1:-1, :] += py[1:-1, :] - py[:-2, :]
    d[0, :]    += py[0, :]
    d[-1, :]   += -py[-2, :]
    d[:, 1:-1] += px[:, 1:-1] - px[:, :-2]
    d[:, 0]    += px[:, 0]
    d[:, -1]   += -px[:, -2]
    return d


# --------------------------------------------------------------------------- #
# Regularizer interface (duck-typed, no ABC needed)
# --------------------------------------------------------------------------- #

@dataclass
class L1:
    """R(x) = ‖x‖_1.   prox: soft-thresholding."""
    name: str = "L1"

    def value(self, x: np.ndarray) -> float:
        return float(np.abs(x).sum())

    def prox(self, z: np.ndarray, tau: float) -> np.ndarray:
        return np.sign(z) * np.maximum(np.abs(z) - tau, 0.0)


@dataclass
class Tikhonov:
    """R(x) = ½‖x‖².   prox closed-form."""
    name: str = "Tikhonov"

    def value(self, x: np.ndarray) -> float:
        return 0.5 * float(x @ x) if x.ndim == 1 else 0.5 * float((x * x).sum())

    def prox(self, z: np.ndarray, tau: float) -> np.ndarray:
        return z / (1.0 + tau)


@dataclass
class TV:
    """Isotropic total variation R(x) = Σ_{ij} √((∇x)_y² + (∇x)_x²).

    Only meaningful when x is reshaped to 2D for the prox. The caller passes
    `shape` (rows, cols) so we can reshape flat arrays internally.

    The prox is solved with Chambolle's dual projected-gradient algorithm.
    """
    shape: tuple
    n_iter: int = 50
    tau: float = 0.125
    name: str = "TV"

    def value(self, x: np.ndarray) -> float:
        X = x.reshape(self.shape, order='F')
        g = gradient2d(X)
        return float(np.sqrt((g * g).sum(axis=-1)).sum())

    def prox(self, z: np.ndarray, lam: float) -> np.ndarray:
        """Argmin_x  ½‖x − z‖² + lam · TV(x).   (lam already absorbs the FISTA 1/L.)"""
        Z = z.reshape(self.shape, order='F')
        p = np.zeros((*Z.shape, 2), dtype=Z.dtype)
        for _ in range(self.n_iter):
            grad = gradient2d(divergence2d(p) - Z / lam)
            p_new = p + self.tau * grad
            mag = np.sqrt((p_new * p_new).sum(axis=-1, keepdims=True))
            p = p_new / np.maximum(1.0, mag)
        X = Z - lam * divergence2d(p)
        return X.flatten(order='F')


@dataclass
class Composite:
    """R(x) = R_a(x) + R_b(x).   Used when we want, e.g., TV + L1.

    Not exact — combines proxes by averaging. For two non-trivial proxes there
    is no closed form; we use a single Douglas-Rachford-style relaxation that's
    cheap and works well in practice. Currently unused; here for future
    experiments.
    """
    a: object
    b: object
    name: str = "Composite"

    def value(self, x):
        return self.a.value(x) + self.b.value(x)

    def prox(self, z, tau):
        return 0.5 * (self.a.prox(z, tau) + self.b.prox(z, tau))
