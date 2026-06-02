"""Quick sanity checks on the Python ERT2D port.

These don't compare against MATLAB output directly, but they verify the things
that are easy to get wrong:
 - Operator shapes
 - Symmetry of the Poisson operator K (G2x = -G1x.T, G2y = -G1y.T)
 - Sensor index recovery (round-trip from physical → grid → physical)
 - Q has the right pattern (each row has exactly 2 non-zeros, ±1)
 - The forward model with uniform conductivity gives non-trivial output
 - The Jacobian matches a finite-difference derivative
"""

from pathlib import Path

import numpy as np
from scipy.io import loadmat

from ert2d import ert2d, param_pack_generator


DATA_DIR = Path(__file__).resolve().parent.parent


def main():
    domain_dim_x, domain_dim_y = 10.0, 5.0
    domain_grid_size = (28, 28)
    sigma_bg = 1.0

    P = param_pack_generator(domain_grid_size, sigma_bg, domain_dim_x, domain_dim_y,
                              data_dir=DATA_DIR)

    print(f"m,n = {P.m},{P.n}   m0,n0 = {P.m0},{P.n0}")
    print(f"nsens = {P.nsens}   nsrc = {P.nsrc}")
    print(f"G1x shape: {P.G1x.shape}  G2x shape: {P.G2x.shape}")
    print(f"G1y shape: {P.G1y.shape}  G2y shape: {P.G2y.shape}")
    print(f"Q shape: {P.Q.shape}   f shape: {P.f.shape}")
    print(f"Ix size: {P.Ix.size}   Iy size: {P.Iy.size}  (both should be {P.m0*P.n0})")

    # ---- Symmetry of div = -grad^T --------------------------------------- #
    diff_x = (P.G2x + P.G1x.T).toarray()
    diff_y = (P.G2y + P.G1y.T).toarray()
    print(f"max |G2x + G1x.T|  = {np.abs(diff_x).max():.3e}  (should be 0)")
    print(f"max |G2y + G1y.T|  = {np.abs(diff_y).max():.3e}  (should be 0)")

    # ---- Sensor recovery --------------------------------------------------- #
    nodes = loadmat(DATA_DIR / "nodes.mat")["nodes"]
    physical = np.column_stack([
        domain_dim_x * nodes[:, 0],
        -domain_dim_y * nodes[:, 1],
    ])
    # Reverse: linear index → (row, col) in (m, n) column-major.
    rows = P.sensInd % P.m
    cols = P.sensInd // P.m
    dx = domain_dim_x / (P.n0 + 1)
    dy = domain_dim_y / (P.m0 + 1)
    nodes_x0 = -domain_dim_x / 2 - dx / 2
    nodes_y0 = -dy / 2
    recovered_x = nodes_x0 + (cols - 0.5) * dx
    recovered_y = nodes_y0 + (rows - 0.5) * dy
    # Cell-center: index i corresponds to cell center at node start + (i + 0.5) * dx
    # but MATLAB uses 1 + floor((sens-node[0]) / dx) → fairly chunky placement;
    # let's just print the discrepancy.
    err_x = physical[:, 0] - (nodes_x0 + (cols + 0.5) * dx)
    err_y = physical[:, 1] - (nodes_y0 + (rows + 0.5) * dy)
    print(f"max sensor x snap error: {np.abs(err_x).max():.3e} (≤ dx/2 = {dx/2:.3e})")
    print(f"max sensor y snap error: {np.abs(err_y).max():.3e} (≤ dy/2 = {dy/2:.3e})")

    # ---- Q row pattern ----------------------------------------------------- #
    Q = P.Q.tocsr()
    nnz_per_row = np.diff(Q.indptr)
    print(f"Q nnz per row: min={nnz_per_row.min()}, max={nnz_per_row.max()} (expect 2)")
    row_sums = Q.sum(axis=1).A.ravel()
    print(f"Q row sums: min={row_sums.min()}, max={row_sums.max()} (expect 0)")

    # ---- Forward solve with uniform cond and the GT cond ------------------- #
    cond_uniform = sigma_bg * np.ones((P.m0, P.n0))
    y_uniform, _ = ert2d(cond_uniform, 1, P)
    print(f"y_uniform: shape={y_uniform.shape}, range=[{y_uniform.min():.4f}, "
          f"{y_uniform.max():.4f}], ||y||={np.linalg.norm(y_uniform):.4f}")

    cond_gt = 1.0 + loadmat(DATA_DIR / "GroundTruthConductivity.mat")["cond"]
    y_truth, _ = ert2d(cond_gt, 1, P)
    print(f"y_truth:   shape={y_truth.shape}, range=[{y_truth.min():.4f}, "
          f"{y_truth.max():.4f}], ||y||={np.linalg.norm(y_truth):.4f}")
    print(f"||y_truth - y_uniform|| = {np.linalg.norm(y_truth - y_uniform):.4f}")

    # ---- Jacobian vs finite differences ------------------------------------ #
    cond0 = cond_gt.copy()
    y0, J = ert2d(cond0, 2, P)
    print(f"Jacobian shape: {J.shape}  (expect (1900, 784))")

    # FD check at a handful of pixels in the centre of the MNIST image
    rng = np.random.default_rng(0)
    test_pixels = rng.choice(P.m0 * P.n0, size=8, replace=False)
    eps = 1e-5
    fd_errs = []
    for pix in test_pixels:
        i, j = np.unravel_index(pix, (P.m0, P.n0), order='F')
        cp = cond0.copy(); cp[i, j] += eps
        y_p, _ = ert2d(cp, 1, P)
        fd = (y_p - y0) / eps
        # Column of J corresponds to pix (column-major flattening).
        j_col = J[:, pix]
        rel = np.linalg.norm(fd - j_col) / max(np.linalg.norm(fd), 1e-12)
        fd_errs.append(rel)
    print(f"Jacobian-vs-FD relative error: max={max(fd_errs):.3e}, "
          f"mean={np.mean(fd_errs):.3e}  (expect < 1e-4)")


if __name__ == "__main__":
    main()
