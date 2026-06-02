"""Python port of ERT2D.m and paramPackGenerator.m.

The numerical layout mirrors the MATLAB code exactly:
- 2D images are stored as (m, n) arrays and flattened with order='F' (column-major)
  so the linear indices match MATLAB's `A(:)`.
- Sensor / source / boundary indices are kept 0-indexed in Python, with the
  +1/-1 conversions applied at the load and use sites.

References (per the MATLAB source):
- Aghasi & Miller (2012), IEEE GRSL 9(2), 237-241.
- Polydorides, Aghasi & Miller (2012), SIAM J. Imaging Sci. 5(3), 912-943.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.sparse import csc_matrix, csr_matrix, hstack, spdiags, vstack
from scipy.sparse.linalg import splu


# --------------------------------------------------------------------------- #
# Finite-difference operators (translated from grad_x / grad_y in MATLAB).
# --------------------------------------------------------------------------- #

def _grad_x(m: int, n: int, Del_hx: np.ndarray):
    """First- and second-order x-derivative operators with Neumann BCs.

    Del_hx has shape (m, n+1). Mirrors `grad_x` in paramPackGenerator.m.
    Gx_1 maps an (m, n) image (column-major flattened) to an (m, n+1) face
    array (column-major flattened); Gx_2 then folds it back to (m, n).
    """
    hx = Del_hx.flatten(order='F')

    # Gx_1: shape (m*(n+1), m*n)
    b1 = 1.0 / hx[: n * m]
    b1[:m] = 0.0
    b2 = -1.0 / hx[m:]
    b2[-m:] = 0.0
    data = np.vstack([b1, b2])
    Gx_1 = spdiags(data, [0, -m], m * (n + 1), m * n).tocsc()

    # Gx_2: shape (m*n, m*(n+1))
    b1 = 1.0 / hx[: n * m]
    b2 = -1.0 / hx[: n * m]
    data = np.vstack([b1, b2])
    Gx_2 = spdiags(data, [m, 0], m * n, m * (n + 1)).tocsc()

    return Gx_1, Gx_2


def _grad_y(m: int, n: int, Del_hy: np.ndarray):
    """First- and second-order y-derivative operators with Neumann BCs.

    Del_hy has shape (m+1, n). Mirrors `grad_y` in paramPackGenerator.m.
    """
    hy = Del_hy.flatten(order='F')
    M = (m + 1) * n

    # ---- Gy_1: build (M x M), then delete every (m+1)-th column ----------- #
    b1 = 1.0 / hy[:M].copy()
    b2_top = -1.0 / hy[1:M]                     # length M - 1
    b2 = np.concatenate([b2_top, [0.0]])        # length M
    # MATLAB: b1(1:m+1:end) = 0  →  zero out every (m+1)-th element
    b1[::(m + 1)] = 0.0
    # MATLAB: b2(m:m+1:end) = 0  →  in 1-indexed, that's indices m, 2m+1, ...
    # which is 0-indexed m-1, 2m, 3m+1, ...  i.e. start=m-1, step=m+1
    b2[m - 1::(m + 1)] = 0.0

    data = np.vstack([b1, b2])
    Gy_1_full = spdiags(data, [0, -1], M, M).tocsc()
    # MATLAB: Gy_1(:, (m+1):(m+1):end) = []  →  drop those columns
    keep_cols = np.setdiff1d(np.arange(M), np.arange(m, M, m + 1))
    Gy_1 = Gy_1_full[:, keep_cols].tocsc()

    # ---- Gy_2: build (M x M), then delete every (m+1)-th row -------------- #
    b1 = -1.0 / hy[:M]
    b2 = np.concatenate([[0.0], 1.0 / hy[: M - 1]])
    data = np.vstack([b1, b2])
    Gy_2_full = spdiags(data, [0, 1], M, M).tocsc()
    keep_rows = np.setdiff1d(np.arange(M), np.arange(m, M, m + 1))
    Gy_2 = Gy_2_full[keep_rows, :].tocsc()

    return Gy_1, Gy_2


# --------------------------------------------------------------------------- #
# ERTParams (the precomputed pack)
# --------------------------------------------------------------------------- #

@dataclass
class ERTParams:
    disbe: np.ndarray            # (m, n)  extended background conductivity
    G1x: csc_matrix              # (m*(n+1), m*n)
    G2x: csc_matrix              # (m*n,     m*(n+1))
    G1y: csc_matrix              # ((m+1)*n, m*n)
    G2y: csc_matrix              # (m*n,     (m+1)*n)
    boundary_conductivity: np.ndarray
    ind_b_nodes: np.ndarray      # 0-indexed
    sensInd: np.ndarray          # 0-indexed linear indices into (m, n)
    sources_index: np.ndarray    # 0-indexed sensor indices that act as sources
    f: csc_matrix                # (m*n, nsens) delta-function RHSs
    Q: csc_matrix                # ((nsens-2)*ne, nsrc*nsens) measurement combiner
    Ix: np.ndarray               # 0-indexed indices into (m, n+1) flat space
    Iy: np.ndarray               # 0-indexed indices into (m+1, n) flat space
    m: int
    n: int
    m0: int
    n0: int
    nsrc: int
    nsens: int


# --------------------------------------------------------------------------- #
# paramPackGenerator
# --------------------------------------------------------------------------- #

def param_pack_generator(
    domain_grid_size,
    sigma_background: float,
    domain_dim_x: float,
    domain_dim_y: float,
    data_dir: str | Path = ".",
) -> ERTParams:
    """Build the ERTParams pack — Python port of paramPackGenerator.m."""

    data_dir = Path(data_dir)
    nodes = loadmat(data_dir / "nodes.mat")["nodes"]                  # (nsens, 2)
    dipole_configuration = loadmat(
        data_dir / "dipole_configuration.mat"
    )["dipole_configuration"].astype(np.int64)                         # (ne, 2)
    dipole_voltages = loadmat(
        data_dir / "dipole_voltages.mat"
    )["dipole_voltages"].astype(np.float64)                            # (ne, 2)

    m0, n0 = int(domain_grid_size[0]), int(domain_grid_size[1])

    dx = domain_dim_x / (n0 + 1)
    dy = domain_dim_y / (m0 + 1)

    # Coordinates of grid points (1D vectors)
    hx0 = np.linspace(-domain_dim_x / 2 - dx / 2,
                       domain_dim_x / 2 + dx / 2, n0 + 3)
    hy0 = np.linspace(-dy / 2, domain_dim_y + dy / 2, m0 + 3)
    nodes_x = hx0
    nodes_y = hy0

    hx = dx * np.ones_like(nodes_x)              # length n+1 = n0+3-1+1 ... check
    hy = dy * np.ones_like(nodes_y)              # MATLAB: hx, hy length = n0+3, m0+3

    # Extended-domain sizes
    n = n0 + 2
    m = m0 + 2

    disbe = sigma_background * np.ones((m, n))

    # Del_hx: (m, n+1) — MATLAB: repmat(hx', m, 1)  where hx is column → hx' row
    Del_hx = np.tile(hx[np.newaxis, :], (m, 1))    # (m, n+1) since hx has n+1 elements... wait
    # In MATLAB hx is length(nodes_x) = n+1 (since nodes_x has n0+3 = n+1 elements? Let's
    # recompute: nodes_x = hx0 has n0+3 entries; with n = n0+2, that's n+1 entries. ✓)
    # So hx length = n+1, repmat(hx', m, 1) → (m, n+1). ✓
    Del_hy = np.tile(hy[:, np.newaxis], (1, n))    # (m+1, n) since hy length = m0+3 = m+1.

    G1x, G2x = _grad_x(m, n, Del_hx)
    G1y, G2y = _grad_y(m, n, Del_hy)

    # Boundary nodes — replicate the MATLAB sweep around the perimeter.
    I = np.concatenate([
        np.arange(1, m),                         # 1 .. m-1 (1-indexed: left column rows)
        m * np.ones(n, dtype=int),
        np.arange(m - 1, 0, -1),
        np.ones(n - 2, dtype=int),
    ])
    J = np.concatenate([
        np.ones(m, dtype=int),
        np.arange(2, n + 1),
        n * np.ones(m - 1, dtype=int),
        np.arange(n - 1, 1, -1),
    ])
    # MATLAB sub2ind([m n], I, J) → column-major linear index, 1-indexed.
    # 0-indexed: idx = (J-1)*m + (I-1)
    ind_b_nodes = (J - 1) * m + (I - 1)

    # Sensor positions in physical units
    sens_nodes = np.column_stack([
        abs(domain_dim_x) * nodes[:, 0],
        -abs(domain_dim_y) * nodes[:, 1],
    ])
    nsens = sens_nodes.shape[0]

    boundary_scale_factor = np.ones(len(ind_b_nodes))
    boundary_conductivity = sigma_background / boundary_scale_factor

    # Sensor grid indices in the extended domain
    sensor_index_x = 1 + np.floor((sens_nodes[:, 0] - nodes_x[0]) / dx).astype(int)
    sensor_index_y = 1 + np.floor((sens_nodes[:, 1] - nodes_y[0]) / dy).astype(int)
    # MATLAB sub2ind([m n], y, x) → linear index (1-indexed), so 0-indexed:
    sensInd = (sensor_index_x - 1) * m + (sensor_index_y - 1)

    ne = dipole_configuration.shape[0]

    # Sources that participate in any experiment (1-indexed in the file → 0-indexed here)
    sources_index = np.sort(np.unique(np.concatenate([
        dipole_configuration[:, 0], dipole_configuration[:, 1],
    ]))) - 1
    nsrc = sources_index.size

    # f: sparse (m*n, nsens), one delta per sensor
    rows = sensInd
    cols = np.arange(nsens)
    f = csc_matrix((np.ones(nsens), (rows, cols)), shape=(m * n, nsens))

    # Q: (nsens-2)*ne by nsrc*nsens
    q_rows, q_cols, q_vals = [], [], []
    k = 0
    # MATLAB: dipole_configuration values are 1-indexed sensor IDs.
    src_lookup = {int(s): i for i, s in enumerate(sources_index + 1)}  # 1-indexed key
    for i in range(ne):
        dip0 = int(dipole_configuration[i, 0])   # 1-indexed sensor id
        dip1 = int(dipole_configuration[i, 1])
        ind1 = src_lookup[dip0]                  # 0-indexed in sources_index
        ind2 = src_lookup[dip1]
        for j_1based in range(1, nsens + 1):
            if j_1based == dip0 or j_1based == dip1:
                continue
            # MATLAB: Q(k, (ind1-1)*nsens + j) = dipole_voltages(i,1)
            # 0-indexed columns: ind1 * nsens + (j_1based - 1)
            q_rows.append(k); q_cols.append(ind1 * nsens + (j_1based - 1))
            q_vals.append(dipole_voltages[i, 0])
            q_rows.append(k); q_cols.append(ind2 * nsens + (j_1based - 1))
            q_vals.append(dipole_voltages[i, 1])
            k += 1
    Q = csc_matrix(
        (np.asarray(q_vals), (np.asarray(q_rows), np.asarray(q_cols))),
        shape=((nsens - 2) * ne, nsrc * nsens),
    )

    # Ix, Iy — interior-pixel indices in the (m, n+1) and (m+1, n) flat spaces.
    Ix_full = np.arange(m * (n + 1)).reshape((m, n + 1), order='F')
    Iy_full = np.arange((m + 1) * n).reshape((m + 1, n), order='F')
    Ix = Ix_full[1:m0 + 1, 1:n0 + 1].flatten(order='F')
    Iy = Iy_full[1:m0 + 1, 1:n0 + 1].flatten(order='F')

    return ERTParams(
        disbe=disbe,
        G1x=G1x, G2x=G2x, G1y=G1y, G2y=G2y,
        boundary_conductivity=boundary_conductivity,
        ind_b_nodes=ind_b_nodes,
        sensInd=sensInd,
        sources_index=sources_index,
        f=f,
        Q=Q,
        Ix=Ix, Iy=Iy,
        m=m, n=n, m0=m0, n0=n0,
        nsrc=nsrc, nsens=nsens,
    )


# --------------------------------------------------------------------------- #
# Augmented-Lagrangian solve of the Neumann Poisson problem.
# --------------------------------------------------------------------------- #

def _solve_poisson(K: csc_matrix, F: np.ndarray) -> np.ndarray:
    """Solve K v = F (sum(v)=0) for every column of F.

    MATLAB stacks [K; ones]\\[F; 0] and lets backslash do the least-squares
    solve. We use the equivalent saddle-point system

        [ K   1 ] [v]   [F]
        [ 1ᵀ  0 ] [α] = [0]

    which is square, sparse, and admits a single LU factorisation reused for
    every right-hand side. K is symmetric with nullspace = constants, so the
    Lagrange multiplier α absorbs the constant offset.
    """
    n = K.shape[0]
    ones_col = csc_matrix(np.ones((n, 1)))
    ones_row = csc_matrix(np.ones((1, n)))
    zero_corner = csc_matrix((1, 1))
    A = vstack([
        hstack([K, ones_col]),
        hstack([ones_row, zero_corner]),
    ]).tocsc()

    nrhs = F.shape[1]
    rhs = np.vstack([F, np.zeros((1, nrhs))])
    lu = splu(A)
    sol = lu.solve(rhs)
    return sol[:n, :]


# --------------------------------------------------------------------------- #
# ERT2D forward solver
# --------------------------------------------------------------------------- #

def ert2d(cond_disb: np.ndarray, evaluation: int, p: ERTParams):
    """Run the ERT forward simulation. Mirrors ERT2D.m.

    Parameters
    ----------
    cond_disb : (m0, n0) array of conductivities.
    evaluation : 1 → return only sens_data; 2 → also return Jacobian.

    Returns
    -------
    sens_data : 1D array of length (nsens-2)*ne, the simulated measurements.
    jacobian  : 2D array of shape ((nsens-2)*ne, m0*n0) when evaluation==2,
                else None.
    """
    if cond_disb.shape != (p.m0, p.n0):
        raise ValueError(
            f"cond_disb shape {cond_disb.shape} != expected ({p.m0}, {p.n0})"
        )
    if evaluation not in (1, 2):
        raise ValueError("evaluation must be 1 or 2")

    # Place user conductivity inside the extended-domain background.
    disbe = p.disbe.copy()
    disbe[1:p.m0 + 1, 1:p.n0 + 1] = cond_disb

    disbee = disbe.copy()
    # MATLAB indexes disbee with a linear (column-major) index list:
    disbee_flat = disbee.flatten(order='F')
    disbee_flat[p.ind_b_nodes] = p.boundary_conductivity
    disbee = disbee_flat.reshape((p.m, p.n), order='F')

    # Stagger conductivity onto x- and y-faces (replicate the last col / row).
    disbfx = np.concatenate([disbee, disbee[:, -1:]], axis=1)    # (m, n+1)
    disbfy = np.concatenate([disbee, disbee[-1:, :]], axis=0)    # (m+1, n)

    dfx = disbfx.flatten(order='F')                              # m*(n+1)
    dfy = disbfy.flatten(order='F')                              # (m+1)*n

    # Build K = G2x · diag(σx) · G1x  +  G2y · diag(σy) · G1y.
    Dx = spdiags(dfx, 0, dfx.size, dfx.size).tocsc()
    Dy = spdiags(dfy, 0, dfy.size, dfy.size).tocsc()
    K = (p.G2x @ (Dx @ p.G1x) + p.G2y @ (Dy @ p.G1y)).tocsc()

    F_dense = p.f.toarray()                                      # (m*n, nsens)
    V = _solve_poisson(K, F_dense)                               # (m*n, nsens)

    if evaluation == 1:
        # data[:, i] = V[sensInd, i] for i in 0 .. nsrc-1.
        # In the MATLAB code this implicitly assumes f's columns are aligned
        # with sources_index — which they are here (sources_index = 0..nsens-1).
        data = V[np.ix_(p.sensInd, np.arange(p.nsrc))]           # (nsens, nsrc)
        sens_data = p.Q @ data.flatten(order='F')
        return sens_data, None

    # evaluation == 2 ---------------------------------------------------------
    data = V[np.ix_(p.sensInd, p.sources_index)]                 # (nsens, nsrc)

    # Voltage gradients across the full extended domain.
    sens_x = p.G1x @ V                                           # (m*(n+1), nsens)
    sens_y = p.G1y @ V                                           # ((m+1)*n, nsens)

    sens_x_int = sens_x[p.Ix, :]                                 # (m0*n0, nsens)
    sens_y_int = sens_y[p.Iy, :]                                 # (m0*n0, nsens)

    npix = p.m0 * p.n0
    sens_flat = np.empty((p.nsens * p.nsrc, npix))
    for i, src_col in enumerate(p.sources_index):
        # Element-wise: sens_x_int[:, src] * sens_x_int + sens_y_int[:, src] * sens_y_int
        sens_block = (
            sens_x_int * sens_x_int[:, src_col:src_col + 1]
            + sens_y_int * sens_y_int[:, src_col:src_col + 1]
        )                                                        # (m0*n0, nsens)
        # MATLAB stores sensitivity(:,:,i) = (...)' → (nsens, m0*n0),
        # then sens_flat((i-1)*nsens+1:i*nsens, :) = sensitivity(:,:,i).
        sens_flat[i * p.nsens:(i + 1) * p.nsens, :] = sens_block.T

    sens_data = p.Q @ data.flatten(order='F')
    jacobian = p.Q @ sens_flat
    return sens_data, jacobian
