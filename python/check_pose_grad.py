"""Finite-difference check of the pose-aware DPS gradient bridge.

Validates that injecting G = Jᵀr/‖r‖ on the warped image and back-propagating
through `_pose_warp` yields the correct analytic gradient of the misfit ‖r‖
w.r.t. BOTH (a) the canonical pixels and (b) the pose params (rot, tx, ty).
"""
import numpy as np
import torch

from ert2d import ert2d, param_pack_generator
from dps_inversion import _pose_warp, DATA_DIR
from mnist import draw_sample

torch.manual_seed(0)
P = param_pack_generator((28, 28), 1.0, 10.0, 5.0, data_dir=DATA_DIR)
sigma_bg = 1.0

# target measurement from a posed digit (so the residual is nonzero & realistic)
img_t0, _ = draw_sample(digit=3, rng=0)
canon_np, _ = draw_sample(digit=3, rng=1)              # a *different* draw → residual
y_target, _ = ert2d(sigma_bg + img_t0, 1, P)


def misfit(canon: torch.Tensor, pose: torch.Tensor) -> float:
    img = _pose_warp(canon, pose[:, 0], pose[:, 1], pose[:, 2])
    img_np = img.detach().numpy().reshape(28, 28).astype(np.float64)
    r = ert2d(sigma_bg + img_np, 1, P)[0] - y_target
    return float(np.sqrt(r @ r))


canon = torch.tensor(canon_np[None, None], dtype=torch.float32)
pose0 = np.array([0.10, 0.05, -0.04], dtype=np.float32)   # rot(rad), tx, ty

# ---- analytic grad via the production bridge ----
c = canon.clone().requires_grad_(True)
p = torch.tensor(pose0[None], requires_grad=True)
img = _pose_warp(c, p[:, 0], p[:, 1], p[:, 2])
img_np = img.detach().numpy().reshape(28, 28).astype(np.float64)
y_pred, J = ert2d(sigma_bg + img_np, 2, P)
r = y_pred - y_target
nb = float(np.sqrt(r @ r))
G = ((J.T @ r) / nb).reshape(28, 28, order="F").astype(np.float32)
img.backward(gradient=torch.from_numpy(G).view(1, 1, 28, 28))
ana_pose = p.grad[0].numpy()
ana_pix = c.grad[0, 0].numpy()

# ---- finite differences ----
h = 1e-3
print("POSE gradient (analytic vs finite-diff):")
for k, nm in enumerate(["rot", "tx", "ty"]):
    pp, pm = pose0.copy(), pose0.copy()
    pp[k] += h; pm[k] -= h
    fd = (misfit(canon, torch.tensor(pp[None])) - misfit(canon, torch.tensor(pm[None]))) / (2 * h)
    print(f"  {nm:3s}  analytic={ana_pose[k]: .5e}  fd={fd: .5e}  "
          f"rel.err={abs(ana_pose[k]-fd)/(abs(fd)+1e-12): .2%}")

print("\nPIXEL gradient (analytic vs finite-diff) at 5 inked pixels:")
ys, xs = np.nonzero(canon_np > 0.4)
idx = np.linspace(0, len(xs) - 1, 5).astype(int)
hp = 1e-2
for j in idx:
    yy, xx = ys[j], xs[j]
    cp = canon.clone(); cm = canon.clone()
    cp[0, 0, yy, xx] += hp; cm[0, 0, yy, xx] -= hp
    fd = (misfit(cp, torch.tensor(pose0[None])) - misfit(cm, torch.tensor(pose0[None]))) / (2 * hp)
    print(f"  px({yy:2d},{xx:2d})  analytic={ana_pix[yy,xx]: .5e}  fd={fd: .5e}  "
          f"rel.err={abs(ana_pix[yy,xx]-fd)/(abs(fd)+1e-12): .2%}")
