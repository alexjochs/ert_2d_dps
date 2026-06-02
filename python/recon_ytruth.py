"""Plain DPS reconstruction of the hold-out measurement y_truth_measurement.mat
with the clean prior. No ground truth exists for this measurement — we draw a
batch of posterior samples and keep the most likely one (lowest ERT misfit)."""
import numpy as np
import torch
from scipy.io import loadmat

from ert2d import param_pack_generator
from diffusion import load as load_diffusion
from dps_inversion import dps_inversion, DATA_DIR
from classifier import load_classifier, predict

CKPT = "checkpoints/ddpm_mnist_clean_step0080000.pt"

y = loadmat(DATA_DIR / "y_truth_measurement.mat")["y_truth"].ravel()
P = param_pack_generator((28, 28), 1.0, 10.0, 5.0, data_dir=DATA_DIR)
clf = load_classifier(device=torch.device("cpu"))

model, diff = load_diffusion(CKPT)
recon_img, hist, info = dps_inversion(
    model, diff, P, y, sigma_bg=1.0, n_steps=300, zeta=100.0, eta=1.0,
    n_samples=20, seed=0, verbose=False,
)
pred = int(predict(clf, recon_img.astype(np.float32)[None])[0])
preds = predict(clf, info["all_recons"].astype(np.float32))
order = np.argsort(info["all_misfits"])
print(f"most-likely reconstruction: digit {pred}   misfit={info['misfit']:.3e}")
print("samples by misfit (pred@misfit):",
      [f"{int(preds[i])}@{info['all_misfits'][i]:.2e}" for i in order])

import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(4, 4))
ax.imshow(recon_img, cmap="gray", vmin=0, vmax=1)
ax.set_title(f"DPS most-likely recon: {pred}  (misfit {info['misfit']:.2e})")
ax.axis("off")
fig.tight_layout()
fig.savefig("outputs/dps_ytruth_recon.png", dpi=130, bbox_inches="tight")
np.save("outputs/dps_ytruth_recon.npy", recon_img)
print("saved outputs/dps_ytruth_recon.png  and  .npy")
