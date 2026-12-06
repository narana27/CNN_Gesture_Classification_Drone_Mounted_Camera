"""Measure the gesture sensor model p(z | g, d, L) by degrading the test crops.

For each range d and motion-blur length L, every test crop is shrunk to the number of pixels
the hand would cover at range d, blurred by L sensor pixels, scaled back up to the CNN input
size and classified. The confusion matrix at each (d, L) is the measurement model.

Run from the project root:  python -m cnn.sweep
Writes results/sensor_model.npz and results/fig_pcorrect_vs_range.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import convolve

from cnn.make_crops import CLASSES, CROP_PX, PAD
from cnn.train import EVAL_TF, OUT, Crops, build_model
from drone_sensor import alpha

HAND_SIZE = 0.18                                        # s: hand width [m]
D_GRID = np.array([1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0])   # range [m]
L_GRID = np.array([0, 2, 4, 6, 8])                      # motion-blur length [sensor px]
RESULTS = Path("results")


def pixels_on_hand(d, s=HAND_SIZE):
    """Pinhole model: an object of size s at range d covers n = alpha * s / d pixels."""
    return alpha * s / d


def motion_kernel(length, angle):
    """
    Normalized line kernel: the image smeared uniformly over `length` pixels in direction
    `angle` [rad]. Each sample point along the line is split bilinearly over its 4 neighbouring
    pixels, so blurs shorter than a pixel or at an angle are still represented correctly.
    """
    if length <= 0:
        return np.ones((1, 1))
    r = int(np.ceil(length / 2)) + 1                    # half-size: the line plus a 1 px margin
    k = np.zeros((2 * r + 1, 2 * r + 1))
    for t in np.linspace(-length / 2, length / 2, 20 * int(np.ceil(length)) + 1):
        x, y = r + t * np.cos(angle), r + t * np.sin(angle)
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - x0, y - y0
        k[y0, x0] += (1 - fx) * (1 - fy)
        k[y0, x0 + 1] += fx * (1 - fy)
        k[y0 + 1, x0] += (1 - fx) * fy
        k[y0 + 1, x0 + 1] += fx * fy
    return k / k.sum()


def degrade(img, d, blur_px, angle):
    """
    What the drone's camera would see: the crop shrunk so the hand spans pixels_on_hand(d),
    blurred by blur_px sensor pixels, then resized back to CROP_PX for the CNN.
    """
    m = int(round(min(CROP_PX, pixels_on_hand(d) * (1 + 2 * PAD))))   # crop includes padding
    small = np.asarray(img.resize((m, m), Image.BOX), dtype=float)    # BOX = sensor pixels average light
    k = motion_kernel(blur_px, angle)
    blurred = np.stack([convolve(small[..., ch], k, mode="nearest") for ch in range(3)], axis=-1)
    out = Image.fromarray(np.clip(blurred, 0, 255).astype(np.uint8))
    return out.resize((CROP_PX, CROP_PX), Image.BILINEAR)


@torch.no_grad()
def main():
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(OUT / "gesture_resnet18.pt", map_location="cpu"))
    model.to(dev).eval()

    test = Crops("test", tf=None)
    imgs = [Image.open(p).convert("RGB") for p in test.paths]
    labels = np.array(test.labels)
    angles = np.random.default_rng(0).uniform(0, np.pi, len(imgs))  # blur direction, fixed per image

    conf = np.zeros((len(D_GRID), len(L_GRID), len(CLASSES), len(CLASSES)), dtype=int)
    for i, d in enumerate(D_GRID):
        for j, L in enumerate(L_GRID):
            x = torch.stack([EVAL_TF(degrade(im, d, L, a)) for im, a in zip(imgs, angles)])
            pred = torch.cat([model(b.to(dev)).argmax(1).cpu() for b in x.split(256)]).numpy()
            np.add.at(conf[i, j], (labels, pred), 1)
            acc = np.trace(conf[i, j]) / conf[i, j].sum()
            print(f"d = {d:4.1f} m ({pixels_on_hand(d):4.1f} px)  blur {L} px  P(correct) = {acc:.3f}",
                  flush=True)

    RESULTS.mkdir(exist_ok=True)
    np.savez(RESULTS / "sensor_model.npz", d_grid=D_GRID, blur_grid=L_GRID, conf=conf,
             classes=np.array(CLASSES))

    p_correct = np.trace(conf, axis1=2, axis2=3) / conf.sum(axis=(2, 3))
    fig, ax = plt.subplots(figsize=(6, 4))
    for j, L in enumerate(L_GRID):
        ax.plot(D_GRID, p_correct[:, j], "o-", label=f"blur {L} px")
    ax.axhline(1 / len(CLASSES), color="gray", ls="--", lw=1, label="chance (1/5)")
    n_of_d = lambda d: pixels_on_hand(np.maximum(d, 1e-6))   # n = alpha s / d is its own inverse
    top = ax.secondary_xaxis("top", functions=(n_of_d, n_of_d))
    top.set_xticks([80, 40, 20, 10])
    top.set_xlabel("pixels on hand  n = α s / d")
    ax.set_xlabel("range d [m]"); ax.set_ylabel("P(correct)"); ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_pcorrect_vs_range.png", dpi=200)


if __name__ == "__main__":
    main()