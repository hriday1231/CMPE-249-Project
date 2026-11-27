"""Draws one validation frame as a horizontal slice: what the cameras see, and where each model hits or misses."""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from occvis import data  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10})
# Indexes 0 to 2 are the region codes, 3 is a ground-truth occupied voxel, 4 to 6 are a model's outcomes.
COLORS = ["#ffffff", "#d9d8d4", "#a3a29d", "#52514e", "#2a78d6", "#eb6834", "#1baf7a"]
LABELS = ["Seen free space", "Occluded space", "Outside all cameras", "Occupied", "Hit", "Missed", "False alarm"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--frame", required=True, help="scene:index, for example scene_Town05:40")
    ap.add_argument("--pred", nargs="*", default=[], help="name=prediction_folder pairs")
    ap.add_argument("--z", type=int, default=3, help="height layer, 3 is about 1.0 to 1.4 m above the road")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = data.split_root(args.root, "val")
    scene, idx = args.frame.split(":")
    idx = int(idx)
    gt = data.load_labels(root, scene, idx)["label"][:, :, args.z]
    region = np.load(os.path.join(args.root, "regions", data.SPLITS["val"], scene, f"{idx}.npz"))["region"][:, :, args.z]
    occupied = gt != data.FREE
    _, _, paths = data.load_cameras(root, scene, idx)

    panels = [("Ground truth", np.where(occupied, 3, region))]
    for item in args.pred:
        name, folder = item.split("=", 1)
        pred = np.load(os.path.join(folder, scene, f"{idx}.npz"))["pred"][:, :, args.z] != data.FREE
        panels.append((name, np.where(occupied & pred, 4, np.where(occupied, 5, np.where(pred, 6, region)))))

    fig, axes = plt.subplots(1, len(panels) + 1, figsize=(3.2 * (len(panels) + 1), 3.7))
    axes[0].imshow(Image.open(paths[0]).convert("RGB"))
    axes[0].set_title("Front camera")
    for ax, (title, grid) in zip(axes[1:], panels):
        # Grid rows run forward along x and columns run left along y, so both flips put forward at the
        # top and the vehicle's left on the left of the picture.
        ax.imshow(grid[::-1, ::-1], cmap=ListedColormap(COLORS), vmin=0, vmax=len(COLORS) - 1, interpolation="nearest")
        ax.plot(99.5, 99.5, marker="^", color="#0b0b0b", ms=6)
        ax.set_title(title)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    used = sorted(set(np.unique(np.stack([g for _, g in panels])).tolist()))
    fig.legend(handles=[Patch(facecolor=COLORS[i], edgecolor="#a3a29d", label=LABELS[i]) for i in used],
               loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(args.out, dpi=200)


if __name__ == "__main__":
    main()
