"""Scores saved predictions on the validation split per visibility region, occlusion depth and distance."""
import argparse
import json
import os
import sys

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from occvis import data, metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="data root that holds the Carla-2Hz folders and regions/")
    ap.add_argument("--pred", required=True, help="folder of <scene>/<frame>.npz files with a uint8 'pred' grid")
    ap.add_argument("--out", required=True, help="results folder, for example results/lss")
    ap.add_argument("--split", default="val")
    args = ap.parse_args()
    root = data.split_root(args.root, args.split)
    regions = os.path.join(args.root, "regions", data.SPLITS[args.split])
    acc = metrics.Accumulator()
    frames = data.list_frames(root)
    for scene, idx in tqdm(frames):
        gt = data.load_labels(root, scene, idx)["label"]
        pred = np.load(os.path.join(args.pred, scene, f"{idx}.npz"))["pred"]
        assert pred.shape == data.GRID and pred.dtype == np.uint8, (scene, idx, pred.shape, pred.dtype)
        reg = np.load(os.path.join(regions, scene, f"{idx}.npz"))
        acc.add(gt, pred, reg["region"], reg["behind"])
    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(os.path.join(args.out, "counts.npz"), counts=acc.counts)
    summary = metrics.summary(acc.counts)
    summary["frames"] = len(frames)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    for key in ("all", "visible", "occluded", "unobserved"):
        s = summary[key]
        print(f"{key:>10}: IoU {s['iou']:.3f}  mIoU {s['miou']:.3f}  recall {s['recall']:.3f}  precision {s['precision']:.3f}")


if __name__ == "__main__":
    main()
