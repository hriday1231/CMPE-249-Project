"""Writes predictions for the visible-only reference: ground truth where a camera sees, free everywhere else."""
import argparse
import os
import sys

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from occvis import data  # noqa: E402
from occvis import visibility as vis  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True, help="prediction folder to write")
    ap.add_argument("--split", default="val")
    args = ap.parse_args()
    root = data.split_root(args.root, args.split)
    regions = os.path.join(args.root, "regions", data.SPLITS[args.split])
    for scene, idx in tqdm(data.list_frames(root)):
        gt = data.load_labels(root, scene, idx)["label"]
        region = np.load(os.path.join(regions, scene, f"{idx}.npz"))["region"]
        pred = np.where(region == vis.VISIBLE, gt, data.FREE).astype(np.uint8)
        os.makedirs(os.path.join(args.out, scene), exist_ok=True)
        np.savez_compressed(os.path.join(args.out, scene, f"{idx}.npz"), pred=pred)


if __name__ == "__main__":
    main()
