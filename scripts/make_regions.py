"""Labels every voxel of a split as visible, occluded or unobserved, caches the labels and writes region statistics."""
import argparse
import json
import os
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from occvis import data, metrics  # noqa: E402
from occvis import visibility as vis  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="data root that holds the Carla-2Hz folders")
    ap.add_argument("--split", default="val")
    ap.add_argument("--stats", default=None, help="where to write the region statistics json")
    ap.add_argument("--stride", type=int, default=1, help="pixel stride of the camera rays")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = data.split_root(args.root, args.split)
    out_dir = os.path.join(args.root, "regions", data.SPLITS[args.split])
    dist = np.digitize(data.horizontal_distance(), metrics.DIST_EDGES[1:-1])
    nr, nd, nc = 3, len(metrics.DIST_NAMES), data.NUM_CLASSES
    by_class = np.zeros((nr, nd, nc), np.int64)
    depth_counts = np.zeros((len(metrics.DEPTH_NAMES), nc), np.int64)
    agree = np.zeros(4, np.int64)
    frames = data.list_frames(root)
    for scene, idx in tqdm(frames):
        path = os.path.join(out_dir, scene, f"{idx}.npz")
        lab = data.load_labels(root, scene, idx)
        if os.path.exists(path):
            cached = np.load(path)
            region, behind = cached["region"], cached["behind"]
        else:
            Ks, poses, _ = data.load_cameras(root, scene, idx)
            region, behind = vis.regions(lab["label"], Ks, poses, device=device, stride=args.stride)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.savez_compressed(path, region=region, behind=behind)
        label = lab["label"].astype(np.int64)
        by_class += np.bincount(((region.astype(np.int64) * nd + dist) * nc + label).ravel(),
                                minlength=by_class.size).reshape(by_class.shape)
        occ = region == vis.OCCLUDED
        dbin = np.digitize(behind[occ].astype(np.float32), metrics.DEPTH_EDGES[1:-1])
        depth_counts += np.bincount(dbin * nc + label[occ], minlength=depth_counts.size).reshape(depth_counts.shape)
        mine, theirs = region == vis.VISIBLE, lab["mask_camera"]
        agree += [(mine & theirs).sum(), (mine & ~theirs).sum(), (~mine & theirs).sum(), (~mine & ~theirs).sum()]

    if args.stats:
        total = by_class.sum()
        occupied = by_class[..., :data.FREE].sum()
        stats = {"split": data.SPLITS[args.split], "frames": len(frames), "voxels_per_frame": int(np.prod(data.GRID))}
        for r, name in enumerate(vis.REGIONS):
            c = by_class[r].sum(0)
            stats[name] = {
                "share_of_voxels": float(c.sum() / total),
                "share_of_occupied": float(c[:data.FREE].sum() / occupied),
                "occupied_rate": float(c[:data.FREE].sum() / max(c.sum(), 1)),
                "class_mix": {data.CLASSES[k]: float(c[k] / max(c[:data.FREE].sum(), 1))
                              for k in range(data.FREE) if c[k]},
                "share_of_occupied_by_distance": {
                    dn: float(by_class[r, d, :data.FREE].sum() / max(by_class[:, d, :data.FREE].sum(), 1))
                    for d, dn in enumerate(metrics.DIST_NAMES)},
            }
        occ_total = depth_counts[:, :data.FREE].sum()
        stats["occluded_by_depth"] = {
            dn: {"share_of_occluded_occupied": float(depth_counts[i, :data.FREE].sum() / occ_total),
                 "occupied_rate": float(depth_counts[i, :data.FREE].sum() / max(depth_counts[i].sum(), 1))}
            for i, dn in enumerate(metrics.DEPTH_NAMES)}
        stats["class_occupied_voxels"] = {data.CLASSES[k]: int(by_class[..., k].sum())
                                          for k in range(data.FREE)}
        tp, ours, theirs, tn = (int(x) for x in agree)
        stats["uniocc_camera_mask"] = {"agreement": (tp + tn) / int(agree.sum()),
                                       "visible_iou": tp / (tp + ours + theirs),
                                       "only_ours_share": ours / int(agree.sum()),
                                       "only_uniocc_share": theirs / int(agree.sum())}
        os.makedirs(os.path.dirname(os.path.abspath(args.stats)), exist_ok=True)
        with open(args.stats, "w") as f:
            json.dump(stats, f, indent=2)
        print(json.dumps({k: stats[k] for k in ("visible", "occluded", "unobserved")}, indent=1)[:2000])


if __name__ == "__main__":
    main()
