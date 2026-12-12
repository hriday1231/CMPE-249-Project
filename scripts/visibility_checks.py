"""Two checks of the visibility labels: occluded road and terrain whose top face is in view (and how much of
each model's occluded score it accounts for), and how far away the voxels are that only our rays reach.
Writes results/regions/visibility_checks.json."""
import argparse
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from occvis import data, visibility as vis  # noqa: E402
from occvis import metrics as M  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="data root that holds the Carla-2Hz folders and regions/")
    ap.add_argument("--pred", nargs=2, required=True, metavar=("LSS_DIR", "PROJ_DIR"))
    ap.add_argument("--out", default="results/regions/visibility_checks.json")
    args = ap.parse_args()
    root = data.split_root(args.root, "val")
    regdir = os.path.join(args.root, "regions", data.SPLITS["val"])
    ground = np.zeros(data.NUM_CLASSES, bool)
    ground[[data.CLASSES.index("road"), data.CLASSES.index("terrain")]] = True
    far = data.horizontal_distance() >= 20.0
    preds = {"lss": args.pred[0], "proj": args.pred[1]}
    t = collections.Counter()
    for scene, idx in data.list_frames(root):
        lab = data.load_labels(root, scene, idx)
        gt = lab["label"]
        reg = np.load(os.path.join(regdir, scene, f"{idx}.npz"))
        region, behind = reg["region"], reg["behind"].astype(np.float32)
        occ = gt != data.FREE
        seen_free = (region == vis.VISIBLE) & ~occ
        # A ground voxel is in view from above when the voxel right over it is free space a ray reached.
        top_seen = np.zeros_like(occ)
        top_seen[:, :, :-1] = seen_free[:, :, 1:]
        hidden = occ & (region == vis.OCCLUDED)
        exposed = hidden & ground[gt] & top_seen
        band = np.digitize(np.nan_to_num(behind), M.DEPTH_EDGES[1:-1])
        t["occupied"] += int(occ.sum())
        t["visible_occupied"] += int((occ & (region == vis.VISIBLE)).sum())
        only_ours = (region == vis.VISIBLE) & ~lab["mask_camera"]
        t["only_ours"] += int(only_ours.sum())
        t["only_ours_far"] += int((only_ours & far).sum())
        t["occluded_occupied"] += int(hidden.sum())
        t["exposed"] += int(exposed.sum())
        t["exposed_far"] += int((exposed & far).sum())
        t["exposed_1_3m"] += int((exposed & (band == 1)).sum())
        t["occluded_ground_1_3m"] += int((hidden & ground[gt] & (band == 1)).sum())
        for m, folder in preds.items():
            p = np.load(os.path.join(folder, scene, f"{idx}.npz"))["pred"] != data.FREE
            hits = hidden & p
            t[f"{m}_hits"] += int(hits.sum())
            t[f"{m}_hits_exposed"] += int((hits & exposed).sum())
            t[f"{m}_hits_1_3m"] += int((hits & (band == 1)).sum())
            t[f"{m}_hits_exposed_1_3m"] += int((hits & exposed & (band == 1)).sum())
            t[f"{m}_rest_hits"] += int((hits & ~exposed).sum())
    out = {
        "frames": len(data.list_frames(root)),
        "uniocc_mask_only_ours_at_20m_or_more": t["only_ours_far"] / t["only_ours"],
        "exposed_ground_voxels": t["exposed"],
        "share_of_occluded_occupied": t["exposed"] / t["occluded_occupied"],
        "share_of_all_occupied": t["exposed"] / t["occupied"],
        "visible_share_of_occupied": t["visible_occupied"] / t["occupied"],
        "visible_share_with_exposed_ground": (t["visible_occupied"] + t["exposed"]) / t["occupied"],
        "share_at_20m_or_more": t["exposed_far"] / t["exposed"],
        "share_in_1_3m_band": t["exposed_1_3m"] / t["exposed"],
        "share_of_occluded_ground_in_1_3m_band": t["exposed_1_3m"] / t["occluded_ground_1_3m"],
    }
    for m in preds:
        rest_gt = t["occluded_occupied"] - t["exposed"]
        out[m] = {
            "share_of_occluded_hits": t[f"{m}_hits_exposed"] / t[f"{m}_hits"],
            "share_of_1_3m_hits": t[f"{m}_hits_exposed_1_3m"] / t[f"{m}_hits_1_3m"],
            "occluded_recall": t[f"{m}_hits"] / t["occluded_occupied"],
            "occluded_recall_without_exposed_ground": t[f"{m}_rest_hits"] / rest_gt,
        }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
