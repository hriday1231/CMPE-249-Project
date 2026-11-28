"""Confusion counts per visibility region and distance band, and the IoU, mIoU and recall built from them."""
import numpy as np

from . import data
from . import visibility as vis

# Horizontal distance from the ego vehicle, and depth behind the first surface for occluded voxels.
DIST_EDGES = [0, 10, 20, 30, 40, np.inf]
DEPTH_EDGES = [0, 1, 3, 10, np.inf]
DIST_NAMES = ["0-10 m", "10-20 m", "20-30 m", "30-40 m", "40+ m"]
DEPTH_NAMES = ["0-1 m", "1-3 m", "3-10 m", "10+ m"]
CELLS = ["visible"] + [f"occluded {d}" for d in DEPTH_NAMES] + ["unobserved"]
MIN_GT = 100  # a class enters a region's mIoU only with at least this many ground-truth voxels there
N = data.NUM_CLASSES
F = data.FREE
GROUND = [data.CLASSES.index("road"), data.CLASSES.index("terrain")]


class Accumulator:
    def __init__(self):
        self.dist = np.digitize(data.horizontal_distance(), DIST_EDGES[1:-1]).astype(np.int64)
        self.counts = np.zeros((len(CELLS), len(DIST_NAMES), N, N), np.int64)

    def add(self, gt, pred, region, behind):
        depth_bin = np.digitize(np.nan_to_num(behind.astype(np.float32)), DEPTH_EDGES[1:-1])
        cell = np.where(region == vis.VISIBLE, 0,
                        np.where(region == vis.UNOBSERVED, len(CELLS) - 1, 1 + depth_bin))
        key = ((cell * len(DIST_NAMES) + self.dist) * N + gt.astype(np.int64)) * N + pred.astype(np.int64)
        self.counts += np.bincount(key.ravel(), minlength=self.counts.size).reshape(self.counts.shape)


def scores(conf):
    """Occupancy IoU, precision and recall (any class against free), plus semantic IoU per class."""
    tp = conf[:F, :F].sum()
    fn = conf[:F, F].sum()
    fp = conf[F, :F].sum()
    inter = np.diag(conf)[:F].astype(np.float64)
    gt = conf.sum(1)[:F]
    union = gt + conf.sum(0)[:F] - inter
    per_class = np.where(gt >= MIN_GT, inter / np.maximum(union, 1), np.nan)
    recall_c = np.where(gt >= MIN_GT, inter / np.maximum(gt, 1), np.nan)
    ratio = lambda a, b: float(a / b) if b else float("nan")  # noqa: E731
    return {
        "voxels": int(conf.sum()), "gt_occupied": int(tp + fn),
        "occupied_share": ratio(tp + fn, conf.sum()),
        "iou": ratio(tp, tp + fp + fn), "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
        "miou": float(np.nanmean(per_class)) if np.isfinite(per_class).any() else float("nan"),
        "class_iou": {data.CLASSES[c]: float(per_class[c]) for c in range(F) if np.isfinite(per_class[c])},
        "class_recall": {data.CLASSES[c]: float(recall_c[c]) for c in range(F) if np.isfinite(recall_c[c])},
    }


def objects_only(conf):
    """The same scores with road and terrain counted as free, so only objects count as occupied."""
    to = np.array([F if c in GROUND else c for c in range(N)])
    merged = np.zeros_like(conf)
    np.add.at(merged, (to[:, None], to[None, :]), conf)
    return scores(merged)


def summary(counts):
    """The numbers the report uses: whole grid, each region, each occlusion depth, and distance bands."""
    occluded = list(range(1, len(CELLS) - 1))
    unobserved = len(CELLS) - 1
    by_region = {"visible": [0], "occluded": occluded, "unobserved": [unobserved]}
    out = {"all": scores(counts.sum((0, 1)))}
    hits = {name: int(counts[cells].sum((0, 1))[:F, :F].sum()) for name, cells in by_region.items()}
    # Where a model's correctly predicted occupied voxels are, which says how much of its score comes
    # from space the cameras see.
    out["hit_share"] = {name: h / max(sum(hits.values()), 1) for name, h in hits.items()}
    for name, cells in by_region.items():
        out[name] = scores(counts[cells].sum((0, 1)))
    for i, name in zip(occluded, DEPTH_NAMES):
        out[f"occluded {name}"] = scores(counts[i].sum(0))
    # Ground goes on behind whatever hides it, so a model can score on hidden road and terrain without
    # inferring anything about hidden objects. These keys separate the two.
    out["hit_share_by_class"] = {}
    for name, cells in {"all": list(range(len(CELLS))), **by_region}.items():
        conf = counts[cells].sum((0, 1))
        out[f"objects {name}"] = objects_only(conf)
        h = conf[:F, :F].sum(1)
        out["hit_share_by_class"][name] = {data.CLASSES[c]: float(h[c] / max(h.sum(), 1)) for c in range(F) if h[c]}
    for i, name in zip(occluded, DEPTH_NAMES):
        out[f"objects occluded {name}"] = objects_only(counts[i].sum(0))
    for d, dname in enumerate(DIST_NAMES):
        out[f"all {dname}"] = scores(counts[:, d].sum(0))
        for name, cells in by_region.items():
            if name != "unobserved":
                out[f"{name} {dname}"] = scores(counts[cells, d].sum(0))
    return out
