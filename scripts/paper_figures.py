"""Draws the report's five figures as vector PDFs from results/ and one validation frame."""
import argparse
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from occvis import data  # noqa: E402

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
    "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "pdf.fonttype": 42, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "hatch.linewidth": 0.5,
})
COL, FULL = 3.5, 7.16
INK, MUTED, LINE = "#17152E", "#56546F", "#C9C8D6"
SEEN, SEEN_TINT = "#00919E", "#A8E0E5"
HIDDEN_RAMP = ["#938ADD", "#7469CC", "#5449B0", "#3A308C"]
OUT_FILL, OUT_HATCH = "#ECEBF1", "#9C9BB0"
MISSED, FALSE_ALARM = "#C2334D", "#D9A11C"
LSS_C, PROJ_C = "#2A78D6", "#EB6834"
BANDS = ["0 to 1 m", "1 to 3 m", "3 to 10 m", "over 10 m"]


def save(fig, out, name):
    fig.savefig(os.path.join(out, name), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def load(results, name):
    with open(os.path.join(results, name, "metrics.json")) as f:
        return json.load(f)


# Figure 1: the three regions, drawn on a small 2D grid with one camera.
def fig_regions(out):
    w, h, cell = 56, 30, 0.4
    occ = np.zeros((h, w), bool)
    occ[11, 22:31] = occ[17, 22:31] = True
    occ[11:18, 22] = occ[11:18, 30] = True
    occ[22:24, 13:15] = True
    occ[3:9, 41] = True
    cam = np.array([0.5, 15.0])
    half = math.radians(55)
    seen = np.zeros((h, w), bool)
    rays = []
    for a in np.linspace(-half, half, 6001):
        d = np.array([math.cos(a), math.sin(a)])
        for t in np.arange(0.05, 80, 0.05):
            x, y = cam + t * d
            i, j = int(y), int(x)
            if not (0 <= i < h and 0 <= j < w):
                rays.append((t, a))
                break
            seen[i, j] = True
            if occ[i, j]:
                rays.append((t, a))
                break
    behind = np.full((h, w), np.nan)
    inview = np.zeros((h, w), bool)
    for i in range(h):
        for j in range(w):
            v = np.array([j + 0.5, i + 0.5]) - cam
            ang = math.atan2(v[1], v[0])
            if abs(ang) > half:
                continue
            inview[i, j] = True
            dist = np.linalg.norm(v)
            d = v / dist
            for t in np.arange(0.05, dist, 0.05):
                x, y = cam + t * d
                if occ[int(y), int(x)]:
                    behind[i, j] = (dist - t) * cell
                    break
    fig, ax = plt.subplots(figsize=(COL, 2.05))
    groups = {}
    for i in range(h):
        for j in range(w):
            if occ[i, j]:
                key = "occ"
            elif not inview[i, j]:
                key = "out"
            elif seen[i, j] or np.isnan(behind[i, j]):
                key = "seen"
            else:
                b = behind[i, j]
                key = "h0" if b < 1 else "h1" if b < 3 else "h2" if b < 10 else "h3"
            groups.setdefault(key, []).append((j, i))
    style = {"seen": dict(fc=SEEN_TINT), "h0": dict(fc=HIDDEN_RAMP[0]), "h1": dict(fc=HIDDEN_RAMP[1]),
             "h2": dict(fc=HIDDEN_RAMP[2]), "h3": dict(fc=HIDDEN_RAMP[3]),
             "out": dict(fc=OUT_FILL, hatch="////", ec=OUT_HATCH), "occ": dict(fc=INK)}
    for key, cells in groups.items():
        for j, i in cells:
            kw = dict(style[key])
            ec = kw.pop("ec", "white")
            ax.add_patch(Rectangle((j, i), 1, 1, lw=0.25 if key != "out" else 0, ec=ec, **kw))
    for t, a in rays[::400]:
        ax.plot([cam[0], cam[0] + t * math.cos(a)], [cam[1], cam[1] + t * math.sin(a)], color=INK, lw=0.35, alpha=0.55)
    ax.add_patch(Rectangle((cam[0] - 0.9, cam[1] - 0.8), 1.4, 1.6, fc=INK, ec="none", zorder=5))
    ax.text(cam[0] - 0.4, cam[1] + 3.6, "camera", fontsize=7, color=INK, zorder=6,
            bbox=dict(fc="white", ec="none", pad=0.6))
    ax.text(26, 14.2, "car", fontsize=7, ha="center", va="center", color=INK)
    ax.set_xlim(-1.5, w)
    ax.set_ylim(h, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    handles = [Patch(fc=SEEN_TINT, ec="none", label="Visible"),
               *[Patch(fc=c, ec="none", label=f"Occluded, {b} behind") for c, b in zip(HIDDEN_RAMP, BANDS)],
               Patch(fc=OUT_FILL, ec=OUT_HATCH, hatch="////", label="Unobserved"),
               Patch(fc=INK, ec="none", label="Occupied")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=6.5, handlelength=1.2,
               columnspacing=1.0, bbox_to_anchor=(0.5, -0.12))
    save(fig, out, "regions.pdf")


# Figure 2: the shared network, and what each lifter puts along one line of sight.
def fig_network(out):
    fig = plt.figure(figsize=(FULL, 1.75))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 25)
    ax.axis("off")
    boxes = [("4 camera images", "512 by 512 each"), ("ResNet-50 encoder", "32 by 32 by 128\nper image"),
             ("Lifter", "LSS or projection"), ("BEV network", "200 by 200 by 128"),
             ("Height head", "16 heights by\n11 classes per cell"), ("Voxel grid", "200 by 200 by 16")]
    x0, bw, gap, y, bh = 1.0, 14.2, 2.4, 14.0, 9.5
    for k, (title, sub) in enumerate(boxes):
        x = x0 + k * (bw + gap)
        key = k == 2
        ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0.0,rounding_size=1.2",
                                    fc="#DDF2F4" if key else "#F1F0F7", ec=SEEN if key else LINE, lw=1.2 if key else 0.6))
        ax.text(x + bw / 2, y + bh - 2.6, title, ha="center", va="center", fontsize=8, fontweight="bold", color=INK)
        ax.text(x + bw / 2, y + 3.4, sub, ha="center", va="center", fontsize=7, color=MUTED, linespacing=1.1)
        if k:
            ax.add_patch(FancyArrowPatch((x - gap + 0.3, y + bh / 2), (x - 0.3, y + bh / 2), arrowstyle="-|>",
                                         mutation_scale=7, lw=0.7, color=INK))
    lx = x0 + 2 * (bw + gap)
    ax.text(lx + bw / 2, y - 1.2, "the only part that differs", ha="center", va="top", fontsize=7, color=SEEN)
    lss = [0.05, 0.06, 0.10, 0.22, 0.50, 1.00, 0.42, 0.16, 0.07, 0.05, 0.04, 0.03, 0.03]
    for row, (name, vals, note) in enumerate([
            ("LSS", lss, "places the feature near the predicted depth"),
            ("Projection", [0.7] * len(lss), "puts the same feature at every depth on the ray")]):
        cx = 3 + row * 50
        cy = 3.6
        ax.text(cx, cy + 4.6, name, fontsize=7.5, fontweight="bold", color=INK)
        ax.text(cx + (5.2 if row == 0 else 11.4), cy + 4.6, note, fontsize=7, color=MUTED)
        ax.add_patch(Rectangle((cx, cy - 0.8), 1.8, 1.6, fc=INK, ec="none"))
        ax.plot([cx + 1.8, cx + 40], [cy, cy], color=INK, lw=0.5)
        for k, v in enumerate(vals):
            ax.add_patch(Rectangle((cx + 3.2 + k * 2.75, cy - 1.15), 2.3, 2.3, fc=SEEN, alpha=max(v, 0.04), ec=SEEN, lw=0.4))
        sx = cx + 3.2 + 5 * 2.75 + 1.15
        ax.plot([sx, sx], [cy - 2.0, cy + 2.0], color=MISSED, lw=0.8)
        ax.text(sx, cy - 2.4, "surface", fontsize=6.5, ha="center", va="top", color=MISSED)
    save(fig, out, "network.pdf")


# Figure 3: IoU by region.
def fig_iou(out, m):
    regions = [("visible", "Visible"), ("occluded", "Occluded"), ("all", "Full grid")]
    fig, ax = plt.subplots(figsize=(COL, 1.85))
    x = np.arange(len(regions))
    bw = 0.34
    for k, (name, color, label) in enumerate([("lss", LSS_C, "LSS"), ("proj", PROJ_C, "Projection")]):
        vals = [100 * m[name][r]["iou"] for r, _ in regions]
        bars = ax.bar(x + (k - 0.5) * bw, vals, bw * 0.92, color=color, label=label, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    ref = 100 * m["visible_oracle"]["all"]["iou"]
    ax.plot([2 - 0.42, 2 + 0.42], [ref, ref], color=INK, lw=0.9, ls=(0, (4, 2)), zorder=4)
    ax.text(2, ref + 1.2, f"visible-only reference {ref:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(x, [lbl for _, lbl in regions])
    ax.set_ylabel("Occupancy IoU")
    ax.set_ylim(0, 50)
    ax.yaxis.grid(True, color="#E6E5EE", lw=0.5, zorder=0)
    ax.legend(loc="upper right", frameon=False, ncol=2)
    save(fig, out, "iou_regions.pdf")


# Figure 4: recall behind a surface by depth, and IoU by distance.
def fig_depth_distance(out, m):
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL, 1.7), gridspec_kw={"wspace": 0.30})
    depth = ["occluded 0-1 m", "occluded 1-3 m", "occluded 3-10 m", "occluded 10+ m"]
    x = np.arange(4)
    bw = 0.36
    for k, (name, color, label) in enumerate([("lss", LSS_C, "LSS"), ("proj", PROJ_C, "Projection")]):
        vals = [100 * m[name][d]["recall"] for d in depth]
        a.bar(x + (k - 0.5) * bw, vals, bw * 0.92, color=color, label=label, zorder=3)
    a.set_xticks(x, ["0 to 1", "1 to 3", "3 to 10", "10+"], fontsize=6.5)
    a.set_xlim(-0.45, 3.45)
    a.set_xlabel("Meters behind the surface")
    a.set_ylabel("Occluded recall")
    a.set_ylim(0, 45)
    a.yaxis.grid(True, color="#E6E5EE", lw=0.5, zorder=0)
    a.set_title("(a)", loc="left", fontsize=8)
    dist = ["0-10 m", "10-20 m", "20-30 m", "30-40 m"]
    xd = np.arange(4)
    for name, color, label in [("lss", LSS_C, "LSS"), ("proj", PROJ_C, "Projection")]:
        b.plot(xd, [100 * m[name][f"visible {d}"]["iou"] for d in dist], color=color, lw=1.1, marker="o", ms=3, label=f"{label}, visible")
        b.plot(xd, [100 * m[name][f"occluded {d}"]["iou"] for d in dist], color=color, lw=1.1, ls=(0, (3, 2)), marker="s", ms=2.6,
               label=f"{label}, occluded")
    b.set_xticks(xd, ["0 to 10", "10 to 20", "20 to 30", "30 to 40"], fontsize=6.5)
    b.set_xlabel("Distance from the car (m)")
    b.set_ylabel("Occupancy IoU")
    b.set_ylim(0, 72)
    b.yaxis.grid(True, color="#E6E5EE", lw=0.5, zorder=0)
    b.set_title("(b)", loc="left", fontsize=8)
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = b.get_legend_handles_labels()
    fig.legend(h2, l2, loc="upper center", ncol=2, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.06))
    save(fig, out, "depth_distance.pdf")


def runs(grid, codes):
    # Runs of one color are merged down the rows into rectangles. Each color is then filled as one
    # compound path, so PDF viewers don't draw hairline seams where two rectangles touch.
    polys = {c: [] for c in codes}
    n, e = grid.shape[0], 0.0
    active = {}
    for r in range(n + 1):
        cur = set()
        if r < n:
            row, start = grid[r], 0
            for c in range(1, n + 1):
                if c == n or row[c] != row[start]:
                    if int(row[start]) in polys:
                        cur.add((int(row[start]), start, c))
                    start = c
        for key in [k for k in active if k not in cur]:
            v, x0, x1 = key
            y0 = active.pop(key)
            polys[v].append([(x0 - e, y0 - e), (x1 + e, y0 - e), (x1 + e, r + e), (x0 - e, r + e)])
        for key in cur:
            active.setdefault(key, r)
    return polys


# Figure 5: one validation frame at two heights.
def fig_frame(out, root, scene, idx, preds, crop):
    split = data.split_root(root, "val")
    gt = data.load_labels(split, scene, idx)["label"]
    region = np.load(os.path.join(root, "regions", data.SPLITS["val"], scene, f"{idx}.npz"))["region"]
    pred = {k: np.load(os.path.join(v, scene, f"{idx}.npz"))["pred"] for k, v in preds.items()}
    colors = {0: "#FFFFFF", 1: "#E3E0F3", 2: "#D3D2DD", 3: INK, 4: INK, 5: MISSED, 6: FALSE_ALARM}
    layers = [(0, "Road level"), (3, "1.0 to 1.4 m")]
    names = ["Labels"] + list(preds)
    fig, axes = plt.subplots(2, 3, figsize=(COL, 2.55), gridspec_kw={"wspace": 0.05, "hspace": 0.12})
    lo, hi = 100 - crop // 2, 100 + crop // 2
    stats = {}
    for r, (z, zname) in enumerate(layers):
        occ = gt[:, :, z] != data.FREE
        reg = region[:, :, z]
        for c, name in enumerate(names):
            if name == "Labels":
                g = np.where(occ, 3, reg)
            else:
                p = pred[name][:, :, z] != data.FREE
                g = np.where(occ & p, 4, np.where(occ, 5, np.where(p, 6, reg)))
                stats.setdefault(zname, {})[name] = {
                    "occupied": int(occ.sum()), "hits": int((occ & p).sum()), "missed": int((occ & ~p).sum()),
                    "false_alarms": int((~occ & p).sum()), "recall": round(float((occ & p).sum() / occ.sum()), 4),
                    "hits_hidden": int((occ & p & (reg == 1)).sum()), "occupied_hidden": int((occ & (reg == 1)).sum())}
            view = g[::-1, ::-1][lo:hi, lo:hi]
            ax = axes[r, c]
            for code, polys in runs(view, colors).items():
                if polys:
                    verts = [pt for poly in polys for pt in poly + [poly[0]]]
                    kinds = [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.LINETO, MplPath.CLOSEPOLY] * len(polys)
                    ax.add_patch(PathPatch(MplPath(verts, kinds), fc=colors[code], ec="none", lw=0))
            ax.plot(crop / 2, crop / 2, marker="^", color="#000000", ms=3.5, mec="white", mew=0.4)
            ax.set_xlim(0, crop)
            ax.set_ylim(crop, 0)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(True)
                s.set_linewidth(0.5)
                s.set_color(MUTED)
            if r == 0:
                ax.set_title(name, fontsize=8)
            if c == 0:
                ax.set_ylabel(zname, fontsize=7.5)
    handles = [Patch(fc="#FFFFFF", ec=MUTED, lw=0.4, label="Seen, free"), Patch(fc="#E3E0F3", ec="none", label="Hidden, free"),
               Patch(fc="#D3D2DD", ec="none", label="Outside all cameras"), Patch(fc=INK, ec="none", label="Occupied, or hit"),
               Patch(fc=MISSED, ec="none", label="Missed"), Patch(fc=FALSE_ALARM, ec="none", label="False alarm")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=6.5, handlelength=1.2,
               columnspacing=1.0, bbox_to_anchor=(0.5, -0.1))
    save(fig, out, "example_frame.pdf")
    return stats


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(here, "results"))
    ap.add_argument("--root", required=True, help="data root that holds Carla-2Hz-val and regions")
    ap.add_argument("--pred", nargs=2, required=True, metavar=("LSS_DIR", "PROJ_DIR"))
    ap.add_argument("--frame", default="scene_Town05:60")
    ap.add_argument("--crop", type=int, default=200, help="cells shown around the car in the frame figure")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    m = {k: load(args.results, k) for k in ("lss", "proj", "visible_oracle")}
    fig_regions(args.out)
    fig_network(args.out)
    fig_iou(args.out, m)
    fig_depth_distance(args.out, m)
    scene, idx = args.frame.split(":")
    stats = fig_frame(args.out, args.root, scene, int(idx), {"LSS": args.pred[0], "Projection": args.pred[1]}, args.crop)
    # Section V-C of the report quotes these counts for the two layers of the example frame.
    with open(os.path.join(args.results, "example_frame.json"), "w") as f:
        json.dump({"frame": args.frame, "layers": stats}, f, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
