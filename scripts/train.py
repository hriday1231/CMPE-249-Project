"""Trains the shared occupancy network with one lifter on the UniOcc-CARLA training split."""
import argparse
import csv
import json
import math
import os
import platform
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from occvis import data  # noqa: E402
from occvis.model import OccNet  # noqa: E402


def label_frequency(root, frames):
    counts = np.zeros(data.NUM_CLASSES, np.int64)
    for scene, idx in frames[::5]:
        counts += np.bincount(data.load_labels(root, scene, idx)["label"].ravel(), minlength=data.NUM_CLASSES)
    return counts / counts.sum()


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       cwd=os.path.dirname(os.path.abspath(__file__))).strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--lifter", required=True, choices=["lss", "proj"])
    ap.add_argument("--out", required=True, help="run folder for the checkpoint and logs")
    ap.add_argument("--split", default="train")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--image-size", type=int, default=512)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-iters", type=int, default=0, help="stop early, for a quick check of the pipeline")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda"
    os.makedirs(args.out, exist_ok=True)
    ds = data.OccDataset(args.root, args.split, args.image_size)
    loader = torch.utils.data.DataLoader(ds, args.batch, shuffle=True, num_workers=args.workers,
                                         drop_last=True, pin_memory=True, persistent_workers=args.workers > 0)
    freq = label_frequency(ds.root, ds.frames)
    model = OccNet(args.lifter, args.image_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = args.epochs * len(loader)
    warmup = min(300, total // 10)
    cosine = lambda s: 0.5 * (1 + math.cos(math.pi * (s - warmup) / (total - warmup)))  # noqa: E731
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warmup if s < warmup else cosine(s))

    meta = {"command": " ".join(sys.argv), "args": vars(args), "git_commit": git_commit(),
            "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
            "python": platform.python_version(), "train_frames": len(ds),
            "class_frequency": dict(zip(data.CLASSES + ["free"], map(float, freq))),
            "parameters": sum(p.numel() for p in model.parameters()), "start": time.strftime("%Y-%m-%d %H:%M:%S")}
    log = open(os.path.join(args.out, "train_log.csv"), "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["epoch", "iter", "loss", "lr", "seconds"])
    step, t0 = 0, time.time()
    model.train()
    for epoch in range(args.epochs):
        for batch in tqdm(loader, desc=f"epoch {epoch + 1}/{args.epochs}"):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(batch["imgs"].to(device, non_blocking=True), batch["K"].to(device),
                               batch["cam2ego"].to(device))
            # Plain cross-entropy over every voxel, as in BEVDet-Occ and FlashOcc. Class weights push a model
            # to call uncertain voxels occupied, which would blur the gap between seen and hidden space.
            loss = F.cross_entropy(logits.float(), batch["label"].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 35.0)
            opt.step()
            sched.step()
            step += 1
            if step % 20 == 0:
                writer.writerow([epoch + 1, step, f"{loss.item():.4f}", f"{sched.get_last_lr()[0]:.2e}",
                                 f"{time.time() - t0:.0f}"])
                log.flush()
            if args.max_iters and step >= args.max_iters:
                break
        torch.save({"model": model.state_dict(), "args": vars(args)}, os.path.join(args.out, "model.pt"))
        if args.max_iters and step >= args.max_iters:
            break
    log.close()
    meta.update({"end": time.strftime("%Y-%m-%d %H:%M:%S"), "iterations": step, "final_loss": loss.item(),
                 "train_hours": round((time.time() - t0) / 3600, 3),
                 "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
