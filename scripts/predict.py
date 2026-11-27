"""Runs a trained checkpoint on a split and saves one uint8 label grid per frame for evaluate.py."""
import argparse
import os
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from occvis import data  # noqa: E402
from occvis.model import OccNet  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True, help="prediction folder to write")
    ap.add_argument("--split", default="val")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    ckpt = torch.load(args.ckpt, map_location="cpu")
    train_args = ckpt["args"]
    model = OccNet(train_args["lifter"], train_args["image_size"])
    model.load_state_dict(ckpt["model"])
    model = model.cuda().eval()
    ds = data.OccDataset(args.root, args.split, train_args["image_size"], with_labels=False)
    loader = torch.utils.data.DataLoader(ds, args.batch, num_workers=args.workers)
    with torch.no_grad():
        for batch in tqdm(loader):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(batch["imgs"].cuda(), batch["K"].cuda(), batch["cam2ego"].cuda())
            preds = logits.argmax(1).to(torch.uint8).cpu().numpy()
            for pred, scene, idx in zip(preds, batch["scene"], batch["idx"].tolist()):
                os.makedirs(os.path.join(args.out, scene), exist_ok=True)
                np.savez_compressed(os.path.join(args.out, scene, f"{idx}.npz"), pred=pred)


if __name__ == "__main__":
    main()
