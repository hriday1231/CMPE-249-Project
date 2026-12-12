"""Times both lifters on one GPU with the same frame: inference latency, a training step and peak memory.
Weights don't change the timing, so the shared network starts from ImageNet and the rest is untrained."""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from occvis import data  # noqa: E402
from occvis.model import OccNet  # noqa: E402


def timed(fn, warmup, runs):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(runs):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / runs * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="data root that holds the Carla-2Hz folders")
    ap.add_argument("--out", default="results/timing.json")
    args = ap.parse_args()
    ds = data.OccDataset(args.root, "val", 512)
    s = ds[0]
    one = {k: s[k].unsqueeze(0).cuda() for k in ("imgs", "K", "cam2ego")}
    four = {k: v.expand(4, *v.shape[1:]).contiguous() for k, v in one.items()}
    labels = s["label"].unsqueeze(0).expand(4, -1, -1, -1).contiguous().cuda()
    out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "frame": f"{s['scene']}:{s['idx']}"}
    for lifter in ("lss", "proj"):
        torch.manual_seed(0)
        model = OccNet(lifter, 512).cuda()
        r = {"parameters": sum(p.numel() for p in model.parameters()),
             "lifter_parameters": sum(p.numel() for p in model.lifter.parameters())}
        model.eval()
        torch.cuda.reset_peak_memory_stats()

        def infer():
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                model(one["imgs"], one["K"], one["cam2ego"])

        r["infer_ms_per_frame"] = round(timed(infer, 10, 50), 1)
        r["infer_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
        torch.cuda.reset_peak_memory_stats()

        def step():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(four["imgs"], four["K"], four["cam2ego"])
            loss = F.cross_entropy(logits.float(), labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        r["train_ms_per_step_batch4"] = round(timed(step, 5, 20), 1)
        r["train_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        out[lifter] = r
        print(lifter, r, flush=True)
        del model, opt
        torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
