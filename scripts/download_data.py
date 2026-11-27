"""Downloads UniOcc-CARLA splits (labels and the four camera images per frame) from Hugging Face."""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from occvis.data import SPLITS  # noqa: E402

REPO = "tasl-lab/uniocc"


def wanted(path):
    name = path.rsplit("/", 1)[-1]
    return name.endswith(".npz") or name == "scene_infos.pkl" or "_camera_" in name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder that will hold Carla-2Hz-train and Carla-2Hz-val")
    ap.add_argument("--splits", nargs="+", default=["train", "val"], choices=list(SPLITS))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    api = HfApi()
    for split in args.splits:
        folder = SPLITS[split]
        files = [f.path for f in api.list_repo_tree(REPO, path_in_repo=folder, recursive=True, repo_type="dataset")
                 if hasattr(f, "size") and wanted(f.path)]
        todo = [f for f in files if not os.path.exists(os.path.join(args.root, f))]
        print(f"{folder}: {len(files)} files, {len(todo)} to download")
        fetch = lambda f: hf_hub_download(REPO, f, repo_type="dataset", local_dir=args.root)  # noqa: E731
        with ThreadPoolExecutor(args.workers) as pool:
            list(tqdm(pool.map(fetch, todo), total=len(todo)))


if __name__ == "__main__":
    main()
