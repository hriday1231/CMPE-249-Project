"""Reads UniOcc-CARLA frames: four camera images, their calibration and the semantic voxel grid."""
import os
import pickle

import numpy as np
import torch
from PIL import Image

CLASSES = ["other", "car", "bicycle", "motorcycle", "pedestrian", "traffic cone",
           "vegetation", "road", "terrain", "building"]
FREE = 10
NUM_CLASSES = 11
GRID = (200, 200, 16)
VOXEL = 0.4
# Grid corner in the ego frame, which is the LiDAR frame (x forward, y left, z up).
# The ground sits near z = -2.0 m, so voxel layer 0 holds the road surface.
GRID_MIN = np.array([-40.0, -40.0, -2.2])
IMAGE_SIZE = 800

# UniOcc stores each camera pose with the camera's x axis forward, y left and z up.
# This turns OpenCV camera coordinates (x right, y down, z forward) into those axes.
CV_TO_UNIOCC = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])

SPLITS = {"train": "Carla-2Hz-train", "val": "Carla-2Hz-val", "mini": "Carla-2Hz-mini"}


def split_root(data_root, split):
    return os.path.join(data_root, SPLITS[split])


def list_frames(root):
    with open(os.path.join(root, "scene_infos.pkl"), "rb") as f:
        infos = pickle.load(f)
    frames = []
    for scene in infos:
        for path in scene["occ_in_scene_paths"]:
            name, file = path.split("/")
            frames.append((name, int(file.split(".")[0])))
    return frames


def load_labels(root, scene, idx):
    d = np.load(os.path.join(root, scene, f"{idx}.npz"), allow_pickle=True)
    return {"label": d["occ_label"].astype(np.uint8),
            "mask_camera": d["occ_mask_camera"].astype(bool),
            "mask_lidar": d["occ_mask_lidar"].astype(bool)}


def load_cameras(root, scene, idx):
    """Intrinsics, camera-to-ego poses in OpenCV axes, and image paths, in UniOcc's camera order."""
    d = np.load(os.path.join(root, scene, f"{idx}.npz"), allow_pickle=True)
    Ks, poses, paths = [], [], []
    for cam in d["cameras"]:
        # The stored filename uses the 10 Hz frame number, while the 2 Hz folders renumber
        # the images to match the npz, so only the camera slot is taken from it.
        slot = cam["filename"].rsplit("_camera_", 1)[1].split(".")[0]
        pose = np.asarray(cam["extrinsics"], dtype=np.float64).copy()
        pose[:3, :3] = pose[:3, :3] @ CV_TO_UNIOCC
        Ks.append(np.asarray(cam["intrinsics"], dtype=np.float64))
        poses.append(pose)
        paths.append(os.path.join(root, scene, f"{idx}_camera_{slot}.png"))
    return np.stack(Ks), np.stack(poses), paths


def voxel_centers():
    i, j, k = np.meshgrid(*[np.arange(n) for n in GRID], indexing="ij")
    return np.stack([i, j, k], -1) * VOXEL + GRID_MIN + VOXEL / 2


def horizontal_distance():
    c = voxel_centers()
    return np.sqrt(c[..., 0] ** 2 + c[..., 1] ** 2)


class OccDataset(torch.utils.data.Dataset):
    """Camera images resized to image_size, matching intrinsics, poses and labels for one split."""

    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __init__(self, data_root, split, image_size=512, with_labels=True):
        self.root = split_root(data_root, split)
        self.frames = list_frames(self.root)
        self.image_size = image_size
        self.with_labels = with_labels

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        scene, idx = self.frames[i]
        Ks, poses, paths = load_cameras(self.root, scene, idx)
        scale = self.image_size / IMAGE_SIZE
        Ks = Ks.copy()
        Ks[:, :2] *= scale
        imgs = []
        for p in paths:
            im = Image.open(p).convert("RGB").resize((self.image_size, self.image_size), Image.BILINEAR)
            im = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)
            imgs.append((im - self.MEAN) / self.STD)
        item = {"imgs": torch.stack(imgs), "K": torch.from_numpy(Ks).float(),
                "cam2ego": torch.from_numpy(poses).float(), "scene": scene, "idx": idx}
        if self.with_labels:
            item["label"] = torch.from_numpy(load_labels(self.root, scene, idx)["label"]).long()
        return item
