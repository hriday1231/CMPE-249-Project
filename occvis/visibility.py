"""Labels every voxel of a frame as visible, occluded or unobserved for the four cameras."""
import numpy as np
import torch

from . import data

VISIBLE, OCCLUDED, UNOBSERVED = 0, 1, 2
REGIONS = ["visible", "occluded", "unobserved"]


def _rays(K, pose, size, stride, device):
    v, u = torch.meshgrid(torch.arange(stride / 2, size, stride, device=device),
                          torch.arange(stride / 2, size, stride, device=device), indexing="ij")
    pix = torch.stack([u, v, torch.ones_like(u)], -1).reshape(-1, 3)
    dirs = pix @ torch.linalg.inv(K).T @ pose[:3, :3].T
    return dirs / dirs.norm(dim=1, keepdim=True), pose[:3, 3]


def _march(occupied, origin, dirs, step, max_dist, chunk=16384):
    """Marks voxels a ray passes before and at its first occupied voxel, and returns hit depths."""
    dev = dirs.device
    gmin = torch.tensor(data.GRID_MIN, device=dev, dtype=torch.float32)
    dims = torch.tensor(data.GRID, device=dev)
    ts = torch.arange(step, max_dist, step, device=dev)
    steps = torch.arange(len(ts), device=dev)
    occ_flat = occupied.reshape(-1)
    seen = torch.zeros(occ_flat.numel(), dtype=torch.bool, device=dev)
    depth = torch.full((dirs.shape[0],), float("inf"), device=dev)
    for s in range(0, dirs.shape[0], chunk):
        pts = origin + dirs[s:s + chunk, None, :] * ts[None, :, None]
        idx = torch.floor((pts - gmin) / data.VOXEL).long()
        # Every camera sits inside the grid, so a ray is inside until it leaves for good.
        inside = ((idx >= 0) & (idx < dims)).all(-1)
        flat = ((idx[..., 0] * dims[1] + idx[..., 1]) * dims[2] + idx[..., 2]).clamp(0, occ_flat.numel() - 1)
        hit = occ_flat[flat] & inside
        first = torch.where(hit.any(1), hit.float().argmax(1), torch.full_like(hit[:, 0], len(ts), dtype=torch.long))
        seen[flat[inside & (steps <= first[:, None])]] = True
        hit_any = first < len(ts)
        depth[s:s + chunk][hit_any] = ts[first[hit_any]]
    return seen.reshape(occupied.shape), depth


def regions(label, Ks, poses, device="cpu", stride=1, step=0.1, max_dist=60.0):
    """Returns the region of every voxel and how far an occluded voxel sits behind the first surface.

    A voxel is visible when some camera ray reaches it before or at the ray's first occupied voxel.
    It is occluded when its center projects inside a camera image but no ray reaches it, and
    unobserved when it is outside all four images. Depth behind the surface is in meters.
    """
    occupied = torch.from_numpy(label != data.FREE).to(device)
    centers = torch.from_numpy(data.voxel_centers().reshape(-1, 3)).float().to(device)
    seen = torch.zeros(data.GRID, dtype=torch.bool, device=device)
    in_view = torch.zeros(centers.shape[0], dtype=torch.bool, device=device)
    behind = torch.full((centers.shape[0],), float("inf"), device=device)
    size = data.IMAGE_SIZE
    for K, pose in zip(Ks, poses):
        K = torch.as_tensor(K, dtype=torch.float32, device=device)
        pose = torch.as_tensor(pose, dtype=torch.float32, device=device)
        dirs, origin = _rays(K, pose, size, stride, device)
        cam_seen, depth = _march(occupied, origin, dirs, step, max_dist)
        seen |= cam_seen
        depth = depth.reshape(len(range(0, size, stride)), -1)

        local = (centers - origin) @ pose[:3, :3]
        z = local[:, 2]
        uv = local[:, :2] / z.clamp(min=1e-6)[:, None] * torch.stack([K[0, 0], K[1, 1]]) + K[:2, 2]
        ok = (z > 0.1) & (uv >= 0).all(1) & (uv < size).all(1)
        in_view |= ok
        px = (uv[ok] / stride).long().clamp(0, depth.shape[1] - 1)
        surface = depth[px[:, 1], px[:, 0]]
        dist = (centers[ok] - origin).norm(dim=1)
        behind[ok] = torch.minimum(behind[ok], (dist - surface).clamp(min=0))

    seen = seen.reshape(-1)
    region = torch.full((centers.shape[0],), UNOBSERVED, dtype=torch.uint8, device=device)
    region[in_view] = OCCLUDED
    region[seen] = VISIBLE
    behind[seen] = 0
    behind[region == UNOBSERVED] = float("nan")
    return (region.reshape(data.GRID).cpu().numpy(),
            behind.reshape(data.GRID).cpu().numpy().astype(np.float16))
