"""Projection view transform (each voxel samples the image features it projects to, as in MonoScene and SimpleBEV). Owner: Pramod Yadav."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data
from .model import Lifter


class ProjLifter(Lifter):
    """Projects every 3D voxel center into each camera, bilinearly samples image features,
    averages across cameras that observe the voxel, and collapses height into BEV.
    """

    def __init__(self, in_channels, out_channels, image_size, feat_stride=16):
        super().__init__(in_channels, out_channels, image_size, feat_stride)
        centers = torch.from_numpy(data.voxel_centers()).float()
        self.register_buffer("voxel_centers", centers, persistent=False)
        self.collapse = nn.Sequential(
            nn.Conv2d(in_channels * data.GRID[2], out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, feats, K, cam2ego):
        batch_size, num_cams, channels, feat_h, feat_w = feats.shape
        gx, gy, gz = data.GRID
        img_h = feat_h * self.feat_stride
        img_w = feat_w * self.feat_stride
        pts = self.voxel_centers.reshape(-1, 3)

        vox_sum = feats.new_zeros((batch_size, channels, gx * gy, gz))
        vox_cnt = feats.new_zeros((batch_size, 1, gx * gy, gz))

        for cam_idx in range(num_cams):
            with torch.amp.autocast(device_type=feats.device.type, enabled=False):
                rot = cam2ego[:, cam_idx, :3, :3].float()
                trans = cam2ego[:, cam_idx, :3, 3].float()
                intr = K[:, cam_idx].float()

                # Transform ego voxel centers into OpenCV camera coordinates: p_cam = R^T (p_ego - t).
                p_cam = (pts.unsqueeze(0) - trans.unsqueeze(1)) @ rot
                p_img = p_cam @ intr.transpose(-1, -2)
                z = p_cam[..., 2]
                z_safe = z.clamp(min=1e-4)
                u = p_img[..., 0] / z_safe
                v = p_img[..., 1] / z_safe

                valid = (z > 0.1) & (u >= 0.0) & (u < img_w) & (v >= 0.0) & (v < img_h)
                # Under align_corners=False, feature pixel (r, c) aligns with image pixel
                # (stride * (c + 0.5), stride * (r + 0.5)) when x_norm = 2 * u / img_w - 1.
                x_norm = 2.0 * (u / img_w) - 1.0
                y_norm = 2.0 * (v / img_h) - 1.0
                grid = torch.stack([x_norm, y_norm], dim=-1)
                grid = torch.where(valid.unsqueeze(-1), grid, grid.new_full((), -2.0))
                grid = grid.view(batch_size, gx * gy, gz, 2)

            feat_cam = feats[:, cam_idx]
            sampled = F.grid_sample(
                feat_cam,
                grid.to(feat_cam.dtype),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )
            valid_mask = valid.view(batch_size, 1, gx * gy, gz).to(feat_cam.dtype)
            vox_sum = vox_sum + sampled * valid_mask
            vox_cnt = vox_cnt + valid_mask

        vox = vox_sum / vox_cnt.clamp(min=1.0)
        bev = vox.view(batch_size, channels, gx, gy, gz).permute(0, 1, 4, 2, 3).reshape(
            batch_size, channels * gz, gx, gy
        )
        return self.collapse(bev)
