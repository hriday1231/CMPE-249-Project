"""Depth-based view transform (Lift-Splat-Shoot, as used by BEVDet and FlashOcc). Owner: Aditya Hegde."""
import torch
import torch.nn as nn

from .model import Lifter


class LSSLifter(Lifter):
    def __init__(self, in_channels, out_channels, image_size, feat_stride=16):
        super().__init__(in_channels, out_channels, image_size, feat_stride)
        self.depth_bins = 112
        self.bev_size = 200
        self.bev_extent = 40.0
        self.bev_cell_size = 0.4
        self.depth_net = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, self.depth_bins + out_channels, 1),
        )

        height = image_size // feat_stride
        width = image_size // feat_stride
        rows = torch.arange(height, dtype=torch.float32) + 0.5
        cols = torch.arange(width, dtype=torch.float32) + 0.5
        row_grid, col_grid = torch.meshgrid(rows, cols, indexing="ij")
        pixels = torch.stack(
            [feat_stride * col_grid, feat_stride * row_grid, torch.ones_like(row_grid)], dim=-1
        )
        depths = torch.arange(self.depth_bins, dtype=torch.float32) * 0.5 + 1.0
        frustum = depths[:, None, None, None] * pixels[None]
        self.register_buffer("frustum", frustum)

    def forward(self, feats, K, cam2ego):
        batch_size, cameras, _, height, width = feats.shape
        predictions = self.depth_net(feats.flatten(0, 1))
        depth_logits, context = predictions.split([self.depth_bins, self.out_channels], dim=1)
        depth_probs = torch.softmax(depth_logits.float(), dim=1)
        lifted = depth_probs.unsqueeze(2) * context.float().unsqueeze(1)
        lifted = lifted.view(batch_size, cameras, self.depth_bins, self.out_channels, height, width)

        inverse_intrinsics = torch.linalg.inv(K.float())
        camera_points = torch.einsum("bnij,dhwj->bndhwi", inverse_intrinsics, self.frustum)
        rotation = cam2ego[..., :3, :3].float()
        translation = cam2ego[..., :3, 3].float()
        ego_points = torch.einsum("bnij,bndhwj->bndhwi", rotation, camera_points)
        ego_points = ego_points + translation[:, :, None, None, None, :]

        x, y, z = ego_points.unbind(dim=-1)
        valid = (x >= -40.0) & (x < 40.0) & (y >= -40.0) & (y < 40.0)
        valid &= (z >= -2.2) & (z < 4.2)
        x_index = ((x + self.bev_extent) / self.bev_cell_size).long()
        y_index = ((y + self.bev_extent) / self.bev_cell_size).long()
        valid &= (x_index >= 0) & (x_index < self.bev_size) & (y_index >= 0) & (y_index < self.bev_size)
        batch_index = torch.arange(batch_size, device=feats.device)[:, None, None, None, None]
        flat_index = batch_index * self.bev_size * self.bev_size
        flat_index = flat_index + x_index * self.bev_size + y_index

        flat_features = lifted.permute(0, 1, 2, 4, 5, 3).reshape(-1, self.out_channels)
        flat_index = flat_index.expand(-1, cameras, -1, -1, -1).reshape(-1)
        flat_valid = valid.reshape(-1)
        bev_flat = torch.zeros(
            batch_size * self.bev_size * self.bev_size,
            self.out_channels,
            dtype=torch.float32,
            device=feats.device,
        )
        bev_flat.index_add_(0, flat_index[flat_valid], flat_features[flat_valid])
        return bev_flat.view(batch_size, self.bev_size, self.bev_size, self.out_channels).permute(0, 3, 1, 2)
