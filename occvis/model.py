"""Shared camera occupancy network. The two models differ only in the view transform (the lifter)."""
import importlib

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from . import data

LIFTERS = {"lss": "occvis.lift_lss:LSSLifter", "proj": "occvis.lift_proj:ProjLifter"}
FEAT_STRIDE = 16


class Lifter(nn.Module):
    """Turns per-camera image features into a bird's-eye-view (BEV) feature map on the label grid.

    forward(feats, K, cam2ego) gets feats (B, N, C, H/16, W/16), intrinsics K (B, N, 3, 3) for the
    resized images, and camera-to-ego poses (B, N, 4, 4) in OpenCV axes (x right, y down, z forward).
    It returns (B, out_channels, 200, 200), where cell (i, j) is centered at x = -40 + 0.4 (i + 0.5)
    and y = -40 + 0.4 (j + 0.5) in the ego frame. Feature pixel (r, c) looks at image pixel
    (16 (c + 0.5), 16 (r + 0.5)), and the label grid spans z = -2.2 to 4.2 m.
    """

    def __init__(self, in_channels, out_channels, image_size, feat_stride=FEAT_STRIDE):
        super().__init__()
        self.in_channels, self.out_channels = in_channels, out_channels
        self.image_size, self.feat_stride = image_size, feat_stride


def conv(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class ImageEncoder(nn.Module):
    def __init__(self, out_channels):
        super().__init__()
        r = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3)
        self.layer4 = r.layer4
        self.lat3 = nn.Conv2d(1024, out_channels, 1)
        self.lat4 = nn.Conv2d(2048, out_channels, 1)
        self.fuse = conv(out_channels, out_channels)

    def forward(self, x):
        c3 = self.stem(x)
        c4 = self.layer4(c3)
        up = F.interpolate(self.lat4(c4), size=c3.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(self.lat3(c3) + up)


class BEVEncoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.d1 = nn.Sequential(conv(c, c), conv(c, c))
        self.d2 = nn.Sequential(conv(c, 2 * c, 2), conv(2 * c, 2 * c))
        self.d3 = nn.Sequential(conv(2 * c, 4 * c, 2), conv(4 * c, 4 * c))
        self.u2 = nn.Sequential(conv(6 * c, 2 * c), conv(2 * c, 2 * c))
        self.u1 = nn.Sequential(conv(3 * c, c), conv(c, c))

    def forward(self, x):
        x1 = self.d1(x)
        x2 = self.d2(x1)
        x3 = self.d3(x2)
        y = self.u2(torch.cat([F.interpolate(x3, size=x2.shape[-2:], mode="bilinear", align_corners=False), x2], 1))
        return self.u1(torch.cat([F.interpolate(y, size=x1.shape[-2:], mode="bilinear", align_corners=False), x1], 1))


class OccHead(nn.Module):
    # Channel-to-height head from FlashOcc: one 2D conv predicts all 16 height layers at once.
    def __init__(self, c, hidden=256):
        super().__init__()
        self.net = nn.Sequential(conv(c, hidden), nn.Conv2d(hidden, data.GRID[2] * data.NUM_CLASSES, 1))

    def forward(self, bev):
        b, _, x, y = bev.shape
        out = self.net(bev).view(b, data.GRID[2], data.NUM_CLASSES, x, y)
        return out.permute(0, 2, 3, 4, 1)


class OccNet(nn.Module):
    def __init__(self, lifter, image_size=512, img_channels=128, bev_channels=128):
        super().__init__()
        module, name = LIFTERS[lifter].split(":")
        self.encoder = ImageEncoder(img_channels)
        self.lifter = getattr(importlib.import_module(module), name)(img_channels, bev_channels, image_size)
        self.bev = BEVEncoder(bev_channels)
        self.head = OccHead(bev_channels)

    def forward(self, imgs, K, cam2ego):
        b, n = imgs.shape[:2]
        feats = self.encoder(imgs.flatten(0, 1))
        feats = feats.view(b, n, *feats.shape[1:])
        return self.head(self.bev(self.lifter(feats, K, cam2ego)))
