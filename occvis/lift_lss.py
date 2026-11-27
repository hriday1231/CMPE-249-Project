"""Depth-based view transform (Lift-Splat-Shoot, as used by BEVDet and FlashOcc). Owner: Aditya Hegde."""
from .model import Lifter


class LSSLifter(Lifter):
    def forward(self, feats, K, cam2ego):
        raise NotImplementedError("E2: predict a depth distribution per feature pixel, lift to 3D and pool into BEV cells")
