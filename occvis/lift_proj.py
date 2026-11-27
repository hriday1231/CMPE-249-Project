"""Projection view transform (each voxel samples the image features it projects to, as in MonoScene and SimpleBEV). Owner: Pramod Yadav."""
from .model import Lifter


class ProjLifter(Lifter):
    def forward(self, feats, K, cam2ego):
        raise NotImplementedError("E3: project voxel centers into each camera, sample features and collapse height into BEV")
