"""Model A - camera-only 3D detector.

Image features are lifted to the metric BEV grid with the calibration (CameraToBEV) and decoded by the same
centre-based head as the other models. There is NO depth sensor: depth must be inferred from appearance and the
ground-plane/size priors implicit in the K sampled heights, so this baseline is expected to be much weaker than LiDAR
at 3D localisation. That is a property of monocular 3D detection, not a bug.
"""
from __future__ import annotations
import torch
import torch.nn as nn
from .camera_encoder import CameraEncoder
from .detection_head import CenterHead
from .fusion_modules import BEVConvNet, CameraToBEV
from .lidar_encoder import conv_bn_relu


class CameraDetector(nn.Module):
    def __init__(self, grid, num_classes, image_hw, cam_cfg: dict, z_samples, bev_channels=64, head_channels=64):
        super().__init__()
        self.encoder = CameraEncoder(**cam_cfg)
        self.lift = CameraToBEV(grid, z_samples, image_hw)
        K, C = len(z_samples), self.encoder.out_channels
        self.reduce = conv_bn_relu(K * C, bev_channels, 1)       # keeps the per-height information (not averaged away)
        self.bev = BEVConvNet(bev_channels, bev_channels, 3)
        self.head = CenterHead(bev_channels, num_classes, head_channels)

    def forward(self, batch: dict) -> dict:
        f = self.encoder(batch["image"])["features"]
        cam, mask = self.lift(f, batch["lidar2img"])
        B, K, C, H, W = cam.shape
        return self.head(self.bev(self.reduce(cam.reshape(B, K * C, H, W))))
