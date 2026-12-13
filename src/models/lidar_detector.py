"""Model B - LiDAR-only 3D detector (pillar encoder + BEV backbone + centre head)."""
from __future__ import annotations
import torch.nn as nn
from .detection_head import CenterHead
from .lidar_encoder import LidarEncoder


class LidarDetector(nn.Module):
    def __init__(self, grid, num_classes, lidar_cfg: dict, head_channels=64):
        super().__init__()
        self.encoder = LidarEncoder(grid, **lidar_cfg)
        self.head = CenterHead(self.encoder.out_channels, num_classes, head_channels)

    def forward(self, batch: dict) -> dict:
        return self.head(self.encoder(batch))
