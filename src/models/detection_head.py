"""Centre-based BEV detection head (CenterNet / CenterPoint style; Zhou et al. 2019, Yin et al. 2021)."""
from __future__ import annotations
import torch
import torch.nn as nn
from .lidar_encoder import conv_bn_relu

REG_DIM = 8  # dx, dy, z, log l, log w, log h, sin yaw, cos yaw


class CenterHead(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, head_channels: int = 64):
        super().__init__()
        self.shared = conv_bn_relu(in_channels, head_channels, 3)
        self.hm = nn.Sequential(conv_bn_relu(head_channels, head_channels, 3), nn.Conv2d(head_channels, num_classes, 1))
        self.reg = nn.Sequential(conv_bn_relu(head_channels, head_channels, 3), nn.Conv2d(head_channels, REG_DIM, 1))
        nn.init.constant_(self.hm[-1].bias, -2.19)  # sigmoid(-2.19)=0.1: avoids huge initial focal loss on the many negatives

    def forward(self, x: torch.Tensor) -> dict:
        x = self.shared(x)
        return {"heatmap": self.hm(x), "reg": self.reg(x)}
