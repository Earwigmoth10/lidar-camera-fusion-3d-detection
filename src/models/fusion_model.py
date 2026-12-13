"""Model C - camera-LiDAR intermediate-fusion 3D detector.

    image --CameraEncoder--> F_img --CameraToBEV(calibration)--> {F_img^k at heights z_k per BEV cell}
    points --LidarEncoder--> F_lidar (BEV)                                   |
                              +----------- fusion module (concat | gated | cross_attention) -----------+
                                                         |
                                                    BEV conv net -> CenterHead -> boxes

Modality dropout (training only): with small probability a sample's camera (or LiDAR) features are zeroed so the model
learns to cope when one sensor is unavailable and does not collapse onto one modality.
At inference ``batch['camera_available']`` / ``batch['lidar_available']`` zero the corresponding branch (Experiment D).
"""
from __future__ import annotations
import torch
import torch.nn as nn
from .camera_encoder import CameraEncoder
from .detection_head import CenterHead
from .fusion_modules import BEVConvNet, CameraToBEV, build_fusion
from .lidar_encoder import LidarEncoder


class FusionDetector(nn.Module):
    def __init__(self, grid, num_classes, image_hw, cam_cfg: dict, lidar_cfg: dict, z_samples, fusion_type="cross_attention",
                 heads=4, bev_channels=64, head_channels=64, p_drop_camera=0.0, p_drop_lidar=0.0):
        super().__init__()
        self.cam_encoder = CameraEncoder(**cam_cfg)
        self.lidar_encoder = LidarEncoder(grid, **lidar_cfg)
        self.lift = CameraToBEV(grid, z_samples, image_hw)
        self.fusion = build_fusion(fusion_type, self.lidar_encoder.out_channels, self.cam_encoder.out_channels, bev_channels, heads)
        self.bev = BEVConvNet(bev_channels, bev_channels, 2)
        self.head = CenterHead(bev_channels, num_classes, head_channels)
        self.p_drop_camera, self.p_drop_lidar = p_drop_camera, p_drop_lidar

    @staticmethod
    def _available(batch, key, B, device):
        flag = batch.get(key)
        return torch.ones(B, dtype=torch.bool, device=device) if flag is None else flag.to(device).bool()

    def forward(self, batch: dict) -> dict:
        B, device = batch["image"].shape[0], batch["image"].device
        lid = self.lidar_encoder(batch)
        cam, mask = self.lift(self.cam_encoder(batch["image"])["features"], batch["lidar2img"])
        keep_cam = self._available(batch, "camera_available", B, device)
        keep_lid = self._available(batch, "lidar_available", B, device)
        if self.training:
            drop_cam = torch.rand(B, device=device) < self.p_drop_camera
            drop_lid = (torch.rand(B, device=device) < self.p_drop_lidar) & ~drop_cam   # never drop both
            keep_cam, keep_lid = keep_cam & ~drop_cam, keep_lid & ~drop_lid
        lid = lid * keep_lid.view(B, 1, 1, 1).to(lid.dtype)
        cam = cam * keep_cam.view(B, 1, 1, 1, 1).to(cam.dtype)
        mask = mask & keep_cam.view(B, 1, 1, 1)
        return self.head(self.bev(self.fusion(lid, cam, mask)))
