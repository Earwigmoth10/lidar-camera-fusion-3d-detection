"""Build grid / model from a config dict."""
from __future__ import annotations
from ..preprocessing.point_cloud_utils import BEVGrid
from .camera_detector import CameraDetector
from .fusion_model import FusionDetector
from .lidar_detector import LidarDetector


def build_grid(cfg: dict) -> BEVGrid:
    d = cfg["data"]
    return BEVGrid(tuple(d["point_cloud_range"]), float(d["voxel_size"]), int(cfg["model"].get("out_stride", 2)))


def build_model(cfg: dict):
    m, d = cfg["model"], cfg["data"]
    grid, nc, hw = build_grid(cfg), len(d["classes"]), tuple(d["image_size"])
    cam = dict(backbone=m["camera"].get("backbone", "tiny_resnet"), out_channels=m["camera"].get("out_channels", 64),
               pretrained=m["camera"].get("pretrained", False), freeze_backbone=m["camera"].get("freeze_backbone", False))
    lid = dict(pillar_channels=m["lidar"].get("pillar_channels", 64), backbone_channels=tuple(m["lidar"].get("backbone_channels", (64, 128, 256))),
               out_channels=m["lidar"].get("out_channels", 64))
    z, bev, hc = m["lift"]["z_samples"], m.get("bev_channels", 64), m["head"].get("channels", 64)
    kind = m["type"]
    if kind == "camera":
        return CameraDetector(grid, nc, hw, cam, z, bev, hc)
    if kind == "lidar":
        return LidarDetector(grid, nc, lid, hc)
    if kind == "fusion":
        f = m["fusion"]; md = f.get("modality_dropout", {})
        return FusionDetector(grid, nc, hw, cam, lid, z, f.get("type", "cross_attention"), f.get("heads", 4), bev, hc,
                              md.get("camera", 0.0), md.get("lidar", 0.0))
    raise ValueError(f"model.type must be camera | lidar | fusion, got '{kind}'")
