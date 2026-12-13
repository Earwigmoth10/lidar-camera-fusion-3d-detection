"""Inference engine: matching (image, point cloud, calibration) -> 3D boxes.

Uses exactly the same preprocessing/assembly code as training (``assemble_inputs``).
Research demonstration only - NOT a safety-certified perception system.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from ..calibration.calibration import KittiCalibration
from ..data.collate import kitti_collate, move_to_device
from ..data.kitti_dataset import assemble_inputs
from ..detection.postprocessing import decode_detections
from ..models.build import build_grid, build_model
from ..preprocessing.camera_preprocessing import CameraPreprocessor, load_image_rgb
from ..preprocessing.lidar_preprocessing import LidarPreprocessor, load_velodyne_bin


class Predictor:
    def __init__(self, checkpoint: str | Path, device: str = "auto"):
        ck = torch.load(checkpoint, map_location="cpu")
        self.cfg = ck["config"]
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device))
        self.grid = build_grid(self.cfg)
        self.model = build_model(self.cfg); self.model.load_state_dict(ck["model"]); self.model.to(self.device).eval()
        d = self.cfg["data"]
        self.classes = tuple(d["classes"])
        self.cam_pre = CameraPreprocessor(d["image_size"])
        self.lid_pre = LidarPreprocessor(self.grid, d.get("max_points_per_pillar", 32), d.get("max_pillars", 12000))

    @torch.no_grad()
    def predict(self, image_path, lidar_path, calib_path, score_thr=0.3, nms_iou=0.5, topk=100) -> dict:
        img, pts = load_image_rgb(image_path), load_velodyne_bin(lidar_path)
        calib = KittiCalibration.from_file(calib_path)
        sample = assemble_inputs(img, pts, calib, self.cam_pre, self.lid_pre)
        sample["sample_id"] = Path(image_path).stem
        batch = move_to_device(kitti_collate([sample]), self.device)
        out = self.model(batch)
        hm = torch.sigmoid(out["heatmap"])[0].float().cpu().numpy(); reg = out["reg"][0].float().cpu().numpy()
        det = decode_detections(hm, reg, self.grid, score_thr, topk, nms_iou)
        det["class_names"] = [self.classes[i] for i in det["labels"]]
        det.update(image=img, points=pts, calib=calib)
        return det
