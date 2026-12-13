"""Batch collation (requires torch).

Variable-length pillar sets are concatenated with a batch index; targets are stacked
(they are padded to fixed ``max_objs`` already).
"""
from __future__ import annotations
import numpy as np


def kitti_collate(batch: list[dict]) -> dict:
    import torch
    out = {}
    out["sample_id"] = [b["sample_id"] for b in batch]
    out["image"] = torch.from_numpy(np.stack([b["image"] for b in batch]))
    out["lidar2img"] = torch.from_numpy(np.stack([b["lidar2img"] for b in batch])).float()
    pillars, coords, npts = [], [], []
    for i, b in enumerate(batch):
        pillars.append(torch.from_numpy(b["pillars"]))
        c = torch.from_numpy(b["pillar_coords"])
        coords.append(torch.cat([torch.full((len(c), 1), i, dtype=torch.long), c], dim=1))
        npts.append(torch.from_numpy(b["pillar_num_points"]))
    out["pillars"] = torch.cat(pillars); out["pillar_coords"] = torch.cat(coords); out["pillar_num_points"] = torch.cat(npts)
    out["camera_available"] = torch.tensor([b.get("camera_available", True) for b in batch])
    out["lidar_available"] = torch.tensor([b.get("lidar_available", True) for b in batch])
    if "targets" in batch[0]:
        out["targets"] = {k: torch.from_numpy(np.stack([b["targets"][k] for b in batch])) for k in batch[0]["targets"]}
        out["gt_boxes"] = [b["gt_boxes"] for b in batch]
        out["gt_labels"] = [b["gt_labels"] for b in batch]
        out["gt_names"] = [b["gt_names"] for b in batch]
        out["gt_difficulty"] = [b["gt_difficulty"] for b in batch]
    return out


def move_to_device(batch: dict, device) -> dict:
    import torch
    def mv(v):
        if isinstance(v, torch.Tensor): return v.to(device, non_blocking=True)
        if isinstance(v, dict): return {k: mv(x) for k, x in v.items()}
        return v
    return {k: mv(v) for k, v in batch.items()}
