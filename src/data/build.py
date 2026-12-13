"""Construct train/val/test datasets and loaders from a config dict."""
from __future__ import annotations
from pathlib import Path
from ..models.build import build_grid
from ..preprocessing.camera_preprocessing import CameraPreprocessor
from ..preprocessing.lidar_preprocessing import LidarPreprocessor
from .dataset import read_split_file, assert_disjoint
from .kitti_dataset import KittiDetectionDataset
from .transforms import Degradation


def build_dataset(cfg: dict, split: str, training: bool = False, degradation: Degradation | None = None):
    d = cfg["data"]
    split_file = Path(d["split_dir"]) / f"{split}.txt"
    if not split_file.is_file():
        raise FileNotFoundError(f"{split_file} not found. Create splits first:  python scripts/make_splits.py --config <cfg>")
    ids = read_split_file(split_file)
    grid = build_grid(cfg)
    return KittiDetectionDataset(
        d["root"], "training", ids=ids, classes=d["classes"],
        camera_pre=CameraPreprocessor(d["image_size"], photometric_aug=training and d.get("photometric_aug", True)),
        lidar_pre=LidarPreprocessor(grid, d.get("max_points_per_pillar", 32), d.get("max_pillars", 12000)),
        grid=grid, training=training, global_aug=training and d.get("global_aug", True),
        degradation=degradation, max_objs=d.get("max_objs", 64), seed=cfg.get("seed", 42), subset=d.get("subset"))


def build_loader(dataset, cfg: dict, shuffle: bool, batch_size: int | None = None):
    import torch
    from torch.utils.data import DataLoader
    from ..utils.reproducibility import seed_worker
    from .collate import kitti_collate
    g = torch.Generator(); g.manual_seed(cfg.get("seed", 42))
    nw = cfg["data"].get("num_workers", 2)
    return DataLoader(dataset, batch_size=batch_size or cfg["train"]["batch_size"], shuffle=shuffle, num_workers=nw,
                      collate_fn=kitti_collate, worker_init_fn=seed_worker, generator=g, pin_memory=torch.cuda.is_available(),
                      drop_last=shuffle, persistent_workers=nw > 0)
