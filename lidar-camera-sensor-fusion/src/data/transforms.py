"""Augmentation and controlled degradation.

* ``global_augmentation`` rotates/scales the LiDAR scene, boxes AND the projection matrix together so that
  the camera-LiDAR correspondence stays exact (M' = M @ A^-1).
* ``Degradation`` simulates reduced sensor information for offline robustness experiments
  (Experiment D). These are *simulations*, not real fog/rain/night data.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


def global_augmentation(points, boxes, lidar2img, rng, rot_range=(-0.3925, 0.3925), scale_range=(0.95, 1.05)):
    theta = rng.uniform(*rot_range)
    s = rng.uniform(*scale_range)
    c, sn = np.cos(theta), np.sin(theta)
    A = np.eye(4)
    A[:3, :3] = s * np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]])
    pts = points.copy()
    pts[:, :3] = pts[:, :3] @ A[:3, :3].T
    b = boxes.copy()
    if len(b):
        b[:, :3] = b[:, :3] @ A[:3, :3].T
        b[:, 3:6] *= s
        b[:, 6] += theta
        b[:, 6] = (b[:, 6] + np.pi) % (2 * np.pi) - np.pi
    new_matrix = np.asarray(lidar2img, dtype=np.float64) @ np.linalg.inv(A)
    return pts, b, new_matrix


@dataclass
class Degradation:
    lidar_drop_ratio: float = 0.0      # randomly delete this fraction of points
    lidar_max_range: float | None = None  # delete points farther than this (m)
    lidar_noise_std: float = 0.0       # Gaussian jitter on x,y,z (m)
    image_brightness: float = 1.0      # multiply pixel values (<1 = darker)
    image_noise_std: float = 0.0       # Gaussian noise on 0-255 scale
    image_blackout: bool = False       # camera completely unavailable
    lidar_blackout: bool = False       # LiDAR completely unavailable

    def is_identity(self) -> bool:
        return self == Degradation()


def degrade_points(points: np.ndarray, d: Degradation, rng: np.random.Generator) -> np.ndarray:
    if d.lidar_blackout:
        return points[:0]
    p = points
    if d.lidar_max_range is not None:
        p = p[np.hypot(p[:, 0], p[:, 1]) <= d.lidar_max_range]
    if d.lidar_drop_ratio > 0:
        p = p[rng.random(len(p)) >= d.lidar_drop_ratio]
    if d.lidar_noise_std > 0:
        p = p.copy()
        p[:, :3] += rng.normal(0, d.lidar_noise_std, size=(len(p), 3))
    return p


def degrade_image(img: np.ndarray, d: Degradation, rng: np.random.Generator) -> np.ndarray:
    if d.image_blackout:
        return np.zeros_like(img)
    out = img.astype(np.float32)
    if d.image_brightness != 1.0:
        out = out * d.image_brightness
    if d.image_noise_std > 0:
        out = out + rng.normal(0, d.image_noise_std, size=out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)
