"""LiDAR loading, validation and pillar conversion.

Representation choice (see research/methodology.md): *pillars* (PointPillars-style).
  point-based  : exact geometry, but irregular -> expensive neighbourhood ops, hard to fuse with images.
  voxel (3D)   : regular, but 3D sparse convs need special libraries (spconv) -> poor portability.
  BEV/pillar   : regular 2D grid -> plain PyTorch convs, runs on modest GPUs, and a BEV grid is a
                 natural meeting point for camera features (each cell can be projected into the image).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from .point_cloud_utils import BEVGrid, filter_range, remove_invalid, points_to_pillars


class CorruptedFileError(IOError):
    pass


def load_velodyne_bin(path: str | Path) -> np.ndarray:
    """KITTI .bin -> (N,4) float32 [x, y, z, intensity]. Raises on missing/corrupt files."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"LiDAR file not found: {path}")
    size = path.stat().st_size
    if size == 0 or size % 16 != 0:
        raise CorruptedFileError(f"{path}: size {size} bytes is not a multiple of 16 (4 float32 per point)")
    return np.fromfile(path, dtype=np.float32).reshape(-1, 4)


def validate_point_cloud(points: np.ndarray, min_points: int = 100) -> list[str]:
    """Return a list of problems (empty list = OK)."""
    problems = []
    if points.ndim != 2 or points.shape[1] < 3:
        return ["array is not (N, >=3)"]
    if len(points) < min_points:
        problems.append(f"only {len(points)} points")
    if not np.isfinite(points).all():
        problems.append("contains NaN/inf")
    if len(points) and np.abs(points[:, :3]).max() > 1000:
        problems.append("coordinates larger than 1 km (wrong units?)")
    if points.shape[1] >= 4 and len(points) and (points[:, 3].min() < 0 or points[:, 3].max() > 1.0 + 1e-6):
        problems.append("intensity outside [0,1]")
    return problems


class LidarPreprocessor:
    def __init__(self, grid: BEVGrid, max_points_per_pillar: int = 32, max_pillars: int = 12000,
                 max_input_points: int | None = None):
        self.grid, self.max_points, self.max_pillars, self.max_input_points = grid, max_points_per_pillar, max_pillars, max_input_points

    def __call__(self, points: np.ndarray, rng: np.random.Generator | None = None) -> dict:
        p = filter_range(remove_invalid(points), self.grid.point_cloud_range)
        if self.max_input_points and len(p) > self.max_input_points:
            rng = rng or np.random.default_rng()
            p = p[rng.choice(len(p), self.max_input_points, replace=False)]
        pillars, coords, npts = points_to_pillars(p, self.grid, self.max_points, self.max_pillars, rng)
        return dict(pillars=pillars, pillar_coords=coords, pillar_num_points=npts, num_points_in_range=len(p))
