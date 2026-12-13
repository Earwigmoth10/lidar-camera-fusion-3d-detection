"""Point-cloud helpers and the BEV grid definition shared by data, models and decoding."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class BEVGrid:
    """Bird's-eye-view grid.

    ``point_cloud_range = (xmin, ymin, zmin, xmax, ymax, zmax)``; pillars are ``voxel_size`` wide.
    Feature maps leaving the network have stride ``out_stride`` w.r.t. the pillar grid.
    Tensor layout is (B, C, H, W) with **H indexing x (forward)** and **W indexing y (left)**.
    """
    point_cloud_range: tuple = (0.0, -40.0, -3.0, 70.4, 40.0, 1.0)
    voxel_size: float = 0.32
    out_stride: int = 2

    @property
    def grid_size(self):
        r = self.point_cloud_range
        return (int(round((r[3] - r[0]) / self.voxel_size)), int(round((r[4] - r[1]) / self.voxel_size)))

    @property
    def cell_size(self) -> float:
        return self.voxel_size * self.out_stride

    @property
    def bev_shape(self):
        nx, ny = self.grid_size
        s = self.out_stride
        return (-(-nx // s), -(-ny // s))  # ceil

    def cell_centers(self) -> np.ndarray:
        """(H, W, 2) metric (x, y) centre of every output cell."""
        H, W = self.bev_shape
        xs = self.point_cloud_range[0] + (np.arange(H) + 0.5) * self.cell_size
        ys = self.point_cloud_range[1] + (np.arange(W) + 0.5) * self.cell_size
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        return np.stack([gx, gy], axis=-1).astype(np.float32)

    def xy_to_cell_float(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=np.float64)
        return np.stack([(xy[..., 0] - self.point_cloud_range[0]) / self.cell_size,
                         (xy[..., 1] - self.point_cloud_range[1]) / self.cell_size], axis=-1)


def remove_invalid(points: np.ndarray) -> np.ndarray:
    return points[np.isfinite(points).all(axis=1)]


def filter_range(points: np.ndarray, pcr) -> np.ndarray:
    m = ((points[:, 0] >= pcr[0]) & (points[:, 0] < pcr[3]) &
         (points[:, 1] >= pcr[1]) & (points[:, 1] < pcr[4]) &
         (points[:, 2] >= pcr[2]) & (points[:, 2] < pcr[5]))
    return points[m]


def random_sample(points: np.ndarray, n: int, rng: np.random.Generator | None = None) -> np.ndarray:
    if len(points) <= n:
        return points
    rng = rng or np.random.default_rng()
    return points[rng.choice(len(points), n, replace=False)]


def rotate_z(points_xyz: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return points_xyz @ R.T


def points_in_boxes(points_xyz: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """(N,) number of LiDAR points inside each (M,7) box -> returns (M,) counts."""
    counts = np.zeros(len(boxes), dtype=np.int64)
    for i, (x, y, z, l, w, h, yaw) in enumerate(np.asarray(boxes, dtype=np.float64)):
        d = points_xyz[:, :3] - np.array([x, y, z])
        c, s = np.cos(-yaw), np.sin(-yaw)
        lx, ly = c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]
        counts[i] = int(((np.abs(lx) <= l / 2) & (np.abs(ly) <= w / 2) & (np.abs(d[:, 2]) <= h / 2)).sum())
    return counts


def points_to_pillars(points: np.ndarray, grid: BEVGrid, max_points: int = 32, max_pillars: int = 12000,
                      rng: np.random.Generator | None = None):
    """Group points (already range-filtered, (N,C)) into BEV pillars.

    Returns ``pillars (P,max_points,C)``, ``coords (P,2)`` = (ix, iy), ``num_points (P,)``.
    Pillars are padded with zeros; ``num_points`` tells the network which entries are real.
    """
    C = points.shape[1]
    nx, ny = grid.grid_size
    if len(points) == 0:
        return (np.zeros((0, max_points, C), np.float32), np.zeros((0, 2), np.int64), np.zeros((0,), np.int64))
    ix = np.floor((points[:, 0] - grid.point_cloud_range[0]) / grid.voxel_size).astype(np.int64)
    iy = np.floor((points[:, 1] - grid.point_cloud_range[1]) / grid.voxel_size).astype(np.int64)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    points, ix, iy = points[ok], ix[ok], iy[ok]
    key = ix * ny + iy
    order = np.argsort(key, kind="stable")
    key_s, pts_s = key[order], points[order]
    uniq, start, counts = np.unique(key_s, return_index=True, return_counts=True)
    U = len(uniq)
    if U > max_pillars:
        rng = rng or np.random.default_rng()
        sel = np.sort(rng.choice(U, max_pillars, replace=False))
    else:
        sel = np.arange(U)
    remap = -np.ones(U, dtype=np.int64)
    remap[sel] = np.arange(len(sel))
    gid = np.repeat(np.arange(U), counts)
    pos = np.arange(len(key_s)) - start[gid]
    keep = (pos < max_points) & (remap[gid] >= 0)
    pillars = np.zeros((len(sel), max_points, C), np.float32)
    pillars[remap[gid[keep]], pos[keep]] = pts_s[keep]
    coords = np.stack([uniq[sel] // ny, uniq[sel] % ny], axis=1).astype(np.int64)
    num_points = np.minimum(counts[sel], max_points).astype(np.int64)
    return pillars, coords, num_points


def points_to_bev_image(points: np.ndarray, grid: BEVGrid, channel: str = "density") -> np.ndarray:
    """(nx, ny) image for visualisation/EDA. channel: density | height | intensity."""
    nx, ny = grid.grid_size
    img = np.zeros((nx, ny), dtype=np.float32)
    ix = np.floor((points[:, 0] - grid.point_cloud_range[0]) / grid.voxel_size).astype(int)
    iy = np.floor((points[:, 1] - grid.point_cloud_range[1]) / grid.voxel_size).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    ix, iy, p = ix[ok], iy[ok], points[ok]
    if channel == "density":
        np.add.at(img, (ix, iy), 1.0)
        return np.log1p(img)
    vals = p[:, 2] - grid.point_cloud_range[2] if channel == "height" else p[:, 3]
    np.maximum.at(img, (ix, iy), vals.astype(np.float32))
    return img
