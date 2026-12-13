"""KITTI camera-LiDAR calibration.

Coordinate systems (KITTI object benchmark)
-------------------------------------------
* LiDAR / Velodyne : x forward, y left,  z up.
* Camera (unrectified cam0): x right, y down, z forward.
* Rectified camera: same axes as the camera, but rotated by ``R0_rect`` so that all
  cameras' image planes are coplanar.
* Image: u to the right, v downwards, in pixels.

Transform chain for camera 2 (left colour camera)::

    X_rect = R0_rect @ Tr_velo_to_cam @ X_lidar          (rigid transforms; extrinsics)
    [u*d, v*d, d]^T = P2 @ [X_rect; 1]                    (perspective projection; intrinsics)

``P2`` is a 3x4 matrix ``[[fx,0,cx,tx],[0,fy,cy,ty],[0,0,1,tz]]``. The 4th column carries the
small baseline offset of camera 2 relative to the reference camera. Nothing here is invented:
all numbers come from the dataset's calibration file.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np


class CalibrationError(ValueError):
    """Raised for missing, malformed or physically implausible calibration."""


def _hom4(m: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[: m.shape[0], : m.shape[1]] = m
    return out


def _to_homogeneous(pts: np.ndarray) -> np.ndarray:
    return np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=pts.dtype)], axis=1)


class KittiCalibration:
    def __init__(self, P2, R0_rect, Tr_velo_to_cam, P3=None):
        try:
            self.P2 = np.asarray(P2, dtype=np.float64).reshape(3, 4)
            self.R0_rect = np.asarray(R0_rect, dtype=np.float64).reshape(3, 3)
            self.Tr_velo_to_cam = _hom4(np.asarray(Tr_velo_to_cam, dtype=np.float64).reshape(3, 4))
            self.P3 = None if P3 is None else np.asarray(P3, dtype=np.float64).reshape(3, 4)
        except ValueError as e:
            raise CalibrationError(f"calibration matrices have wrong sizes: {e}") from e
        self.validate()
        self._R0_4 = _hom4(self.R0_rect)
        self._lidar_to_rect_4 = self._R0_4 @ self.Tr_velo_to_cam
        self._rect_to_lidar_4 = np.linalg.inv(self._lidar_to_rect_4)

    # ------------------------------------------------------------------ io
    @classmethod
    def from_file(cls, path: str | Path) -> "KittiCalibration":
        path = Path(path)
        if not path.is_file():
            raise CalibrationError(f"calibration file not found: {path}")
        vals = {}
        for line in path.read_text().splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            try:
                vals[k.strip()] = np.array([float(x) for x in v.split()], dtype=np.float64)
            except ValueError as e:
                raise CalibrationError(f"{path}: cannot parse line for '{k}'") from e
        for key in ("P2", "R0_rect", "Tr_velo_to_cam"):
            if key not in vals:
                raise CalibrationError(f"{path}: missing entry '{key}'")
        return cls(vals["P2"], vals["R0_rect"], vals["Tr_velo_to_cam"], vals.get("P3"))

    def to_text(self) -> str:
        """Serialise in KITTI format (used by tests / synthetic data)."""
        f = lambda m: " ".join(f"{x:.12e}" for x in np.asarray(m).reshape(-1))
        return (f"P2: {f(self.P2)}\nR0_rect: {f(self.R0_rect)}\n"
                f"Tr_velo_to_cam: {f(self.Tr_velo_to_cam[:3])}\n")

    # ------------------------------------------------------------ validation
    def validate(self) -> None:
        for name, m in (("P2", self.P2), ("R0_rect", self.R0_rect), ("Tr_velo_to_cam", self.Tr_velo_to_cam)):
            if not np.all(np.isfinite(m)):
                raise CalibrationError(f"{name} contains NaN/inf")
        for name, R in (("R0_rect", self.R0_rect), ("Tr_velo_to_cam rotation", self.Tr_velo_to_cam[:3, :3])):
            if not np.allclose(R @ R.T, np.eye(3), atol=1e-2) or abs(np.linalg.det(R) - 1) > 1e-2:
                raise CalibrationError(f"{name} is not a proper rotation matrix")
        if self.P2[0, 0] <= 0 or self.P2[1, 1] <= 0:
            raise CalibrationError("focal lengths in P2 must be positive")
        if not np.allclose(self.P2[2, :3], [0, 0, 1], atol=1e-6):
            raise CalibrationError("third row of P2 should start with [0, 0, 1]")

    # ------------------------------------------------------------ intrinsics
    @property
    def K(self) -> np.ndarray:
        return self.P2[:, :3]

    fx = property(lambda s: s.P2[0, 0])
    fy = property(lambda s: s.P2[1, 1])
    cx = property(lambda s: s.P2[0, 2])
    cy = property(lambda s: s.P2[1, 2])

    # ------------------------------------------------------------ transforms
    @property
    def lidar_to_rect_matrix(self) -> np.ndarray:
        return self._lidar_to_rect_4.copy()

    @property
    def lidar2img(self) -> np.ndarray:
        """3x4 matrix mapping homogeneous LiDAR points to ``[u*d, v*d, d]``."""
        return self.P2 @ self._lidar_to_rect_4

    def lidar_to_rect(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        return (_to_homogeneous(pts) @ self._lidar_to_rect_4.T)[:, :3]

    def rect_to_lidar(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        return (_to_homogeneous(pts) @ self._rect_to_lidar_4.T)[:, :3]

    def rect_to_image(self, pts_rect: np.ndarray):
        """Returns ``(uv (N,2), depth (N,))``. Points with depth<=0 are behind the camera."""
        pts_rect = np.asarray(pts_rect, dtype=np.float64).reshape(-1, 3)
        uvw = _to_homogeneous(pts_rect) @ self.P2.T
        depth = uvw[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = uvw[:, :2] / depth[:, None]
        return uv, depth

    def lidar_to_image(self, pts_lidar: np.ndarray):
        return self.rect_to_image(self.lidar_to_rect(pts_lidar))

    def lidar_rotation_to_rect(self) -> np.ndarray:
        return self._lidar_to_rect_4[:3, :3].copy()
