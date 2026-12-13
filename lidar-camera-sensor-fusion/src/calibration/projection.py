"""LiDAR -> image projection with validity, depth and boundary checks."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .calibration import KittiCalibration


@dataclass
class ProjectionResult:
    uv: np.ndarray      # (N,2) pixel coordinates (NaN where depth<=0)
    depth: np.ndarray   # (N,) distance along the camera optical axis (metres)
    mask: np.ndarray    # (N,) True if in front of camera AND inside the image


def project_points(points_xyz: np.ndarray, matrix: np.ndarray, image_hw, min_depth: float = 0.1) -> ProjectionResult:
    """Project LiDAR points with a 3x4 ``lidar2img`` matrix (possibly adapted to a resized image).

    ``matrix`` must already include any image resize/pad transform (see
    ``CameraPreprocessor``): ``matrix_aug = T @ lidar2img`` with T a 3x3 pixel transform.
    """
    pts = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
    matrix = np.asarray(matrix, dtype=np.float64).reshape(3, 4)
    h = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
    uvd = h @ matrix.T
    depth = uvd[:, 2]
    in_front = depth > min_depth
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = uvd[:, :2] / depth[:, None]
    uv[~in_front] = np.nan
    H, W = image_hw
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    return ProjectionResult(uv=uv, depth=depth, mask=in_front & inside)


def project_lidar_to_image(points_xyz, calib: KittiCalibration, image_hw, min_depth: float = 0.1) -> ProjectionResult:
    return project_points(points_xyz, calib.lidar2img, image_hw, min_depth)


def depth_consistency_error(points_xyz: np.ndarray, calib: KittiCalibration) -> float:
    """Max |depth from P2 - (z_rect + P2[2,3])|. Must be ~0: the two routes to depth must agree."""
    rect = calib.lidar_to_rect(points_xyz)
    _, depth = calib.rect_to_image(rect)
    expected = rect[:, 2] + calib.P2[2, 3]
    return float(np.max(np.abs(depth - expected))) if len(depth) else 0.0


def boxes_to_image_bboxes(corners: np.ndarray, matrix: np.ndarray, image_hw=None, min_depth: float = 0.1):
    """2D axis-aligned hull of projected 3D box corners.

    corners (N,8,3) in LiDAR frame. Returns ``(bboxes (N,4) x1,y1,x2,y2, valid (N,))``.
    Corners behind the camera are discarded (an approximation of proper frustum clipping).
    """
    N = corners.shape[0]
    out = np.full((N, 4), np.nan)
    valid = np.zeros(N, dtype=bool)
    for i in range(N):
        r = project_points(corners[i], matrix, image_hw or (1e9, 1e9), min_depth)
        ok = r.depth > min_depth
        if ok.sum() == 0:
            continue
        uv = r.uv[ok]
        out[i] = [uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()]
        valid[i] = True
    if image_hw is not None:
        H, W = image_hw
        out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, W - 1)
        out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, H - 1)
    return out, valid


def bbox2d_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0
