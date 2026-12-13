"""3D box geometry (LiDAR frame: x forward, y left, z up).

Box format everywhere: ``(x, y, z, l, w, h, yaw)`` with (x,y,z) the *geometric centre*,
``l`` along the heading direction, ``w`` across, ``h`` vertical, ``yaw`` about +z (rad).
"""
from __future__ import annotations
import numpy as np

_SX = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * 0.5
_SY = np.array([1, -1, -1, 1, 1, -1, -1, 1]) * 0.5
_SZ = np.array([-1, -1, -1, -1, 1, 1, 1, 1]) * 0.5


def normalize_angle(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def boxes_to_corners(boxes) -> np.ndarray:
    """(N,7) -> (N,8,3). Corners 0-3 bottom face, 4-7 top face."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
    x, y, z, l, w, h, yaw = b.T
    lx, ly, lz = l[:, None] * _SX, w[:, None] * _SY, h[:, None] * _SZ
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    X = c * lx - s * ly + x[:, None]
    Y = s * lx + c * ly + y[:, None]
    Z = lz + z[:, None]
    return np.stack([X, Y, Z], axis=-1)


def validate_boxes(boxes) -> np.ndarray:
    """Boolean mask of finite boxes with strictly positive dimensions."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
    return np.isfinite(b).all(axis=1) & (b[:, 3:6] > 0).all(axis=1)


# ------------------------------------------------------------------ polygons
def _poly_area(p: np.ndarray) -> float:
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _ccw(p: np.ndarray) -> np.ndarray:
    return p if _poly_area(p) >= 0 else p[::-1]


def _clip_polygon(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman clipping of a convex ``subject`` by a convex CCW ``clip``."""
    out = [tuple(p) for p in subject]
    for i in range(len(clip)):
        a, b = clip[i], clip[(i + 1) % len(clip)]
        inp, out = out, []
        if not inp:
            break
        ab = b - a
        inside = lambda p: ab[0] * (p[1] - a[1]) - ab[1] * (p[0] - a[0]) >= -1e-12
        s = inp[-1]
        for e in inp:
            if inside(e):
                if not inside(s):
                    out.append(_intersect(s, e, a, b))
                out.append(e)
            elif inside(s):
                out.append(_intersect(s, e, a, b))
            s = e
    return np.array(out, dtype=np.float64).reshape(-1, 2)


def _intersect(s, e, a, b):
    s, e, a, b = map(np.asarray, (s, e, a, b))
    d1, d2 = e - s, b - a
    denom = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(denom) < 1e-12:
        return tuple(e)
    t = ((a[0] - s[0]) * d2[1] - (a[1] - s[1]) * d2[0]) / denom
    return tuple(s + t * d1)


def _bev_polys(boxes: np.ndarray):
    c = boxes_to_corners(boxes)[:, [0, 3, 2, 1], :2]  # reorder to CCW
    return [_ccw(p) for p in c]


def _pair_intersections(a: np.ndarray, b: np.ndarray):
    """Yield (i, j, bev_inter_area) for box pairs whose circumscribed circles overlap."""
    pa, pb = _bev_polys(a), _bev_polys(b)
    ra = 0.5 * np.hypot(a[:, 3], a[:, 4])
    rb = 0.5 * np.hypot(b[:, 3], b[:, 4])
    for i in range(len(a)):
        d = np.hypot(b[:, 0] - a[i, 0], b[:, 1] - a[i, 1])
        for j in np.nonzero(d < ra[i] + rb)[0]:
            inter = _clip_polygon(pa[i], pb[j])
            yield i, j, abs(_poly_area(inter))


def bev_iou_matrix(a, b) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64).reshape(-1, 7)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 7)
    iou = np.zeros((len(a), len(b)))
    if len(a) == 0 or len(b) == 0:
        return iou
    area_a, area_b = a[:, 3] * a[:, 4], b[:, 3] * b[:, 4]
    for i, j, inter in _pair_intersections(a, b):
        iou[i, j] = inter / max(area_a[i] + area_b[j] - inter, 1e-9)
    return iou


def iou3d_matrix(a, b) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64).reshape(-1, 7)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 7)
    iou = np.zeros((len(a), len(b)))
    if len(a) == 0 or len(b) == 0:
        return iou
    va, vb = a[:, 3] * a[:, 4] * a[:, 5], b[:, 3] * b[:, 4] * b[:, 5]
    for i, j, inter in _pair_intersections(a, b):
        zov = min(a[i, 2] + a[i, 5] / 2, b[j, 2] + b[j, 5] / 2) - max(a[i, 2] - a[i, 5] / 2, b[j, 2] - b[j, 5] / 2)
        if zov <= 0:
            continue
        vi = inter * zov
        iou[i, j] = vi / max(va[i] + vb[j] - vi, 1e-9)
    return iou


def nms_bev(boxes, scores, iou_thr: float = 0.5) -> np.ndarray:
    """Greedy rotated-BEV NMS. Returns indices of kept boxes (highest score first)."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
    order = np.argsort(-np.asarray(scores))
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        ious = bev_iou_matrix(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thr]
    return np.array(keep, dtype=np.int64)


# ------------------------------------------------- KITTI camera <-> LiDAR boxes
def kitti_cam_box_to_lidar(loc_cam, h, w, l, ry, calib) -> np.ndarray:
    """KITTI label (location = bottom-centre in rectified camera frame, rotation_y) -> lidar box."""
    loc = np.asarray(loc_cam, dtype=np.float64)
    centre_rect = loc + np.array([0.0, -h / 2.0, 0.0])      # y axis points down
    centre = calib.rect_to_lidar(centre_rect[None])[0]
    d_rect = np.array([np.cos(ry), 0.0, -np.sin(ry)])        # heading in camera frame
    d = np.linalg.inv(calib.lidar_rotation_to_rect()) @ d_rect
    yaw = float(np.arctan2(d[1], d[0]))
    return np.array([*centre, l, w, h, yaw])


def lidar_box_to_kitti_cam(box, calib) -> dict:
    x, y, z, l, w, h, yaw = [float(v) for v in box]
    c_rect = calib.lidar_to_rect(np.array([[x, y, z]]))[0]
    loc = c_rect + np.array([0.0, h / 2.0, 0.0])
    d = calib.lidar_rotation_to_rect() @ np.array([np.cos(yaw), np.sin(yaw), 0.0])
    ry = float(np.arctan2(-d[2], d[0]))
    return dict(h=h, w=w, l=l, loc=loc, ry=ry, alpha=float(normalize_angle(ry - np.arctan2(loc[0], loc[2]))))


def kitti_label_corners_rect(loc, h, w, l, ry) -> np.ndarray:
    """(8,3) corners of a KITTI label box in the *rectified camera* frame (no LiDAR involved).

    Used to check a label against the intrinsics P2 independently of Tr_velo_to_cam.
    """
    x = np.array([l, l, -l, -l, l, l, -l, -l]) / 2
    y = np.array([0, 0, 0, 0, -h, -h, -h, -h], dtype=float)
    z = np.array([w, -w, -w, w, w, -w, -w, w]) / 2
    c, s = np.cos(ry), np.sin(ry)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return (R @ np.stack([x, y, z])).T + np.asarray(loc, dtype=float)
