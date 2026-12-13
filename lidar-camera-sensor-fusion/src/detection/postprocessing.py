"""Decode network outputs into 3D boxes (NumPy; runs on CPU after the network)."""
from __future__ import annotations
import numpy as np
from scipy.ndimage import maximum_filter
from ..preprocessing.point_cloud_utils import BEVGrid
from .box_utils import nms_bev


def decode_detections(heatmap_prob: np.ndarray, reg: np.ndarray, grid: BEVGrid, score_thr: float = 0.1,
                      topk: int = 100, nms_iou: float | None = 0.5, peak_kernel: int = 3) -> dict:
    """heatmap_prob (C,H,W) in [0,1]; reg (8,H,W) raw regression -> dict(boxes (N,7), scores, labels).

    1. Peak extraction: a cell is a candidate only if it is the max of its kxk neighbourhood
       (this replaces most of classical NMS in centre-based detectors).
    2. Keep the top-k above ``score_thr`` and decode (cell + offset) -> metric centre, exp() -> sizes,
       atan2(sin,cos) -> yaw.
    3. Optional class-wise rotated BEV NMS to remove residual duplicates.
    """
    C, H, W = heatmap_prob.shape
    peaks = heatmap_prob * (heatmap_prob == maximum_filter(heatmap_prob, size=(1, peak_kernel, peak_kernel), mode="constant"))
    flat = peaks.reshape(-1)
    idx = np.argsort(-flat)[:topk]
    idx = idx[flat[idx] >= score_thr]
    if len(idx) == 0:
        return dict(boxes=np.zeros((0, 7)), scores=np.zeros(0), labels=np.zeros(0, dtype=np.int64))
    cls, rem = idx // (H * W), idx % (H * W)
    ci, cj = rem // W, rem % W
    r = reg[:, ci, cj]  # (8,N)
    cs = grid.cell_size
    x = grid.point_cloud_range[0] + (ci + np.clip(r[0], 0, 1)) * cs
    y = grid.point_cloud_range[1] + (cj + np.clip(r[1], 0, 1)) * cs
    dims = np.exp(np.clip(r[3:6], -3, 3))
    yaw = np.arctan2(r[6], r[7])
    boxes = np.stack([x, y, r[2], dims[0], dims[1], dims[2], yaw], axis=1)
    scores, labels = flat[idx], cls.astype(np.int64)
    if nms_iou is not None and len(boxes) > 1:
        keep = []
        for c in np.unique(labels):
            sel = np.nonzero(labels == c)[0]
            keep.extend(sel[nms_bev(boxes[sel], scores[sel], nms_iou)])
        keep = np.array(sorted(keep, key=lambda k: -scores[k]), dtype=np.int64)
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    return dict(boxes=boxes, scores=scores, labels=labels)
