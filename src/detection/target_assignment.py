"""Ground-truth -> training targets for the centre-based BEV detector (CenterNet / CenterPoint style).

For every GT box we find the BEV cell containing its centre and
  * draw a 2D Gaussian into that class' heatmap (peak = 1 at the centre cell),
  * store a regression vector at that cell index:
        [dx, dy, z, log l, log w, log h, sin(yaw), cos(yaw)]
    where (dx,dy) in [0,1) is the sub-cell offset of the centre.
Target assignment is therefore "one positive cell per object" (no anchors, no IoU matching).
"""
from __future__ import annotations
import numpy as np
from ..preprocessing.point_cloud_utils import BEVGrid

REG_DIM = 8


def gaussian_radius(height: float, width: float, min_overlap: float = 0.7) -> float:
    """CenterNet radius so a box shifted by <=radius still has IoU >= min_overlap."""
    a1 = 1; b1 = height + width; c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + np.sqrt(max(b1 ** 2 - 4 * a1 * c1, 0))) / 2
    a2 = 4; b2 = 2 * (height + width); c2 = (1 - min_overlap) * width * height
    r2 = (b2 + np.sqrt(max(b2 ** 2 - 4 * a2 * c2, 0))) / 2
    a3 = 4 * min_overlap; b3 = -2 * min_overlap * (height + width); c3 = (min_overlap - 1) * width * height
    r3 = (b3 + np.sqrt(max(b3 ** 2 - 4 * a3 * c3, 0))) / 2
    return min(r1, r2, r3)


def draw_gaussian(heatmap: np.ndarray, centre_ij, radius: int) -> None:
    i, j = centre_ij
    d = 2 * radius + 1
    sigma = d / 6
    ys, xs = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    g = np.exp(-(xs * xs + ys * ys) / (2 * sigma * sigma))
    H, W = heatmap.shape
    top, bottom = min(i, radius), min(H - i, radius + 1)
    left, right = min(j, radius), min(W - j, radius + 1)
    patch = heatmap[i - top:i + bottom, j - left:j + right]
    gp = g[radius - top:radius + bottom, radius - left:radius + right]
    np.maximum(patch, gp, out=patch)


def build_targets(boxes: np.ndarray, labels: np.ndarray, grid: BEVGrid, num_classes: int, max_objs: int = 64,
                  min_radius: int = 1) -> dict:
    H, W = grid.bev_shape
    heatmap = np.zeros((num_classes, H, W), dtype=np.float32)
    ind = np.zeros(max_objs, dtype=np.int64)
    mask = np.zeros(max_objs, dtype=np.float32)
    reg = np.zeros((max_objs, REG_DIM), dtype=np.float32)
    k = 0
    for box, lab in zip(np.asarray(boxes, dtype=np.float64).reshape(-1, 7), labels):
        if lab < 0 or k >= max_objs:
            continue
        cf = grid.xy_to_cell_float(box[:2])
        i, j = int(np.floor(cf[0])), int(np.floor(cf[1]))
        if not (0 <= i < H and 0 <= j < W):
            continue  # centre outside the detection range
        r = max(min_radius, int(gaussian_radius(box[3] / grid.cell_size, box[4] / grid.cell_size)))
        draw_gaussian(heatmap[lab], (i, j), r)
        heatmap[lab, i, j] = 1.0
        ind[k] = i * W + j
        mask[k] = 1.0
        reg[k] = [cf[0] - i, cf[1] - j, box[2], np.log(box[3]), np.log(box[4]), np.log(box[5]),
                  np.sin(box[6]), np.cos(box[6])]
        k += 1
    return dict(heatmap=heatmap, ind=ind, mask=mask, reg=reg)


def dense_reg_from_targets(targets: dict, grid: BEVGrid) -> np.ndarray:
    """Scatter sparse regression targets into a dense (8,H,W) map (used in tests / oracle decoding)."""
    H, W = grid.bev_shape
    dense = np.zeros((REG_DIM, H * W), dtype=np.float32)
    for n in np.nonzero(targets["mask"])[0]:
        dense[:, targets["ind"][n]] = targets["reg"][n]
    return dense.reshape(REG_DIM, H, W)
