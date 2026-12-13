"""3D / BEV Average Precision (KITTI-style, R40) -- a *simplified re-implementation*.

Follows the logic of the official KITTI devkit (class-specific IoU thresholds 0.7/0.5/0.5, Easy/Moderate/Hard
difficulty from 2D height, occlusion and truncation, 40 recall positions, ignored 'neighbour' classes) but is
NOT the official evaluation code. Known simplifications:
  * predicted boxes are not filtered by their projected 2D height (the devkit ignores small detections);
  * BEV/3D IoU use LiDAR-frame boxes with exact rotated-polygon intersection (devkit uses camera-frame boxes);
  * DontCare regions are not used.
Numbers are therefore comparable *between the models in this repository*, not directly with the public
KITTI leaderboard. For leaderboard-grade numbers export predictions in KITTI format and run the official
devkit / server.
"""
from __future__ import annotations
import numpy as np
from ..detection.box_utils import bev_iou_matrix, iou3d_matrix

IOU_THRESHOLDS = {"Car": 0.7, "Pedestrian": 0.5, "Cyclist": 0.5}
IGNORED_NEIGHBOURS = {"Car": ("Van",), "Pedestrian": ("Person_sitting",), "Cyclist": ()}
DIFFICULTY_NAMES = {0: "Easy", 1: "Moderate", 2: "Hard"}


def _ap_r40(tp_fp_scores: list, n_gt: int, n_recall: int = 40) -> tuple[float, np.ndarray, np.ndarray]:
    if n_gt == 0:
        return float("nan"), np.zeros(0), np.zeros(0)
    if not tp_fp_scores:
        return 0.0, np.zeros(0), np.zeros(0)
    arr = np.array(tp_fp_scores)
    arr = arr[np.argsort(-arr[:, 0], kind="stable")]
    tp = np.cumsum(arr[:, 1] == 1)
    fp = np.cumsum(arr[:, 1] == 0)
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1)
    ap = 0.0
    for r in np.linspace(1.0 / n_recall, 1.0, n_recall):
        m = precision[recall >= r]
        ap += (m.max() if len(m) else 0.0)
    return 100.0 * ap / n_recall, precision, recall


def evaluate_class(preds: list[dict], gts: list[dict], cls_name: str, cls_idx: int, mode: str = "3d",
                   difficulty: int = 1, iou_thr: float | None = None, distance_range=None) -> dict:
    """Average precision for one class / one difficulty / one IoU type.

    preds[i]: dict(boxes (N,7), scores (N,), labels (N,)) ; gts[i]: dict(gt_boxes, gt_names, gt_difficulty).
    distance_range=(lo, hi): GT/detections whose BEV centre distance lies outside are ignored (Experiment E).
    """
    thr = IOU_THRESHOLDS[cls_name] if iou_thr is None else iou_thr
    iou_fn = iou3d_matrix if mode == "3d" else bev_iou_matrix
    records, n_valid = [], 0
    dist = lambda b: np.hypot(b[:, 0], b[:, 1])
    for p, g in zip(preds, gts):
        names = np.asarray(g["gt_names"])
        gb = np.asarray(g["gt_boxes"]).reshape(-1, 7)
        diff = np.asarray(g["gt_difficulty"])
        in_class = names == cls_name
        neighbour = np.isin(names, IGNORED_NEIGHBOURS[cls_name])
        relevant = in_class | neighbour
        valid = in_class & (diff >= 0) & (diff <= difficulty)
        if distance_range is not None and len(gb):
            d = dist(gb)
            valid &= (d >= distance_range[0]) & (d < distance_range[1])
        gb_r, valid_r = gb[relevant], valid[relevant]
        n_valid += int(valid_r.sum())
        sel = np.asarray(p["labels"]) == cls_idx
        db, ds = np.asarray(p["boxes"]).reshape(-1, 7)[sel], np.asarray(p["scores"])[sel]
        if len(db) == 0:
            continue
        order = np.argsort(-ds)
        db, ds = db[order], ds[order]
        ious = iou_fn(db, gb_r) if len(gb_r) else np.zeros((len(db), 0))
        taken = np.zeros(len(gb_r), dtype=bool)
        det_out_of_range = np.zeros(len(db), dtype=bool)
        if distance_range is not None:
            dd = dist(db)
            det_out_of_range = (dd < distance_range[0]) | (dd >= distance_range[1])
        for i in range(len(db)):
            cand = np.where(valid_r & ~taken, ious[i], -1.0) if len(gb_r) else np.array([])
            if len(cand) and cand.max() >= thr:
                j = int(cand.argmax()); taken[j] = True
                records.append((ds[i], 1))
                continue
            ign = np.where(~valid_r, ious[i], -1.0) if len(gb_r) else np.array([])
            if (len(ign) and ign.max() >= thr) or det_out_of_range[i]:
                continue  # matched an ignored GT or outside the evaluated range -> neither TP nor FP
            records.append((ds[i], 0))
    ap, prec, rec = _ap_r40(records, n_valid)
    return dict(ap=ap, n_gt=n_valid, n_det=len(records), precision=prec, recall=rec)


def evaluate_all(preds, gts, classes=("Car", "Pedestrian", "Cyclist"), modes=("bev", "3d"), difficulties=(0, 1, 2),
                 distance_range=None) -> dict:
    """Nested dict result[mode][class][difficulty_name] = AP (percent) plus mAP per mode/difficulty."""
    out = {}
    for mode in modes:
        out[mode] = {}
        for ci, cn in enumerate(classes):
            out[mode][cn] = {}
            for d in difficulties:
                r = evaluate_class(preds, gts, cn, ci, mode, d, distance_range=distance_range)
                out[mode][cn][DIFFICULTY_NAMES[d]] = None if np.isnan(r["ap"]) else round(r["ap"], 3)
                out[mode][cn][DIFFICULTY_NAMES[d] + "_n_gt"] = r["n_gt"]
        out[mode]["mAP"] = {}
        for d in difficulties:
            vals = [out[mode][cn][DIFFICULTY_NAMES[d]] for cn in classes if out[mode][cn][DIFFICULTY_NAMES[d]] is not None]
            out[mode]["mAP"][DIFFICULTY_NAMES[d]] = round(float(np.mean(vals)), 3) if vals else None
    return out


def precision_recall_at_score(preds, gts, cls_name, cls_idx, score_thr=0.3, mode="3d", difficulty=1) -> dict:
    """Operating-point precision/recall: keep only detections with score >= score_thr."""
    filt = [dict(boxes=p["boxes"][np.asarray(p["scores"]) >= score_thr], scores=np.asarray(p["scores"])[np.asarray(p["scores"]) >= score_thr],
                 labels=np.asarray(p["labels"])[np.asarray(p["scores"]) >= score_thr]) for p in preds]
    r = evaluate_class(filt, gts, cls_name, cls_idx, mode, difficulty)
    if len(r["recall"]) == 0:
        return dict(precision=0.0, recall=0.0, n_gt=r["n_gt"])
    return dict(precision=float(r["precision"][-1]), recall=float(r["recall"][-1]), n_gt=r["n_gt"])
