"""Run a trained detector over a dataset split and compute metrics, timing, parameters and memory.

``evaluate_predictions`` is torch-free; ``predict_dataset`` / ``evaluate_model`` need PyTorch.
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
from ..detection.postprocessing import decode_detections
from .metrics import evaluate_all, precision_recall_at_score


def collect_ground_truth(dataset) -> list[dict]:
    return [dataset.get_gt(i) for i in range(len(dataset))]


def evaluate_predictions(preds, gts, classes, distance_ranges=None, score_thr_pr=0.3) -> dict:
    res = dict(overall=evaluate_all(preds, gts, classes))
    res["precision_recall@score%.2f" % score_thr_pr] = {
        c: precision_recall_at_score(preds, gts, c, i, score_thr_pr) for i, c in enumerate(classes)}
    if distance_ranges:
        res["by_distance"] = {f"{lo}-{hi}m": evaluate_all(preds, gts, classes, modes=("3d",), difficulties=(1,), distance_range=(lo, hi))
                              for lo, hi in distance_ranges}
    return res


def count_parameters(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return dict(total=total, trainable=train, megabytes_fp32=round(total * 4 / 1e6, 2))


def predict_dataset(model, dataset, grid, device, batch_size=4, num_workers=0, score_thr=0.05, topk=100, nms_iou=0.5):
    import torch
    from torch.utils.data import DataLoader
    from ..data.collate import kitti_collate, move_to_device
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=kitti_collate)
    model.eval()
    preds, t_model, n = [], 0.0, 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for batch in loader:
            batch = move_to_device(batch, device)
            if device.type == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(batch)
            if device.type == "cuda": torch.cuda.synchronize()
            t_model += time.perf_counter() - t0
            hm = torch.sigmoid(out["heatmap"]).float().cpu().numpy()
            reg = out["reg"].float().cpu().numpy()
            for b in range(hm.shape[0]):
                preds.append(decode_detections(hm[b], reg[b], grid, score_thr, topk, nms_iou))
            n += hm.shape[0]
    stats = dict(model_ms_per_frame=1000 * t_model / max(n, 1), frames=n)
    if device.type == "cuda":
        stats["peak_gpu_mem_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
    return preds, stats


def evaluate_model(model, dataset, grid, device, out_json: str | Path | None = None, distance_ranges=((0, 20), (20, 40), (40, 70)),
                   **kw) -> dict:
    preds, stats = predict_dataset(model, dataset, grid, device, **{k: v for k, v in kw.items() if k in
                                   ("batch_size", "num_workers", "score_thr", "topk", "nms_iou")})
    gts = collect_ground_truth(dataset)
    res = evaluate_predictions(preds, gts, dataset.classes, distance_ranges)
    res["efficiency"] = {**stats, **count_parameters(model)}
    res["protocol"] = "simplified KITTI-style R40 AP (see src/evaluation/metrics.py); not the official devkit"
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(res, indent=2, default=float))
    return res
