"""Matplotlib visualisations (headless-safe; no Open3D dependency)."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ..detection.box_utils import boxes_to_corners
from ..calibration.projection import project_points

CLASS_COLORS = {0: "#e41a1c", 1: "#377eb8", 2: "#4daf4a", -1: "#999999"}
_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def _save(fig, path):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)


def plot_projection_overlay(image_rgb, uv, depth, mask, path=None, title="LiDAR points projected on image (colour = depth)", max_depth=70.0):
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.imshow(image_rgb)
    sc = ax.scatter(uv[mask, 0], uv[mask, 1], c=np.clip(depth[mask], 0, max_depth), s=2, cmap="turbo", vmin=0, vmax=max_depth)
    fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.01, label="depth (m)")
    ax.set_title(f"{title}  [{int(mask.sum())} points visible]"); ax.axis("off")
    _save(fig, path); return fig


def draw_boxes_on_image(ax, boxes, matrix, labels=None, scores=None, color=None, image_hw=None, lw=1.5, linestyle="-"):
    corners = boxes_to_corners(boxes)
    for i, c in enumerate(corners):
        r = project_points(c, matrix, image_hw or (1e9, 1e9))
        if (r.depth <= 0.1).any():
            continue
        col = color or CLASS_COLORS.get(int(labels[i]) if labels is not None else 0, "w")
        for a, b in _EDGES:
            ax.plot(r.uv[[a, b], 0], r.uv[[a, b], 1], color=col, lw=lw, ls=linestyle)
        if scores is not None:
            ax.text(r.uv[:, 0].min(), r.uv[:, 1].min() - 2, f"{scores[i]:.2f}", color=col, fontsize=7)


def draw_boxes_bev(ax, boxes, labels=None, color=None, lw=1.5, linestyle="-"):
    for i, c in enumerate(boxes_to_corners(boxes)):
        poly = c[[0, 1, 2, 3, 0], :2]
        col = color or CLASS_COLORS.get(int(labels[i]) if labels is not None else 0, "k")
        ax.plot(poly[:, 1], poly[:, 0], color=col, lw=lw, ls=linestyle)  # plot y (left) horizontally, x (forward) up
        f = (c[0, :2] + c[1, :2]) / 2  # front edge midpoint marks heading
        m = c[:4, :2].mean(0)
        ax.plot([m[1], f[1]], [m[0], f[0]], color=col, lw=lw, ls=linestyle)


def plot_bev(points, gt_boxes=None, pred_boxes=None, gt_labels=None, pred_labels=None, pcr=(0, -40, -3, 70.4, 40, 1), path=None, title="Bird's-eye view"):
    fig, ax = plt.subplots(figsize=(6, 7.5))
    m = (points[:, 0] >= pcr[0]) & (points[:, 0] < pcr[3]) & (np.abs(points[:, 1]) < pcr[4])
    ax.scatter(points[m, 1], points[m, 0], c=points[m, 2], s=0.3, cmap="viridis")
    if gt_boxes is not None and len(gt_boxes):
        draw_boxes_bev(ax, gt_boxes, gt_labels, color="lime", linestyle="-", lw=1.2)
    if pred_boxes is not None and len(pred_boxes):
        draw_boxes_bev(ax, pred_boxes, pred_labels, linestyle="--", lw=1.2)
    ax.set_xlim(pcr[4], pcr[1]); ax.set_ylim(pcr[0], pcr[3]); ax.set_aspect("equal")
    ax.set_xlabel("y (left) [m]"); ax.set_ylabel("x (forward) [m]"); ax.set_title(title + "  (green=GT, dashed=prediction)")
    _save(fig, path); return fig


def plot_lidar_3d(points, boxes=None, labels=None, path=None, max_points=20000, title="LiDAR 3D view"):
    fig = plt.figure(figsize=(8, 6)); ax = fig.add_subplot(111, projection="3d")
    p = points[np.random.default_rng(0).choice(len(points), min(len(points), max_points), replace=False)]
    ax.scatter(p[:, 0], p[:, 1], p[:, 2], c=p[:, 2], s=0.2, cmap="viridis")
    if boxes is not None:
        for i, c in enumerate(boxes_to_corners(boxes)):
            for a, b in _EDGES:
                ax.plot(c[[a, b], 0], c[[a, b], 1], c[[a, b], 2], color=CLASS_COLORS.get(int(labels[i]) if labels is not None else 0, "r"))
    ax.set_xlim(0, 60); ax.set_ylim(-30, 30); ax.set_zlim(-3, 5); ax.set_title(title)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z"); ax.view_init(25, 200)
    _save(fig, path); return fig


def plot_prediction_panels(image_rgb, points, matrix, gt_boxes, gt_labels, pred, path=None, classes=("Car", "Pedestrian", "Cyclist")):
    """3-panel figure: camera view, BEV, 3D view -- GT vs prediction."""
    fig = plt.figure(figsize=(18, 5.5))
    ax1 = fig.add_subplot(1, 3, 1); ax1.imshow(image_rgb)
    if gt_boxes is not None and len(gt_boxes):
        draw_boxes_on_image(ax1, gt_boxes, matrix, color="lime", image_hw=image_rgb.shape[:2], lw=1.0)
    if len(pred["boxes"]):
        draw_boxes_on_image(ax1, pred["boxes"], matrix, pred["labels"], pred["scores"], image_hw=image_rgb.shape[:2], linestyle="--")
    ax1.set_title("Camera view (green = GT, dashed = prediction)"); ax1.axis("off")
    ax2 = fig.add_subplot(1, 3, 2)
    m = (points[:, 0] > 0) & (points[:, 0] < 70.4) & (np.abs(points[:, 1]) < 40)
    ax2.scatter(points[m, 1], points[m, 0], c=points[m, 2], s=0.3, cmap="viridis")
    if gt_boxes is not None and len(gt_boxes): draw_boxes_bev(ax2, gt_boxes, color="lime", lw=1.0)
    if len(pred["boxes"]): draw_boxes_bev(ax2, pred["boxes"], pred["labels"], linestyle="--")
    ax2.set_xlim(40, -40); ax2.set_ylim(0, 70.4); ax2.set_aspect("equal"); ax2.set_title("Bird's-eye view")
    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    p = points[m][::6]; ax3.scatter(p[:, 0], p[:, 1], p[:, 2], c=p[:, 2], s=0.2, cmap="viridis")
    for boxes, col in ((gt_boxes, "lime"), (pred["boxes"], None)):
        if boxes is None or not len(boxes): continue
        for i, c in enumerate(boxes_to_corners(boxes)):
            colr = col or CLASS_COLORS.get(int(pred["labels"][i]), "r")
            for a, b in _EDGES: ax3.plot(c[[a, b], 0], c[[a, b], 1], c[[a, b], 2], color=colr, lw=0.8)
    ax3.set_xlim(0, 60); ax3.set_ylim(-30, 30); ax3.set_zlim(-3, 5); ax3.view_init(25, 200); ax3.set_title("3D view")
    handles = [plt.Line2D([], [], color=CLASS_COLORS[i], label=c) for i, c in enumerate(classes)]
    ax1.legend(handles=handles, loc="lower right", fontsize=7)
    _save(fig, path); return fig
