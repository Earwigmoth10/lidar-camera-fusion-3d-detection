"""Synthetic KITTI-format data for UNIT/INTEGRATION TESTS ONLY.

!! Everything here is generated. Results obtained from it are never reported as experimental results. !!
The calibration numbers are typical of a KITTI camera 2 rig and are used only so that tests exercise
realistic magnitudes.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image
from src.calibration.calibration import KittiCalibration
from src.detection.box_utils import boxes_to_corners, lidar_box_to_kitti_cam
from src.calibration.projection import boxes_to_image_bboxes

# lidar (x fwd, y left, z up) -> camera (x right, y down, z fwd) axis permutation + small offsets
_TR = np.array([[0, -1, 0, -0.004], [0, 0, -1, -0.07], [1, 0, 0, -0.27]], dtype=float)
_P2 = np.array([[721.5377, 0, 609.5593, 44.85728], [0, 721.5377, 172.854, 0.2163791], [0, 0, 1, 0.002745884]])


def make_calibration() -> KittiCalibration:
    return KittiCalibration(_P2, np.eye(3), _TR)


def make_scene(rng, n_boxes=3):
    boxes = []
    for _ in range(n_boxes):
        x, y = rng.uniform(8, 45), rng.uniform(-8, 8)
        boxes.append([x, y, -1.0 + 0.8, 3.9, 1.6, 1.56, rng.uniform(-np.pi, np.pi)])
    boxes = np.array(boxes)
    pts = []
    for b in boxes:  # LiDAR-like points on box surfaces + ground
        c = boxes_to_corners(b[None])[0]
        u = rng.random((150, 3))
        pts.append(c[0] + u[:, :1] * (c[3] - c[0]) + u[:, 1:2] * (c[1] - c[0]) + u[:, 2:3] * (c[4] - c[0]))
    ground = np.c_[rng.uniform(0, 60, 6000), rng.uniform(-20, 20, 6000), -1.73 + rng.normal(0, 0.02, 6000)]
    pts = np.vstack(pts + [ground])
    pts = np.c_[pts, rng.random(len(pts))].astype(np.float32)
    return boxes, pts


def write_fake_kitti(root: Path, n_frames=4, seed=0, split="training"):
    rng = np.random.default_rng(seed)
    root = Path(root) / split
    for sub in ("image_2", "velodyne", "calib", "label_2"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    calib = make_calibration()
    all_boxes = {}
    for i in range(n_frames):
        fid = f"{i:06d}"
        boxes, pts = make_scene(rng)
        all_boxes[fid] = boxes
        Image.fromarray(rng.integers(0, 255, (375, 1242, 3), dtype=np.uint8)).save(root / "image_2" / f"{fid}.png")
        pts.tofile(root / "velodyne" / f"{fid}.bin")
        (root / "calib" / f"{fid}.txt").write_text(calib.to_text())
        bb, ok = boxes_to_image_bboxes(boxes_to_corners(boxes), calib.lidar2img, (375, 1242))
        lines = []
        for b, box2d, v in zip(boxes, bb, ok):
            k = lidar_box_to_kitti_cam(b, calib)
            if not v: box2d = [0, 0, 1, 1]
            lines.append("Car 0.00 0 {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f}".format(
                k["alpha"], *box2d, k["h"], k["w"], k["l"], *k["loc"], k["ry"]))
        lines.append("DontCare -1 -1 -10 0 0 10 10 -1 -1 -1 -1000 -1000 -1000 -10")
        (root / "label_2" / f"{fid}.txt").write_text("\n".join(lines) + "\n")
    return all_boxes
