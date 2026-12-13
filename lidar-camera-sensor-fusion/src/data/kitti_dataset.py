"""KITTI 3D Object Detection loader.

Expected layout (official download, see data/README.md)::

    <root>/training/{image_2,velodyne,calib,label_2}/<id>.{png,bin,txt,txt}
    <root>/testing/{image_2,velodyne,calib}/<id>...          (no public labels)

A sample is a plain dict of NumPy arrays. ``KittiDetectionDataset`` implements ``__len__``/``__getitem__``
so it works directly as a PyTorch map-style Dataset *without importing torch*.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from ..calibration.calibration import KittiCalibration, CalibrationError
from ..calibration.projection import bbox2d_iou
from ..detection.box_utils import kitti_cam_box_to_lidar, kitti_label_corners_rect, validate_boxes
from ..preprocessing.point_cloud_utils import points_in_boxes
from ..detection.target_assignment import build_targets
from ..preprocessing.camera_preprocessing import CameraPreprocessor, load_image_rgb, adapt_projection_matrix
from ..preprocessing.lidar_preprocessing import LidarPreprocessor, load_velodyne_bin, validate_point_cloud
from ..preprocessing.point_cloud_utils import BEVGrid
from .dataset import IntegrityReport
from .transforms import Degradation, degrade_image, degrade_points, global_augmentation

DEFAULT_CLASSES = ("Car", "Pedestrian", "Cyclist")


@dataclass
class KittiObject:
    name: str
    truncated: float
    occluded: int
    alpha: float
    bbox: np.ndarray       # (4,) x1,y1,x2,y2 in original image pixels
    h: float
    w: float
    l: float
    loc: np.ndarray        # (3,) bottom-centre, rectified camera frame
    ry: float
    score: float = 1.0

    @property
    def height2d(self) -> float:
        return float(self.bbox[3] - self.bbox[1])


def parse_label_file(path: str | Path) -> list[KittiObject]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"label file not found: {path}")
    objs = []
    for ln, line in enumerate(path.read_text().splitlines(), 1):
        f = line.split()
        if not f:
            continue
        if len(f) < 15:
            raise ValueError(f"{path}:{ln}: expected >=15 fields, got {len(f)}")
        objs.append(KittiObject(name=f[0], truncated=float(f[1]), occluded=int(float(f[2])), alpha=float(f[3]),
                                bbox=np.array(f[4:8], dtype=np.float64), h=float(f[8]), w=float(f[9]), l=float(f[10]),
                                loc=np.array(f[11:14], dtype=np.float64), ry=float(f[14]),
                                score=float(f[15]) if len(f) > 15 else 1.0))
    return objs


def kitti_difficulty(height2d: float, occluded: int, truncated: float) -> int:
    """0=Easy, 1=Moderate, 2=Hard, -1=harder than 'Hard' (ignored). Official KITTI thresholds."""
    if height2d >= 40 and occluded <= 0 and truncated <= 0.15:
        return 0
    if height2d >= 25 and occluded <= 1 and truncated <= 0.30:
        return 1
    if height2d >= 25 and occluded <= 2 and truncated <= 0.50:
        return 2
    return -1


def objects_to_gt(objs: list[KittiObject], calib: KittiCalibration, classes=DEFAULT_CLASSES) -> dict:
    """Convert label objects (DontCare removed) to LiDAR-frame boxes, class ids and difficulty."""
    objs = [o for o in objs if o.name != "DontCare"]
    boxes = np.array([kitti_cam_box_to_lidar(o.loc, o.h, o.w, o.l, o.ry, calib) for o in objs]).reshape(-1, 7)
    return dict(
        gt_boxes=boxes,
        gt_names=np.array([o.name for o in objs], dtype=object),
        gt_labels=np.array([classes.index(o.name) if o.name in classes else -1 for o in objs], dtype=np.int64),
        gt_difficulty=np.array([kitti_difficulty(o.height2d, o.occluded, o.truncated) for o in objs], dtype=np.int64),
        gt_bbox2d=np.array([o.bbox for o in objs]).reshape(-1, 4),
    )


def assemble_inputs(image_rgb, points, calib: KittiCalibration, camera_pre: CameraPreprocessor,
                    lidar_pre: LidarPreprocessor, rng=None, lidar2img=None) -> dict:
    """Shared by the dataset and the inference engine, so train and test preprocessing cannot diverge."""
    cam = camera_pre(image_rgb, rng)
    M = calib.lidar2img if lidar2img is None else lidar2img
    lid = lidar_pre(points, rng)
    return dict(image=cam["image"], image_transform=cam["transform"], image_valid_hw=cam["valid_hw"],
                lidar2img=adapt_projection_matrix(M, cam["transform"]).astype(np.float32), **lid)


class KittiDetectionDataset:
    def __init__(self, root, split="training", ids=None, classes=DEFAULT_CLASSES, camera_pre=None, lidar_pre=None,
                 grid: BEVGrid | None = None, training=False, require_labels=True, global_aug=False,
                 degradation: Degradation | None = None, max_objs=64, seed=0, subset: int | None = None):
        self.root = Path(root) / split
        self.classes = tuple(classes)
        self.grid = grid or (lidar_pre.grid if lidar_pre else BEVGrid())
        self.camera_pre = camera_pre or CameraPreprocessor()
        self.lidar_pre = lidar_pre or LidarPreprocessor(self.grid)
        self.training, self.require_labels, self.global_aug = training, require_labels, global_aug
        self.degradation = degradation or Degradation()
        self.max_objs, self.seed = max_objs, seed
        if ids is None:
            d = self.root / "image_2"
            if not d.is_dir():
                raise FileNotFoundError(f"{d} does not exist. Download KITTI (see data/README.md) and set data.root")
            ids = sorted(p.stem for p in d.glob("*.png"))
        self.ids = list(ids)[:subset] if subset else list(ids)
        self._epoch_rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.ids)

    def path(self, kind: str, fid: str) -> Path:
        sub, ext = dict(image=("image_2", "png"), lidar=("velodyne", "bin"), calib=("calib", "txt"), label=("label_2", "txt"))[kind]
        return self.root / sub / f"{fid}.{ext}"

    def get_raw(self, idx: int) -> dict:
        fid = self.ids[idx]
        calib = KittiCalibration.from_file(self.path("calib", fid))
        out = dict(sample_id=fid, image_rgb=load_image_rgb(self.path("image", fid)),
                   points=load_velodyne_bin(self.path("lidar", fid)), calib=calib)
        if self.require_labels:
            out["objects"] = parse_label_file(self.path("label", fid))
            out.update(objects_to_gt(out["objects"], calib, self.classes))
        return out

    def get_gt(self, idx: int) -> dict:
        """Labels + calibration only (no image / point-cloud IO). Used by the evaluator."""
        fid = self.ids[idx]
        calib = KittiCalibration.from_file(self.path("calib", fid))
        out = objects_to_gt(parse_label_file(self.path("label", fid)), calib, self.classes)
        out["sample_id"] = fid
        return out

    def __getitem__(self, idx: int) -> dict:
        raw = self.get_raw(idx)
        rng = np.random.default_rng((self.seed, idx, int(self._epoch_rng.integers(1 << 30)))) if self.training \
            else np.random.default_rng((self.seed, idx))
        points, img = raw["points"], raw["image_rgb"]
        M = raw["calib"].lidar2img
        boxes = raw.get("gt_boxes", np.zeros((0, 7)))
        if self.training and self.global_aug:
            points, boxes, M = global_augmentation(points, boxes, M, rng)
        if not self.degradation.is_identity():
            points = degrade_points(points, self.degradation, rng)
            img = degrade_image(img, self.degradation, rng)
        sample = assemble_inputs(img, points, raw["calib"], self.camera_pre, self.lidar_pre, rng, lidar2img=M)
        sample["sample_id"] = raw["sample_id"]
        sample["image_hw_original"] = img.shape[:2]
        sample["camera_available"] = not self.degradation.image_blackout
        sample["lidar_available"] = not self.degradation.lidar_blackout
        if self.require_labels:
            sample.update(gt_boxes=boxes.astype(np.float32), gt_labels=raw["gt_labels"], gt_names=raw["gt_names"],
                          gt_difficulty=raw["gt_difficulty"])
            sample["targets"] = build_targets(boxes, raw["gt_labels"], self.grid, len(self.classes), self.max_objs)
        return sample


def check_kitti_integrity(root, split="training", ids=None, deep=True, require_labels=True,
                          min_points=100, min_label_iou=0.5, min_frac_boxes_with_points=0.5,
                          points_check_max_range=40.0, min_points_in_box=5) -> IntegrityReport:
    """Verify file presence, readability, calibration sanity, box validity and cross-modal consistency.

    Two *independent* consistency checks (a check that re-uses the same calibration on both sides would be circular):
      1. label <-> intrinsics : project each label's camera-frame 3D box with P2 only and compare its 2D hull with
         the annotated 2D box (catches corrupted labels / wrong P2).
      2. label <-> LiDAR     : count real LiDAR points inside every ground-truth box (boxes are moved to the LiDAR
         frame with Tr_velo_to_cam). Near, un-occluded objects should contain points; if most boxes are empty the
         calibration extrinsics or the frame pairing is wrong.
    """
    root = Path(root) / split
    ds = KittiDetectionDataset(root.parent, split, ids=ids, require_labels=require_labels)
    rep = IntegrityReport(n_frames=len(ds.ids), missing=dict(image=[], lidar=[], calib=[], label=[]),
                          corrupted=dict(image=[], lidar=[], calib=[], label=[]))
    n_pts, n_boxes, ious, has_pts = [], 0, [], []
    kinds = ["image", "lidar", "calib"] + (["label"] if require_labels else [])
    for fid in ds.ids:
        present = True
        for k in kinds:
            if not ds.path(k, fid).is_file():
                rep.missing[k].append(fid); present = False
        if not present or not deep:
            continue
        try:
            img = load_image_rgb(ds.path("image", fid))
        except Exception as e:
            rep.corrupted["image"].append((fid, str(e))); continue
        try:
            pts = load_velodyne_bin(ds.path("lidar", fid))
            for pb in validate_point_cloud(pts, min_points):
                rep.inconsistent.append((fid, f"point cloud: {pb}"))
            n_pts.append(len(pts))
        except Exception as e:
            rep.corrupted["lidar"].append((fid, str(e))); continue
        try:
            calib = KittiCalibration.from_file(ds.path("calib", fid))
        except CalibrationError as e:
            rep.corrupted["calib"].append((fid, str(e))); continue
        if require_labels:
            try:
                objs = parse_label_file(ds.path("label", fid))
                gt = objects_to_gt(objs, calib, ds.classes)
            except Exception as e:
                rep.corrupted["label"].append((fid, str(e))); continue
            bad = ~validate_boxes(gt["gt_boxes"])
            if bad.any():
                rep.inconsistent.append((fid, f"{int(bad.sum())} invalid boxes (non-finite or non-positive size)"))
            if len(gt["gt_boxes"]):
                n_boxes += len(gt["gt_boxes"])
                objs_nd = [o for o in objs if o.name != "DontCare"]
                counts = points_in_boxes(pts[:, :3], gt["gt_boxes"])
                for i, o in enumerate(objs_nd):
                    if gt["gt_labels"][i] < 0 or gt["gt_difficulty"][i] < 0:
                        continue
                    uv, depth = calib.rect_to_image(kitti_label_corners_rect(o.loc, o.h, o.w, o.l, o.ry))  # P2 only
                    if (depth > 0.1).all():
                        ious.append(bbox2d_iou([uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()], o.bbox))
                    if gt["gt_difficulty"][i] <= 1 and np.hypot(*gt["gt_boxes"][i, :2]) <= points_check_max_range:
                        has_pts.append(counts[i] >= min_points_in_box)
    rep.stats["points/frame"] = f"mean {np.mean(n_pts):.0f} (min {min(n_pts)}, max {max(n_pts)})" if n_pts else "n/a"
    if require_labels:
        rep.stats["gt boxes"] = n_boxes
        if ious:
            rep.stats["label-vs-P2 2D IoU"] = f"median {np.median(ious):.2f} over {len(ious)} boxes"
            if np.median(ious) < min_label_iou:
                rep.inconsistent.append(("*", f"median label-vs-P2 2D IoU {np.median(ious):.2f} < {min_label_iou}: "
                                              "labels and intrinsics look mismatched"))
        if has_pts:
            frac = float(np.mean(has_pts))
            rep.stats["GT boxes with LiDAR pts"] = f"{100 * frac:.0f}% of {len(has_pts)} easy/moderate boxes within {points_check_max_range:.0f} m"
            if frac < min_frac_boxes_with_points:
                rep.inconsistent.append(("*", f"only {100 * frac:.0f}% of near GT boxes contain >= {min_points_in_box} LiDAR points: "
                                              "LiDAR-camera calibration or frame pairing looks mismatched"))
    return rep
