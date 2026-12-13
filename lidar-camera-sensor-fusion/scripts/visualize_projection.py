"""Project LiDAR points onto the camera image of a real KITTI frame (depth-coloured) + print calibration sanity checks."""
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.calibration.calibration import KittiCalibration
from src.calibration.projection import project_lidar_to_image, depth_consistency_error
from src.preprocessing.camera_preprocessing import load_image_rgb
from src.preprocessing.lidar_preprocessing import load_velodyne_bin
from src.utils.visualization import plot_projection_overlay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/kitti"); ap.add_argument("--split", default="training"); ap.add_argument("--id", default="000000")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    r = Path(a.root) / a.split
    img = load_image_rgb(r / "image_2" / f"{a.id}.png"); pts = load_velodyne_bin(r / "velodyne" / f"{a.id}.bin")
    calib = KittiCalibration.from_file(r / "calib" / f"{a.id}.txt")
    res = project_lidar_to_image(pts[:, :3], calib, img.shape[:2])
    print(f"points: {len(pts)}  in front of camera: {(res.depth > 0.1).sum()}  inside image: {res.mask.sum()}")
    print(f"depth consistency (max abs error, m): {depth_consistency_error(pts[:, :3], calib):.2e}")
    out = a.out or f"results/figures/projection_{a.split}_{a.id}.png"
    plot_projection_overlay(img, res.uv, res.depth, res.mask, out); print("saved", out)


if __name__ == "__main__":
    main()
