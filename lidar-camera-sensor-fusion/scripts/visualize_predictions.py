"""Camera / BEV / 3D panels with ground truth vs predictions for a KITTI frame (optionally several models side by side)."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name=checkpoint ...")
    ap.add_argument("--ids", nargs="+", required=True); ap.add_argument("--root", default="data/raw/kitti"); ap.add_argument("--split", default="training")
    ap.add_argument("--score-thr", type=float, default=0.3); ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    try:
        import torch  # noqa
    except ImportError:
        sys.exit("PyTorch is not installed (pip install -r requirements.txt).")
    from src.calibration.calibration import KittiCalibration
    from src.data.kitti_dataset import objects_to_gt, parse_label_file
    from src.inference.predict import Predictor
    from src.utils.visualization import plot_prediction_panels
    preds = {}
    for spec in a.models:
        n, p = spec.split("=", 1); preds[n] = Predictor(p, a.device)
    r = Path(a.root) / a.split
    for fid in a.ids:
        gt = None
        lab = r / "label_2" / f"{fid}.txt"
        for name, P in preds.items():
            det = P.predict(r / "image_2" / f"{fid}.png", r / "velodyne" / f"{fid}.bin", r / "calib" / f"{fid}.txt", a.score_thr)
            if gt is None and lab.is_file():
                gt = objects_to_gt(parse_label_file(lab), det["calib"], P.classes)
            keep = gt["gt_labels"] >= 0 if gt is not None else None
            plot_prediction_panels(det["image"], det["points"], det["calib"].lidar2img, gt["gt_boxes"][keep] if gt else None,
                                   gt["gt_labels"][keep] if gt else None, det, f"results/figures/pred_{name}_{fid}.png", P.classes)
            print("saved", f"results/figures/pred_{name}_{fid}.png")


if __name__ == "__main__":
    main()
