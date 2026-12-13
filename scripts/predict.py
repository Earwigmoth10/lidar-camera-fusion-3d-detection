"""Run a trained model on one matching camera image + LiDAR scan + calibration file."""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True); ap.add_argument("--image", required=True)
    ap.add_argument("--lidar", required=True); ap.add_argument("--calib", required=True)
    ap.add_argument("--score-thr", type=float, default=0.3); ap.add_argument("--out", default=None); ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    try:
        import torch  # noqa
    except ImportError:
        sys.exit("PyTorch is not installed (pip install -r requirements.txt).")
    from src.inference.predict import Predictor
    det = Predictor(a.checkpoint, a.device).predict(a.image, a.lidar, a.calib, a.score_thr)
    rows = [dict(class_name=n, score=float(s), box_xyzlwh_yaw=[float(v) for v in b]) for n, s, b in zip(det["class_names"], det["scores"], det["boxes"])]
    print(json.dumps(rows, indent=2))
    if a.out: Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
