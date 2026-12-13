"""Validate a local KITTI download: file presence, readability, calibration, boxes and cross-modal consistency."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.kitti_dataset import check_kitti_integrity


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/kitti"); ap.add_argument("--split", default="training")
    ap.add_argument("--max-frames", type=int, default=None, help="check only the first N frames (quick pass)")
    ap.add_argument("--shallow", action="store_true", help="only check that files exist")
    ap.add_argument("--no-labels", action="store_true", help="for the 'testing' split (no public labels)")
    ap.add_argument("--out", default="results/metrics/dataset_check.json")
    a = ap.parse_args()
    d = Path(a.root) / a.split / "image_2"
    if not d.is_dir():
        sys.exit(f"{d} not found. See data/README.md for download instructions, then pass --root.")
    ids = sorted(p.stem for p in d.glob("*.png"))[: a.max_frames]
    rep = check_kitti_integrity(a.root, a.split, ids=ids, deep=not a.shallow, require_labels=not a.no_labels)
    print(rep.summary())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(rep.to_dict(), indent=2, default=str))
    sys.exit(0 if rep.ok else 1)


if __name__ == "__main__":
    main()
