"""Create train/val/test id lists (data/processed/splits/*.txt).

Preferred: --from-dir <dir with train.txt val.txt [test.txt]>, e.g. the standard KITTI ImageSets files (Chen et al., 2015
3712/3769 split) that are sequence-disjoint. Fallback: contiguous-block split of the labelled frames (reduces but cannot
fully remove leakage between neighbouring frames). The official KITTI *test* set has no public labels, so a held-out
'test' list is carved from the labelled data; official server submission is a separate step.
"""
import argparse, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dataset import make_block_splits, read_split_file, write_splits, assert_disjoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/kitti"); ap.add_argument("--out", default="data/processed/splits")
    ap.add_argument("--from-dir", default=None); ap.add_argument("--ratios", nargs=3, type=float, default=[0.7, 0.15, 0.15])
    ap.add_argument("--block-size", type=int, default=50); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.from_dir:
        splits = {k: read_split_file(Path(a.from_dir) / f"{k}.txt") for k in ("train", "val", "test") if (Path(a.from_dir) / f"{k}.txt").is_file()}
        if "test" not in splits:
            print("WARNING: no test.txt supplied -> no held-out test split; create one before final evaluation.")
    else:
        d = Path(a.root) / "training" / "label_2"
        if not d.is_dir(): sys.exit(f"{d} not found; download KITTI first (data/README.md)")
        splits = make_block_splits(sorted(p.stem for p in d.glob("*.txt")), tuple(a.ratios), a.block_size, a.seed)
    assert_disjoint(splits); write_splits(splits, a.out)
    print({k: len(v) for k, v in splits.items()}, "->", a.out)


if __name__ == "__main__":
    main()
