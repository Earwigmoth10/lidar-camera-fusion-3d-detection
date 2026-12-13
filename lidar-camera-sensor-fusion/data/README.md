# Data setup (nothing is downloaded automatically)

The loader works on a **locally downloaded** KITTI 3D Object Detection dataset. No data is stored in this repository.

## 1. Register and download (official source)
Site: <https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d> (free registration / e-mail required).
Download the *training* parts you need (approximate sizes from the official page - **verify there before downloading**):

| File | Needed for | Approx. size |
|---|---|---|
| Left colour images of object data set | camera branch | ~12 GB |
| Velodyne point clouds | LiDAR branch | ~29 GB |
| Camera calibration matrices of object data set | projection / fusion | ~16 MB |
| Training labels of object data set | supervision & evaluation | ~5 MB |

Total for training data: **about 41 GB** (plus the same again while unzipping, unless you delete the zips).
The *testing* split (7,518 frames) has **no public labels**; this project therefore carves a held-out test set out of the
7,481 labelled training frames (`scripts/make_splits.py`). Download the testing archives only if you want to submit to the
official server.

**Licence:** KITTI is released under CC BY-NC-SA 3.0 (non-commercial, share-alike, attribution to Geiger et al.). Check the
official page for current terms.

## 2. Expected layout
```
data/raw/kitti/training/{image_2,velodyne,calib,label_2}/NNNNNN.{png,bin,txt,txt}
```
Point `data.root` in the YAML configs (or `--root`) to `data/raw/kitti` (or anywhere else).

## 3. Verify, then split
```bash
python scripts/check_dataset.py --root data/raw/kitti           # integrity + calibration/label consistency
python scripts/make_splits.py   --root data/raw/kitti           # -> data/processed/splits/{train,val,test}.txt
# preferred: sequence-disjoint standard split files (e.g. ImageSets/train.txt, val.txt) via --from-dir
python scripts/visualize_projection.py --root data/raw/kitti --id 000000
```
Limited disk/time? Use `--max-frames 200` for checks and `data.subset=200` for debug training.

## nuScenes (possible extension, not implemented)
Registration + acceptance of terms at <https://www.nuscenes.org/>. The full dataset is hundreds of GB; the "mini" split
(10 scenes) is a few GB. A separate loader (`src/data/nuscenes_dataset.py`) would be needed - it must not be mixed into the
KITTI loader. See `research/dataset_selection.md`.
