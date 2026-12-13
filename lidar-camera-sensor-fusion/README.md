# LiDAR-Camera Sensor Fusion for 3D Object Detection

A modular, research-oriented PyTorch project that asks: **does deep-learning fusion of RGB camera and LiDAR data improve 3D object
detection compared with either sensor alone?** It builds three detectors under one shared protocol - camera-only (A), LiDAR-only (B)
and camera-LiDAR fusion (C) - on KITTI, with a verified calibration/projection pipeline, a KITTI-style evaluator, and controlled
degradation experiments.

> ## Project status (read this first)
> | Component | Status |
> |---|---|
> | Calibration, projection, box geometry, LiDAR/camera preprocessing, augmentation, dataset loader, integrity checks, splits, target coding, AP evaluator | **Implemented, unit-tested (45 tests passed)** - on synthetic KITTI-format fixtures only |
> | Camera / LiDAR encoders, camera->BEV lifting, fusion modules, detectors, loss, trainer, inference, evaluation runner | **Implemented, NOT yet executed** (the build sandbox had no PyTorch, GPU or network). 8 PyTorch tests exist and were *skipped*, not passed |
> | Real-KITTI dataset check | **Not run** (no data in sandbox) |
> | Training of any model | **Not done** |
> | Test-set / validation evaluation, robustness experiments | **Not done** |
> | **Experimental results** | **None. No numbers in this repo are experimental results.** |
> | Reference verification (DOIs etc.) | **Not done** (offline) - see `research/references.md` |
>
> Expect to fix small first-run bugs in the PyTorch half. Start with `python -m unittest tests.test_torch_models -v`.
> This is a research demonstration, **not** a safety-certified perception system and must not control a vehicle.

## Why camera + LiDAR?
Cameras give dense appearance but no direct depth; LiDAR gives accurate 3D geometry (distance from laser time-of-flight, each point an
x,y,z + intensity) but is sparse at range and colourless. Details in [`research/research_background.md`](research/research_background.md).

## Architecture
![architecture](results/figures/architecture.png)

Both modalities meet on one **metric bird's-eye-view grid**. LiDAR points become pillars -> PointNet -> 2D backbone. Each BEV cell is
projected through the dataset calibration into the image (at K heights) to read camera features. Fusion (concat / gated / per-cell
cross-attention) combines features that describe the *same place*, then a centre-based head predicts class, (x,y,z), (l,w,h), yaw and
score. Full description: [`research/model_architecture.md`](research/model_architecture.md).

## Calibration in one paragraph
`X_rect = R0_rect * Tr_velo_to_cam * X_lidar`, then `[u d, v d, d]^T = P2 [X_rect; 1]`. Values are read from the KITTI calib files, never
invented. Resizing the image multiplies pixel coordinates, so the projection matrix is adapted (`T @ lidar2img`) for the network input;
augmentations that move the LiDAR scene update the matrix too (unit-tested).

## Dataset
KITTI 3D Object Detection (chosen over nuScenes for simplicity and student-scale hardware - rationale in
[`research/dataset_selection.md`](research/dataset_selection.md)). **Not downloaded by this repo**; follow [`data/README.md`](data/README.md)
(registration, ~41 GB of training files, CC BY-NC-SA 3.0).

## Installation
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # install a CUDA-matched torch first if you have a GPU: https://pytorch.org
python -m unittest discover -s tests -t . -v   # 45 NumPy tests run anywhere; torch tests need PyTorch
```
No GPU? Use free Colab/Kaggle GPUs: clone the repo, mount your KITTI copy, `pip install -r requirements.txt`, run the commands below.
CPU-only works for smoke tests (`--override data.subset=32 train.epochs=1 train.max_steps_per_epoch=3 data.num_workers=0`).

## Workflow
```bash
python scripts/check_dataset.py --root data/raw/kitti            # 1. verify files, calibration, label<->LiDAR consistency
python scripts/make_splits.py   --root data/raw/kitti            # 2. train/val/test lists (prefer --from-dir with sequence-disjoint lists)
python scripts/visualize_projection.py --id 000000               # 3. eyeball the projection - points must sit on objects

python scripts/train_camera.py                                   # 4. identical recipe for all three models
python scripts/train_lidar.py
python scripts/train_fusion.py                                   #    fusion type: --override model.fusion.type=concat|gated|cross_attention

python scripts/evaluate.py --checkpoint checkpoints/lidar/best.pt --split val          # 5. validation metrics -> results/metrics/
python scripts/evaluate.py --checkpoint checkpoints/fusion/best.pt --split test --final-test   # 6. ONCE, after all choices are frozen
python scripts/run_robustness.py --models camera=... lidar=... fusion=...              # 7. Experiments D/E (simulated degradations)
python scripts/make_results_report.py --split val                # 8. tables + comparison/runtime figures from real result files
python scripts/predict.py --checkpoint ... --image I.png --lidar L.bin --calib C.txt   # inference on one frame
python scripts/visualize_predictions.py --models fusion=... --ids 000010 # camera / BEV / 3D panels, GT vs prediction
```
**Training vs validation vs test.** Train: weights are fitted. Validation: monitor overfitting, choose checkpoints/hyper-parameters.
Test: touched once at the end to estimate generalisation; the evaluator refuses it without `--final-test`.

## Evaluation
Simplified KITTI-style R40 AP (3D and BEV; IoU 0.7 Car / 0.5 Pedestrian & Cyclist; Easy/Moderate/Hard; distance bins), precision/recall at a
score threshold, ms/frame, parameters, peak GPU memory. **It is not the official devkit** (differences listed in `src/evaluation/metrics.py`);
compare models *within this repo*, not against the public leaderboard.

## Results
**None yet.** Tables/figures will be generated into `results/metrics/` and `results/figures/` by the scripts above; the only figure
currently present is the architecture *diagram*, which is a design drawing, not a result.

## Repository map
`src/calibration` projection geometry - `src/data` loaders/aug - `src/preprocessing` camera & LiDAR - `src/models` encoders, fusion, detectors -
`src/detection` boxes/targets/decoding - `src/losses` - `src/training` - `src/evaluation` - `src/inference` - `scripts/` CLI - `tests/` - `research/` docs (incl. `DEVLOG.md`).

## Limitations
Single dataset/split; simplified evaluator; camera branch has no depth estimate (expected to be weak alone); degradations are simulated;
KITTI has no weather metadata so visibility experiments are not run; random block splits may leak between neighbouring frames; no safety claims.

## Future work
Official-devkit export, sequence-disjoint splits, nuScenes loader (`src/data/nuscenes_dataset.py`), learned depth in the camera branch,
multi-seed statistics, real adverse-condition data.

## References / acknowledgements
See [`research/references.md`](research/references.md) (verification caveat there). Models are compact original implementations inspired by
PointNet, PointPillars, CenterNet/CenterPoint and OFT; no third-party code is copied. KITTI data (c) Geiger et al., CC BY-NC-SA 3.0.
Code: MIT.
