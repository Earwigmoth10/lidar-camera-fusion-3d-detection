<div align="center">

#  LiDAR–Camera Fusion for 3D Object Detection

**Does combining an RGB camera with LiDAR make 3D object detection better than either sensor alone?**
A modular, reproducible PyTorch research project built to answer that with controlled experiments, not assumptions.

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/dataset-KITTI-1f6feb)
![License](https://img.shields.io/badge/code%20license-MIT-green)
![Status](https://img.shields.io/badge/status-research%20prototype-orange)
![Tests](https://img.shields.io/badge/unit%20tests-45%20pass%20%7C%208%20torch%20pending-yellowgreen)

<img width="1774" height="699" alt="Camera-LiDAR Fusion Architecture" src="https://github.com/user-attachments/assets/d47b572d-8205-4400-a757-47165af6ac55" />


<sub>Network architecture (design diagram - not a result)</sub>

</div>

---

##  Contents
[Overview](#-overview) · [Status](#-project-status-honest-version) · [Sensors in 60 seconds](#-camera-and-lidar-in-60-seconds) · [Architecture](#-system-architecture) · [Calibration](#-calibration--projection) · [Models](#-the-three-models) · [Dataset](#-dataset) · [Quick start](#-quick-start) · [Experiments](#-experiments) · [Evaluation](#-evaluation-protocol) · [Synthetic gallery](#-synthetic-visual-gallery) · [Tests](#-testing) · [Structure](#-repository-structure) · [Limitations](#-limitations) · [Roadmap](#-roadmap) · [References](#-references--acknowledgements)

---

##  Overview

Cameras see **appearance** (colour, texture, class) but cannot measure distance directly. LiDAR measures **geometry** (accurate 3D position and shape from laser time-of-flight) but is sparse at range and colourless. This project builds and compares three 3D detectors under **one identical protocol**:

| | Model | Sees | Role |
|---|---|---|---|
| **A** | Camera-only | RGB image | baseline |
| **B** | LiDAR-only | point cloud | baseline |
| **C** | **Camera + LiDAR fusion** | both, on a shared metric BEV grid | proposed |


### Research question
> *How can camera and LiDAR information be effectively combined through deep learning to improve 3D object detection and spatial perception compared with individual sensor modalities?*

Hypotheses to **test, not assume** - any of them may be rejected by the data:
**H1** LiDAR-only beats camera-only at 3D localisation · **H2** fusion ≥ LiDAR-only, with the biggest gains on small / distant / sparse objects · **H3** fusion degrades more gracefully when LiDAR points are removed.

### Highlights
-  **Verified geometry** - KITTI calibration parsing, LiDAR→image projection with validity, depth-consistency and image-boundary checks, resize-aware projection matrices.
-  **Dataset integrity checker** with two *independent* cross-modal consistency checks (labels vs intrinsics, and real LiDAR points inside ground-truth boxes) - a first, circular version was caught and replaced during development.
-  **LiDAR pillar encoder** (PointPillars-style) and **ResNet-style camera encoder**, meeting on one BEV grid.
-  **Calibration-driven camera→BEV lifting** and three fusion operators: *concat*, *gated*, *per-cell cross-attention*.
-  **Centre-based 3D head** (CenterNet/CenterPoint family) shared by all three models, with focal-heatmap + L1 regression loss.
-  **Full training stack**: AMP, gradient clipping, one-cycle LR, early stopping, best/last checkpoints, logs, curves, hardware report.
-  **KITTI-style R40 AP evaluator** (3D and BEV, Easy/Moderate/Hard, distance bins), runtime and parameter counts.
-  **Controlled degradation experiments** (dropped points, range limits, noise, darkness, a missing sensor).
-  **Leakage-aware splits** and a test split that the evaluator refuses to touch without `--final-test`.

---

##  Project status (honest version)

| Component | Status |
|---|---|
| Calibration, projection, box geometry, LiDAR/camera preprocessing, augmentation, dataset loader, integrity checks, splits, target coding, AP evaluator |  **Implemented and unit-tested** (45 tests pass) - on *synthetic KITTI-format fixtures* |
| Encoders, camera→BEV lifting, fusion modules, detectors, loss, trainer, inference, evaluation runner |  **Implemented, not yet executed** - written in a sandbox without PyTorch/GPU. 8 PyTorch tests exist and were *skipped*, not passed. Expect small first-run fixes. |
| Real-KITTI dataset check · training · validation/test evaluation · robustness runs |  **Not done yet** |
| **Experimental results** |  **None. No number in this repository is an experimental result.** |
| Reference verification (DOIs, venues) |  Pending - see [`research/references.md`](research/references.md) |

>  Research demonstration only. **Not** a safety-certified perception system; never use it to control a vehicle.

---

##  Camera and LiDAR in 60 seconds

| | Camera | LiDAR |
|---|---|---|
| Measures | light intensity per pixel (R, G, B) | distance to surfaces via laser time-of-flight, `d = c·t / 2` |
| Output | dense 2D image, e.g. 1242 × 375 | sparse 3D points `(x, y, z, intensity)` |
| Strength | texture, colour, class, small distant objects | accurate 3D position & shape, independent of lighting |
| Weakness | no direct depth, hurt by darkness / glare | sparse at range, no colour, hurt by rain/fog/dark surfaces |

**Why calibration matters:** to say *which pixel a LiDAR point lands on* you need the camera intrinsics and the LiDAR→camera extrinsics. A small error shifts far points by many pixels.


---

##  System architecture

Both sensors meet on one **metric BEV grid** (0.64 m cells over x ∈ [0, 70.4] m, y ∈ [−40, 40] m). For every BEV cell, the camera branch reads image features along the vertical column above that cell, found by projecting it through the calibration. The LiDAR branch contributes the 3D structure of the same cell, and fusion combines evidence about the *same place in the world*.

<div align="center">
<img width="1572" height="598" alt="camera_to_bev" src="https://github.com/user-attachments/assets/eb62639f-2d6c-4d31-a2cc-6a8ec989f7f4" />


<sub>Calibration-based camera→BEV lifting: K heights per cell, bilinear sampling, validity mask.</sub>
</div>

<table>
<tr>
<td width="50%"><img width="1836" height="548" alt="pillar_encoder" src="https://github.com/user-attachments/assets/51ec556e-ff85-468c-8206-0b2aba9d4a04" /><br><sub><b>LiDAR pillar encoder</b> - points → pillars → PointNet → pseudo-image → 2D backbone.</sub></td>
<td width="50%"><img width="1818" height="924" alt="cross_attention_fusion" src="https://github.com/user-attachments/assets/7cc04274-63e4-4e83-82db-778c60987ecc" /><br><sub><b>Cross-attention fusion</b> - the LiDAR feature (query) attends to K camera heights; invisible heights are masked.</sub></td>
</tr>
</table>

**Known weakness (by design, stated openly):** the camera branch does not estimate depth, so a pixel's evidence is spread along its viewing ray. The LiDAR branch must resolve depth, which is why the camera-only model is expected to be weak at 3D localisation.

Full description: [`research/model_architecture.md`](research/model_architecture.md) · methodology: [`research/methodology.md`](research/methodology.md).

---

##  Calibration & projection

<div align="center"><img width="1828" height="785" alt="coordinate_frames" src="https://github.com/user-attachments/assets/875fb820-87cc-405f-89ce-635ac9631c65" /></div>

```text
X_rect = R0_rect · Tr_velo_to_cam · X_lidar            # extrinsics: LiDAR frame → rectified camera frame
[u·d, v·d, d]ᵀ = P2 · [X_rect; 1]                     # intrinsics + perspective projection
u = (fx·X + cx·Z + tx) / (Z + tz),   v = (fy·Y + cy·Z + ty) / (Z + tz)
```
All values come from the dataset's calibration files, never invented. Resizing the image by `s` multiplies pixel coordinates, so the network-space matrix is `T @ lidar2img`. LiDAR augmentations update the matrix as `M' = M · A⁻¹` (unit-tested to keep pixel positions invariant). Horizontal flips are intentionally **not** used.

---

##  The three models

| Block | Implementation | Notes |
|---|---|---|
| Camera encoder | ResNet-style CNN + 2-level FPN, stride 8 | trained from scratch by default; optional torchvision ResNet-18 (ImageNet weights, frozen or fine-tuned - licence noted in code) |
| LiDAR encoder | pillar PointNet (0.32 m pillars) + 3-block BEV backbone | plain PyTorch ops, no sparse-conv library needed |
| Camera→BEV | `grid_sample` at K = 4 heights, fp32 projection | returns features + validity mask |
| Fusion | `concat` · `gated` · `cross_attention` | selectable by config (Experiment C) |
| Head | centre-based heatmap + (dx, dy, z, log l, log w, log h, sin, cos) | peak extraction + rotated-BEV NMS |
| Loss | focal heatmap + L1 offset/z/size/orientation | all weights configurable; empty frames handled |
| Regularisation | modality dropout on the camera branch | prevents collapse onto one modality |

Models are **compact original implementations** inspired by PointNet, PointPillars, CenterNet/CenterPoint and OFT - not reproductions, and with no claim of matching their published accuracy.

---

##  Dataset

**KITTI 3D Object Detection** (Car, Pedestrian, Cyclist), chosen over nuScenes for its single camera + single LiDAR and simple text calibration, which keeps the geometry inspectable and the project trainable on student hardware. Rationale: [`research/dataset_selection.md`](research/dataset_selection.md).

-  **Not downloaded by this repo.** Register and download from the official site; step-by-step in [`data/README.md`](data/README.md) (about 41 GB of training files; verify sizes on the official page).
-  KITTI is **CC BY-NC-SA 3.0** (non-commercial). Cite Geiger *et al.*
-  KITTI's test labels are private, so a held-out test split is carved from the 7,481 labelled frames in contiguous blocks (sequence-disjoint lists preferred).
-  nuScenes is a planned extension (separate loader; needed for weather/lighting experiments).

---

##  Quick start

```bash
git clone https://github.com/<your-username>/lidar-camera-fusion-3d-detection.git
cd lidar-camera-fusion-3d-detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # install a CUDA-matched torch first if you have a GPU
python -m unittest discover -s tests -t . -v   # NumPy tests run anywhere; torch tests need PyTorch
```

**Workflow**
```bash
python scripts/check_dataset.py --root data/raw/kitti          # 1. integrity + calibration/label consistency
python scripts/make_splits.py   --root data/raw/kitti          # 2. train/val/test lists
python scripts/visualize_projection.py --id 000000             # 3. eyeball it: points must sit on objects

python scripts/train_camera.py                                 # 4. identical recipe for all three models
python scripts/train_lidar.py
python scripts/train_fusion.py                                 #    --override model.fusion.type=concat|gated|cross_attention

python scripts/evaluate.py --checkpoint checkpoints/fusion/best.pt --split val                 # 5. validation metrics
python scripts/evaluate.py --checkpoint checkpoints/fusion/best.pt --split test --final-test   # 6. ONCE, after freezing choices
python scripts/run_robustness.py --models camera=... lidar=... fusion=...                      # 7. Experiments D/E
python scripts/make_results_report.py --split val              # 8. tables + figures from real result files
python scripts/predict.py --checkpoint ... --image I.png --lidar L.bin --calib C.txt           # single-frame inference
python scripts/visualize_predictions.py --models fusion=... --ids 000010                       # camera / BEV / 3D panels
```

**No GPU?** Use free Colab/Kaggle GPUs. For a smoke test, shrink the run:
`--override data.subset=32 train.epochs=1 train.max_steps_per_epoch=3 data.num_workers=0` *(CPU smoke tests are intended but not yet verified)*.

**Configuration** lives in `configs/{camera,lidar,fusion}_config.yaml` (shared data/train/loss settings for a fair comparison). Common overrides: `train.epochs`, `train.batch_size`, `data.subset`, `model.fusion.type`, `model.camera.backbone=resnet18`, `seed`.

---

##  Experiments


| ID | Question | Status |
|---|---|---|
| **A** | Camera-only vs LiDAR-only |   run |
| **B** | Fusion vs the best single modality |   run |
| **C** | Concat vs gated vs cross-attention |   run |
| **D** | Degraded / missing sensor (simulated) |  run |
| **E** | AP by distance and point density |  run |
| **F** | Visibility conditions |  planned on KITTI  → nuScenes |

**Fairness rules:** same split, augmentation, loss, optimiser, schedule, epochs and evaluator for every model; validation set for all selection; test set once; ideally 3 seeds → mean ± std. Details: [`research/experiments.md`](research/experiments.md).

---

##  Evaluation protocol

Simplified **KITTI-style R40 AP** - 3D and BEV; IoU 0.7 (Car) / 0.5 (Pedestrian, Cyclist); Easy / Moderate / Hard; distance bins; precision/recall at a score threshold; ms/frame, parameter count, peak GPU memory.

> It is **not** the official devkit (differences documented in `src/evaluation/metrics.py`). Compare models *within this repository*, not against the public leaderboard.

##  Results

**None yet.** `results/metrics/` and `results/figures/` are intentionally empty until real experiments are run; `scripts/make_results_report.py` builds tables and comparison figures only from real result files.

---

##  Synthetic visual gallery

> **Everything in this section is a toy simulation** - a ray-cast 64-beam sensor against hand-placed boxes. It is **not KITTI data, not a model output and not a result.** Only synthetic ground-truth boxes are drawn; there are no fake detections or scores. These renders demonstrate the visualisation tooling and intuition (density, occlusion, degradation).

<div align="center">
<img width="1600" height="1000" alt="synthetic_orbit" src="https://github.com/user-attachments/assets/422544ef-fc6b-46e0-8a6f-119d8de7f14c" />
<br>
<sub>Orbiting 3D view of a synthetic intersection</sub>
</div>

<table>
<tr>
<td><img width="2240" height="912" alt="synthetic_scene_intersection" src="https://github.com/user-attachments/assets/4a437b95-a857-4800-9920-93316e3acd99" /><br><sub>Intersection</sub></td>
</tr>
<tr>
<td><img width="2240" height="923" alt="synthetic_demo" src="https://github.com/user-attachments/assets/847b8e70-007d-4583-b5bb-19ee703b0444" />
<br><sub>Intersection</sub></td>
</tr>
<tr>
<td><img width="2240" height="980" alt="synthetic_scene_highway" src="https://github.com/user-attachments/assets/24a1cc2f-13ee-4b59-928b-55f2fb7f7bb7" /><br><sub>Highway</sub></td>
<td><img width="2240" height="980" alt="synthetic_demo" src="https://github.com/user-attachments/assets/5d482775-eab9-4eba-ae90-c36e5ff40e4c" />
<br><sub>3D + bird's-eye view</sub></td>
</tr>
</table>

<div align="center">
<img width="2100" height="924" alt="synthetic_beam_density" src="https://github.com/user-attachments/assets/6fb495b2-f172-48ea-b618-1d223d3e4ae4" />
<br>
<sub>Same scene with 64 / 32 / 16 beams: fewer beams → sparser far objects</sub>
<br><br>
<img width="1800" height="1380" alt="synthetic_degradations" src="https://github.com/user-attachments/assets/af71ec5e-282c-4037-86b9-0de40e5e4ea0" />
<br>
<sub>The LiDAR degradations used by Experiment D, rendered with the repo's own <code>src/data/transforms.py</code></sub>
<br><br>
<img width="1820" height="1625" alt="synthetic_camera_projection" src="https://github.com/user-attachments/assets/8bf4389c-56ff-41f1-b5a3-b0b86bf4e06a" />
<br>
<sub>LiDAR projected through a (synthetic, KITTI-like) calibration into an image plane</sub>
<br><br>
<img width="1110" height="772" alt="synthetic_points_vs_distance" src="https://github.com/user-attachments/assets/3034e84b-2868-45cf-8b61-9de58ba68b96" />
<br>
<sub>Why far objects are hard: points per car vs distance. Small crossings between curves are sampling artefacts of the toy sensor model.</sub>
</div>

Regenerate: `python scripts/make_diagrams.py` · `python scripts/make_architecture_diagram.py` · `python scripts/make_synthetic_demo.py` · `python scripts/make_synthetic_scenes.py`.

---

##  Testing

```bash
python -m unittest discover -s tests -t . -v
```
| Suite | Covers | Status |
|---|---|---|
| `test_geometry` | calibration round-trips, projection, depth consistency, resize adaptation, rotated BEV/3D IoU (analytic cases), NMS, KITTI heading convention |  pass |
| `test_data_pipeline` | camera & pillar preprocessing, corruption handling, augmentation invariance, degradations, KITTI loader, integrity checker (incl. a deliberately broken calibration), splits |  pass |
| `test_detection_eval` | target encode→decode round trip, AP (perfect / empty / false positives / difficulty / distance / ignored classes) |  pass |
| `test_torch_models` | encoder & fusion shapes, projection sampling, gradients, "fusion uses both modalities", overfit-one-batch, train→checkpoint→inference |  **skipped until PyTorch is available** |

Unit tests passing ≠ training completed ≠ real-data evaluation completed; these are tracked separately in the status table above.

---

##  Repository structure

```text
lidar-camera-fusion-3d-detection/
├── configs/            camera / lidar / fusion YAML (shared settings → fair comparison)
├── data/               README with dataset instructions (no data committed)
├── docs/figures/       design diagrams + clearly-labelled synthetic renders
├── notebooks/          01 dataset · 02 camera · 03 LiDAR · 04 results analysis
├── research/           background, problem, objectives, methodology, architecture, experiments, references, DEVLOG, report draft
├── results/            figures/ metrics/ logs/   (empty until real experiments)
├── scripts/            check_dataset · make_splits · visualize_* · train_* · evaluate · run_robustness · predict · make_* (figures)
├── src/
│   ├── calibration/    calibration.py · projection.py
│   ├── data/           kitti_dataset · dataset · transforms · collate · build
│   ├── preprocessing/  camera_preprocessing · lidar_preprocessing · point_cloud_utils
│   ├── models/         camera_encoder · lidar_encoder · fusion_modules · fusion_model · *_detector · detection_head · build
│   ├── detection/      box_utils · target_assignment · postprocessing
│   ├── losses/         detection_loss
│   ├── training/       trainer · cli
│   ├── evaluation/     metrics · evaluate
│   ├── inference/      predict
│   └── utils/          visualization · logging · reproducibility
├── tests/              geometry · data pipeline · detection/eval · torch models
├── requirements.txt · LICENSE (MIT) · README.md
```

---

##  Limitations

- Single dataset and split; offline AP says nothing about real-world driving safety.
- Simplified evaluator (not the official devkit).
- Camera branch has **no depth estimate**; expected to be weak alone.
- Degradations are **simulations** on clear-weather data, not real fog/rain/night.
- Block splits can leak between neighbouring frames without sequence ids.
- KITTI has no weather metadata, so the visibility experiment (F) is not run.
- The PyTorch half is unexecuted; first runs may need fixes.

##  Roadmap

- [ ] Run PyTorch tests and fix first-run issues
- [ ] Download KITTI, run `check_dataset.py`, create sequence-disjoint splits
- [ ] Train A / B / C with identical recipes (3 seeds)
- [ ] Validation results, fusion-operator ablation, robustness and distance analysis
- [ ] One final test-set evaluation; generate real prediction visualisations
- [ ] Official-devkit export · nuScenes loader · learned depth in the camera branch

---

##  References & acknowledgements

Selected works (full list with a verification caveat in [`research/references.md`](research/references.md) - **confirm titles, venues and DOIs before citing**):
KITTI (Geiger *et al.*, 2012/2013) · nuScenes (Caesar *et al.*, 2020) · PointNet (Qi *et al.*, 2017) · PointPillars (Lang *et al.*, 2019) · CenterNet / CenterPoint (Zhou *et al.*, 2019; Yin *et al.*, 2021) · OFT (Roddick *et al.*, 2019) · BEVFusion (Liang *et al.*, 2022; Liu *et al.*, 2023) · ResNet (He *et al.*, 2016) · Focal Loss (Lin *et al.*, 2017).

Built with PyTorch, NumPy, SciPy, Pillow and Matplotlib. KITTI data © A. Geiger, P. Lenz, R. Urtasun - **CC BY-NC-SA 3.0**.

## 📄 License & disclaimer
Code: **MIT** ([`LICENSE`](LICENSE)). Datasets keep their own non-commercial licences. This software is provided for research and education, without warranty, and is **not** intended for safety-critical use.

<div align="center"><sub>If this project helps you, consider giving it a ⭐</sub></div>
