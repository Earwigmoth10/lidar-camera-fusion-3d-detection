# Experiments (protocol and status)

All models: same split, same augmentation, same loss, same optimiser/schedule/epochs, same evaluation code. Validation set for
checkpoint selection and tuning; test split touched once (`--final-test`).

| ID | Question | Command | Status |
|---|---|---|---|
| A | camera-only vs LiDAR-only | train_camera.py, train_lidar.py, evaluate.py | **not run** (no PyTorch/GPU/KITTI in sandbox) |
| B | fusion vs best single modality | train_fusion.py | **not run** |
| C | concat vs gated vs cross-attention | `--override model.fusion.type=...` (+ `--name`) | **not run** |
| D | degraded / missing sensor (simulated) | scripts/run_robustness.py | **not run** |
| E | AP by distance (0-20 / 20-40 / 40-70 m) | included in `evaluate.py` output `by_distance` | **not run** |
| F | visibility conditions | - | **not planned for KITTI**: no reliable weather/lighting metadata; candidate for nuScenes |

Run order and fairness rules: (1) `check_dataset.py` -> (2) `make_splits.py` -> (3) smoke-test with `--override data.subset=64 train.epochs=1`
-> (4) full runs with identical settings, ideally 3 seeds (`--override seed=1`) to report mean +- std -> (5) evaluate on val, choose
nothing based on test -> (6) one `--final-test` evaluation per final model -> (7) `make_results_report.py`.

**Limitations.** Degradations are simulations on clear-weather data, not real fog/rain/night. A single dataset, single split and
(unless repeated) single seed give wide uncertainty; differences of a few AP points may be noise. Offline AP says nothing about
driving safety.
