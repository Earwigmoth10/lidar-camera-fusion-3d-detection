# Development log

## Session 1 (sandbox: Ubuntu 24.04, Python 3.12, 1 CPU core, 3.9 GB RAM, no GPU, **no network**, **no PyTorch**, no KITTI)
**Executed and verified here (NumPy only):** calibration, projection, box geometry (rotated BEV/3D IoU, NMS), point-cloud
preprocessing/pillars, camera preprocessing, calibration-aware augmentation, degradations, KITTI dataset on *synthetic* KITTI-format fixtures, integrity
checker, block splits, target encode/decode round trip, KITTI-style AP evaluator, CLI scripts (dataset check, splits, projection, guards).
**Unit tests:** 45 passed, 8 skipped (the PyTorch tests - skipped, **not passed**).
**Written but never executed:** every module importing torch - encoders, CameraToBEV, fusion modules, detectors, loss, trainer, collate, evaluate_model,
predictor, train/evaluate/predict/visualise scripts, robustness script. Expect to fix small bugs on first run; start with
`python -m unittest tests.test_torch_models -v`.
**Not done:** any training, any evaluation on real data, real-data figures, reference verification (offline), notebooks executed.

### Defects found and fixed during development
1. Test used a wrong hand formula for pixel u (cx multiplies z, not z+tz) - test fixed, implementation was right.
2. **Circular consistency check:** first label-vs-calibration check converted labels to LiDAR and projected back through the same calibration, so it passed even with a
   deliberately broken Tr_velo_to_cam. Replaced by (a) label vs P2-only projection and (b) real LiDAR points inside GT boxes; regression test with a 5 m extrinsic error now fails as it should.
3. `make_block_splits` produced an empty test split on small inputs; now guarantees non-empty splits (regression test added).
4. float32 point rounding made augmentation-invariance test fail at 1e-6 px; tolerance set to 1e-3 px (physically irrelevant).
5. Removed an unmeasured GPU-memory claim from the dataset comparison.
