# Deep Learning-Based LiDAR and Camera Fusion for Robust 3D Object Detection - Technical Report (DRAFT)

**Status: methods complete, experiments NOT yet run. Sections marked PENDING contain no data on purpose.**

## Abstract
PENDING - to be written after experiments. (Planned content: question, KITTI setup, three models, key AP numbers with uncertainty, main limitation.)

## 1. Introduction / 2. Research Background / 3. Problem Statement / 4. Objectives
See `research_background.md`, `problem_statement.md`, `research_objectives.md`.

## 5. Related Work
Pillar/point/voxel LiDAR detectors (refs 5-7), centre-based heads (8-9), monocular BEV lifting (12-13), multimodal fusion (14-17).

## 6. Dataset / 7. Sensor Calibration
See `dataset_selection.md`, `research_background.md` section 5, `src/calibration/`.

## 8. Methodology / 9. Model Architecture / 10. Training Procedure / 11. Experimental Setup / 12. Metrics
See `methodology.md`, `model_architecture.md`, `experiments.md`, `src/evaluation/metrics.py` (simplified KITTI-style R40 AP).

## 13. Results
PENDING. (Tables are produced by `scripts/make_results_report.py` from real `results/metrics/*.json` files only.)

## 14. Discussion / 15. Limitations
PENDING discussion. Known limitations already: simplified evaluator (not the official devkit), single dataset, no depth estimation in the
camera branch, simulated degradations only, block-split leakage risk without sequence ids, no safety claims.

## 16. Conclusion
PENDING.

## 17. References
See `references.md` (verification status stated there).
