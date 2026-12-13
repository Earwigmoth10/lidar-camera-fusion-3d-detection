# Research objectives
1. Build a verified camera-LiDAR geometric pipeline (calibration parsing, projection, validity checks).
2. Build modality-specific encoders (CNN for images, pillar network for point clouds).
3. Implement three detectors with a shared head/loss/training recipe: camera-only (A), LiDAR-only (B), fusion (C).
4. Compare three fusion operators (concat, gated, cross-attention) - Experiment C.
5. Measure 3D/BEV AP per class and difficulty, runtime, parameters - Experiments A, B, E.
6. Measure sensitivity to simulated sensor degradation (dropped points, range limits, noise, darkness, one sensor missing) - Experiment D.
7. Report all outcomes, including negative ones, with limitations.

**Hypotheses (to be tested, not assumed):** H1 LiDAR-only > camera-only for 3D localisation. H2 fusion >= LiDAR-only, with the
largest gains for small/distant/sparse objects (pedestrians, cyclists, > 40 m). H3 fusion degrades more gracefully than LiDAR-only
when LiDAR points are removed. Any of these may be rejected by the data.
