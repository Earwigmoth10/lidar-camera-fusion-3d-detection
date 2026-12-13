# Problem statement
Cameras and LiDAR each fail in different ways: cameras lack reliable depth and degrade in darkness/glare; LiDAR is sparse at
range, colourless, and degrades with weather and low-reflectivity surfaces. Real perception systems combine them, yet the
benefit of fusion is **not automatic** - it depends on calibration quality, the fusion design, and the training protocol, and
a poorly designed fusion can be no better (or worse) than the best single sensor.

**Question.** *How can camera and LiDAR information be effectively combined through deep learning to improve 3D object
detection and spatial perception compared with individual sensor modalities?*

**Scope.** Offline detection of Car / Pedestrian / Cyclist on the KITTI 3D object benchmark data, using one front camera
and one LiDAR. Compare camera-only, LiDAR-only and fused models under an identical data split, training budget and evaluation
protocol; probe sensitivity with simulated degradations. **Out of scope:** real-time deployment, tracking, planning, any
safety claim, adverse-weather performance (no reliable metadata in KITTI).
