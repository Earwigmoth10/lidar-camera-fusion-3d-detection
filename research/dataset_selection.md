# Dataset selection: KITTI vs nuScenes

*Figures below come from the datasets' public descriptions as known when this document was written; the build sandbox had no
internet access, so **re-verify every number on the official pages** (KITTI: cvlibs.net/datasets/kitti, nuScenes: nuscenes.org).*

| Criterion | KITTI 3D Object Detection | nuScenes |
|---|---|---|
| Sensors | 1 x 64-beam Velodyne HDL-64E, stereo colour cameras (left colour image used) | 32-beam LiDAR, 6 cameras (360 deg), 5 radars |
| Labelled frames | 7,481 train / 7,518 test (test labels withheld) | 1,000 scenes x 20 s; ~40k keyframes annotated at 2 Hz |
| Annotation | 3D boxes in camera frame, 2D boxes, occlusion/truncation flags, ~8 classes (Car, Pedestrian, Cyclist used here) | 3D boxes, 23 classes, attributes, visibility |
| Calibration | per-frame text file (P0-P3, R0_rect, Tr_velo_to_cam) | per-sensor extrinsics/intrinsics in a relational database (devkit needed) |
| Size | ~41 GB for needed training parts | hundreds of GB (full); "mini" a few GB |
| Format | PNG, flat float32 .bin, text | JPEG, .pcd.bin, JSON tables + `nuscenes-devkit` |
| Access | free registration | free registration, terms acceptance |
| Licence | CC BY-NC-SA 3.0 | non-commercial research terms (CC BY-NC-SA 4.0 for the data) |
| Hardware | expected to fit one consumer GPU (memory use of this repo is NOT yet measured) | multi-camera, much heavier |
| Evaluation | AP at IoU 0.7/0.5/0.5, Easy/Mod/Hard | NDS / mAP with centre-distance matching |

## Recommendation: **KITTI** as the primary dataset
* One camera + one LiDAR, simple text calibration -> the camera-LiDAR geometry (the core of this project) is easy to inspect and verify.
* Smaller and simpler to load, so a student with one GPU (or free Colab) can run every experiment.
* Standard, well-understood evaluation protocol and a large body of reference work.

Limitations to state honestly: only the forward-facing camera field of view is annotated; daytime, mostly clear weather in
one German city, so Experiment F (visibility) has **no reliable metadata** in KITTI and is not run. nuScenes (with night/rain
scene descriptions) is the natural extension for that experiment.
