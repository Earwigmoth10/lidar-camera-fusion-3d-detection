# Methodology
**Status legend:** [executed] ran in the build sandbox, [written] implemented but not yet executed (PyTorch unavailable there).

1. **Data** [executed on synthetic fixtures only]: KITTI loader with integrity checks - file presence, readability, calibration
   sanity (rotation matrices, finite, focal > 0), box validity, point-cloud validity and two *independent* cross-modal checks
   (labels vs P2 2D boxes; real LiDAR points inside GT boxes). A first version of the label check re-used the same calibration on
   both sides and could not fail (circular); it was replaced (see DEVLOG).
2. **Splits**: contiguous-block split (default 70/15/15 of the 7,481 labelled frames) or externally supplied sequence-disjoint
   lists. KITTI's test labels are private, so the held-out test split is carved from the labelled frames. The test split is only
   evaluated with `--final-test`.
3. **LiDAR representation**: pillars (0.32 m, range x [0,70.4], y [-40,40], z [-3,1]; <=32 points/pillar, <=12,000 pillars).
   *Point-based* nets keep exact geometry but are costly and irregular; *3D voxel* nets need sparse-conv libraries;
   *pillars/BEV* use ordinary 2D convs and share a metric grid with camera features - chosen for portability and fusion.
4. **Camera**: letterbox 192x640, ImageNet normalisation, brightness/contrast jitter (no geometric aug).
5. **Augmentation**: global LiDAR rotation (+-22.5 deg) and scale (0.95-1.05) with the projection matrix updated as M' = M A^-1 (unit-tested to keep pixel positions invariant).
6. **Detector** (all three): centre-based BEV head - one heatmap per class + (dx,dy,z,log l,log w,log h,sin,cos); decoded by 3x3 peak
   extraction, top-k, optional rotated-BEV NMS. Recognised design family (CenterNet/CenterPoint); this is a compact
   re-implementation, **not** a reproduction of any published model.
7. **Camera-only (A)**: image features lifted to BEV by calibration-based sampling at K heights (OFT-style idea) -> BEV convs -> head.
8. **LiDAR-only (B)**: pillar encoder (PointNet per pillar) + 3-block BEV backbone -> head.
9. **Fusion (C)**: both encoders; camera features sampled into the *same* BEV cells; fusion = concat | gated | per-cell cross-attention over the K
   camera samples (query = LiDAR feature); modality dropout on the camera branch.
10. **Loss**: see `src/losses/detection_loss.py` (focal heatmap + L1 offset/z/log-size/sin-cos).
11. **Training**: AdamW, one-cycle LR, grad clipping, AMP on GPU, early stopping on *validation* loss, best/last checkpoints, history + curves, hardware log.
12. **Evaluation**: simplified KITTI-style R40 AP (3D and BEV), Easy/Moderate/Hard, IoU 0.7/0.5/0.5, distance bins; precision/recall at a fixed score; ms/frame, parameters, peak GPU memory.
    Not the official devkit (documented differences in `src/evaluation/metrics.py`).
