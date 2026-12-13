# Research background (beginner-friendly)

## 1. Camera imaging
* **RGB image**: a grid of pixels, each with red/green/blue intensities (0-255). KITTI images are 1242 x 375.
* **Resolution**: number of pixels (width x height). More pixels = finer detail, more compute.
* **Pixel coordinates**: (u, v) with u to the right, v **down**, origin at the top-left.
* **Visual features**: edges, colours, textures, shapes - what distinguishes a car from a wall. Cameras are rich in appearance but give **no direct distance**; a small far car and a big near car look alike.
* **CNN**: stacks of small learned filters slid over the image; early layers detect edges, deeper ones parts and objects. Striding/pooling shrinks the map (our encoder outputs 1/8 resolution).

## 2. LiDAR sensing
* **LiDAR** (Light Detection And Ranging) fires short laser pulses and measures the **time of flight** t; distance = c*t/2 (c = speed of light). A spinning unit (64 beams in KITTI) does this ~10 times per second in all directions.
* **Point cloud**: the set of measured 3D points. Each has **x, y, z** (KITTI LiDAR frame: x forward, y left, z up, metres) and an **intensity** (reflectivity of the surface, 0-1).
* **Density**: points per area drops with the square of distance - a car at 5 m may have thousands of points, at 50 m only a few dozen. Detection therefore degrades with range.
* LiDAR gives accurate geometry independent of ambient light, but no colour/texture, is sparse, and is affected by rain/fog/dust and reflective or dark surfaces.

## 3. Sensor fusion
* **Complementary**: camera = dense appearance (class, texture, lane markings, distant small objects); LiDAR = precise 3D position, shape, free of lighting.
* **Calibration** is required to say *which pixel a LiDAR point corresponds to*: intrinsics (focal length, principal point of the camera) and extrinsics (rotation + translation between LiDAR and camera). A few centimetres or a fraction of a degree of error shifts far points by many pixels.
* **Early fusion**: merge raw data (e.g. colour the points with pixel values, or add depth channels to the image). Simple and information-preserving, but needs perfect alignment and mixes very different data types before any learning.
* **Intermediate (feature) fusion**: each sensor has its own encoder; learned feature maps are combined (concat, gating, attention) *before* the detection head. Flexible and typically strong; needs a shared geometric frame - **our choice** (BEV grid).
* **Late fusion**: each sensor produces detections; they are merged (e.g. by score/NMS). Modular and robust to one sensor failing, but cannot exploit cross-modal evidence for hard cases.

## 4. 3D object detection
* **2D detection**: axis-aligned rectangle in the image (x1,y1,x2,y2).
* **3D detection**: an oriented cuboid in metric space: centre (x,y,z), size (length, width, height), and **orientation** (yaw, rotation about the vertical axis) - plus class and confidence.
* **Evaluation**: a prediction is correct if its **IoU** (intersection over union of volumes, or of BEV footprints) with a ground-truth box exceeds a threshold (KITTI: 0.7 for cars, 0.5 for pedestrians/cyclists). **AP** is the area under the precision-recall curve; KITTI reports Easy/Moderate/Hard by object size, occlusion, truncation.

## 5. Coordinate systems and projection (used in this repo)
```
X_rect = R0_rect * Tr_velo_to_cam * X_lidar          (extrinsics: LiDAR frame -> rectified camera frame)
[u*d, v*d, d]  = P2 * [X_rect; 1]                    (intrinsics + perspective: camera frame -> pixels, d = depth)
u = (fx*x + cx*z + tx) / (z + tz),  v = (fy*y + cy*z + ty) / (z + tz)
```
Resizing the image by factor s multiplies (u, v) by s, i.e. replace P by diag(s,s,1)*P. Horizontal flips or crops would need
matching matrix changes; this repo uses letterbox resize only (see `src/preprocessing/camera_preprocessing.py`).
