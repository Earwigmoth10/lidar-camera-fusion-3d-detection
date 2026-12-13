# Model architecture
![architecture](../results/figures/architecture.png)

| Block | Input -> Output | Notes |
|---|---|---|
| CameraEncoder | (B,3,192,640) -> (B,64,24,80) | ResNet-style (4 stages) + 2-level FPN, from scratch; optional torchvision ResNet-18 (ImageNet weights, frozen or fine-tuned) |
| PillarFeatureNet | (P,32,4) pillars -> (P,64) | 9-D decorated points -> Linear-BN-ReLU -> max over points |
| Scatter + BEVBackbone | (B,64,220,250) -> (B,64,110,125) | strides 2/4/8 blocks, upsampled and concatenated |
| CameraToBEV | (B,64,24,80) + lidar2img -> (B,K,64,110,125) + mask | K=4 heights; bilinear `grid_sample`; fp32 projection |
| Fusion (concat / gated / cross-attention) | LiDAR BEV + camera BEV -> (B,64,110,125) | cross-attn: query LiDAR cell, keys/values the K height samples |
| BEV conv net + CenterHead | -> heatmap (B,3,H,W), reg (B,8,H,W) | cell = 0.64 m |

**How the modalities interact.** For every BEV cell the camera branch contributes "what the image looks like along the vertical column
above this cell", found by projecting that column through the calibration. The LiDAR branch contributes "what 3D structure is here".
Cross-attention lets the LiDAR evidence choose which height's appearance to read; the gate/concat variants mix them
more directly. Cells outside the image or behind the camera receive no camera feature (mask), and the network is told so.
**Known weakness:** no depth is predicted, so image evidence is smeared along each viewing ray; the LiDAR branch must resolve depth.
Parameter counts and memory: **not yet measured** (`count_parameters` in `src/evaluation/evaluate.py` reports them at evaluation).
