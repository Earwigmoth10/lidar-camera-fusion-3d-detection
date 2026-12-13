"""Camera->BEV lifting and camera/LiDAR feature fusion operators.

Spatial correspondence (the key design decision)
------------------------------------------------
LiDAR features live on a metric BEV grid. For every BEV cell we know its (x,y) in the LiDAR frame, and we pick K
heights z_k. Each 3D point (x,y,z_k) is projected into the image with the dataset calibration (already adapted to the
resized image, see CameraPreprocessor) and camera features are bilinearly sampled there. So camera feature (k) at a
cell is *the image evidence along the vertical column above that cell*. This follows the idea of the
Orthographic Feature Transform (Roddick et al., BMVC 2019) using sampling instead of voxel integral images.
Fusion therefore happens between features that refer to the SAME place in the world, not between unrelated vectors.
Limitation: no depth is estimated, so a pixel's feature is placed at every cell along its viewing ray; the LiDAR
branch is what disambiguates depth.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..preprocessing.point_cloud_utils import BEVGrid
from .lidar_encoder import conv_bn_relu


class CameraToBEV(nn.Module):
    def __init__(self, grid: BEVGrid, z_samples, image_hw, min_depth: float = 0.1):
        super().__init__()
        centres = torch.from_numpy(grid.cell_centers())                     # (H,W,2)
        H, W = centres.shape[:2]
        K = len(z_samples)
        pts = torch.ones(K, H, W, 4)
        pts[..., :2] = centres[None]
        for k, z in enumerate(z_samples):
            pts[k, :, :, 2] = z
        self.register_buffer("points", pts.reshape(-1, 4), persistent=False)
        self.K, self.H, self.W, self.image_hw, self.min_depth = K, H, W, tuple(image_hw), min_depth

    def forward(self, feat: torch.Tensor, lidar2img: torch.Tensor):
        """feat (B,C,Hf,Wf); lidar2img (B,3,4) for the network input image. -> (B,K,C,H,W) features, (B,K,H,W) validity mask."""
        B, C = feat.shape[:2]
        with torch.autocast(device_type=feat.device.type, enabled=False):   # pixel coordinates need fp32 precision
            uvd = torch.einsum("bij,nj->bni", lidar2img.float(), self.points)  # (B,N,3)
            d = uvd[..., 2]
            ds = d.clamp(min=self.min_depth)
            Hi, Wi = self.image_hw
            gx, gy = uvd[..., 0] / ds / Wi * 2 - 1, uvd[..., 1] / ds / Hi * 2 - 1
            inside = (d > self.min_depth) & (gx > -1) & (gx < 1) & (gy > -1) & (gy < 1)
            grid = torch.stack([gx, gy], -1).view(B, self.K * self.H, self.W, 2)
            sampled = F.grid_sample(feat.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        sampled = sampled.view(B, C, self.K, self.H, self.W).permute(0, 2, 1, 3, 4)
        mask = inside.view(B, self.K, self.H, self.W)
        sampled = sampled * mask[:, :, None].to(sampled.dtype)
        return sampled.to(feat.dtype), mask


def masked_mean(cam: torch.Tensor, mask: torch.Tensor):
    """cam (B,K,C,H,W), mask (B,K,H,W) -> mean over valid heights (B,C,H,W) and fraction valid (B,1,H,W)."""
    m = mask[:, :, None].to(cam.dtype)
    mean = (cam * m).sum(1) / m.sum(1).clamp(min=1.0)
    return mean, m.mean(1)


class BEVConvNet(nn.Module):
    def __init__(self, cin, cout, n=2):
        super().__init__()
        self.net = nn.Sequential(conv_bn_relu(cin, cout), *[conv_bn_relu(cout, cout) for _ in range(n - 1)])

    def forward(self, x): return self.net(x)


class ConcatFusion(nn.Module):
    """Baseline (Experiment C): spatially aligned channel concatenation (+ camera-validity channel) -> conv."""
    def __init__(self, c_lidar, c_cam, out):
        super().__init__()
        self.conv = conv_bn_relu(c_lidar + c_cam + 1, out)

    def forward(self, lidar, cam, mask):
        cm, valid = masked_mean(cam, mask)
        return self.conv(torch.cat([lidar, cm, valid], 1))


class GatedFusion(nn.Module):
    """Learned per-cell gate decides how much camera evidence to add to the LiDAR feature."""
    def __init__(self, c_lidar, c_cam, out):
        super().__init__()
        self.proj = nn.Conv2d(c_cam, c_lidar, 1)
        self.gate = nn.Sequential(nn.Conv2d(c_lidar + c_cam + 1, c_lidar, 3, 1, 1), nn.Sigmoid())
        self.out = conv_bn_relu(c_lidar, out)

    def forward(self, lidar, cam, mask):
        cm, valid = masked_mean(cam, mask)
        g = self.gate(torch.cat([lidar, cm, valid], 1))
        return self.out(lidar + g * self.proj(cm))


class CrossAttentionFusion(nn.Module):
    """Per-cell cross-modal attention.

    Query  = LiDAR feature of the cell. Keys/values = the K camera features sampled along the vertical column
    above the same cell. The LiDAR evidence ("something solid is here, ~1.5 m tall") decides which height's image
    appearance to read. Cells whose column is not visible in the image get zero camera contribution.
    """
    def __init__(self, c_lidar, c_cam, out, heads: int = 4):
        super().__init__()
        assert c_lidar % heads == 0, "c_lidar must be divisible by heads"
        self.heads, self.hd = heads, c_lidar // heads
        self.q = nn.Conv2d(c_lidar, c_lidar, 1)
        self.k = nn.Conv2d(c_cam, c_lidar, 1)
        self.v = nn.Conv2d(c_cam, c_lidar, 1)
        self.proj = nn.Conv2d(c_lidar, c_lidar, 1)
        self.norm = nn.BatchNorm2d(c_lidar)
        self.out = conv_bn_relu(c_lidar, out)

    def forward(self, lidar, cam, mask):
        B, K, Cc, H, W = cam.shape
        q = self.q(lidar).view(B, 1, self.heads, self.hd, H, W)
        flat = cam.reshape(B * K, Cc, H, W)
        k = self.k(flat).view(B, K, self.heads, self.hd, H, W)
        v = self.v(flat).view(B, K, self.heads, self.hd, H, W)
        attn = (q * k).sum(3) / math.sqrt(self.hd)                    # (B,K,heads,H,W)
        attn = attn.masked_fill(~mask[:, :, None], -1e4).softmax(dim=1)
        ctx = (attn[:, :, :, None] * v).sum(1).reshape(B, -1, H, W)   # (B,C,H,W)
        any_valid = mask.any(1, keepdim=True).to(ctx.dtype)
        return self.out(self.norm(lidar + self.proj(ctx * any_valid)))


def build_fusion(kind: str, c_lidar: int, c_cam: int, out: int, heads: int = 4) -> nn.Module:
    kind = kind.lower()
    if kind == "concat": return ConcatFusion(c_lidar, c_cam, out)
    if kind == "gated": return GatedFusion(c_lidar, c_cam, out)
    if kind in ("cross_attention", "attention"): return CrossAttentionFusion(c_lidar, c_cam, out, heads)
    raise ValueError(f"unknown fusion type '{kind}' (concat | gated | cross_attention)")
