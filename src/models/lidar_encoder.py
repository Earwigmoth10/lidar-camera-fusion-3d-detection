"""LiDAR feature extractor: PointPillars-style (Lang et al., CVPR 2019) pillar encoder + 2D BEV backbone.

Why pillars: points -> per-pillar PointNet (Qi et al., 2017) -> pseudo-image -> ordinary 2D convolutions. This keeps
geometry learnable from raw points, avoids custom sparse-3D CUDA ops, and yields a BEV feature map in the same
metric grid that the camera features are lifted into (see fusion_modules.CameraToBEV).
This is a compact re-implementation written for this project, not a copy of the official code.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..preprocessing.point_cloud_utils import BEVGrid


def conv_bn_relu(cin, cout, k=3, s=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class PillarFeatureNet(nn.Module):
    """Points in a pillar -> one vector. Input per point: x,y,z,intensity + offset to pillar mean (3) + offset to pillar centre (2) = 9."""
    def __init__(self, out_channels: int, grid: BEVGrid):
        super().__init__()
        self.grid = grid
        self.linear = nn.Linear(9, out_channels, bias=False)
        self.norm = nn.BatchNorm1d(out_channels)

    def forward(self, pillars, coords, num_points):
        P, M, _ = pillars.shape
        mask = (torch.arange(M, device=pillars.device)[None, :] < num_points[:, None])          # (P,M)
        xyz = pillars[:, :, :3]
        mean = (xyz * mask[..., None]).sum(1, keepdim=True) / num_points.clamp(min=1)[:, None, None].to(pillars.dtype)
        r = self.grid.point_cloud_range
        cx = (coords[:, 1].to(pillars.dtype) + 0.5) * self.grid.voxel_size + r[0]
        cy = (coords[:, 2].to(pillars.dtype) + 0.5) * self.grid.voxel_size + r[1]
        f_centre = pillars[:, :, :2] - torch.stack([cx, cy], 1)[:, None, :]
        feats = torch.cat([pillars, xyz - mean, f_centre], dim=-1) * mask[..., None]
        x = self.linear(feats)                                                                   # (P,M,C)
        x = F.relu(self.norm(x.permute(0, 2, 1))).permute(0, 2, 1)
        return (x * mask[..., None]).max(dim=1).values                                           # (P,C), max-pool over points


class BEVBackbone(nn.Module):
    """3 down-sampling blocks (strides 2,4,8 w.r.t. the pillar grid) -> upsample to stride 2 -> concat -> fuse."""
    def __init__(self, in_ch, chans=(64, 128, 256), out_ch=64):
        super().__init__()
        blocks, cin = [], in_ch
        for c in chans:
            blocks.append(nn.Sequential(conv_bn_relu(cin, c, 3, 2), conv_bn_relu(c, c), conv_bn_relu(c, c)))
            cin = c
        self.blocks = nn.ModuleList(blocks)
        self.ups = nn.ModuleList([conv_bn_relu(c, out_ch, 1) for c in chans])
        self.out = conv_bn_relu(out_ch * len(chans), out_ch)

    def forward(self, x):
        feats = []
        for b in self.blocks:
            x = b(x); feats.append(x)
        size = feats[0].shape[-2:]
        ups = [F.interpolate(u(f), size=size, mode="bilinear", align_corners=False) if f.shape[-2:] != size else u(f)
               for u, f in zip(self.ups, feats)]
        return self.out(torch.cat(ups, dim=1))


class LidarEncoder(nn.Module):
    def __init__(self, grid: BEVGrid, pillar_channels=64, backbone_channels=(64, 128, 256), out_channels=64):
        super().__init__()
        if grid.out_stride != 2:
            raise ValueError("LidarEncoder produces stride-2 features; set model.out_stride: 2")
        self.grid, self.out_channels, self.pillar_channels = grid, out_channels, pillar_channels
        self.pfn = PillarFeatureNet(pillar_channels, grid)
        self.backbone = BEVBackbone(pillar_channels, tuple(backbone_channels), out_channels)

    def forward(self, batch: dict) -> torch.Tensor:
        """batch['pillars'] (P,M,4), batch['pillar_coords'] (P,3)=(b,ix,iy), batch['pillar_num_points'] (P,) -> (B,C,H,W)."""
        B = batch["lidar2img"].shape[0]
        nx, ny = self.grid.grid_size
        pillars = batch["pillars"]
        canvas = torch.zeros(B, nx, ny, self.pillar_channels, device=pillars.device, dtype=pillars.dtype)
        if pillars.shape[0] > 0:
            f = self.pfn(pillars, batch["pillar_coords"], batch["pillar_num_points"])
            c = batch["pillar_coords"]
            canvas[c[:, 0], c[:, 1], c[:, 2]] = f.to(canvas.dtype)
        x = self.backbone(canvas.permute(0, 3, 1, 2).contiguous())
        H, W = self.grid.bev_shape
        if x.shape[-2:] != (H, W):
            x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)
        return x
