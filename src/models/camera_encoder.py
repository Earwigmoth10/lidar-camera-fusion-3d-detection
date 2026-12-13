"""Camera feature extractor: ResNet-style CNN + light FPN neck, output stride 8.

Backbones
  * ``tiny_resnet`` (default): small ResNet-style network trained FROM SCRATCH. No external weights.
  * ``resnet18``: torchvision ResNet-18 (He et al., CVPR 2016). With ``pretrained=True`` it loads the torchvision
    ``IMAGENET1K_V1`` weights (trained on ImageNet-1k; torchvision code is BSD-3-Clause, ImageNet data is for
    non-commercial research - check terms before redistribution). ``freeze_backbone=True`` freezes all backbone
    parameters AND keeps their BatchNorm layers in eval mode; otherwise the backbone is fine-tuned.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(cout)
        self.short = None if (stride == 1 and cin == cout) else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)), inplace=True)
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.short is None else self.short(x)), inplace=True)


def _stage(cin, cout, stride):
    return nn.Sequential(BasicBlock(cin, cout, stride), BasicBlock(cout, cout, 1))


class CameraEncoder(nn.Module):
    output_stride = 8

    def __init__(self, backbone: str = "tiny_resnet", out_channels: int = 64, pretrained: bool = False, freeze_backbone: bool = False):
        super().__init__()
        self.backbone_name, self.freeze_backbone = backbone, freeze_backbone
        if backbone == "tiny_resnet":
            self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                                      nn.Conv2d(32, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
            self.layer1, self.layer2, self.layer3 = _stage(32, 64, 2), _stage(64, 128, 2), _stage(128, 256, 2)
        elif backbone == "resnet18":
            from torchvision.models import resnet18, ResNet18_Weights
            net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
            self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
            self.layer1, self.layer2, self.layer3 = net.layer1, net.layer2, net.layer3
        else:
            raise ValueError(f"unknown camera backbone '{backbone}' (use tiny_resnet | resnet18)")
        self.lat2 = nn.Conv2d(128, out_channels, 1); self.lat3 = nn.Conv2d(256, out_channels, 1)
        self.fuse = nn.Sequential(nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))
        self.out_channels = out_channels
        if freeze_backbone:
            for m in (self.stem, self.layer1, self.layer2, self.layer3):
                for p in m.parameters():
                    p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:  # frozen backbone must not update BN running statistics
            for m in (self.stem, self.layer1, self.layer2, self.layer3):
                m.eval()
        return self

    def forward(self, image: torch.Tensor) -> dict:
        """image (B,3,H,W) -> {'features': (B,C,H/8,W/8), 'intermediate': [c2 (stride 8), c3 (stride 16)]}"""
        x = self.layer1(self.stem(image))
        c2 = self.layer2(x)
        c3 = self.layer3(c2)
        p2 = self.lat2(c2)
        p3 = F.interpolate(self.lat3(c3), size=p2.shape[-2:], mode="bilinear", align_corners=False)
        return {"features": self.fuse(p2 + p3), "intermediate": [c2, c3]}
