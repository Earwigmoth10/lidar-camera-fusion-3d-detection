"""Training objective for the centre-based BEV detector.

    L = w_hm * L_hm  +  w_off * L_off  +  w_z * L_z  +  w_dim * L_dim  +  w_rot * L_rot

L_hm  : penalty-reduced pixel-wise focal loss (CornerNet/CenterNet). With p = sigmoid(logit), y the Gaussian target:
        positives (y==1): -(1-p)^a log p ;  negatives: -(1-y)^b p^a log(1-p) ;  summed and divided by #positives.
        Down-weights the ~99.99% easy background cells and softens the penalty next to an object's centre.
L_off : L1 between predicted and true sub-cell centre offset (dx,dy in [0,1)) at positive cells.
L_z   : L1 on the centre height z (metres).
L_dim : L1 on log(l), log(w), log(h) -> scale-invariant size error.
L_rot : L1 on (sin yaw, cos yaw) (+ optional unit-norm penalty). Avoids the +-pi discontinuity of regressing the angle.
Regression terms are averaged over positive cells only; frames with no objects contribute only L_hm (n_pos clamped to 1),
so empty frames are handled without NaNs. All terms are computed in fp32 for numerical stability under AMP.
Fusion-specific losses are deliberately NOT added: modality dropout already regularises the fusion (see fusion_model.py).
"""
from __future__ import annotations
import torch
import torch.nn as nn

DEFAULT_WEIGHTS = dict(heatmap=1.0, offset=1.0, z=1.0, dim=1.0, rot=1.0, unit_norm=0.0)


def heatmap_focal_loss(logits: torch.Tensor, target: torch.Tensor, alpha: float = 2.0, beta: float = 4.0, eps: float = 1e-4):
    p = torch.sigmoid(logits.float()).clamp(eps, 1 - eps)
    pos = target.eq(1).float()
    neg = 1.0 - pos
    pos_loss = torch.log(p) * (1 - p).pow(alpha) * pos
    neg_loss = torch.log(1 - p) * p.pow(alpha) * (1 - target).pow(beta) * neg
    n_pos = pos.sum().clamp(min=1.0)
    return -(pos_loss.sum() + neg_loss.sum()) / n_pos


def gather_at(reg: torch.Tensor, ind: torch.Tensor) -> torch.Tensor:
    """reg (B,D,H,W), ind (B,M) flat cell indices -> (B,M,D)."""
    B, D = reg.shape[:2]
    flat = reg.reshape(B, D, -1).permute(0, 2, 1)
    return flat.gather(1, ind.unsqueeze(-1).expand(-1, -1, D))


class DetectionLoss(nn.Module):
    def __init__(self, weights: dict | None = None):
        super().__init__()
        self.w = {**DEFAULT_WEIGHTS, **(weights or {})}

    def forward(self, out: dict, targets: dict) -> dict:
        hm = heatmap_focal_loss(out["heatmap"], targets["heatmap"])
        pred = gather_at(out["reg"].float(), targets["ind"])
        tgt, mask = targets["reg"].float(), targets["mask"].float()
        n = mask.sum().clamp(min=1.0)
        l1 = (pred - tgt).abs()
        term = lambda sl: (l1[..., sl].mean(-1) * mask).sum() / n
        off, z, dim, rot = term(slice(0, 2)), term(slice(2, 3)), term(slice(3, 6)), term(slice(6, 8))
        unit = ((pred[..., 6:8].norm(dim=-1) - 1).abs() * mask).sum() / n
        total = (self.w["heatmap"] * hm + self.w["offset"] * off + self.w["z"] * z + self.w["dim"] * dim
                 + self.w["rot"] * rot + self.w["unit_norm"] * unit)
        return dict(total=total, heatmap=hm.detach(), offset=off.detach(), z=z.detach(), dim=dim.detach(), rot=rot.detach())
