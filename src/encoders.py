"""
Small configurable CNN encoders for the first cross-view baseline.

Two independent towers (separate weights, same class):

- panorama encoder:  (B, 1, 81, 200) -> (B, D)   [panoramas_200x81 cache]
- map-patch encoder: (B, 1, S, S)    -> (B, D)   [S = patch_size]

Both return RAW (unnormalized) embeddings; L2 normalization happens in the
LightningModule so pre-normalization norms can be logged as a health metric
(a shrinking raw norm means the embedding head is dying).

Design notes:
- stride-2 Conv-BN-ReLU blocks, channel widths from config
- AdaptiveAvgPool2d to a coarse grid (pool_hw) instead of 1x1: keeps some
  spatial layout, which matters for cross-view matching (the left half of a
  panorama shows different terrain than the right half)
- a linear head maps the pooled grid to embed_dim
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Conv -> BN -> ReLU with stride 2 (spatial halving)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConvEncoder(nn.Module):
    """Configurable CNN -> coarse spatial pool -> linear embedding head.

    Args:
        in_ch: input channels (1 for grayscale)
        channels: channel width after each stride-2 block
        embed_dim: output embedding dimension D
        pool_hw: (h, w) adaptive-pool grid before the linear head
        bn_neck: apply BatchNorm1d to the embedding ("BN neck", standard in
            ReID/metric learning). Verified necessary here: without it the
            fc bias dominates the tiny pooled features at init, so every
            input maps to nearly the same vector (offdiag cosine ~0.99) and
            cosine-triplet training stalls at the margin floor. The BN neck
            removes the constant component and restores per-sample signal.
    """

    def __init__(self, in_ch: int = 1, channels=(32, 64, 128, 256),
                 embed_dim: int = 128, pool_hw=(4, 4), bn_neck: bool = True):
        super().__init__()
        blocks = []
        ch = in_ch
        for c in channels:
            blocks.append(ConvBlock(ch, int(c)))
            ch = int(c)
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((int(pool_hw[0]), int(pool_hw[1])))
        self.fc = nn.Linear(ch * int(pool_hw[0]) * int(pool_hw[1]), int(embed_dim),
                            bias=not bn_neck)
        self.bn_neck = nn.BatchNorm1d(int(embed_dim)) if bn_neck else None
        self.embed_dim = int(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, in_ch, H, W) float in [0, 1] -> (B, embed_dim) raw embedding."""
        f = self.features(x)
        p = self.pool(f).flatten(1)
        z = self.fc(p)
        if self.bn_neck is not None:
            z = self.bn_neck(z)
        return z
