"""
Aspect-preserving input geometry for foundation-model backbones (DINOv3).

Why this exists
---------------
The challenge panoramas are ~10:1 (800x81 cache, 6965x706 full resolution).
DINOv3's official eval preprocessing (dinov3/data/transforms.py,
``make_eval_transform``) is resize-256 + center-crop-224 on natural images —
published top teams anyway feed square 224x224 crops. Blindly squashing a
10:1 panorama to 224x224 destroys the aspect ratio (an unverified hypothesis
in the literature report), so this module implements the valid alternatives:

- ``native``     : pass the input through unchanged (the DINOv3 ConvNeXt
                   backbones are fully convolutional and the ViT uses RoPE
                   computed from the actual H, W, so both accept arbitrary
                   sizes; verified against the official hub models).
- ``resize``     : direct resize to ``target_hw``. Aspect-preserving only when
                   the input is already square (map patches 64x64 -> 224x224);
                   aspect-DISTORTING for panoramas — kept only as the explicit
                   square-resize ablation.
- ``resize_pad`` : aspect-preserving resize so the image fits INSIDE
                   ``target_hw``, then zero-pad (in normalized space, i.e.
                   ImageNet-mean color) bottom/right to exactly ``target_hw``.
- ``tile``       : split the width into chunks of at most ``max_tile_w``
                   pixels, ``resize_pad`` each chunk to ``tile_hw``, return a
                   5-D (B, T, C, h, w) tensor; the encoder averages the T tile
                   descriptors before the projection neck.

All transforms are deterministic and applied INSIDE the encoder wrapper
(src/dinov3_encoder.py), so training, validation, gallery encoding and
inference always see identical preprocessing. Pad value 0.0 in normalized
space equals the ImageNet channel mean — the least surprising constant input.
"""

import math
from typing import Mapping, Sequence, Tuple

import torch
import torch.nn.functional as F

MODES = ("native", "resize", "resize_pad", "tile")


def _hw(target_hw: Sequence[int]) -> Tuple[int, int]:
    th, tw = int(target_hw[0]), int(target_hw[1])
    if th <= 0 or tw <= 0:
        raise ValueError(f"target_hw must be positive, got {tuple(target_hw)}")
    return th, tw


def fit_size(h: int, w: int, target_hw: Sequence[int]) -> Tuple[int, int]:
    """Largest (new_h, new_w) with the aspect ratio of (h, w) fitting inside target_hw."""
    th, tw = _hw(target_hw)
    h, w = int(h), int(w)
    if h <= 0 or w <= 0:
        raise ValueError(f"input size must be positive, got {(h, w)}")
    scale = min(th / h, tw / w)
    new_h = min(max(1, int(round(h * scale))), th)
    new_w = min(max(1, int(round(w * scale))), tw)
    return new_h, new_w


def resize_exact(x: torch.Tensor, target_hw: Sequence[int]) -> torch.Tensor:
    """Direct bilinear resize to exactly target_hw (distorts aspect if it differs)."""
    th, tw = _hw(target_hw)
    if tuple(x.shape[-2:]) == (th, tw):
        return x
    return F.interpolate(x, size=(th, tw), mode="bilinear", align_corners=False)


def resize_pad(x: torch.Tensor, target_hw: Sequence[int], pad_value: float = 0.0) -> torch.Tensor:
    """Aspect-preserving fit inside target_hw, then pad bottom/right to exactly target_hw.

    x: (B, C, H, W). Returns (B, C, th, tw). The pad region is filled with
    ``pad_value`` (0.0 = ImageNet mean when x is already normalized).
    """
    th, tw = _hw(target_hw)
    h, w = int(x.shape[-2]), int(x.shape[-1])
    new_h, new_w = fit_size(h, w, (th, tw))
    if (new_h, new_w) != (h, w):
        x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False)
    pad_h, pad_w = th - new_h, tw - new_w
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, pad_w, 0, pad_h), value=float(pad_value))
    return x


def tile_bounds(w: int, max_tile_w: int) -> list:
    """Even split of width ``w`` into ceil(w/max_tile_w) consecutive [x0, x1) chunks."""
    w, max_tile_w = int(w), int(max_tile_w)
    if w <= 0 or max_tile_w <= 0:
        raise ValueError(f"width and max_tile_w must be positive, got {(w, max_tile_w)}")
    n = max(1, math.ceil(w / max_tile_w))
    base, rem = divmod(w, n)
    bounds, x0 = [], 0
    for i in range(n):
        x1 = x0 + base + (1 if i < rem else 0)
        bounds.append((x0, x1))
        x0 = x1
    return bounds


def make_tiles(x: torch.Tensor, tile_hw: Sequence[int], max_tile_w: int,
               pad_value: float = 0.0) -> torch.Tensor:
    """Split (B, C, H, W) along width into tiles, each resize_pad to tile_hw.

    Returns (B, T, C, th, tw) where T = ceil(W / max_tile_w). Tiles are
    consecutive, non-overlapping, and cover the full width; each tile is
    aspect-preserving resized/padded independently.
    """
    if x.ndim != 4:
        raise ValueError(f"expected a BCHW tensor, got shape {tuple(x.shape)}")
    th, tw = _hw(tile_hw)
    bounds = tile_bounds(int(x.shape[-1]), int(max_tile_w))
    tiles = [resize_pad(x[:, :, :, x0:x1], (th, tw), pad_value) for x0, x1 in bounds]
    return torch.stack(tiles, dim=1)


def apply_geometry(x: torch.Tensor, cfg: Mapping, pad_value: float = 0.0) -> torch.Tensor:
    """Apply the configured geometry to a normalized (B, C, H, W) tensor.

    ``cfg`` keys: ``mode`` (default "native"); ``target_hw`` for
    resize/resize_pad; ``tile_hw`` + optional ``max_tile_w`` (default:
    tile width) for tile. Returns a 4-D tensor for native/resize/resize_pad
    and a 5-D (B, T, C, h, w) tensor for tile.
    """
    mode = str(cfg.get("mode", "native")).lower()
    if mode == "native":
        return x
    if mode == "resize":
        return resize_exact(x, cfg["target_hw"])
    if mode == "resize_pad":
        return resize_pad(x, cfg["target_hw"], pad_value)
    if mode == "tile":
        tile_hw = cfg["tile_hw"]
        max_tile_w = int(cfg.get("max_tile_w", int(tile_hw[1])))
        return make_tiles(x, tile_hw, max_tile_w, pad_value)
    raise ValueError(f"unknown geometry mode {mode!r}; expected one of {MODES}")
