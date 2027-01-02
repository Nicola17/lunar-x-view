"""
DINOv3 foundation-model encoders (Meta FAIR) for the cross-view pipeline.

Source: https://github.com/facebookresearch/dinov3 (paper: arXiv:2508.10104).
Hub entry points verified against dinov3/hub/backbones.py @ main:

- ``dinov3_convnext_tiny`` : ConvNeXt-T, 27.8M params, 768-d descriptor,
  fully convolutional (accepts any HxW; verified at 81x800, 96x800, 224x224).
- ``dinov3_vits16``        : ViT-S/16, 21.6M params, 384-d descriptor, RoPE
  positional embeddings computed from the actual H, W (accepts arbitrary
  sizes; verified at 81x800, 96x800, 224x224).

Both hub models return a pooled (B, D) descriptor from ``forward(x)``
(ConvNeXt: global average pool + final LayerNorm; ViT: normalized CLS token),
so this wrapper mirrors ``ResNetEncoder`` exactly: grayscale -> 3-channel
repeat -> ImageNet normalization (DINOv3's official preprocessing, see
dinov3/data/transforms.py: IMAGENET_DEFAULT_MEAN/STD) -> optional input
geometry (src/input_geometry.py) -> backbone -> linear projection to
embed_dim -> optional BN neck. Raw (unnormalized) embeddings are returned;
L2 normalization happens in the LightningModule as with the other encoders.

LICENSE / WEIGHTS (read before use)
-----------------------------------
Code and weights are distributed under the custom DINOv3 License
(https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md, last
updated 2025-08-19): royalty-free use/reproduction/modification permitted
with conditions — redistribution only under the same license with a copy of
the agreement, attribution in publications, and restricted-use clauses
(no military/warfare, nuclear, espionage, weapons end uses; export-control
compliance). We do NOT commit or redistribute weights in this repository.
Meta gates the weight downloads behind a license-acceptance form
(https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/);
the direct dl.fbaipublicfiles.com URLs return 403 AccessDenied without
accepting it (verified 2027-01-02). Do not bypass that gate: accept the
license, download the .pth locally, and pass its path as
``model.dinov3.weights_path`` (the hub ``weights`` argument accepts local
paths). Unit tests inject mock backbones and never download anything.
"""

from typing import Mapping, Optional, Sequence

import torch
import torch.nn as nn

from input_geometry import apply_geometry


class DinoV3Encoder(nn.Module):
    """DINOv3 backbone -> descriptor -> linear head -> optional BN neck.

    Args:
        arch: ``dinov3_convnext_tiny`` or ``dinov3_vits16`` (exact torch.hub
            entry-point names of the official facebookresearch/dinov3 repo).
        in_ch: input channels; the challenge data uses 1 (grayscale), repeated
            to 3 channels like ResNetEncoder.
        embed_dim: output embedding dimension D (128 keeps the controlled
            comparison with the ResNet baseline).
        pretrained: load pretrained weights via torch.hub (default True).
        weights_path: optional LOCAL .pth path passed to the hub ``weights``
            argument (the supported way to use weights downloaded after
            accepting the DINOv3 License). "" = hub default URL.
        frozen: freeze the backbone (requires_grad=False + kept in eval()
            mode during training) — the cheap feature-smoke / linear-probe
            mode; False fine-tunes end-to-end (the initial exp6 baseline).
        bn_neck: BatchNorm1d on the embedding, as in ConvEncoder/ResNetEncoder.
        imagenet_norm: normalize with ImageNet channel statistics (DINOv3
            official preprocessing; keep True).
        geometry: input-geometry config mapping (src/input_geometry.py),
            e.g. ``{"mode": "resize_pad", "target_hw": [96, 800]}``. Applied
            inside the encoder so train/val/gallery/inference all match.
        backbone: optional pre-built backbone module (test injection; skips
            torch.hub entirely). Must return (B, backbone_dim) from forward.
        backbone_dim: descriptor dim of an injected backbone; defaults to the
            verified per-arch table value.
        hub_repo: torch.hub repo (default "facebookresearch/dinov3").
    """

    # hub entry point -> backbone descriptor dim (verified against
    # dinov3/hub/backbones.py and by building both hub models with
    # pretrained=False: ConvNeXt-T dims[-1]=768, ViT-S/16 embed_dim=384)
    ARCHITECTURES = {
        "dinov3_convnext_tiny": 768,
        "dinov3_vits16": 384,
    }
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)
    HUB_REPO = "facebookresearch/dinov3"

    def __init__(self, arch: str = "dinov3_convnext_tiny", in_ch: int = 1,
                 embed_dim: int = 128, pretrained: bool = True,
                 weights_path: str = "", frozen: bool = False,
                 bn_neck: bool = True, imagenet_norm: bool = True,
                 geometry: Optional[Mapping] = None,
                 backbone: Optional[nn.Module] = None,
                 backbone_dim: Optional[int] = None,
                 hub_repo: Optional[str] = None):
        super().__init__()
        arch = str(arch).lower()
        if arch not in self.ARCHITECTURES:
            raise ValueError(
                f"unknown DINOv3 architecture {arch!r}; expected one of "
                f"{tuple(self.ARCHITECTURES)}")
        if int(in_ch) not in (1, 3):
            raise ValueError(f"DinoV3Encoder supports in_ch=1 or 3, got {in_ch}")

        if backbone is None:
            backbone = self._load_hub_backbone(
                arch, bool(pretrained), str(weights_path or ""),
                str(hub_repo or "") or self.HUB_REPO)
        self.backbone = backbone

        feat_dim = int(backbone_dim) if backbone_dim is not None \
            else self.ARCHITECTURES[arch]
        self.fc = nn.Linear(feat_dim, int(embed_dim), bias=not bn_neck)
        self.bn_neck = nn.BatchNorm1d(int(embed_dim)) if bn_neck else None
        self.embed_dim = int(embed_dim)
        self.arch = arch
        self.in_ch = int(in_ch)
        self.pretrained = bool(pretrained)
        self.imagenet_norm = bool(imagenet_norm)
        self.frozen = bool(frozen)
        self.geometry = dict(geometry) if geometry else {"mode": "native"}
        if self.frozen:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
        self.register_buffer(
            "input_mean", torch.tensor(self.IMAGENET_MEAN).view(1, 3, 1, 1),
            persistent=False)
        self.register_buffer(
            "input_std", torch.tensor(self.IMAGENET_STD).view(1, 3, 1, 1),
            persistent=False)

    @staticmethod
    def _load_hub_backbone(arch: str, pretrained: bool, weights_path: str,
                           hub_repo: str) -> nn.Module:
        """Build the official hub backbone; fail with license guidance, not a bare error."""
        kwargs = {"pretrained": pretrained}
        if weights_path:
            kwargs["weights"] = weights_path
        try:
            return torch.hub.load(hub_repo, arch, **kwargs)
        except Exception as e:
            raise RuntimeError(
                f"could not build DINOv3 backbone {arch!r} via torch.hub "
                f"(repo {hub_repo!r}): {e}\n"
                "DINOv3 weights are distributed by Meta under the custom DINOv3 "
                "License (github.com/facebookresearch/dinov3/blob/main/LICENSE.md). "
                "The download URLs are gated behind Meta's license-acceptance form "
                "(ai.meta.com/resources/models-and-libraries/dinov3-downloads/); "
                "direct dl.fbaipublicfiles.com URLs return 403 AccessDenied without "
                "accepting it. Accept the license, download the .pth locally, and "
                "pass its path as model.dinov3.weights_path — do not bypass the gate "
                "or use unofficial weights.") from e

    def train(self, mode: bool = True):
        """Keep a frozen backbone in eval() mode even when the encoder trains."""
        super().train(mode)
        if self.frozen:
            self.backbone.eval()
        return self

    def _prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        """(B, in_ch, H, W) in [0, 1] -> normalized 3-channel -> geometry.

        Returns a 4-D tensor (native/resize/resize_pad) or 5-D (B, T, C, h, w)
        (tile). Padding uses 0.0 in normalized space = ImageNet mean color.
        """
        if x.ndim != 4:
            raise ValueError(f"expected a BCHW tensor, got shape {tuple(x.shape)}")
        if self.in_ch == 1:
            if x.shape[1] != 1:
                raise ValueError(f"expected 1 input channel, got {x.shape[1]}")
            x = x.repeat(1, 3, 1, 1)
        elif x.shape[1] != 3:
            raise ValueError(f"expected 3 input channels, got {x.shape[1]}")
        if self.imagenet_norm:
            x = (x - self.input_mean) / self.input_std
        return apply_geometry(x, self.geometry, pad_value=0.0)

    def backbone_features(self, x: torch.Tensor) -> torch.Tensor:
        """Prepared input -> backbone descriptor(s): (B, D) or (B, T, D) for tiles."""
        x = self._prepare_input(x)
        if x.ndim == 5:
            B, T, C, H, W = x.shape
            z = self.backbone(x.reshape(B * T, C, H, W))
            return z.reshape(B, T, -1)
        z = self.backbone(x)
        if z.ndim > 2:  # defensive: pool token maps if a backbone returns them
            z = z.flatten(2).mean(-1)
        return z

    def pooled(self, x: torch.Tensor) -> torch.Tensor:
        """Backbone descriptor before the projection head (tile-averaged)."""
        z = self.backbone_features(x)
        if z.ndim == 3:
            z = z.mean(dim=1)
        return z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, in_ch, H, W) float in [0, 1] -> (B, embed_dim) raw embedding.

        Tile geometry: the T per-tile backbone descriptors are averaged BEFORE
        the projection neck, so the BN neck always sees one vector per sample.
        """
        z = self.pooled(x)
        if z.shape[-1] != self.fc.in_features:
            raise RuntimeError(
                f"backbone returned dim {z.shape[-1]} but the projection head "
                f"expects {self.fc.in_features} (arch {self.arch!r})")
        z = self.fc(z)
        if self.bn_neck is not None:
            z = self.bn_neck(z)
        return z
