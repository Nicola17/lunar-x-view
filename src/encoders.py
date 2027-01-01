"""
Configurable CNN encoders for the cross-view baseline.

Two independent towers (separate weights, same configured family):

- panorama encoder:  (B, 1, 81, 200) -> (B, D)   [panoramas_200x81 cache]
- map-patch encoder: (B, 1, S, S)    -> (B, D)   [S = patch_size]

``model.backbone`` selects the original ConvEncoder or a torchvision ResNet-18/
ResNet-34 with optional ImageNet pretraining. Both return RAW (unnormalized)
embeddings; L2 normalization happens in the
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
import torch.nn.functional as F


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

    def pooled(self, x: torch.Tensor) -> torch.Tensor:
        """Conv trunk + adaptive pool + flatten, before the embedding head."""
        return self.pool(self.features(x)).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, in_ch, H, W) float in [0, 1] -> (B, embed_dim) raw embedding."""
        z = self.fc(self.pooled(x))
        if self.bn_neck is not None:
            z = self.bn_neck(z)
        return z


class ResNetEncoder(nn.Module):
    """Torchvision ResNet -> global average pool -> linear embedding head.

    Args:
        arch: ``resnet18`` or ``resnet34``.
        in_ch: input channels; the challenge data uses 1 (grayscale).
        embed_dim: output embedding dimension D.
        pretrained: initialize from ImageNet1K-V1 weights (torchvision downloads
            and caches them on first use).
        bn_neck: apply BatchNorm1d to the embedding, as in ConvEncoder.
        imagenet_norm: normalize with ImageNet channel statistics before the
            pretrained stem.

    Grayscale handling: a 1-channel input is repeated to 3 channels instead of
    summing/averaging the pretrained RGB filters. Together with per-channel
    ImageNet normalization this preserves the activation distribution expected
    by the pretrained convolution and BatchNorm layers. Only the first
    convolution pays the extra input-channel cost; all remaining computation
    is identical to a 3-channel ResNet.

    ResNet uses global average pooling, so the ConvEncoder ``pool_hw`` and
    ``channels`` settings do not apply. The embedding head and optional BN neck
    intentionally match ConvEncoder to keep backbone comparisons controlled.
    """

    ARCHITECTURES = ("resnet18", "resnet34")
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(self, arch: str = "resnet18", in_ch: int = 1,
                 embed_dim: int = 128, pretrained: bool = True,
                 bn_neck: bool = True, imagenet_norm: bool = True):
        super().__init__()
        arch = str(arch).lower()
        if arch not in self.ARCHITECTURES:
            raise ValueError(
                f"unknown ResNet architecture {arch!r}; expected {self.ARCHITECTURES}")
        if int(in_ch) not in (1, 3):
            raise ValueError(f"ResNetEncoder supports in_ch=1 or 3, got {in_ch}")
        try:
            from torchvision import models
        except ImportError as e:
            raise ImportError("ResNetEncoder requires torchvision") from e

        constructors = {
            "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
            "resnet34": (models.resnet34, models.ResNet34_Weights.IMAGENET1K_V1),
        }
        constructor, imagenet_weights = constructors[arch]
        backbone = constructor(weights=imagenet_weights if pretrained else None)

        self.features = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
            backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4,
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(backbone.fc.in_features, int(embed_dim),
                            bias=not bn_neck)
        self.bn_neck = nn.BatchNorm1d(int(embed_dim)) if bn_neck else None
        self.embed_dim = int(embed_dim)
        self.arch = arch
        self.in_ch = int(in_ch)
        self.pretrained = bool(pretrained)
        self.imagenet_norm = bool(imagenet_norm)
        self.register_buffer(
            "input_mean", torch.tensor(self.IMAGENET_MEAN).view(1, 3, 1, 1),
            persistent=False)
        self.register_buffer(
            "input_std", torch.tensor(self.IMAGENET_STD).view(1, 3, 1, 1),
            persistent=False)

    def _prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        """Convert challenge grayscale input to the pretrained 3-channel stem."""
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
        return x

    def pooled(self, x: torch.Tensor) -> torch.Tensor:
        """ResNet trunk + global average pool, before the embedding head."""
        return self.pool(self.features(self._prepare_input(x))).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, in_ch, H, W) float in [0, 1] -> (B, embed_dim) raw embedding."""
        z = self.fc(self.pooled(x))
        if self.bn_neck is not None:
            z = self.bn_neck(z)
        return z


class ConvDecoder(nn.Module):
    """Mirror-style decoder: linear -> small spatial map -> upsample blocks -> image.

    Outputs sigmoid activations in [0, 1] at exactly ``out_hw`` (final bilinear
    interpolate handles sizes that are not powers of two, e.g. the 81x200 pano).
    """

    def __init__(self, embed_dim: int, out_hw, in_ch: int = 1,
                 channels=(128, 64, 32)):
        super().__init__()
        out_h, out_w = int(out_hw[0]), int(out_hw[1])
        n_up = max(1, len(channels) - 1)
        self.h0 = max(1, out_h // (2 ** n_up))
        self.w0 = max(1, out_w // (2 ** n_up))
        self.out_hw = (out_h, out_w)
        self.fc = nn.Linear(int(embed_dim), int(channels[0]) * self.h0 * self.w0)
        blocks = []
        c_in = int(channels[0])
        for c_out in channels[1:]:
            blocks += [nn.Upsample(scale_factor=2, mode="nearest"),
                       nn.Conv2d(c_in, int(c_out), 3, padding=1),
                       nn.ReLU(inplace=True)]
            c_in = int(c_out)
        self.blocks = nn.Sequential(*blocks)
        self.out_conv = nn.Conv2d(c_in, in_ch, 3, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(z.shape[0], -1, self.h0, self.w0)
        h = self.blocks(h)
        h = F.interpolate(h, size=self.out_hw, mode="bilinear", align_corners=False)
        return torch.sigmoid(self.out_conv(h))


class VAEEncoder(nn.Module):
    """Variational encoder: ConvEncoder trunk + μ/log σ² heads + reparameterization
    + reconstruction decoder.

    ``encode(x)`` returns (μ, log σ²); ``forward_full(x)`` additionally samples
    z = μ + σ·ε (reparameterization trick) and decodes it. The trunk uses
    bn_neck=False — the KL term shapes the latent geometry instead.
    """

    def __init__(self, in_ch: int = 1, channels=(32, 64, 128, 256),
                 embed_dim: int = 128, pool_hw=(4, 4), out_hw=(64, 64),
                 decoder_channels=(128, 64, 32)):
        super().__init__()
        self.trunk = ConvEncoder(in_ch=in_ch, channels=channels, embed_dim=embed_dim,
                                 pool_hw=pool_hw, bn_neck=False)
        feat_dim = int(channels[-1]) * int(pool_hw[0]) * int(pool_hw[1])
        self.fc_mu = nn.Linear(feat_dim, int(embed_dim))
        self.fc_logvar = nn.Linear(feat_dim, int(embed_dim))
        self.decoder = ConvDecoder(int(embed_dim), out_hw, in_ch=in_ch,
                                   channels=decoder_channels)
        self.embed_dim = int(embed_dim)

    def encode(self, x: torch.Tensor):
        """x -> (μ, log σ²); log σ² clamped for numerical stability."""
        p = self.trunk.pooled(x)
        mu = self.fc_mu(p)
        logvar = self.fc_logvar(p).clamp(-8.0, 8.0)
        return mu, logvar

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward_full(self, x: torch.Tensor, sample: bool = True):
        """x -> (μ, log σ², z, reconstruction); z sampled unless sample=False."""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar) if sample else mu
        return mu, logvar, z, self.decode(z)
