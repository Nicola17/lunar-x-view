"""
Lunar X-view: Baseline model architectures.

This module contains model definitions for cross-view geolocalization.
The core challenge: match a ground-level 360° panorama to a top-down orbital map.

Key difficulties:
- Extreme viewpoint difference (ground vs. orbital)
- Illumination mismatch (variable sun angle in panos vs. fixed in map)
- No elevation data (pixels only)
- Repetitive terrain (craters look similar)
"""

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Standard convolutional block: Conv -> BN -> ReLU."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=kernel // 2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class PanoramaEncoder(nn.Module):
    """
    CNN encoder for 360° panoramas.

    Input: (B, 1, H, W) grayscale panorama (typically 706x6965, often downscaled)
    Output: (B, embed_dim) global descriptor

    The panorama is treated as a wide image. We use strided convolutions
    to progressively reduce spatial dimensions while increasing channels.
    """

    def __init__(self, embed_dim: int = 512, in_height: int = 176, in_width: int = 1741):
        super().__init__()
        self.embed_dim = embed_dim

        # Encoder: progressively downsample
        self.encoder = nn.Sequential(
            ConvBlock(1, 32, stride=2),      # H/2, W/2
            ConvBlock(32, 64, stride=2),     # H/4, W/4
            ConvBlock(64, 128, stride=2),    # H/8, W/8
            ConvBlock(128, 256, stride=2),   # H/16, W/16
            ConvBlock(256, 512, stride=2),   # H/32, W/32
        )

        # Adaptive pooling to handle variable input sizes
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 1, H, W) panorama image, values in [0, 1]
        Returns:
            (B, embed_dim) L2-normalized descriptor
        """
        features = self.encoder(x)
        pooled = self.pool(features).flatten(1)
        embed = self.fc(pooled)
        return F.normalize(embed, p=2, dim=1)


class MapPatchEncoder(nn.Module):
    """
    CNN encoder for orbital map patches.

    Input: (B, 1, H, W) map patch (square, e.g., 64x64 or 128x128 pixels)
    Output: (B, embed_dim) descriptor

    Should produce descriptors in the SAME embedding space as PanoramaEncoder
    for cross-view matching.
    """

    def __init__(self, embed_dim: int = 512):
        super().__init__()
        self.embed_dim = embed_dim

        self.encoder = nn.Sequential(
            ConvBlock(1, 32, stride=2),
            ConvBlock(32, 64, stride=2),
            ConvBlock(64, 128, stride=2),
            ConvBlock(128, 256, stride=2),
            ConvBlock(256, 512, stride=2),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 1, H, W) map patch, values in [0, 1]
        Returns:
            (B, embed_dim) L2-normalized descriptor
        """
        features = self.encoder(x)
        pooled = self.pool(features).flatten(1)
        embed = self.fc(pooled)
        return F.normalize(embed, p=2, dim=1)


class CrossViewMatcher(nn.Module):
    """
    Siamese-style cross-view matching network.

    Encodes panoramas and map patches into a shared embedding space,
    then matches via cosine similarity.

    Training: contrastive loss (matched pairs close, unmatched pairs far)
    Inference: slide over map, find patch with highest similarity
    """

    def __init__(self, embed_dim: int = 512):
        super().__init__()
        self.pano_encoder = PanoramaEncoder(embed_dim=embed_dim)
        self.map_encoder = MapPatchEncoder(embed_dim=embed_dim)
        self.embed_dim = embed_dim

        # Learnable temperature for similarity scaling
        self.logit_scale = nn.Parameter(torch.log(torch.tensor(10.0)))

    def encode_panorama(self, pano: torch.Tensor) -> torch.Tensor:
        """Encode panorama to embedding. Input: (B, 1, H, W)"""
        return self.pano_encoder(pano)

    def encode_map_patch(self, patch: torch.Tensor) -> torch.Tensor:
        """Encode map patch to embedding. Input: (B, 1, H, W)"""
        return self.map_encoder(patch)

    def similarity(self, pano_embed: torch.Tensor, map_embed: torch.Tensor) -> torch.Tensor:
        """
        Compute scaled cosine similarity between panorama and map embeddings.

        Args:
            pano_embed: (B, D) panorama descriptors
            map_embed: (B, D) or (N, D) map descriptors

        Returns:
            (B,) or (B, N) similarity scores
        """
        scale = self.logit_scale.exp().clamp(max=100)
        return scale * (pano_embed @ map_embed.T)

    def forward(
        self,
        pano: torch.Tensor,
        map_patch: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass for training.

        Args:
            pano: (B, 1, H, W) panorama images
            map_patch: (B, 1, H, W) corresponding map patches

        Returns:
            pano_embed, map_embed, similarity_matrix
        """
        pano_embed = self.encode_panorama(pano)
        map_embed = self.encode_map_patch(map_patch)
        sim = self.similarity(pano_embed, map_embed)
        return pano_embed, map_embed, sim


class CoarseToFineLocalizer:
    """
    Coarse-to-fine localization strategy.

    1. COARSE: Divide map into grid cells, encode each cell,
       find best matching cells for a panorama (fast, approximate)
    2. FINE: Within top-K cells, slide a smaller window at full
       resolution to pinpoint exact location (slow, precise)

    This dramatically reduces the search space compared to
    exhaustively sliding over the entire 750 km² map.
    """

    def __init__(
        self,
        matcher: CrossViewMatcher,
        map_image: np.ndarray,
        coarse_cell_size: int = 256,   # pixels (1280m at 5m/px)
        fine_window_size: int = 64,    # pixels (320m at 5m/px)
        top_k: int = 10,
        device: str = "cpu",
    ):
        self.matcher = matcher.to(device)
        self.matcher.eval()
        self.map_image = map_image
        self.coarse_cell = coarse_cell_size
        self.fine_window = fine_window_size
        self.top_k = top_k
        self.device = device

        # Precompute coarse grid embeddings
        self._coarse_embeddings: Optional[torch.Tensor] = None
        self._coarse_positions: Optional[list] = None

    def _build_coarse_index(self):
        """Precompute embeddings for all coarse grid cells."""
        h, w = self.map_image.shape
        embeddings = []
        positions = []

        with torch.no_grad():
            for y in range(0, h, self.coarse_cell):
                for x in range(0, w, self.coarse_cell):
                    patch = self.map_image[y:y + self.coarse_cell, x:x + self.coarse_cell]
                    # Pad to fixed size
                    if patch.shape[0] < self.coarse_cell or patch.shape[1] < self.coarse_cell:
                        padded = np.zeros((self.coarse_cell, self.coarse_cell), dtype=patch.dtype)
                        padded[:patch.shape[0], :patch.shape[1]] = patch
                        patch = padded

                    tensor = torch.from_numpy(patch).float().unsqueeze(0).unsqueeze(0) / 255.0
                    tensor = tensor.to(self.device)
                    emb = self.matcher.encode_map_patch(tensor)
                    embeddings.append(emb.cpu())
                    positions.append((x + self.coarse_cell // 2, y + self.coarse_cell // 2))

        self._coarse_embeddings = torch.cat(embeddings, dim=0)
        self._coarse_positions = positions

    def localize(self, pano: np.ndarray) -> Tuple[int, int, float]:
        """
        Localize a panorama on the map.

        Args:
            pano: (H, W) grayscale panorama as numpy array

        Returns:
            (x, y, confidence) - pixel coordinates and match confidence
        """
        if self._coarse_embeddings is None:
            self._build_coarse_index()

        with torch.no_grad():
            # Encode panorama
            pano_tensor = torch.from_numpy(pano).float().unsqueeze(0).unsqueeze(0) / 255.0
            pano_tensor = pano_tensor.to(self.device)
            pano_emb = self.matcher.encode_panorama(pano_tensor).cpu()

            # Stage 1: Coarse search
            sims = (pano_emb @ self._coarse_embeddings.T).squeeze(0)
            top_indices = torch.topk(sims, self.top_k).indices.tolist()

            # Stage 2: Fine search within top-K cells
            best_x, best_y, best_sim = 0, 0, -1.0
            h, w = self.map_image.shape

            for idx in top_indices:
                cx, cy = self._coarse_positions[idx]
                x0 = max(0, cx - self.coarse_cell // 2)
                y0 = max(0, cy - self.coarse_cell // 2)
                x1 = min(w, cx + self.coarse_cell // 2)
                y1 = min(h, cy + self.coarse_cell // 2)

                # Slide fine window over this cell
                for fy in range(y0, y1 - self.fine_window, self.fine_window // 2):
                    for fx in range(x0, x1 - self.fine_window, self.fine_window // 2):
                        patch = self.map_image[fy:fy + self.fine_window, fx:fx + self.fine_window]
                        tensor = torch.from_numpy(patch).float().unsqueeze(0).unsqueeze(0) / 255.0
                        tensor = tensor.to(self.device)
                        emb = self.matcher.encode_map_patch(tensor).cpu()
                        sim = float((pano_emb @ emb.T).squeeze())

                        if sim > best_sim:
                            best_sim = sim
                            best_x = fx + self.fine_window // 2
                            best_y = fy + self.fine_window // 2

        return best_x, best_y, best_sim


if __name__ == "__main__":
    # Smoke test
    print("Lunar X-view models module")
    matcher = CrossViewMatcher(embed_dim=256)
    print(f"Parameters: {sum(p.numel() for p in matcher.parameters()):,}")

    # Test forward pass
    pano = torch.randn(2, 1, 176, 1741)
    patch = torch.randn(2, 1, 64, 64)
    pe, me, sim = matcher(pano, patch)
    print(f"Pano embed: {pe.shape}, Map embed: {me.shape}, Sim: {sim.shape}")
