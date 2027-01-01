"""
Lunar X-view: Training loop for cross-view matching.

Training strategy:
1. For each labeled panorama, extract the corresponding map patch
   centered at the ground truth (x, y) location.
2. Train with contrastive loss: matched (pano, patch) pairs should
   have high similarity, mismatched pairs should have low similarity.
3. Data augmentation: random crops, flips, brightness/contrast jitter
   to improve robustness to illumination changes.
"""

import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from data_loading import LunarMap, PanoramaDataset, MAP_RESOLUTION_M_PER_PX
from models import CrossViewMatcher


class CrossViewDataset(Dataset):
    """
    Dataset that yields (panorama, map_patch) pairs for contrastive training.

    For each panorama, extracts a map patch centered at the ground truth location.
    Also yields negative samples (random map patches) for contrastive learning.
    """

    def __init__(
        self,
        pano_dataset: PanoramaDataset,
        lunar_map: LunarMap,
        patch_size: int = 128,
        pano_downscale: int = 4,
        num_negatives: int = 4,
        augment: bool = True,
    ):
        self.pano_dataset = pano_dataset
        self.lunar_map = lunar_map
        self.patch_size = patch_size
        self.pano_downscale = pano_downscale
        self.num_negatives = num_negatives
        self.augment = augment

        # Filter to only panoramas that have labels
        self.valid_indices = [
            i for i in range(len(pano_dataset))
            if pano_dataset.labels is not None
            and pano_dataset.pano_ids[i] in set(pano_dataset.labels.iloc[:, 0])
        ]

        # Precompute map dimensions
        self.map_h, self.map_w = lunar_map.shape

    def __len__(self) -> int:
        return len(self.valid_indices)

    def _augment_patch(self, patch: np.ndarray) -> np.ndarray:
        """Apply random augmentation to a map patch."""
        if not self.augment:
            return patch

        # Random horizontal/vertical flip
        if np.random.rand() > 0.5:
            patch = np.fliplr(patch)
        if np.random.rand() > 0.5:
            patch = np.flipud(patch)

        # Random brightness/contrast
        if np.random.rand() > 0.5:
            alpha = 1.0 + np.random.uniform(-0.3, 0.3)  # contrast
            beta = np.random.uniform(-30, 30)             # brightness
            patch = np.clip(patch.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        return patch

    def _augment_pano(self, pano: np.ndarray) -> np.ndarray:
        """Apply random augmentation to a panorama."""
        if not self.augment:
            return pano

        # Random horizontal roll (simulates different heading)
        if np.random.rand() > 0.5:
            shift = np.random.randint(0, pano.shape[1])
            pano = np.roll(pano, shift, axis=1)

        # Random brightness/contrast
        if np.random.rand() > 0.5:
            alpha = 1.0 + np.random.uniform(-0.3, 0.3)
            beta = np.random.uniform(-30, 30)
            pano = np.clip(pano.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        return pano

    def __getitem__(self, idx: int) -> dict:
        real_idx = self.valid_indices[idx]
        item = self.pano_dataset[real_idx]

        pano = item["image"]
        # PanoramaDataset yields label keys "x_m"/"y_m" (meters), see data_loading.py
        true_x = item["x_m"]
        true_y = item["y_m"]

        # Downscale panorama
        if self.pano_downscale > 1:
            h, w = pano.shape
            new_h, new_w = h // self.pano_downscale, w // self.pano_downscale
            from PIL import Image
            pano = np.array(Image.fromarray(pano).resize((new_w, new_h), Image.BILINEAR))

        pano = self._augment_pano(pano)

        # Extract positive map patch (centered at ground truth; get_patch takes METERS)
        pos_patch = self.lunar_map.get_patch(true_x, true_y, self.patch_size)
        pos_patch = self._augment_patch(pos_patch)

        # Extract negative map patches (random locations).
        # nx/ny are PIXEL indices, so use get_patch_at_pixel — get_patch expects meters.
        neg_patches = []
        for _ in range(self.num_negatives):
            nx = np.random.randint(0, self.map_w)  # pixel column
            ny = np.random.randint(0, self.map_h)  # pixel row
            neg = self.lunar_map.get_patch_at_pixel(nx, ny, self.patch_size)
            neg = self._augment_patch(neg)
            neg_patches.append(neg)

        return {
            "pano": torch.from_numpy(pano).float().unsqueeze(0) / 255.0,
            "pos_patch": torch.from_numpy(pos_patch).float().unsqueeze(0) / 255.0,
            "neg_patches": torch.stack([
                torch.from_numpy(p).float().unsqueeze(0) / 255.0 for p in neg_patches
            ]),
            "true_x": true_x,
            "true_y": true_y,
            "pano_id": item["pano_id"],
        }


class ContrastiveLoss(nn.Module):
    """
    InfoNCE contrastive loss for cross-view matching.

    For each panorama, the positive map patch should have higher similarity
    than all negative patches. Uses in-batch negatives plus explicit negatives.
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        pano_embed: torch.Tensor,      # (B, D)
        pos_embed: torch.Tensor,        # (B, D)
        neg_embed: torch.Tensor,        # (B, N, D)
    ) -> torch.Tensor:
        B, D = pano_embed.shape
        N = neg_embed.shape[1]

        # Positive similarity: (B, 1)
        pos_sim = (pano_embed * pos_embed).sum(dim=1, keepdim=True) / self.temperature

        # Negative similarities: (B, N)
        neg_sims = torch.bmm(
            pano_embed.unsqueeze(1),           # (B, 1, D)
            neg_embed.transpose(1, 2),          # (B, D, N)
        ).squeeze(1) / self.temperature          # (B, N)

        # In-batch negatives: other panoramas' positive patches
        # (B, B) similarity matrix
        in_batch_sims = (pano_embed @ pos_embed.T) / self.temperature
        # Mask out diagonal (self-similarity)
        mask = torch.eye(B, device=pano_embed.device, dtype=torch.bool)
        in_batch_sims = in_batch_sims.masked_fill(mask, float("-inf"))

        # Concatenate all logits: [positive, explicit_negatives, in_batch_negatives]
        all_neg_sims = torch.cat([neg_sims, in_batch_sims], dim=1)  # (B, N+B-1)
        logits = torch.cat([pos_sim, all_neg_sims], dim=1)           # (B, 1+N+B-1)

        # Target is always index 0 (the positive)
        targets = torch.zeros(B, dtype=torch.long, device=pano_embed.device)

        return F.cross_entropy(logits, targets)


def train_epoch(
    model: CrossViewMatcher,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
    epoch: int,
) -> float:
    """Train for one epoch, return average loss."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch in pbar:
        pano = batch["pano"].to(device)
        pos_patch = batch["pos_patch"].to(device)
        neg_patches = batch["neg_patches"].to(device)  # (B, N, 1, H, W)

        B, N, C, H, W = neg_patches.shape
        neg_patches = neg_patches.view(B * N, C, H, W)

        optimizer.zero_grad()

        # Encode
        pano_emb = model.encode_panorama(pano)
        pos_emb = model.encode_map_patch(pos_patch)
        neg_emb = model.encode_map_patch(neg_patches).view(B, N, -1)

        # Loss
        loss = criterion(pano_emb, pos_emb, neg_emb)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    return total_loss / max(num_batches, 1)


def train(
    data_root: Path,
    output_dir: Path,
    epochs: int = 10,
    batch_size: int = 8,
    lr: float = 1e-4,
    embed_dim: int = 512,
    patch_size: int = 128,
    pano_downscale: int = 4,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    """Main training function."""
    from data_loading import load_train_data

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading training data from {data_root}...")
    lunar_map, pano_dataset = load_train_data(data_root)
    print(f"  Map: {lunar_map.shape} ({lunar_map.width_m:.0f}m x {lunar_map.height_m:.0f}m)")
    print(f"  Panoramas: {len(pano_dataset)}")

    dataset = CrossViewDataset(
        pano_dataset=pano_dataset,
        lunar_map=lunar_map,
        patch_size=patch_size,
        pano_downscale=pano_downscale,
        num_negatives=4,
        augment=True,
    )
    print(f"  Training pairs: {len(dataset)}")

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )

    model = CrossViewMatcher(embed_dim=embed_dim).to(device)
    criterion = ContrastiveLoss(temperature=0.07)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"\nTraining on {device} for {epochs} epochs...")
    print(f"  Embed dim: {embed_dim}, Patch size: {patch_size}, Batch size: {batch_size}")

    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, dataloader, optimizer, criterion, device, epoch)
        scheduler.step()

        print(f"Epoch {epoch}/{epochs} - Loss: {loss:.4f} - LR: {scheduler.get_last_lr()[0]:.2e}")

        # Save checkpoint
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": loss,
            "embed_dim": embed_dim,
            "patch_size": patch_size,
        }
        torch.save(checkpoint, output_dir / "last_checkpoint.pt")

        if loss < best_loss:
            best_loss = loss
            torch.save(checkpoint, output_dir / "best_checkpoint.pt")
            print(f"  -> New best! Saved to {output_dir / 'best_checkpoint.pt'}")

    print(f"\nTraining complete. Best loss: {best_loss:.4f}")
    return model


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train Lunar X-view cross-view matcher")
    parser.add_argument("--data-root", type=str, default="..", help="Path to data root")
    parser.add_argument("--output-dir", type=str, default="checkpoints", help="Output directory")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--embed-dim", type=int, default=512)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--pano-downscale", type=int, default=4)
    args = parser.parse_args()

    train(
        data_root=Path(args.data_root),
        output_dir=Path(args.output_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        embed_dim=args.embed_dim,
        patch_size=args.patch_size,
        pano_downscale=args.pano_downscale,
    )
