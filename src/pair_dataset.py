"""
Torch dataset of (panorama, map patch) pairs with augmentation, plus a
spatially-blocked train/val split.

Pair semantics: each item is a panorama taken at a labeled position plus a
north-up map patch centered at that position. Augmentations:

- joint yaw      : world yaw applied consistently to both views
                   (see augmentations.py) -- keeps pairs geometrically valid
- photometric    : gamma/brightness/contrast jitter on the panorama only
                   (pano sun varies per image; map sun is fixed at test)
- jitter_m       : patch-center offset in meters (robustness to localization
                   error; small jitter = positive, large = hard negative)
- hard_negatives : extra patches sampled at nearby-but-wrong offsets for
                   contrastive losses
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from augmentations import (downscale_pil, random_photometric, yaw_map_patch,
                           yaw_panorama)
from data_loading import LunarMap


def spatial_block_split(labels: pd.DataFrame, bounds: dict, val_fraction: float = 0.15,
                        grid: int = 8, seed: int = 42):
    """Split panorama indices into train/val by spatial grid cells.

    Grid cells over the map bounds are assigned to validation with
    probability ``val_fraction`` (seeded), so validation panos come from
    held-out REGIONS. This mimics the train/test region shift; a random
    split would leak because neighboring panos are close in space.

    Returns (train_idx, val_idx): numpy arrays of positional indices into
    ``labels``.
    """
    rng = np.random.default_rng(seed)
    xmin, xmax = bounds["xmin"], bounds["xmax"]
    ymin, ymax = bounds["ymin"], bounds["ymax"]
    gx = np.clip(((labels["x"] - xmin) / (xmax - xmin) * grid).astype(int), 0, grid - 1)
    gy = np.clip(((labels["y"] - ymin) / (ymax - ymin) * grid).astype(int), 0, grid - 1)
    cell_is_val = rng.random((grid, grid)) < val_fraction
    is_val = cell_is_val[gy.to_numpy(), gx.to_numpy()]
    idx = np.arange(len(labels))
    return idx[~is_val], idx[is_val]


class PanoMapPairDataset(Dataset):
    """(panorama, map patch) pairs for contrastive cross-view training.

    Args:
        pano_dir: directory with panorama PNGs
        labels_csv: CSV with panorama_id,x,y (meters)
        lunar_map: LunarMap for patch extraction
        indices: optional positional indices into labels (for splits)
        patch_size: output map patch side in pixels
        downscale: panorama downscale factor (6965x706 -> /4 = 1741x176)
        yaw_augment: apply random joint yaw to both views
        yaw_range: yaw sampled ~ U(-yaw_range, +yaw_range) degrees
        photometric: random gamma/brightness/contrast on the panorama
        jitter_m: patch-center jitter radius in meters (0 = exact label)
        hard_negatives: number of extra negative patches per item
        hard_negative_range: (min, max) offset in meters for negatives
            (used when negative_mining_strategy="uniform")
        negative_mining_strategy: "uniform" (sample U(hard_negative_range)) or
            "ring" (sample from geographic distance rings, see ring_ranges_m)
        ring_ranges_m: list of [min_m, max_m] distance rings for "ring" strategy,
            e.g. [[10, 50], [50, 200], [200, 1000]]. Negatives are distributed
            across rings round-robin. All values in METERS.
        min_negative_distance_m: hard floor on negative center distance (meters).
            Applied in both strategies to guard against false negatives from
            patch overlap. Default 0.0 (no floor beyond the range minimum).
            The floor is a RADIAL (center-to-center) distance: for a square
            patch of side W meters it guarantees that no negative center falls
            inside the positive patch for EVERY bearing only when
            floor >= (W/2)*sqrt(2) (e.g. 160*sqrt(2) ~= 226.3 m for 64 px /
            320 m patches — a 160 m floor does NOT suffice at diagonal
            bearings), and zero patch-area overlap for every bearing requires
            floor >= W*sqrt(2) (~= 452.5 m for 320 m patches). The guarantee
            also assumes jitter_m = 0 and that the final map-bounds clamp (used
            near edges after 8 failed resamples) does not trigger. See
            docs/ring-negative-experiment.md §3 and tests/test_ring_geometry.py.
        seed: RNG seed
        edge_margin_m: if > 0, drop labels closer than this to any map edge
            (their patches would be zero-padded; recommend >= src patch half
            in meters, i.e. src_size/2 * 5 for 5 m/px)
    """

    def __init__(self, pano_dir, labels_csv, lunar_map: LunarMap, indices=None,
                 patch_size: int = 256, downscale: int = 4,
                 yaw_augment: bool = False, yaw_range: float = 180.0,
                 photometric: bool = False, jitter_m: float = 0.0,
                 hard_negatives: int = 0,
                 hard_negative_range=(100.0, 1000.0), seed: int = 0,
                 edge_margin_m: float = 0.0,
                 negative_mining_strategy: str = "uniform",
                 ring_ranges_m=None,
                 min_negative_distance_m: float = 0.0):
        self.pano_dir = Path(pano_dir)
        self.labels = pd.read_csv(labels_csv)
        if indices is not None:
            self.labels = self.labels.iloc[list(indices)].reset_index(drop=True)
        self.lmap = lunar_map
        if edge_margin_m > 0:
            # drop labels whose source patch would extend past a map edge
            # (get_patch zero-pads out-of-bounds; rotation moves the zeros into view)
            b = lunar_map.bounds
            d_min = np.minimum.reduce([
                self.labels["x"].to_numpy() - b["xmin"],
                b["xmax"] - self.labels["x"].to_numpy(),
                self.labels["y"].to_numpy() - b["ymin"],
                b["ymax"] - self.labels["y"].to_numpy(),
            ])
            self.labels = self.labels[d_min >= edge_margin_m].reset_index(drop=True)
        self.patch_size = patch_size
        # source patch side with rotation headroom (1.5x > sqrt(2)); kept even so
        # LunarMap.get_patch returns an exact slice (odd sizes get a 1px pad border)
        self.src_size = int(math.ceil(patch_size * 1.5))
        if self.src_size % 2:
            self.src_size += 1
        self.downscale = downscale
        self.yaw_augment = yaw_augment
        self.yaw_range = yaw_range
        self.photometric = photometric
        self.jitter_m = jitter_m
        self.hard_negatives = hard_negatives
        self.hn_range = hard_negative_range
        self.negative_mining_strategy = negative_mining_strategy
        self.min_negative_distance_m = float(min_negative_distance_m)
        if negative_mining_strategy == "ring":
            if not ring_ranges_m:
                raise ValueError("ring_ranges_m required when negative_mining_strategy='ring'")
            self.ring_ranges_m = [tuple(float(v) for v in r) for r in ring_ranges_m]
            for lo, hi in self.ring_ranges_m:
                if lo < 0 or hi <= lo:
                    raise ValueError(f"invalid ring range [{lo}, {hi}]: need 0 <= lo < hi")
        elif negative_mining_strategy == "uniform":
            self.ring_ranges_m = None
        else:
            raise ValueError(
                f"unknown negative_mining_strategy {negative_mining_strategy!r}; "
                f"expected 'uniform' or 'ring'")
        self.rng = np.random.default_rng(seed)
        self._ring_counter = 0  # round-robin ring selection

    def __len__(self) -> int:
        return len(self.labels)

    def _load_pano(self, pano_id: str) -> np.ndarray:
        """Load panorama as float32 in [0, 1], downscaled."""
        img = Image.open(self.pano_dir / pano_id).convert("L")
        img = downscale_pil(img, self.downscale)
        return np.asarray(img, dtype=np.float32) / 255.0

    def _sample_yaw(self) -> float:
        if not self.yaw_augment:
            return 0.0
        return float(self.rng.uniform(-self.yaw_range, self.yaw_range))

    def _patch_at(self, x_m: float, y_m: float, yaw: float) -> np.ndarray:
        """Map patch at (x_m, y_m), yawed, as float32 in [0, 1]."""
        src = self.lmap.get_patch(x_m, y_m, self.src_size)
        patch = yaw_map_patch(src, yaw, out_size=self.patch_size)
        return patch.astype(np.float32) / 255.0

    def _sample_ring_distance(self) -> tuple:
        """Sample (min_m, max_m) from the configured rings, round-robin.

        Round-robin ensures each ring gets an equal share of negatives over
        time, preventing any single scale from dominating the gradient.
        """
        idx = self._ring_counter % len(self.ring_ranges_m)
        self._ring_counter += 1
        return self.ring_ranges_m[idx]

    def _negative_xy(self, x_m: float, y_m: float):
        """Sample a hard-negative center, keeping its patch inside the map.

        Negatives sampled outside the map would be (mostly) zero-padded
        patches — useless as hard negatives — so resample a few times and
        finally clamp into the valid center range (src patch fully inside).

        Two strategies:
        - "uniform": distance ~ U(hn_range), the original behavior
        - "ring": distance ~ U(ring_lo, ring_hi) with rings selected round-robin

        Both enforce min_negative_distance_m as a hard floor and respect map
        bounds. All distances are in METERS.
        """
        b = self.lmap.bounds
        margin = (self.src_size // 2) * self.lmap.resolution
        x_lo, x_hi = b["xmin"] + margin, b["xmax"] - margin
        y_lo, y_hi = b["ymin"] + margin, b["ymax"] - margin
        nx, ny = x_m, y_m
        for _ in range(8):
            ang = self.rng.uniform(0, 2 * np.pi)
            if self.negative_mining_strategy == "ring":
                r_lo, r_hi = self._sample_ring_distance()
            else:
                r_lo, r_hi = self.hn_range
            # enforce the safety floor
            r_lo = max(r_lo, self.min_negative_distance_m)
            if r_hi <= r_lo:
                r_hi = r_lo + 1.0  # degenerate ring: nudge to keep sampling valid
            r = self.rng.uniform(r_lo, r_hi)
            nx, ny = x_m + r * np.cos(ang), y_m + r * np.sin(ang)
            if x_lo <= nx <= x_hi and y_lo <= ny <= y_hi:
                return nx, ny
        return min(max(nx, x_lo), x_hi), min(max(ny, y_lo), y_hi)

    def __getitem__(self, idx: int) -> dict:
        row = self.labels.iloc[idx]
        pano_id = row["panorama_id"]
        x_m, y_m = float(row["x"]), float(row["y"])
        yaw = self._sample_yaw()

        pano = self._load_pano(pano_id)
        pano = yaw_panorama(pano, yaw)
        if self.photometric:
            pano = random_photometric(pano, self.rng)

        px, py = x_m, y_m
        if self.jitter_m > 0:
            ang = self.rng.uniform(0, 2 * np.pi)
            r = self.rng.uniform(0, self.jitter_m)
            px += r * np.cos(ang)
            py += r * np.sin(ang)
        patch = self._patch_at(px, py, yaw)

        item = {
            "pano": torch.from_numpy(np.ascontiguousarray(pano)).unsqueeze(0),   # (1, Hs, Ws)
            "patch": torch.from_numpy(np.ascontiguousarray(patch)).unsqueeze(0),  # (1, S, S)
            "pano_id": pano_id,
            "xy": torch.tensor([x_m, y_m], dtype=torch.float32),
            # float32 tensor (not a Python float) so collated batches stay float32
            # — MPS rejects float64 tensors when Lightning moves the batch to device
            "yaw_deg": torch.tensor(float(yaw), dtype=torch.float32),
        }

        if self.hard_negatives > 0:
            negs = []
            for _ in range(self.hard_negatives):
                nx, ny = self._negative_xy(x_m, y_m)
                negs.append(self._patch_at(nx, ny, yaw))
            item["neg_patches"] = torch.from_numpy(
                np.ascontiguousarray(np.stack(negs))).unsqueeze(1)  # (N, 1, S, S)

        return item
