"""
Lunar X-view: Data loading utilities.

Dataset structure (in parent directory, accessible via `data` symlink):
    data/
    ├── train/
    │   ├── map/           # map.png + metadata.json
    │   ├── panoramas/     # 10,808 PNG files (6965x706, 8-bit grayscale)
    │   └── labels.csv     # panorama_id, x, y
    └── test/
        ├── map/           # map.png + metadata.json
        └── panoramas/     # 10,000 PNG files (no labels)

Coordinate system:
    - Map: top-down view, 5m/pixel resolution
    - Panorama: 360° cylindrical projection, camera at 2.5m height
    - Panorama center column = North (0°)
    - Labels are (x, y) in map pixel coordinates
"""

import json
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset

# Default data root: parent directory (where train/ and test/ live)
DEFAULT_DATA_ROOT = Path(__file__).resolve().parent.parent

# Panorama constants
PANO_WIDTH = 6965   # pixels (360° cylindrical projection)
PANO_HEIGHT = 706   # pixels
CAMERA_HEIGHT_M = 2.5
MAP_RESOLUTION_M_PER_PX = 5.0

# Map illumination (fixed)
MAP_SUN_AZIMUTH_DEG = 90.0
MAP_SUN_ELEVATION_DEG = 20.0


class LunarMap:
    """Handler for orbital map images and metadata."""

    def __init__(self, map_dir: Path):
        self.map_dir = Path(map_dir)
        self._image: Optional[np.ndarray] = None
        self._metadata: Optional[dict] = None

    @property
    def image(self) -> np.ndarray:
        """Load map image as numpy array (H, W), 8-bit grayscale."""
        if self._image is None:
            # Find the PNG file in the map directory
            png_files = list(self.map_dir.glob("*.png"))
            if not png_files:
                raise FileNotFoundError(f"No PNG found in {self.map_dir}")
            img = Image.open(png_files[0])
            self._image = np.array(img)
        return self._image

    @property
    def metadata(self) -> dict:
        """Load map metadata JSON."""
        if self._metadata is None:
            json_files = list(self.map_dir.glob("*.json"))
            if json_files:
                with open(json_files[0]) as f:
                    self._metadata = json.load(f)
            else:
                self._metadata = {}
        return self._metadata

    @property
    def shape(self) -> Tuple[int, int]:
        """Return (height, width) of the map in pixels."""
        return self.image.shape

    @property
    def width_m(self) -> float:
        """Map width in meters."""
        return self.shape[1] * MAP_RESOLUTION_M_PER_PX

    @property
    def height_m(self) -> float:
        """Map height in meters."""
        return self.shape[0] * MAP_RESOLUTION_M_PER_PX

    def get_patch(self, x: int, y: int, size: int) -> np.ndarray:
        """
        Extract a square patch from the map centered at (x, y).

        Args:
            x, y: Center coordinates in map pixels
            size: Patch size in pixels (will be size x size)

        Returns:
            Patch as numpy array, zero-padded if out of bounds
        """
        half = size // 2
        h, w = self.shape

        x0, x1 = max(0, x - half), min(w, x + half)
        y0, y1 = max(0, y - half), min(h, y + half)

        patch = self.image[y0:y1, x0:x1]

        # Pad if necessary
        if patch.shape[0] < size or patch.shape[1] < size:
            padded = np.zeros((size, size), dtype=patch.dtype)
            dy = (size - patch.shape[0]) // 2
            dx = (size - patch.shape[1]) // 2
            padded[dy:dy + patch.shape[0], dx:dx + patch.shape[1]] = patch
            patch = padded

        return patch


class PanoramaDataset(Dataset):
    """
    PyTorch Dataset for lunar panoramas.

    Args:
        pano_dir: Directory containing panorama PNGs
        labels_csv: Optional path to labels CSV (for training)
        transform: Optional transform to apply to images
        downscale: Factor to downscale panoramas (e.g., 4 = 1/4 size)
    """

    def __init__(
        self,
        pano_dir: Path,
        labels_csv: Optional[Path] = None,
        transform=None,
        downscale: int = 1,
    ):
        self.pano_dir = Path(pano_dir)
        self.transform = transform
        self.downscale = downscale

        # List all panorama files
        self.pano_files = sorted(self.pano_dir.glob("*.png"))
        self.pano_ids = [f.stem for f in self.pano_files]

        # Load labels if provided
        self.labels: Optional[pd.DataFrame] = None
        if labels_csv and Path(labels_csv).exists():
            self.labels = pd.read_csv(labels_csv)

    def __len__(self) -> int:
        return len(self.pano_files)

    def __getitem__(self, idx: int) -> dict:
        pano_path = self.pano_files[idx]
        pano_id = self.pano_ids[idx]

        # Load image
        img = Image.open(pano_path)
        img_np = np.array(img)

        # Downscale if requested
        if self.downscale > 1:
            h, w = img_np.shape
            new_h, new_w = h // self.downscale, w // self.downscale
            img = img.resize((new_w, new_h), Image.BILINEAR)
            img_np = np.array(img)

        result = {
            "image": img_np,
            "pano_id": pano_id,
            "path": str(pano_path),
        }

        # Add label if available
        if self.labels is not None:
            row = self.labels[self.labels.iloc[:, 0] == pano_id]
            if len(row) > 0:
                result["x"] = float(row.iloc[0, 1])
                result["y"] = float(row.iloc[0, 2])

        if self.transform:
            result["image"] = self.transform(result["image"])

        return result


def load_train_data(data_root: Path = DEFAULT_DATA_ROOT) -> Tuple[LunarMap, PanoramaDataset]:
    """Load training region data (map + labeled panoramas)."""
    data_root = Path(data_root)
    train_dir = data_root / "train"

    lmap = LunarMap(train_dir / "map")
    dataset = PanoramaDataset(
        pano_dir=train_dir / "panoramas",
        labels_csv=train_dir / "labels.csv",
    )
    return lmap, dataset


def load_test_data(data_root: Path = DEFAULT_DATA_ROOT) -> Tuple[LunarMap, PanoramaDataset]:
    """Load test region data (map + unlabeled panoramas)."""
    data_root = Path(data_root)
    test_dir = data_root / "test"

    lmap = LunarMap(test_dir / "map")
    dataset = PanoramaDataset(pano_dir=test_dir / "panoramas")
    return lmap, dataset


def pano_angle_to_column(angle_deg: float) -> int:
    """Convert compass angle (0=North, 90=East) to panorama column index."""
    return int((angle_deg % 360) / 360.0 * PANO_WIDTH) % PANO_WIDTH


def column_to_pano_angle(col: int) -> float:
    """Convert panorama column index to compass angle in degrees."""
    return (col / PANO_WIDTH) * 360.0


if __name__ == "__main__":
    # Quick smoke test
    print("Lunar X-view data loading module")
    print(f"Default data root: {DEFAULT_DATA_ROOT}")
    print(f"Panorama size: {PANO_WIDTH}x{PANO_HEIGHT}")
    print(f"Map resolution: {MAP_RESOLUTION_M_PER_PX} m/px")
