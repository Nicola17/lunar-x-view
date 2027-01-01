"""
Lunar X-view: Data loading utilities.

Dataset structure (extracted from Zenodo archives):
    data/
    ├── train/
    │   ├── map/           # map.png + train_map_metadata.json
    │   ├── panoramas/     # 10,808 PNG files (6965x706, 8-bit grayscale)
    │   └── labels.csv     # panorama_id, x, y  (coordinates in METERS)
    └── test/
        ├── map/           # map.png + test_map_metadata.json
        └── panoramas/     # 10,000 PNG files (no labels)

Coordinate system (from map metadata):
    - PANGU model Cartesian coordinates in METERS
    - image_right = +X, image_up = +Y
    - Map resolution: 5 m/pixel
    - Pixel conversion: column = (x - xmin) / 5 - 0.5
                        row    = (ymax - y) / 5 - 0.5
    - Panorama: 360° cylindrical projection, camera at 2.5m height
    - Panorama center column = North (0°)
"""

import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:
    torch = None
    class Dataset:
        pass  # Fallback for testing without torch

# Default data root: parent directory (where train_extracted/ and test_extracted/ live)
DEFAULT_DATA_ROOT = Path(__file__).resolve().parent.parent.parent

# Panorama constants
PANO_WIDTH = 6965   # pixels (360° cylindrical projection)
PANO_HEIGHT = 706   # pixels
CAMERA_HEIGHT_M = 2.5
MAP_RESOLUTION_M_PER_PX = 5.0

# Map illumination (fixed)
MAP_SUN_AZIMUTH_DEG = 90.0
MAP_SUN_ELEVATION_DEG = 20.0


class LunarMap:
    """
    Handler for orbital map images and metadata.

    Coordinates are in METERS (PANGU model Cartesian). Use the conversion
    methods to translate between meters and pixel indices.
    """

    def __init__(self, map_dir: Path):
        self.map_dir = Path(map_dir)
        self._image: Optional[np.ndarray] = None
        self._metadata: Optional[dict] = None

    @property
    def image(self) -> np.ndarray:
        """Load map image as numpy array (H, W), 8-bit grayscale."""
        if self._image is None:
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

    # --- Coordinate bounds (in meters) ---

    @property
    def bounds(self) -> dict:
        """Return coordinate bounds in meters."""
        return self.metadata.get("bounds_metres", {})

    @property
    def xmin(self) -> float:
        return self.bounds.get("xmin", 0.0)

    @property
    def xmax(self) -> float:
        return self.bounds.get("xmax", 0.0)

    @property
    def ymin(self) -> float:
        return self.bounds.get("ymin", 0.0)

    @property
    def ymax(self) -> float:
        return self.bounds.get("ymax", 0.0)

    @property
    def resolution(self) -> float:
        """Map resolution in meters per pixel."""
        res = self.metadata.get("resolution_metres_per_pixel", {})
        return res.get("x", MAP_RESOLUTION_M_PER_PX)

    @property
    def width_m(self) -> float:
        """Map width in meters."""
        return self.xmax - self.xmin

    @property
    def height_m(self) -> float:
        """Map height in meters."""
        return self.ymax - self.ymin

    # --- Coordinate conversion: meters <-> pixels ---

    def meters_to_pixel(self, x_m: float, y_m: float) -> Tuple[float, float]:
        """
        Convert model coordinates (meters) to fractional pixel indices.

        From metadata:
            column = (x - xmin) / resolution - 0.5
            row    = (ymax - y) / resolution - 0.5

        Returns:
            (column, row) as floats (fractional pixel-centre indices)
        """
        col = (x_m - self.xmin) / self.resolution - 0.5
        row = (self.ymax - y_m) / self.resolution - 0.5
        return col, row

    def pixel_to_meters(self, col: float, row: float) -> Tuple[float, float]:
        """
        Convert fractional pixel indices to model coordinates (meters).

        Returns:
            (x_m, y_m) in meters
        """
        x_m = self.xmin + (col + 0.5) * self.resolution
        y_m = self.ymax - (row + 0.5) * self.resolution
        return x_m, y_m

    def get_patch(
        self,
        x_m: float,
        y_m: float,
        size_px: int,
    ) -> np.ndarray:
        """
        Extract a square patch from the map centered at (x_m, y_m) in METERS.

        Args:
            x_m, y_m: Center coordinates in meters
            size_px: Patch side in pixels (size_px x size_px output)

        Returns:
            Patch as numpy array. Out-of-bounds areas are zero-padded, with the
            visible content placed at its correct offset within the patch (so
            the patch center always corresponds to (x_m, y_m)). Centers far
            outside the map yield an all-zero patch instead of crashing
            (negative-index slicing must never wrap around).
        """
        col, row = self.meters_to_pixel(x_m, y_m)
        cx, cy = int(round(col)), int(round(row))

        half = size_px // 2
        h, w = self.shape

        # intended slice in image coords (may exceed bounds)
        x0, x1 = cx - half, cx + half
        y0, y1 = cy - half, cy + half
        # clamp to valid image bounds — never slice with negative indices
        ix0, ix1 = max(0, x0), min(w, x1)
        iy0, iy1 = max(0, y0), min(h, y1)

        patch = np.zeros((size_px, size_px), dtype=self.image.dtype)
        if ix1 > ix0 and iy1 > iy0:
            dx, dy = ix0 - x0, iy0 - y0  # content offset within the patch (>= 0)
            patch[dy:dy + (iy1 - iy0), dx:dx + (ix1 - ix0)] = self.image[iy0:iy1, ix0:ix1]
        return patch

    def get_patch_at_pixel(
        self,
        col: int,
        row: int,
        size_px: int,
    ) -> np.ndarray:
        """Extract a patch at pixel coordinates (col, row).

        Same semantics as ``get_patch``: zero-padded out of bounds, content
        placed at its correct offset, no negative-index wraparound.
        """
        half = size_px // 2
        h, w = self.shape

        x0, x1 = col - half, col + half
        y0, y1 = row - half, row + half
        ix0, ix1 = max(0, x0), min(w, x1)
        iy0, iy1 = max(0, y0), min(h, y1)

        patch = np.zeros((size_px, size_px), dtype=self.image.dtype)
        if ix1 > ix0 and iy1 > iy0:
            dx, dy = ix0 - x0, iy0 - y0
            patch[dy:dy + (iy1 - iy0), dx:dx + (ix1 - ix0)] = self.image[iy0:iy1, ix0:ix1]
        return patch


class PanoramaDataset(Dataset):
    """
    PyTorch Dataset for lunar panoramas.

    Labels are in METERS (PANGU model Cartesian coordinates).
    Use lunar_map.meters_to_pixel() to convert to pixel indices.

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
        self.pano_ids = [f.name for f in self.pano_files]  # e.g., "00001.png"

        # Load labels if provided
        self.labels: Optional[pd.DataFrame] = None
        self._label_map: dict = {}
        if labels_csv and Path(labels_csv).exists():
            self.labels = pd.read_csv(labels_csv)
            # Build lookup: pano_id -> (x_m, y_m)
            for _, row in self.labels.iterrows():
                self._label_map[row.iloc[0]] = (float(row.iloc[1]), float(row.iloc[2]))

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

        # Add label if available (in METERS)
        if pano_id in self._label_map:
            x_m, y_m = self._label_map[pano_id]
            result["x_m"] = x_m
            result["y_m"] = y_m

        if self.transform:
            result["image"] = self.transform(result["image"])

        return result

    def get_label_meters(self, pano_id: str) -> Optional[Tuple[float, float]]:
        """Get (x, y) in meters for a panorama ID."""
        return self._label_map.get(pano_id)


def _find_data_dir(data_root: Path, split: str) -> Path:
    """
    Find the data directory for a split, handling both extracted and
    pre-extracted layouts.

    Looks for:
    1. {data_root}/{split}/           (direct)
    2. {data_root}/{split}_extracted/{split}/  (our extraction layout)
    """
    data_root = Path(data_root)

    # Option 1: direct
    direct = data_root / split
    if direct.exists():
        return direct

    # Option 2: extracted subfolder
    extracted = data_root / f"{split}_extracted" / split
    if extracted.exists():
        return extracted

    raise FileNotFoundError(
        f"Could not find '{split}' data. Looked in:\n"
        f"  {direct}\n"
        f"  {extracted}"
    )


def load_train_data(data_root: Path = DEFAULT_DATA_ROOT) -> Tuple[LunarMap, PanoramaDataset]:
    """Load training region data (map + labeled panoramas)."""
    train_dir = _find_data_dir(Path(data_root), "train")

    lmap = LunarMap(train_dir / "map")
    dataset = PanoramaDataset(
        pano_dir=train_dir / "panoramas",
        labels_csv=train_dir / "labels.csv",
    )
    return lmap, dataset


def load_test_data(data_root: Path = DEFAULT_DATA_ROOT) -> Tuple[LunarMap, PanoramaDataset]:
    """Load test region data (map + unlabeled panoramas)."""
    test_dir = _find_data_dir(Path(data_root), "test")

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
    
    # Try loading train data
    try:
        lmap, dataset = load_train_data()
        print(f"\nTrain map: {lmap.shape} px ({lmap.width_m:.0f}m x {lmap.height_m:.0f}m)")
        print(f"Bounds: x=[{lmap.xmin}, {lmap.xmax}], y=[{lmap.ymin}, {lmap.ymax}]")
        print(f"Panoramas: {len(dataset)}")
        
        # Test coordinate conversion
        item = dataset[0]
        if "x_m" in item:
            col, row = lmap.meters_to_pixel(item["x_m"], item["y_m"])
            print(f"\nFirst pano: {item['pano_id']}")
            print(f"  Label (m): ({item['x_m']:.1f}, {item['y_m']:.1f})")
            print(f"  Pixel: (col={col:.1f}, row={row:.1f})")
    except FileNotFoundError as e:
        print(f"\nData not yet available: {e}")
