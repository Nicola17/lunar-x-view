"""
Lunar X-view: augmentation transforms for (panorama, map patch) pairs.

Conventions (from the official challenge data page and its orientation
figure, https://kelvins.esa.int/lunar-x-view/data/):

- Panorama: 360 deg cylindrical projection. A bearing theta (deg) maps to
  column ``W * (0.5 - theta/360) mod W``: center column = 0 deg (North),
  left quarter = 90 deg, left/right edges = 180 deg, right three-quarter
  = 270 deg.
- Map: north-up, +X right, +Y up. Bearing theta corresponds to the
  direction vector ``d(theta) = (-sin theta, cos theta)`` in (X, Y).

A *joint yaw* rotates the WORLD (terrain + sun) by alpha around the camera
position while the camera and coordinate frame stay fixed:

- panorama  -> circular column shift (features move to new bearings)
- map patch -> image rotation about the patch center

Both views then show the same yawed world, so a (pano, patch) pair stays
geometrically consistent. NOTE: a rigid rotation does NOT simulate a
different sun (sun-terrain shading is preserved); it only changes absolute
orientation, which the challenge fixes at test time (center = North,
north-up map, fixed map sun).
"""

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Bearing <-> panorama column (official convention)
# ---------------------------------------------------------------------------

def bearing_to_column(bearing_deg: float, width: int) -> float:
    """Map a bearing (deg) to a panorama column index (float, mod width)."""
    return ((0.5 - (bearing_deg % 360.0) / 360.0) * width) % width


def column_to_bearing(col: float, width: int) -> float:
    """Map a panorama column index to a bearing (deg, mod 360)."""
    return ((0.5 - col / width) * 360.0) % 360.0


# ---------------------------------------------------------------------------
# Joint yaw (world rotation)
# ---------------------------------------------------------------------------

def yaw_panorama(pano: np.ndarray, yaw_deg: float) -> np.ndarray:
    """Circularly shift panorama columns for a world yaw of ``yaw_deg``.

    Positive yaw = bearings increase. A feature at column ``c`` moves to
    column ``c - W*yaw/360 (mod W)``. Works on any dtype; rolls axis 1.
    Shift is rounded to whole columns (at full width 1 col ~ 0.05 deg).
    """
    w = pano.shape[1]
    shift = int(round(w * yaw_deg / 360.0))
    return np.roll(pano, -shift, axis=1)


def yaw_map_patch(patch: np.ndarray, yaw_deg: float, out_size: int | None = None) -> np.ndarray:
    """Rotate a north-up map patch for a world yaw of ``yaw_deg``.

    Positive yaw rotates the content counter-clockwise visually (PIL
    convention), consistent with ``yaw_panorama``: a feature at bearing 0
    (image top) moves to bearing 90 (image left) for yaw=+90, exactly like
    the panorama center column moving to the left quarter.

    If ``out_size`` is given, the rotated image is center-cropped to
    (out_size, out_size). Provide a source patch of side >=
    out_size*sqrt(2) so the crop is artifact-free at any angle.
    """
    img = Image.fromarray(patch)
    rot = img.rotate(yaw_deg, resample=Image.BICUBIC)
    arr = np.asarray(rot)
    if out_size is not None:
        h, w = arr.shape[:2]
        y0 = (h - out_size) // 2
        x0 = (w - out_size) // 2
        arr = arr[y0:y0 + out_size, x0:x0 + out_size]
    return arr


def apply_joint_yaw(pano: np.ndarray, patch: np.ndarray, yaw_deg: float,
                    patch_out_size: int | None = None):
    """Apply a consistent world yaw to a (panorama, map patch) pair."""
    return yaw_panorama(pano, yaw_deg), yaw_map_patch(patch, yaw_deg, patch_out_size)


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------

def downscale_pil(img: Image.Image, factor: int) -> Image.Image:
    """Downscale a PIL image by an integer factor (bilinear)."""
    if factor <= 1:
        return img
    return img.resize((img.width // factor, img.height // factor), Image.BILINEAR)


# ---------------------------------------------------------------------------
# Photometric jitter (float images in [0, 1])
# ---------------------------------------------------------------------------

def gamma_correct(img: np.ndarray, gamma: float) -> np.ndarray:
    """Gamma correction; gamma < 1 brightens, gamma > 1 darkens."""
    return np.clip(img, 0.0, 1.0) ** gamma


def adjust_brightness(img: np.ndarray, factor: float) -> np.ndarray:
    return np.clip(img * factor, 0.0, 1.0)


def adjust_contrast(img: np.ndarray, factor: float) -> np.ndarray:
    mean = float(img.mean())
    return np.clip((img - mean) * factor + mean, 0.0, 1.0)


def random_photometric(img: np.ndarray, rng: np.random.Generator,
                       gamma_range=(0.7, 1.4),
                       brightness_range=(0.8, 1.2),
                       contrast_range=(0.8, 1.25)) -> np.ndarray:
    """Random gamma + brightness + contrast jitter.

    Approximates sun elevation / intensity variation between panoramas
    (local time varies per panorama; the map sun is fixed at test time, so
    this is applied to panoramas only by default).
    """
    out = gamma_correct(img, rng.uniform(*gamma_range))
    out = adjust_brightness(out, rng.uniform(*brightness_range))
    out = adjust_contrast(out, rng.uniform(*contrast_range))
    return out.astype(np.float32)
