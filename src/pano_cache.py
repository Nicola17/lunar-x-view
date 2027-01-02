"""
Shared panorama cache generation: BOX area-average resampling.

Provenance: ported from full-panorama-challenge @ 3785c17 (PR #16 line,
branch dinov3-test-adapter) to newmodel-1600x162-fixes. Verified byte-identical
to this branch's scripts/convert_panoramas.py at 200x81, 800x81, and 1600x162
on synthetic 6965x706 input (SHA-256 match, 2027-01-02).

This module extracts the EXACT resize logic from scripts/convert_panoramas.py
(the verified train-cache generator) so that train and test caches are
produced by identical code. The train caches (panoramas_200x81,
panoramas_800x81) were generated with:

    target_size(6965, 706, max_dim=200, aniso=4) -> (200, 81)
    target_size(6965, 706, max_dim=800, aniso=1) -> (800, 81)
    resample = PIL Image.Resampling.BOX (area-average)

Design notes:
- ``target_size`` caps the longest side at ``max_dim`` and scales the other
  axis by ``aniso`` (x:y reduction ratio). aniso=1 gives isotropic reduction
  (800x81 from 6965x706); aniso=4 preserves the original 20:5 pick (200x81).
- The epsilon in ``target_size`` guards against float floor
  (6965/(6965/800) == 799.999...).
- Writes are atomic (temp file + os.replace) so an interrupted run never
  leaves partial PNGs; existing outputs are validated before skipping.
- ``convert_one`` is import-compatible with the multiprocessing Pool usage in
  scripts/convert_panoramas.py.

For aspect-preserving backbone inputs (e.g. DINOv3 at 224x224), use
``target_size_explicit`` with an explicit (width, height) output — the BOX
resampling is the same, only the target geometry changes.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Optional, Tuple

from PIL import Image

RESAMPLING = {
    "box": Image.Resampling.BOX,
    "bilinear": Image.Resampling.BILINEAR,
    "lanczos": Image.Resampling.LANCZOS,
}

# Full-resolution panorama dimensions (verified against the data).
PANO_FULL_WIDTH = 6965
PANO_FULL_HEIGHT = 706


def target_size(width: int, height: int, max_dim: int, aniso: float) -> Tuple[int, int]:
    """Longest side capped at max_dim; x:y reduction ratio = aniso (4 = 20:5).

    6965x706 with max_dim=200, aniso=4 -> fx=34.825, fy=8.706 -> 200x81.
    6965x706 with max_dim=800, aniso=1 -> fx=8.70625, fy=8.70625 -> 800x81.
    The epsilon guards against float floor (6965/(6965/200) == 199.999...).

    Returns (out_width, out_height) — note PIL resize takes (width, height).
    """
    fx = max(width, height) / max_dim
    fy = fx / aniso
    return (max(1, int(width / fx + 1e-6)), max(1, int(height / fy + 1e-6)))


def target_size_explicit(width: int, height: int, out_width: int, out_height: int) -> Tuple[int, int]:
    """Explicit output size for aspect-preserving / backbone-native inputs.

    Use this when the target geometry is not expressible as (max_dim, aniso),
    e.g. square 224x224 inputs for DINOv3/ConvNeXt backbones. The BOX
    area-average resampling applied afterwards is identical.
    """
    return (max(1, int(out_width)), max(1, int(out_height)))


def is_valid(dst: Path, size: Tuple[int, int]) -> bool:
    """True if dst exists and is a readable PNG of the expected size/mode."""
    try:
        with Image.open(dst) as im:
            im.verify()
        with Image.open(dst) as im:
            return im.size == size and im.mode == "L"
    except Exception:  # noqa: BLE001 - any failure means "not valid"
        return False


def convert_one(job):
    """Convert one panorama. Job tuple: (src, dst, size, resample_name, force).

    Returns (status, src) where status is 'ok' | 'skip' | 'error'.
    Import-compatible with scripts/convert_panoramas.py's Pool usage.
    """
    src, dst, size, resample_name, force = job
    dst = Path(dst)
    if not force and is_valid(dst, size):
        return ("skip", src)
    try:
        with Image.open(src) as img:
            out = img.convert("L").resize(size, RESAMPLING[resample_name])
        tmp = dst.with_name(dst.name + ".tmp")  # not matched by *.png globs
        out.save(tmp, format="PNG")
        os.replace(tmp, dst)  # atomic: no partial PNGs on kill
        return ("ok", src)
    except Exception as e:  # noqa: BLE001 - report and continue
        return ("error", f"{src}: {e}")


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes (for cache equivalence verification)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def array_checksum(arr) -> str:
    """SHA-256 of a numpy array's bytes (for pixel-level equivalence)."""
    import numpy as np

    a = np.ascontiguousarray(arr)
    return hashlib.sha256(a.tobytes()).hexdigest()


def representative_pixels(arr, n: int = 8, seed: int = 0) -> dict:
    """Sample n deterministic pixel values from an array for spot-checking.

    Returns {index_2d: value} with indices chosen by a seeded RNG so the
    same array always yields the same sample points.
    """
    import numpy as np

    a = np.asarray(arr)
    rng = np.random.default_rng(seed)
    flat_idx = rng.choice(a.size, size=min(n, a.size), replace=False)
    out = {}
    for fi in sorted(flat_idx.tolist()):
        idx = np.unravel_index(fi, a.shape)
        out[str(idx)] = int(a[idx])
    return out
