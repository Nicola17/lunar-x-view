"""Unit tests for src/pano_cache.py — BOX area-average cache generation.

Verifies:
- target_size reproduces the verified train cache geometries (200x81, 800x81)
- convert_one produces byte-identical output to the original
  scripts/convert_panoramas.py logic (same PIL calls)
- determinism: same input -> same SHA-256
- atomic writes leave no .tmp files behind
- explicit-size targets for aspect-preserving backbone inputs

Run:  python -m unittest tests.test_pano_cache -v
"""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from pano_cache import (  # noqa: E402
    PANO_FULL_HEIGHT,
    PANO_FULL_WIDTH,
    array_checksum,
    convert_one,
    file_sha256,
    is_valid,
    representative_pixels,
    target_size,
    target_size_explicit,
)


def _make_pano(path: Path, w=PANO_FULL_WIDTH, h=PANO_FULL_HEIGHT, seed=0):
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, (h, w), dtype=np.uint8)
    Image.fromarray(arr).save(path)
    return arr


def _reference_convert(src: Path, dst: Path, size, resample=Image.Resampling.BOX):
    """The EXACT logic from scripts/convert_panoramas.py (pre-refactor)."""
    with Image.open(src) as img:
        out = img.convert("L").resize(size, resample)
    out.save(dst, format="PNG")


class TestTargetSize(unittest.TestCase):
    def test_200x81_geometry(self):
        """max_dim=200, aniso=4 -> 200x81 (the original 20:5 pick)."""
        self.assertEqual(target_size(6965, 706, 200, 4.0), (200, 81))

    def test_800x81_geometry(self):
        """max_dim=800, aniso=1 -> 800x81 (isotropic, exp5 cache)."""
        self.assertEqual(target_size(6965, 706, 800, 1.0), (800, 81))

    def test_float_floor_guard(self):
        """6965/(6965/200) == 199.999... must still give 200, not 199."""
        w, h = target_size(6965, 706, 200, 4.0)
        self.assertEqual(w, 200)

    def test_explicit_size(self):
        self.assertEqual(target_size_explicit(6965, 706, 224, 224), (224, 224))
        self.assertEqual(target_size_explicit(6965, 706, 800, 81), (800, 81))

    def test_min_size_clamp(self):
        # target_size is designed for DOWNscaling; max_dim > input upscales
        # (same behavior as the original convert_panoramas.py).
        self.assertEqual(target_size(10, 5, 1000, 1.0), (1000, 500))
        w, h = target_size_explicit(6965, 706, 0, 0)
        self.assertEqual((w, h), (1, 1))


class TestConvertOneEquivalence(unittest.TestCase):
    """convert_one must be byte-identical to the original convert_panoramas.py."""

    def test_byte_identical_to_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "pano.png"
            _make_pano(src, w=6965, h=706, seed=1)
            size = target_size(6965, 706, 800, 1.0)

            ref = tmp / "ref.png"
            new = tmp / "new.png"
            _reference_convert(src, ref, size)
            status, _ = convert_one((str(src), str(new), size, "box", True))
            self.assertEqual(status, "ok")
            self.assertEqual(file_sha256(ref), file_sha256(new))

    def test_byte_identical_200x81(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "pano.png"
            _make_pano(src, seed=2)
            size = target_size(6965, 706, 200, 4.0)
            ref = tmp / "ref.png"
            new = tmp / "new.png"
            _reference_convert(src, ref, size)
            convert_one((str(src), str(new), size, "box", True))
            self.assertEqual(file_sha256(ref), file_sha256(new))

    def test_pixel_array_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "pano.png"
            _make_pano(src, seed=3)
            size = (800, 81)
            ref = tmp / "ref.png"
            new = tmp / "new.png"
            _reference_convert(src, ref, size)
            convert_one((str(src), str(new), size, "box", True))
            with Image.open(ref) as im:
                a = np.array(im)
            with Image.open(new) as im:
                b = np.array(im)
            self.assertEqual(a.shape, b.shape)
            self.assertEqual(array_checksum(a), array_checksum(b))
            self.assertTrue(np.array_equal(a, b))

    def test_determinism(self):
        """Same input converted twice -> identical SHA-256."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "pano.png"
            _make_pano(src, seed=4)
            size = (800, 81)
            out1, out2 = tmp / "a.png", tmp / "b.png"
            convert_one((str(src), str(out1), size, "box", True))
            convert_one((str(src), str(out2), size, "box", True))
            self.assertEqual(file_sha256(out1), file_sha256(out2))

    def test_skip_when_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "pano.png"
            _make_pano(src, seed=5)
            size = (800, 81)
            out = tmp / "out.png"
            convert_one((str(src), str(out), size, "box", True))
            status, _ = convert_one((str(src), str(out), size, "box", False))
            self.assertEqual(status, "skip")

    def test_force_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "pano.png"
            _make_pano(src, seed=6)
            size = (800, 81)
            out = tmp / "out.png"
            convert_one((str(src), str(out), size, "box", True))
            sha1 = file_sha256(out)
            _make_pano(src, seed=7)  # different content
            status, _ = convert_one((str(src), str(out), size, "box", True))
            self.assertEqual(status, "ok")
            self.assertNotEqual(sha1, file_sha256(out))

    def test_no_tmp_files_left(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "pano.png"
            _make_pano(src, seed=8)
            out = tmp / "out.png"
            convert_one((str(src), str(out), (800, 81), "box", True))
            tmp_files = list(tmp.glob("*.tmp"))
            self.assertEqual(tmp_files, [])

    def test_is_valid_detects_corrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            bad = tmp / "bad.png"
            bad.write_bytes(b"not a png")
            self.assertFalse(is_valid(bad, (800, 81)))
            self.assertFalse(is_valid(tmp / "missing.png", (800, 81)))

    def test_wrong_size_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "pano.png"
            _make_pano(src, seed=9)
            out = tmp / "out.png"
            convert_one((str(src), str(out), (800, 81), "box", True))
            self.assertTrue(is_valid(out, (800, 81)))
            self.assertFalse(is_valid(out, (200, 81)))

    def test_error_on_missing_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            status, msg = convert_one((str(tmp / "nope.png"), str(tmp / "out.png"),
                                       (800, 81), "box", True))
            self.assertEqual(status, "error")


class TestRepresentativePixels(unittest.TestCase):
    def test_deterministic(self):
        rng = np.random.default_rng(0)
        arr = rng.integers(0, 255, (81, 800), dtype=np.uint8)
        a = representative_pixels(arr, n=8, seed=42)
        b = representative_pixels(arr, n=8, seed=42)
        self.assertEqual(a, b)

    def test_values_match_array(self):
        rng = np.random.default_rng(1)
        arr = rng.integers(0, 255, (10, 10), dtype=np.uint8)
        px = representative_pixels(arr, n=5, seed=0)
        for idx_str, val in px.items():
            idx = eval(idx_str)  # noqa: S307 - test-only, trusted input
            self.assertEqual(int(arr[idx]), val)


if __name__ == "__main__":
    unittest.main()
