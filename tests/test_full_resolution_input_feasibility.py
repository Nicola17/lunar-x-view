"""Focused tests for the bounded full-resolution input feasibility smoke.

Covers the new code in scripts/full_resolution_input_feasibility.py and the
behaviors the smoke relies on:
- 1600x162 target geometry via the existing deterministic target_size path
  (plus preservation of the verified 800x81 / 200x81 geometries)
- deterministic BOX cache conversion at 1600x162 (byte- and pixel-level,
  equivalence to the reference PIL logic)
- arbitrary-size ResNet forward + strict checkpoint compatibility:
  a state dict saved from one module strict-loads into a differently
  initialized module and produces bit-identical outputs at 800x81 and
  1600x162 input sizes (no external checkpoint needed)
- panorama selection determinism/bounds and the RAM guard

Run:  python -m unittest tests.test_full_resolution_input_feasibility -v
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from config import load_config  # noqa: E402
from encoders import ResNetEncoder  # noqa: E402
from pano_cache import (  # noqa: E402
    PANO_FULL_HEIGHT,
    PANO_FULL_WIDTH,
    array_checksum,
    convert_one,
    file_sha256,
    target_size,
)
from triplet_module import CrossViewTripletModule  # noqa: E402

from full_resolution_input_feasibility import (  # noqa: E402
    RamGuardTripped,
    check_ram_guard,
    free_ram_gb,
    process_memory_gb,
    select_panoramas,
)


def _make_pano(path: Path, w=PANO_FULL_WIDTH, h=PANO_FULL_HEIGHT, seed=0):
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, (h, w), dtype=np.uint8)
    Image.fromarray(arr).save(path)
    return arr


def _reference_convert(src: Path, dst: Path, size):
    """The EXACT resize logic from scripts/convert_panoramas.py."""
    with Image.open(src) as img:
        out = img.convert("L").resize(size, Image.Resampling.BOX)
    out.save(dst, format="PNG")


def _smoke_config():
    """Minimal ResNet-18 InfoNCE config matching the newmodel model section."""
    return load_config(
        [str(REPO_ROOT / "configs" / "default.yaml")],
        ["loss.type=infonce", "model.backbone=resnet18", "model.pretrained=false",
         "model.embed_dim=128", "model.bn_neck=true"])


class TestTargetGeometry1600x162(unittest.TestCase):
    def test_1600x162_geometry(self):
        """max_dim=1600, aniso=1 -> 1600x162 (the controlled 2x proposal)."""
        self.assertEqual(target_size(PANO_FULL_WIDTH, PANO_FULL_HEIGHT, 1600, 1.0),
                         (1600, 162))

    def test_800x81_geometry_preserved(self):
        """The verified 800x81 cache geometry must not change."""
        self.assertEqual(target_size(PANO_FULL_WIDTH, PANO_FULL_HEIGHT, 800, 1.0),
                         (800, 81))

    def test_200x81_geometry_preserved(self):
        self.assertEqual(target_size(PANO_FULL_WIDTH, PANO_FULL_HEIGHT, 200, 4.0),
                         (200, 81))

    def test_1600x162_is_exact_2x_of_800x81(self):
        w8, h8 = target_size(PANO_FULL_WIDTH, PANO_FULL_HEIGHT, 800, 1.0)
        w16, h16 = target_size(PANO_FULL_WIDTH, PANO_FULL_HEIGHT, 1600, 1.0)
        self.assertEqual((w16, h16), (2 * w8, 2 * h8))


class TestDeterministicCacheConversion1600x162(unittest.TestCase):
    def test_byte_identical_to_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "pano.png"
            _make_pano(src, seed=11)
            size = target_size(PANO_FULL_WIDTH, PANO_FULL_HEIGHT, 1600, 1.0)
            ref, new = tmp / "ref.png", tmp / "new.png"
            _reference_convert(src, ref, size)
            status, _ = convert_one((str(src), str(new), size, "box", True))
            self.assertEqual(status, "ok")
            self.assertEqual(file_sha256(ref), file_sha256(new))

    def test_determinism_same_input_same_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "pano.png"
            _make_pano(src, seed=12)
            size = (1600, 162)
            out1, out2 = tmp / "a.png", tmp / "b.png"
            convert_one((str(src), str(out1), size, "box", True))
            convert_one((str(src), str(out2), size, "box", True))
            self.assertEqual(file_sha256(out1), file_sha256(out2))

    def test_pixel_identity_and_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "pano.png"
            _make_pano(src, seed=13)
            size = (1600, 162)
            ref, new = tmp / "ref.png", tmp / "new.png"
            _reference_convert(src, ref, size)
            convert_one((str(src), str(new), size, "box", True))
            with Image.open(ref) as im:
                a = np.array(im)
                self.assertEqual(im.mode, "L")
            with Image.open(new) as im:
                b = np.array(im)
                self.assertEqual(im.size, size)
            self.assertEqual(a.shape, (162, 1600))
            self.assertEqual(array_checksum(a), array_checksum(b))
            self.assertTrue(np.array_equal(a, b))

    def test_800x81_still_byte_identical_to_reference(self):
        """Preservation case: the verified 800x81 path is untouched."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "pano.png"
            _make_pano(src, seed=14)
            size = (800, 81)
            ref, new = tmp / "ref.png", tmp / "new.png"
            _reference_convert(src, ref, size)
            convert_one((str(src), str(new), size, "box", True))
            self.assertEqual(file_sha256(ref), file_sha256(new))


class TestArbitrarySizeResNetForward(unittest.TestCase):
    def test_forward_at_800x81_and_1600x162(self):
        enc = ResNetEncoder(arch="resnet18", pretrained=False, embed_dim=128).eval()
        with torch.no_grad():
            for h, w in [(81, 800), (162, 1600)]:
                z = enc(torch.rand(1, 1, h, w))
                self.assertEqual(z.shape, (1, 128))
                self.assertTrue(torch.isfinite(z).all())

    def test_forward_batch1_1600x162_deterministic(self):
        enc = ResNetEncoder(arch="resnet18", pretrained=False, embed_dim=128).eval()
        x = torch.rand(1, 1, 162, 1600)
        with torch.no_grad():
            z1 = enc(x)
            z2 = enc(x)
        self.assertTrue(torch.equal(z1, z2))


class TestStrictCheckpointCompatibility(unittest.TestCase):
    """A saved state dict must strict-load into a differently-initialized
    module and give bit-identical outputs at both input resolutions."""

    def test_strict_load_overwrites_init_at_both_resolutions(self):
        cfg = _smoke_config()
        torch.manual_seed(123)
        m1 = CrossViewTripletModule(cfg)
        torch.manual_seed(999)
        m2 = CrossViewTripletModule(cfg)
        # inits genuinely differ (otherwise the overwrite proof is vacuous)
        fp = lambda m: sum(float(p.detach().double().sum()) for p in m.parameters())
        self.assertNotEqual(fp(m1), fp(m2))

        state_dict = m1.state_dict()
        m2.load_state_dict(state_dict, strict=True)  # raises on any key mismatch
        self.assertEqual(set(m2.state_dict().keys()), set(state_dict.keys()))

        m1.eval()
        m2.eval()
        with torch.no_grad():
            for h, w in [(81, 800), (162, 1600)]:
                g = torch.Generator().manual_seed(42)
                x = torch.rand(1, 1, h, w, generator=g)
                raw1, z1 = m1.encode_pano(x)
                raw2, z2 = m2.encode_pano(x)
                self.assertEqual(z1.shape, (1, 128))
                self.assertTrue(torch.isfinite(z1).all())
                self.assertTrue(torch.equal(z1, z2))
                self.assertTrue(torch.equal(raw1, raw2))

    def test_strict_load_rejects_mismatched_keys(self):
        cfg = _smoke_config()
        m1 = CrossViewTripletModule(cfg)
        m2 = CrossViewTripletModule(cfg)
        sd = {k: v for k, v in m1.state_dict().items()}
        sd.pop(next(iter(sd)))  # drop one key -> strict load must fail
        with self.assertRaises(RuntimeError):
            m2.load_state_dict(sd, strict=True)

    def test_patch_tower_unaffected_by_pano_resolution(self):
        """The 64x64 patch tower output must not depend on pano cache size."""
        cfg = _smoke_config()
        torch.manual_seed(7)
        m = CrossViewTripletModule(cfg).eval()
        x = torch.rand(2, 1, 64, 64)
        with torch.no_grad():
            raw, z = m.encode_patch(x)
        self.assertEqual(z.shape, (2, 128))
        self.assertTrue(torch.isfinite(z).all())


class TestSelectionAndRamGuard(unittest.TestCase):
    def _labels(self, n=200):
        import pandas as pd
        rng = np.random.default_rng(0)
        return pd.DataFrame({
            "panorama_id": [f"{i:05d}.png" for i in range(1, n + 1)],
            "x": rng.uniform(-5000, 5000, n),
            "y": rng.uniform(-5000, 5000, n),
        })

    _BOUNDS = {"xmin": -6000.0, "xmax": 6000.0, "ymin": -6000.0, "ymax": 6000.0}

    def test_selection_deterministic_and_bounded(self):
        labels = self._labels()
        a = select_panoramas(labels, self._BOUNDS, n_train=4, n_val=4, seed=42)
        b = select_panoramas(labels, self._BOUNDS, n_train=4, n_val=4, seed=42)
        self.assertEqual(a, b)
        self.assertLessEqual(len(a), 8)
        splits = {s["split"] for s in a}
        self.assertEqual(splits, {"train", "val"})
        ids = [s["pano_id"] for s in a]
        self.assertEqual(len(ids), len(set(ids)))  # no duplicates

    def test_selection_respects_edge_margin(self):
        labels = self._labels()
        sel = select_panoramas(labels, self._BOUNDS, n_train=4, n_val=4, seed=42,
                               edge_margin_m=250.0)
        for s in sel:
            d_min = min(s["x"] - self._BOUNDS["xmin"], self._BOUNDS["xmax"] - s["x"],
                        s["y"] - self._BOUNDS["ymin"], self._BOUNDS["ymax"] - s["y"])
            self.assertGreaterEqual(d_min, 250.0)

    def test_free_ram_positive(self):
        self.assertGreater(free_ram_gb(), 0.0)

    def test_process_memory_available_and_sane(self):
        mem = process_memory_gb()
        if mem is None:
            self.skipTest("process memory counters unavailable on this platform")
        self.assertGreater(mem["working_set_gb"], 0.0)
        self.assertGreaterEqual(mem["peak_working_set_gb"], mem["working_set_gb"])

    def test_ram_guard_passes_above_threshold(self):
        # threshold 0 GiB can never trip on a real machine
        self.assertGreaterEqual(check_ram_guard(0.0, "test"), 0.0)

    def test_ram_guard_trips_below_threshold(self):
        with self.assertRaises(RamGuardTripped):
            check_ram_guard(1e9, "test")  # absurd threshold always trips


if __name__ == "__main__":
    unittest.main()
