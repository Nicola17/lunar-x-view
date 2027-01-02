"""Tests for src/input_geometry.py (aspect-preserving pano/patch geometry).

All CPU-only, no downloads. Run with the project venv:
    .venv/Scripts/python.exe -m unittest tests.test_input_geometry -v
"""

import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from input_geometry import (apply_geometry, fit_size, make_tiles, resize_exact,
                            resize_pad, tile_bounds)


class TestFitSize(unittest.TestCase):
    def test_downscale_fits_inside_target(self):
        # 800x81 into 224x224: scale = min(224/81, 224/800) = 0.28
        self.assertEqual(fit_size(81, 800, (224, 224)), (23, 224))

    def test_pad_only_case_keeps_size(self):
        # 800x81 into 96x800: scale = min(96/81, 800/800) = 1.0 -> no resample
        self.assertEqual(fit_size(81, 800, (96, 800)), (81, 800))

    def test_upscale_fits(self):
        # 64x64 into 224x224: scale = 3.5
        self.assertEqual(fit_size(64, 64, (224, 224)), (224, 224))

    def test_never_exceeds_target(self):
        for h, w in [(81, 800), (706, 6965), (64, 64), (1, 1000)]:
            for th, tw in [(224, 224), (96, 800), (37, 53)]:
                nh, nw = fit_size(h, w, (th, tw))
                self.assertLessEqual(nh, th)
                self.assertLessEqual(nw, tw)
                self.assertGreaterEqual(nh, 1)
                self.assertGreaterEqual(nw, 1)

    def test_aspect_ratio_preserved(self):
        h, w = 81, 800
        nh, nw = fit_size(h, w, (224, 224))
        # rounding to integers may perturb the ratio by < 1 px per axis
        self.assertAlmostEqual(nh / nw, h / w, delta=0.02)

    def test_invalid_sizes_raise(self):
        with self.assertRaises(ValueError):
            fit_size(0, 800, (224, 224))
        with self.assertRaises(ValueError):
            fit_size(81, 800, (0, 224))


class TestResizePad(unittest.TestCase):
    def test_pad_only_no_resample(self):
        x = torch.arange(2 * 1 * 81 * 800, dtype=torch.float32).reshape(2, 1, 81, 800)
        out = resize_pad(x, (96, 800), pad_value=-1.0)
        self.assertEqual(tuple(out.shape), (2, 1, 96, 800))
        # content untouched (scale 1.0 -> no interpolation)
        self.assertTrue(torch.equal(out[:, :, :81, :], x))
        # bottom 15 rows are pure padding
        self.assertTrue(torch.all(out[:, :, 81:, :] == -1.0))

    def test_downscale_then_pad(self):
        x = torch.rand(3, 2, 81, 800)
        out = resize_pad(x, (224, 224), pad_value=0.0)
        self.assertEqual(tuple(out.shape), (3, 2, 224, 224))
        # fit_size(81, 800, (224, 224)) = (23, 224): rows 23.. are padding, width exact
        self.assertTrue(torch.all(out[:, :, 23:, :] == 0.0))

    def test_square_input_no_pad(self):
        x = torch.rand(2, 3, 64, 64)
        out = resize_pad(x, (224, 224))
        self.assertEqual(tuple(out.shape), (2, 3, 224, 224))

    def test_batch_dim_preserved(self):
        x = torch.rand(5, 1, 81, 800)
        self.assertEqual(tuple(resize_pad(x, (96, 800)).shape), (5, 1, 96, 800))


class TestResizeExact(unittest.TestCase):
    def test_map_patch_upscale(self):
        x = torch.rand(4, 1, 64, 64)
        out = resize_exact(x, (224, 224))
        self.assertEqual(tuple(out.shape), (4, 1, 224, 224))

    def test_identity_when_already_target(self):
        x = torch.rand(2, 3, 224, 224)
        self.assertIs(resize_exact(x, (224, 224)), x)

    def test_square_squash_ablation_shape(self):
        # the pano square-resize ablation: 10:1 -> 1:1 (aspect-distorting)
        x = torch.rand(2, 1, 81, 800)
        out = resize_exact(x, (224, 224))
        self.assertEqual(tuple(out.shape), (2, 1, 224, 224))


class TestTiling(unittest.TestCase):
    def test_tile_bounds_even_split(self):
        self.assertEqual(tile_bounds(800, 200), [(0, 200), (200, 400), (400, 600), (600, 800)])
        bounds = tile_bounds(800, 300)  # ceil(800/300) = 3 tiles: 267/267/266
        self.assertEqual(len(bounds), 3)
        self.assertEqual(bounds[0], (0, 267))
        self.assertEqual(bounds[-1][1], 800)
        # consecutive and covering
        for (a0, a1), (b0, b1) in zip(bounds, bounds[1:]):
            self.assertEqual(a1, b0)

    def test_make_tiles_shapes(self):
        x = torch.rand(2, 1, 81, 800)
        out = make_tiles(x, (96, 200), max_tile_w=200)
        self.assertEqual(tuple(out.shape), (2, 4, 1, 96, 200))

    def test_tiles_reconstruct_input_when_no_resample(self):
        # tile_hw tall enough that scale = 1.0: content must be exact slices
        x = torch.arange(1 * 1 * 81 * 800, dtype=torch.float32).reshape(1, 1, 81, 800)
        tiles = make_tiles(x, (96, 200), max_tile_w=200, pad_value=-1.0)
        self.assertEqual(tuple(tiles.shape), (1, 4, 1, 96, 200))
        reconstructed = torch.cat([tiles[0, t, 0, :81, :] for t in range(4)], dim=-1)
        self.assertTrue(torch.equal(reconstructed, x[0, 0]))
        # padding rows are the pad value
        self.assertTrue(torch.all(tiles[:, :, :, 81:, :] == -1.0))

    def test_last_tile_narrower_still_padded_to_tile_hw(self):
        x = torch.rand(1, 1, 81, 500)
        tiles = make_tiles(x, (96, 200), max_tile_w=200)  # 3 tiles: 200/200/100
        self.assertEqual(tuple(tiles.shape), (1, 3, 1, 96, 200))

    def test_invalid_input_raises(self):
        with self.assertRaises(ValueError):
            make_tiles(torch.rand(1, 81, 800), (96, 200), 200)  # not BCHW
        with self.assertRaises(ValueError):
            tile_bounds(800, 0)


class TestApplyGeometry(unittest.TestCase):
    def test_native_passthrough(self):
        x = torch.rand(2, 3, 81, 800)
        self.assertIs(apply_geometry(x, {"mode": "native"}), x)
        self.assertIs(apply_geometry(x, {}), x)  # default mode

    def test_resize_mode(self):
        x = torch.rand(2, 3, 64, 64)
        out = apply_geometry(x, {"mode": "resize", "target_hw": [224, 224]})
        self.assertEqual(tuple(out.shape), (2, 3, 224, 224))

    def test_resize_pad_mode(self):
        x = torch.rand(2, 3, 81, 800)
        out = apply_geometry(x, {"mode": "resize_pad", "target_hw": [96, 800]})
        self.assertEqual(tuple(out.shape), (2, 3, 96, 800))

    def test_tile_mode_returns_5d(self):
        x = torch.rand(2, 3, 81, 800)
        out = apply_geometry(x, {"mode": "tile", "tile_hw": [96, 200], "max_tile_w": 200})
        self.assertEqual(out.ndim, 5)
        self.assertEqual(tuple(out.shape), (2, 4, 3, 96, 200))

    def test_tile_mode_default_max_tile_w(self):
        x = torch.rand(1, 3, 81, 800)
        out = apply_geometry(x, {"mode": "tile", "tile_hw": [96, 256]})
        self.assertEqual(tuple(out.shape), (1, 4, 3, 96, 256))  # ceil(800/256)=4

    def test_unknown_mode_raises(self):
        with self.assertRaises(ValueError):
            apply_geometry(torch.rand(1, 3, 8, 8), {"mode": "squash"})

    def test_list_config_values_work(self):
        # OmegaConf ListConfig behaves like a list for indexing/int()
        x = torch.rand(1, 3, 81, 800)
        out = apply_geometry(x, {"mode": "resize_pad", "target_hw": [96, 800]})
        self.assertEqual(tuple(out.shape), (1, 3, 96, 800))


if __name__ == "__main__":
    unittest.main()
