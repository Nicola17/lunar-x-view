"""Regression tests for the coordinate key/unit fixes in training.py and inference.py.

Covers:
- PanoramaDataset label keys are "x_m"/"y_m" in METERS (data_loading.py contract)
- training.CrossViewDataset uses those keys and samples negatives in the same
  units get_patch_at_pixel expects (pixels), positives via get_patch (meters)
- inference.generate_submission writes METERS (pixel_to_meters), not raw pixels
- inference.evaluate_on_train does not skip labeled items and does not
  re-scale meter labels
- pair_dataset hard-negative offsets are in meters (live-pipeline guard)

Run with the project venv:  .venv/Scripts/python.exe -m unittest tests.test_coordinate_units -v
"""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import data_loading  # noqa: E402
import inference as inference_mod  # noqa: E402
import training as training_mod  # noqa: E402
from data_loading import LunarMap, PanoramaDataset  # noqa: E402
from pair_dataset import PanoMapPairDataset  # noqa: E402

RES = 5.0  # m/px


def _write_map(map_dir: Path, h: int, w: int, xmin: float, xmax: float,
               ymin: float, ymax: float) -> None:
    map_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 255, (h, w), dtype=np.uint8)).save(map_dir / "map.png")
    meta = {
        "bounds_metres": {"xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax},
        "resolution_metres_per_pixel": {"x": RES, "y": RES},
    }
    (map_dir / "map_metadata.json").write_text(json.dumps(meta))


def _write_panos(pano_dir: Path, ids, w=16, h=8) -> None:
    pano_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    for pid in ids:
        Image.fromarray(rng.integers(0, 255, (h, w), dtype=np.uint8)).save(pano_dir / pid)


def _write_labels(path: Path, rows) -> None:
    pd.DataFrame(rows, columns=["panorama_id", "x", "y"]).to_csv(path, index=False)


class SyntheticDataTestCase(unittest.TestCase):
    """Builds a small synthetic train/test dataset in a temp dir."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        # train map: 40 rows x 60 cols at 5 m/px -> x in [0,300], y in [0,200]
        _write_map(self.root / "train" / "map", 40, 60, 0.0, 300.0, 0.0, 200.0)
        _write_panos(self.root / "train" / "panoramas", ["00001.png", "00002.png"])
        _write_labels(self.root / "train" / "labels.csv",
                      [("00001.png", 150.0, 100.0), ("00002.png", 50.0, 50.0)])
        # test map: same geometry
        _write_map(self.root / "test" / "map", 40, 60, 0.0, 300.0, 0.0, 200.0)
        _write_panos(self.root / "test" / "panoramas", ["00001.png", "00002.png"])
        self.lmap = LunarMap(self.root / "train" / "map")

    def tearDown(self):
        self.tmp.cleanup()

    def _pano_dataset(self, split="train"):
        labels = self.root / split / "labels.csv"
        return PanoramaDataset(
            pano_dir=self.root / split / "panoramas",
            labels_csv=labels if labels.exists() else None,
        )


class TestLabelKeys(SyntheticDataTestCase):
    def test_panorama_dataset_yields_meter_keys(self):
        ds = self._pano_dataset()
        item = ds[0]
        self.assertIn("x_m", item)
        self.assertIn("y_m", item)
        self.assertNotIn("x", item)
        self.assertNotIn("y", item)
        self.assertEqual((item["x_m"], item["y_m"]), (150.0, 100.0))  # meters, unscaled


class TestCrossViewDatasetUnits(SyntheticDataTestCase):
    def test_getitem_keys_and_sampling_units(self):
        ds = training_mod.CrossViewDataset(
            pano_dataset=self._pano_dataset(),
            lunar_map=self.lmap,
            patch_size=8,
            pano_downscale=1,
            num_negatives=2,
            augment=False,
        )
        # spy on the two patch extractors to record the units of their arguments
        calls = {"meters": [], "pixels": []}
        orig_m, orig_px = self.lmap.get_patch, self.lmap.get_patch_at_pixel

        def spy_m(x, y, size):
            calls["meters"].append((x, y))
            return orig_m(x, y, size)

        def spy_px(c, r, size):
            calls["pixels"].append((c, r))
            return orig_px(c, r, size)

        self.lmap.get_patch = spy_m
        self.lmap.get_patch_at_pixel = spy_px
        try:
            item = ds[0]
        finally:
            self.lmap.get_patch = orig_m
            self.lmap.get_patch_at_pixel = orig_px

        # keys fixed: no KeyError, true coords come through in meters
        self.assertEqual(item["true_x"], 150.0)
        self.assertEqual(item["true_y"], 100.0)
        self.assertEqual(item["pano_id"], "00001.png")
        self.assertEqual(tuple(item["pos_patch"].shape), (1, 8, 8))
        self.assertEqual(tuple(item["neg_patches"].shape), (2, 1, 8, 8))

        # positive patch: exactly one get_patch call, in METERS at the label position
        self.assertEqual(len(calls["meters"]), 1)
        self.assertEqual(calls["meters"][0], (150.0, 100.0))
        # negatives: sampled in PIXELS via get_patch_at_pixel (map is 60 x 40 px)
        self.assertEqual(len(calls["pixels"]), 2)
        for c, r in calls["pixels"]:
            self.assertIsInstance(c, (int, np.integer))
            self.assertIsInstance(r, (int, np.integer))
            self.assertTrue(0 <= c < 60, f"column {c} out of pixel range")
            self.assertTrue(0 <= r < 40, f"row {r} out of pixel range")


class _FakeLocalizer:
    """Stands in for CoarseToFineLocalizer; returns fixed PIXEL coordinates."""

    pixel_xy = (10, 20)  # col, row

    def __init__(self, **kwargs):
        pass

    def localize(self, pano):
        return (*self.pixel_xy, 0.5)


class TestGenerateSubmissionMeters(SyntheticDataTestCase):
    def test_submission_csv_coordinates_are_meters(self):
        ckpt = self.root / "ckpt.pt"
        from models import CrossViewMatcher
        torch.save({"model_state_dict": CrossViewMatcher(embed_dim=8).state_dict(),
                    "embed_dim": 8}, ckpt)

        original = inference_mod.CoarseToFineLocalizer
        inference_mod.CoarseToFineLocalizer = _FakeLocalizer
        try:
            out = self.root / "submission.csv"
            inference_mod.generate_submission(
                checkpoint_path=ckpt, data_root=self.root, output_path=out,
                pano_downscale=1, max_panoramas=2, device="cpu")
        finally:
            inference_mod.CoarseToFineLocalizer = original

        # expected meters for pixel (col=10, row=20) on this map
        exp_x, exp_y = self.lmap.pixel_to_meters(10, 20)
        self.assertAlmostEqual(exp_x, 52.5)   # 0 + (10 + 0.5) * 5
        self.assertAlmostEqual(exp_y, 97.5)   # 200 - (20 + 0.5) * 5

        with open(out, newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertAlmostEqual(float(row["x"]), exp_x, places=6)
            self.assertAlmostEqual(float(row["y"]), exp_y, places=6)
            # meters must lie inside the map bounds, not in pixel index range
            self.assertTrue(0.0 <= float(row["x"]) <= 300.0)
            self.assertTrue(0.0 <= float(row["y"]) <= 200.0)


class TestEvaluateOnTrainUnits(SyntheticDataTestCase):
    def test_no_silent_skip_and_no_double_conversion(self):
        captured = {}

        def fake_score(pred_x, pred_y, true_x, true_y):
            captured["pred_x"] = list(pred_x)
            captured["pred_y"] = list(pred_y)
            captured["true_x"] = list(true_x)
            captured["true_y"] = list(true_y)
            return {"score": 0.0, "total": len(true_x), "mean_error_m": 0.0,
                    "median_error_m": 0.0, "within_5m": len(true_x), "within_100m": len(true_x)}

        # fake localizer returns the pixel position of label (150, 100) -> round-trips exactly
        col, row = self.lmap.meters_to_pixel(150.0, 100.0)

        class _RoundTripLocalizer(_FakeLocalizer):
            def localize(self, pano):
                return (col, row, 0.9)

        orig_localizer = inference_mod.CoarseToFineLocalizer
        orig_load_model = inference_mod.load_model
        orig_score = inference_mod.score_submission
        orig_load_train = data_loading.load_train_data
        inference_mod.CoarseToFineLocalizer = _RoundTripLocalizer
        inference_mod.load_model = lambda *a, **k: None
        inference_mod.score_submission = fake_score
        data_loading.load_train_data = lambda root: (self.lmap, self._pano_dataset())
        try:
            inference_mod.evaluate_on_train(
                checkpoint_path=self.root / "unused.pt",
                data_root=self.root, max_panoramas=10)
        finally:
            inference_mod.CoarseToFineLocalizer = orig_localizer
            inference_mod.load_model = orig_load_model
            inference_mod.score_submission = orig_score
            data_loading.load_train_data = orig_load_train

        # both labeled panoramas processed (old code silently skipped every item)
        self.assertEqual(len(captured["true_x"]), 2)
        # labels used directly in meters (old code multiplied by 5 -> 750/250)
        self.assertEqual(captured["true_x"], [150.0, 50.0])
        self.assertEqual(captured["true_y"], [100.0, 50.0])
        # predictions converted pixel -> meters with the map origin offset
        self.assertAlmostEqual(captured["pred_x"][0], 150.0, places=6)
        self.assertAlmostEqual(captured["pred_y"][0], 100.0, places=6)


class TestPairDatasetNegativeUnits(SyntheticDataTestCase):
    def test_hard_negative_offsets_are_meters(self):
        # big synthetic map: 400x400 px at 5 m/px -> 2000 x 2000 m
        big = self.root / "big" / "map"
        _write_map(big, 400, 400, 0.0, 2000.0, 0.0, 2000.0)
        _write_labels(self.root / "big" / "labels.csv", [("00001.png", 1000.0, 1000.0)])
        _write_panos(self.root / "big" / "panoramas", ["00001.png"])
        lmap = LunarMap(big)
        ds = PanoMapPairDataset(
            pano_dir=self.root / "big" / "panoramas",
            labels_csv=self.root / "big" / "labels.csv",
            lunar_map=lmap, patch_size=8, downscale=1,
            hard_negatives=2, hard_negative_range=(100.0, 400.0), seed=0)
        for _ in range(20):
            nx, ny = ds._negative_xy(1000.0, 1000.0)
            dist = float(np.hypot(nx - 1000.0, ny - 1000.0))
            # offsets sampled in METERS within the configured meter range
            self.assertGreaterEqual(dist, 100.0 - 1e-6)
            self.assertLessEqual(dist, 400.0 + 1e-6)
            # and inside the map bounds in meters
            self.assertTrue(0.0 <= nx <= 2000.0 and 0.0 <= ny <= 2000.0)


if __name__ == "__main__":
    unittest.main()
