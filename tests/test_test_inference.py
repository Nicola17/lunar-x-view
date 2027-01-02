"""Unit tests for src/test_inference.py — model-agnostic test inference.

Covers:
- TestPanoDataset: deterministic preprocessing, ID ordering, tensor shapes
- encode_test_panoramas: batch clamping, num_workers=0, determinism
- load_model_from_checkpoint: builds the right architecture from config,
  loads a Lightning state_dict (synthetic checkpoint)
- run_test_inference: end-to-end on a synthetic test region, outputs land
  in the output dir, predictions are finite and inside map bounds when the
  gallery covers the map
- smoke gate constants

Run:  python -m unittest tests.test_test_inference -v
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from test_inference import (  # noqa: E402
    MAX_BATCH_SIZE,
    SMOKE_MAX_PANOS,
    TestPanoDataset,
    encode_test_panoramas,
    load_model_from_checkpoint,
    run_test_inference,
)


def _write_test_region(root: Path, n_panos=4, pano_w=64, pano_h=16,
                       map_w=40, map_h=30, seed=0):
    """Create a synthetic test region: map + metadata + pano cache dir."""
    rng = np.random.default_rng(seed)
    map_dir = root / "map"
    map_dir.mkdir(parents=True)
    Image.fromarray(rng.integers(0, 255, (map_h, map_w), dtype=np.uint8)).save(
        map_dir / "map.png")
    meta = {
        "bounds_metres": {"xmin": -5310.0, "xmax": -5310.0 + map_w * 5,
                           "ymin": 26980.0 - map_h * 5, "ymax": 26980.0},
        "resolution_metres_per_pixel": {"x": 5, "y": 5},
    }
    (map_dir / "test_map_metadata.json").write_text(json.dumps(meta))

    pano_dir = root / "panos"
    pano_dir.mkdir()
    ids = []
    for i in range(1, n_panos + 1):
        pid = f"{i:05d}.png"
        Image.fromarray(rng.integers(0, 255, (pano_h, pano_w), dtype=np.uint8)).save(
            pano_dir / pid)
        ids.append(pid)
    return map_dir, pano_dir, ids


def _write_synthetic_checkpoint(root: Path, cfg_overrides=None):
    """Train-free synthetic Lightning checkpoint for a tiny conv model."""
    from config import load_config
    from triplet_module import CrossViewTripletModule

    cfg = load_config(
        [str(REPO_ROOT / "configs" / "default.yaml")],
        ["model.backbone=conv", "model.embed_dim=16",
         "model.pano.channels=[8,16]", "model.pano.pool_hw=[2,2]",
         "model.patch.channels=[8,16]", "model.patch.pool_hw=[2,2]",
         "model.patch.input_hw=[16,16]", "model.pano.input_hw=[16,64]",
         "loss.margin=0.2", "logging.heatmap_max=4",
         ] + (cfg_overrides or []))
    model = CrossViewTripletModule(cfg)
    ckpt = root / "synthetic.ckpt"
    torch.save({"state_dict": model.state_dict(), "epoch": 0}, ckpt)
    return ckpt, cfg


class TestTestPanoDataset(unittest.TestCase):
    def test_deterministic_preprocessing(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, pano_dir, ids = _write_test_region(Path(tmp), n_panos=3)
            ds = TestPanoDataset(pano_dir)
            self.assertEqual(len(ds), 3)
            self.assertEqual(ds.pano_ids, sorted(ids))
            item1 = ds[0]
            item2 = ds[0]
            self.assertEqual(item1["pano_id"], item2["pano_id"])
            self.assertTrue(torch.equal(item1["pano"], item2["pano"]))
            self.assertEqual(item1["pano"].shape[0], 1)  # (1,H,W)
            self.assertGreaterEqual(float(item1["pano"].min()), 0.0)
            self.assertLessEqual(float(item1["pano"].max()), 1.0)

    def test_subset_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, pano_dir, ids = _write_test_region(Path(tmp), n_panos=4)
            ds = TestPanoDataset(pano_dir, pano_ids=ids[:2])
            self.assertEqual(len(ds), 2)

    def test_empty_dir_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                TestPanoDataset(Path(tmp))


class TestEncodeTestPanoramas(unittest.TestCase):
    def test_batch_clamped_and_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _, pano_dir, ids = _write_test_region(tmp, n_panos=4)
            ckpt, cfg = _write_synthetic_checkpoint(tmp)
            model, _, _ = load_model_from_checkpoint(
                ckpt, [REPO_ROOT / "configs" / "default.yaml"],
                ["model.backbone=conv", "model.embed_dim=16",
                 "model.pano.channels=[8,16]", "model.pano.pool_hw=[2,2]",
                 "model.patch.channels=[8,16]", "model.patch.pool_hw=[2,2]",
                 "model.patch.input_hw=[16,16]", "model.pano.input_hw=[16,64]",
                 "logging.heatmap_max=4"])
            ds = TestPanoDataset(pano_dir)
            # batch_size above MAX must be clamped; different batch sizes can
            # differ by float reduction order, so compare with tolerance.
            out1 = encode_test_panoramas(model, ds, batch_size=999, device="cpu")
            out2 = encode_test_panoramas(model, ds, batch_size=2, device="cpu")
            self.assertEqual(len(out1["pano_ids"]), 4)
            self.assertTrue(torch.allclose(out1["z_pano"], out2["z_pano"], atol=1e-5))
            # same batch size twice -> bitwise identical (true determinism)
            out3 = encode_test_panoramas(model, ds, batch_size=2, device="cpu")
            self.assertTrue(torch.equal(out2["z_pano"], out3["z_pano"]))
            self.assertEqual(out1["z_pano"].shape[0], 4)
            # normalized embeddings have unit norm
            norms = out1["z_pano"].norm(dim=1)
            self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-5))

    def test_max_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _, pano_dir, _ = _write_test_region(tmp, n_panos=4)
            ckpt, _ = _write_synthetic_checkpoint(tmp)
            model, _, _ = load_model_from_checkpoint(
                ckpt, [REPO_ROOT / "configs" / "default.yaml"],
                ["model.backbone=conv", "model.embed_dim=16",
                 "model.pano.channels=[8,16]", "model.pano.pool_hw=[2,2]",
                 "model.patch.channels=[8,16]", "model.patch.pool_hw=[2,2]",
                 "model.patch.input_hw=[16,16]", "model.pano.input_hw=[16,64]",
                 "logging.heatmap_max=4"])
            ds = TestPanoDataset(pano_dir)
            out = encode_test_panoramas(model, ds, batch_size=2, max_samples=2)
            self.assertEqual(len(out["pano_ids"]), 2)


class TestLoadModelFromCheckpoint(unittest.TestCase):
    def test_loads_synthetic_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ckpt, _ = _write_synthetic_checkpoint(tmp)
            model, cfg, epoch = load_model_from_checkpoint(
                ckpt, [REPO_ROOT / "configs" / "default.yaml"],
                ["model.backbone=conv", "model.embed_dim=16",
                 "model.pano.channels=[8,16]", "model.pano.pool_hw=[2,2]",
                 "model.patch.channels=[8,16]", "model.patch.pool_hw=[2,2]",
                 "model.patch.input_hw=[16,16]", "model.pano.input_hw=[16,64]",
                 "logging.heatmap_max=4"])
            self.assertEqual(epoch, 0)
            self.assertFalse(model.training)

    def test_architecture_mismatch_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ckpt, _ = _write_synthetic_checkpoint(tmp)
            # embed_dim=999 does not match the checkpoint's 16
            with self.assertRaises(Exception):
                load_model_from_checkpoint(
                    ckpt, [REPO_ROOT / "configs" / "default.yaml"],
                    ["model.backbone=conv", "model.embed_dim=999",
                     "model.pano.channels=[8,16]", "model.pano.pool_hw=[2,2]",
                     "model.patch.channels=[8,16]", "model.patch.pool_hw=[2,2]",
                     "model.patch.input_hw=[16,16]", "model.pano.input_hw=[16,64]",
                     "logging.heatmap_max=4"])


class TestRunTestInference(unittest.TestCase):
    def test_end_to_end_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            map_dir, pano_dir, ids = _write_test_region(
                tmp, n_panos=4, pano_w=64, pano_h=16, map_w=40, map_h=30)
            ckpt, _ = _write_synthetic_checkpoint(tmp)
            out_dir = tmp / "out"

            overrides = ["model.backbone=conv", "model.embed_dim=16",
                         "model.pano.channels=[8,16]", "model.pano.pool_hw=[2,2]",
                         "model.patch.channels=[8,16]", "model.patch.pool_hw=[2,2]",
                         "model.patch.input_hw=[16,16]", "model.pano.input_hw=[16,64]",
                         "logging.heatmap_max=4"]
            result = run_test_inference(
                checkpoint_path=ckpt,
                config_paths=[REPO_ROOT / "configs" / "default.yaml"],
                test_map_dir=map_dir,
                pano_cache_dir=pano_dir,
                output_dir=out_dir,
                overrides=overrides,
                device="cpu",
                batch_size=2,
                max_panoramas=4,
                gallery_stride_px=8,
                gallery_patch_size=16,
                top_k=3,
            )

            # outputs exist
            self.assertTrue(Path(result["predictions_path"]).exists())
            self.assertTrue(Path(result["report_path"]).exists())

            # predictions: one per pano, finite, inside map bounds
            preds = result["predictions"]
            self.assertEqual(set(preds.keys()), set(ids))
            b = result["summary"]["map_bounds_m"]
            for pid, p in preds.items():
                self.assertTrue(np.isfinite(p["x"]) and np.isfinite(p["y"]))
                self.assertTrue(b["xmin"] <= p["x"] <= b["xmax"],
                                f"{pid} x={p['x']} outside bounds")
                self.assertTrue(b["ymin"] <= p["y"] <= b["ymax"],
                                f"{pid} y={p['y']} outside bounds")
                self.assertTrue(np.isfinite(p["top1_similarity"]))

            # raw predictions JSON has the documented structure
            raw = json.loads(Path(result["predictions_path"]).read_text())
            self.assertEqual(raw["n_panoramas"], 4)
            self.assertIn("gallery", raw)
            self.assertIn("readout", raw)
            self.assertIn("NOT an official submission", raw["format"])

            # report mentions the no-labels caveat
            report = Path(result["report_path"]).read_text()
            self.assertIn("no labels", report.lower())
            self.assertIn("HUMAN", report.upper())

    def test_summary_has_no_accuracy_claims(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            map_dir, pano_dir, _ = _write_test_region(tmp, n_panos=2)
            ckpt, _ = _write_synthetic_checkpoint(tmp)
            overrides = ["model.backbone=conv", "model.embed_dim=16",
                         "model.pano.channels=[8,16]", "model.pano.pool_hw=[2,2]",
                         "model.patch.channels=[8,16]", "model.patch.pool_hw=[2,2]",
                         "model.patch.input_hw=[16,16]", "model.pano.input_hw=[16,64]",
                         "logging.heatmap_max=4"]
            result = run_test_inference(
                checkpoint_path=ckpt,
                config_paths=[REPO_ROOT / "configs" / "default.yaml"],
                test_map_dir=map_dir, pano_cache_dir=pano_dir,
                output_dir=tmp / "out", overrides=overrides,
                max_panoramas=2, gallery_stride_px=8, gallery_patch_size=16)
            summary = result["summary"]
            # no error/penalty/accuracy keys — test has no labels
            for forbidden in ("median_error_m", "mean_error_m", "official_score",
                              "frac_within_5m", "frac_within_100m", "penalty"):
                self.assertNotIn(forbidden, summary)
            self.assertIn("note", summary)
            self.assertIn("NO labels", summary["note"])


class TestSmokeConstants(unittest.TestCase):
    def test_smoke_limits(self):
        self.assertEqual(SMOKE_MAX_PANOS, 8)
        self.assertEqual(MAX_BATCH_SIZE, 64)


if __name__ == "__main__":
    unittest.main()
