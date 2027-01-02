"""Smoke tests for the full-panorama evaluation harness.

These are lightweight CPU-only tests that validate the harness wiring
without running any real model inference or GPU compute:

- grid_ceiling_metrics: analytical grid-ceiling computation
- build_default_matrix: matrix construction from the checkpoint registry
- EvalCell/EvalMatrix serialization round-trip
- format_matrix_report: report generation for ok/blocked/error cells
- Checkpoint registry paths exist in the read-only source checkout

Run with the project venv:
    .venv/Scripts/python.exe -m unittest tests.test_full_panorama_eval -v
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from full_panorama_eval import (  # noqa: E402
    CHECKPOINT_REGISTRY,
    EvalCell,
    EvalMatrix,
    build_default_matrix,
    format_matrix_report,
    grid_ceiling_metrics,
    save_matrix_results,
)

SOURCE_REPO = Path("C:/Users/nicol/lunar-x-view/solution")


class TestGridCeiling(unittest.TestCase):
    """Analytical grid-ceiling computation (no model, no data)."""

    def test_stride32_ceiling_matches_notes(self):
        """§16 of project-notes: stride 160m -> max 113m, mean 61m, 97.1% <=100m."""
        # Train map: 7970 x 19710 m, patch 320 m (64 px at 5 m/px)
        gc = grid_ceiling_metrics(7970.0, 19710.0, stride_m=160.0, patch_size_m=320.0)
        self.assertAlmostEqual(gc["max_error_m"], 160.0 / np.sqrt(2), places=1)
        self.assertAlmostEqual(gc["max_error_m"], 113.1, places=1)
        # Mean error for uniform offset in a square cell: ~0.383 * stride
        self.assertAlmostEqual(gc["mean_error_m"], 61.0, delta=5.0)
        # 97.1% within 100m per §16
        self.assertAlmostEqual(gc["frac_within_100m"], 0.971, delta=0.01)
        # Only 0.3% within 5m (1 map pixel)
        self.assertLess(gc["frac_within_5m"], 0.01)

    def test_stride8_ceiling(self):
        """Stride 40m (8px): max ~28m, mean ~15m, 100% <=100m, ~4.9% <=5m."""
        gc = grid_ceiling_metrics(7970.0, 19710.0, stride_m=40.0, patch_size_m=320.0)
        self.assertAlmostEqual(gc["max_error_m"], 40.0 / np.sqrt(2), places=1)
        self.assertAlmostEqual(gc["max_error_m"], 28.3, places=1)
        self.assertAlmostEqual(gc["frac_within_100m"], 1.0, places=3)
        # §16 says 4.9% within 5m at 40m stride
        self.assertAlmostEqual(gc["frac_within_5m"], 0.049, delta=0.01)

    def test_degenerate_geometry(self):
        gc = grid_ceiling_metrics(0.0, 0.0, stride_m=160.0, patch_size_m=320.0)
        self.assertIn("error", gc)

    def test_positions_estimate(self):
        gc = grid_ceiling_metrics(7970.0, 19710.0, stride_m=160.0, patch_size_m=320.0)
        # usable area: (7970-320) x (19710-320) = 7650 x 19390 m
        # positions ~ (7650/160) * (19390/160) ~ 47.8 * 121.2 ~ 5794
        self.assertGreater(gc["positions_estimate"], 5000)
        self.assertLess(gc["positions_estimate"], 7000)


class TestMatrixConstruction(unittest.TestCase):
    """Matrix building from the checkpoint registry."""

    def test_default_matrix_has_all_cells(self):
        m = build_default_matrix(SOURCE_REPO)
        # 3 checkpoints x 2 strides = 6 cells
        self.assertEqual(len(m.cells), 6)
        names = {c.name for c in m.cells}
        expected = {
            "exp1-infonce/stride32", "exp1-infonce/stride8",
            "exp4-resnet18-infonce/stride32", "exp4-resnet18-infonce/stride8",
            "exp5-resnet18-infonce-800x81/stride32", "exp5-resnet18-infonce-800x81/stride8",
        }
        self.assertEqual(names, expected)

    def test_matrix_filter_by_checkpoint(self):
        m = build_default_matrix(SOURCE_REPO, checkpoints=["exp1-infonce"])
        self.assertEqual(len(m.cells), 2)
        self.assertTrue(all("exp1" in c.name for c in m.cells))

    def test_matrix_filter_by_stride(self):
        m = build_default_matrix(SOURCE_REPO, strides_px=[8])
        self.assertEqual(len(m.cells), 3)
        self.assertTrue(all(c.gallery_stride_px == 8 for c in m.cells))

    def test_cell_fields(self):
        m = build_default_matrix(SOURCE_REPO)
        cell = m.cells[0]
        self.assertTrue(cell.checkpoint_path.endswith(".ckpt"))
        self.assertTrue(len(cell.config_paths) >= 1)
        self.assertIn(cell.pano_dirname, ("panoramas_200x81", "panoramas_800x81"))
        self.assertIn(cell.gallery_stride_px, (8, 32))
        self.assertEqual(cell.status, "pending")


class TestCheckpointRegistry(unittest.TestCase):
    """Validate that registry paths point to real files in the source checkout."""

    @unittest.skipUnless(SOURCE_REPO.is_dir(), "source checkout not available")
    def test_checkpoints_exist(self):
        for name, reg in CHECKPOINT_REGISTRY.items():
            ckpt = SOURCE_REPO / reg["checkpoint"]
            self.assertTrue(ckpt.exists(), f"{name}: missing {ckpt}")

    @unittest.skipUnless(SOURCE_REPO.is_dir(), "source checkout not available")
    def test_configs_exist(self):
        for name, reg in CHECKPOINT_REGISTRY.items():
            for cfg in reg["configs"]:
                p = SOURCE_REPO / cfg
                self.assertTrue(p.exists(), f"{name}: missing config {p}")

    def test_registry_has_expected_entries(self):
        self.assertIn("exp1-infonce", CHECKPOINT_REGISTRY)
        self.assertIn("exp4-resnet18-infonce", CHECKPOINT_REGISTRY)
        self.assertIn("exp5-resnet18-infonce-800x81", CHECKPOINT_REGISTRY)
        # exp1 uses 200x81, exp5 uses 800x81
        self.assertEqual(CHECKPOINT_REGISTRY["exp1-infonce"]["pano_dirname"], "panoramas_200x81")
        self.assertEqual(CHECKPOINT_REGISTRY["exp5-resnet18-infonce-800x81"]["pano_dirname"], "panoramas_800x81")


class TestSerialization(unittest.TestCase):
    """EvalCell / EvalMatrix JSON round-trip."""

    def test_cell_to_dict(self):
        cell = EvalCell(
            name="test/stride32",
            checkpoint_path="/fake/ckpt.ckpt",
            config_paths=["/fake/cfg.yaml"],
            pano_dirname="panoramas_200x81",
            gallery_stride_px=32,
            description="test cell",
            metrics={"soft_median_error_m": 123.4},
            grid_ceiling={"max_error_m": 113.0},
            runtime_s=1.5,
            status="ok",
        )
        d = cell.to_dict()
        self.assertEqual(d["name"], "test/stride32")
        self.assertEqual(d["status"], "ok")
        self.assertEqual(d["metrics"]["soft_median_error_m"], 123.4)
        # JSON-serializable
        json.dumps(d)

    def test_matrix_save_and_load(self):
        m = EvalMatrix(top_k=10, temperature=0.05, batch_size=64)
        m.cells.append(EvalCell(
            name="a/stride32", checkpoint_path="/x", config_paths=[],
            pano_dirname="panoramas_200x81", gallery_stride_px=32,
            status="ok", metrics={"n_queries": 100},
        ))
        m.cells.append(EvalCell(
            name="b/stride8", checkpoint_path="/y", config_paths=[],
            pano_dirname="panoramas_800x81", gallery_stride_px=8,
            status="blocked", error_message="no full-res panos",
        ))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "results.json"
            save_matrix_results(m, out)
            self.assertTrue(out.exists())
            loaded = json.loads(out.read_text())
            self.assertEqual(len(loaded["cells"]), 2)
            self.assertEqual(loaded["cells"][0]["status"], "ok")
            self.assertEqual(loaded["cells"][1]["status"], "blocked")


class TestReportFormatting(unittest.TestCase):
    """Human-readable report generation."""

    def _make_matrix(self):
        m = EvalMatrix(top_k=10, temperature=0.05)
        # OK cell
        c1 = EvalCell(
            name="exp1-infonce/stride32", checkpoint_path="/x", config_paths=[],
            pano_dirname="panoramas_200x81", gallery_stride_px=32,
            status="ok", runtime_s=42.0,
            metrics={
                "n_queries": 1589, "n_gallery": 5856,
                "soft_median_error_m": 2590.0, "soft_mean_error_m": 3000.0,
                "soft_frac_within_5m": 0.001, "soft_frac_within_100m": 0.006,
                "soft_official_score_mean": 0.999,
                "top1_median_error_m": 3091.0, "top1_frac_within_5m": 0.0,
                "top1_frac_within_100m": 0.008, "top1_official_score_mean": 0.998,
                "top1_sim_mean": 0.706,
                "recall_top1": 0.111, "recall_top5": 0.269, "recall_top10": 0.35,
                "pair_median_error_m": 1370.0,
            },
            grid_ceiling={"max_error_m": 113.0, "mean_error_m": 61.0,
                          "frac_within_100m": 0.971, "mean_penalty": 0.805},
        )
        # Blocked cell
        c2 = EvalCell(
            name="exp5-resnet18-infonce-800x81/stride8", checkpoint_path="/y",
            config_paths=[], pano_dirname="panoramas_800x81", gallery_stride_px=8,
            status="blocked", error_message="checkpoint not found",
        )
        m.cells = [c1, c2]
        return m

    def test_report_contains_key_sections(self):
        report = format_matrix_report(self._make_matrix())
        self.assertIn("FULL-PANORAMA", report)
        self.assertIn("exp1-infonce", report)
        self.assertIn("soft centroid", report)
        self.assertIn("top-1 argmax", report)
        self.assertIn("grid ceiling", report)
        self.assertIn("pair retrieval", report)
        self.assertIn("BLOCKED", report)

    def test_report_handles_all_statuses(self):
        m = EvalMatrix()
        for status in ("pending", "ok", "blocked", "error"):
            m.cells.append(EvalCell(
                name=f"ckpt/stride32", checkpoint_path="/x", config_paths=[],
                pano_dirname="panoramas_200x81", gallery_stride_px=32,
                status=status,
                error_message="some error" if status in ("blocked", "error") else "",
                metrics={"n_queries": 10, "n_gallery": 100,
                         "soft_median_error_m": 100.0, "soft_mean_error_m": 150.0,
                         "soft_frac_within_5m": 0.1, "soft_frac_within_100m": 0.5,
                         "soft_official_score_mean": 0.5,
                         "top1_median_error_m": 120.0, "top1_frac_within_5m": 0.05,
                         "top1_frac_within_100m": 0.4, "top1_official_score_mean": 0.6,
                         "top1_sim_mean": 0.5,
                         "recall_top1": 0.1, "recall_top5": 0.2, "recall_top10": 0.3,
                         "pair_median_error_m": 200.0} if status == "ok" else {},
                grid_ceiling={"max_error_m": 113.0, "mean_error_m": 61.0,
                              "frac_within_100m": 0.97, "mean_penalty": 0.8} if status == "ok" else {},
            ))
        report = format_matrix_report(m)
        self.assertIn("pending", report)
        self.assertIn("BLOCKED", report)
        self.assertIn("ERROR", report)


class TestFullResolutionAvailability(unittest.TestCase):
    """Verify full-resolution panoramas are available at the Synology data root."""

    # Data root with full-resolution extracted data (verified 2027-01-02)
    DATA_ROOT = Path("C:/Users/nicol/Synology/SynologyDrive/development/lunar-x-view")

    @unittest.skipUnless(DATA_ROOT.is_dir(), "Synology data root not available")
    def test_full_res_train_panoramas_available(self):
        """Full-resolution 6965x706 train panoramas are extracted and available.

        Verified 2027-01-02: 10,808 files at
        C:/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/
        train_extracted/train/panoramas/, each 6965x706 px.
        """
        full_pano_dir = self.DATA_ROOT / "train_extracted" / "train" / "panoramas"
        self.assertTrue(full_pano_dir.is_dir(),
                        f"full-res pano dir not found: {full_pano_dir}")
        n_files = len(list(full_pano_dir.glob("*.png")))
        self.assertEqual(n_files, 10808,
                         f"expected 10808 full-res train panoramas, got {n_files}")

    @unittest.skipUnless(DATA_ROOT.is_dir(), "Synology data root not available")
    def test_full_res_test_panoramas_available(self):
        """Full-resolution 6965x706 test panoramas are extracted and available.

        Verified 2027-01-02: 10,000 files at
        C:/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/
        test_extracted/test/panoramas/, each 6965x706 px. No labels (held out
        by ESA for leaderboard scoring).
        """
        full_pano_dir = self.DATA_ROOT / "test_extracted" / "test" / "panoramas"
        self.assertTrue(full_pano_dir.is_dir(),
                        f"full-res test pano dir not found: {full_pano_dir}")
        n_files = len(list(full_pano_dir.glob("*.png")))
        self.assertEqual(n_files, 10000,
                         f"expected 10000 full-res test panoramas, got {n_files}")

    @unittest.skipUnless(DATA_ROOT.is_dir(), "Synology data root not available")
    def test_all_resolution_caches_available(self):
        """All three resolution caches are accessible from the data root."""
        train_dir = self.DATA_ROOT / "train_extracted" / "train"
        expected = {
            "panoramas": 10808,       # 6965x706 full resolution
            "panoramas_200x81": 10808, # 200x81 aniso cache
            "panoramas_800x81": 10808, # 800x81 iso cache (via junction)
        }
        for dirname, expected_count in expected.items():
            d = train_dir / dirname
            self.assertTrue(d.is_dir(), f"missing cache dir: {d}")
            n = len(list(d.glob("*.png")))
            self.assertEqual(n, expected_count,
                             f"{dirname}: expected {expected_count}, got {n}")


if __name__ == "__main__":
    unittest.main()
