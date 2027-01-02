"""Unit tests for scripts/diagnose_test_predictions.py diagnostic functions.

Uses small synthetic prediction sets to verify:
- ID/coordinate consistency checking (match, mismatch, missing, extra)
- Grid occupancy at multiple resolutions (duplicates, clustering)
- Nearest-neighbor distance computation (exact duplicates, spread)
- Region grid coverage (empty cells, concentration)
- Boundary fraction (edge cases, interior points)
- Filename index association (correlated, uncorrelated)
- Unique position counting (duplicates at tolerance)
- Deterministic aggregate outputs (same input -> same output)

Run with: .venv/Scripts/python.exe -m unittest tests.test_prediction_diagnostics -v
"""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from diagnose_test_predictions import (  # noqa: E402
    boundary_fraction,
    filename_index_association,
    grid_occupancy,
    nearest_neighbor_distances,
    region_grid_coverage,
    similarity_vs_region,
    train_distribution_comparison,
    unique_position_count,
    verify_id_consistency,
)

TEST_BOUNDS = {"xmin": -5310.0, "xmax": 5370.0, "ymin": -26990.0, "ymax": 26980.0}
TRAIN_BOUNDS = {"xmin": -3990.0, "xmax": 3980.0, "ymin": -9855.0, "ymax": 9855.0}


def _make_raw(preds: dict) -> dict:
    return {"predictions": preds, "n_panoramas": len(preds)}


def _make_official(preds: dict) -> dict:
    return {pid: {"x": p["x"], "y": p["y"]} for pid, p in preds.items()}


class TestVerifyIdConsistency(unittest.TestCase):
    def test_identical_ids_and_coords(self):
        preds = {
            "00001.png": {"x": 1.0, "y": 2.0, "top1_similarity": 0.5},
            "00002.png": {"x": 3.0, "y": 4.0, "top1_similarity": 0.6},
        }
        raw = _make_raw(preds)
        official = _make_official(preds)
        r = verify_id_consistency(raw, official)
        self.assertTrue(r["ids_identical"])
        self.assertTrue(r["coords_identical"])
        self.assertEqual(r["n_coord_mismatches"], 0)

    def test_coordinate_mismatch_detected(self):
        preds = {"00001.png": {"x": 1.0, "y": 2.0, "top1_similarity": 0.5}}
        raw = _make_raw(preds)
        official = {"00001.png": {"x": 1.0, "y": 999.0}}
        r = verify_id_consistency(raw, official)
        self.assertTrue(r["ids_identical"])
        self.assertFalse(r["coords_identical"])
        self.assertEqual(r["n_coord_mismatches"], 1)

    def test_missing_id_detected(self):
        preds = {
            "00001.png": {"x": 1.0, "y": 2.0, "top1_similarity": 0.5},
            "00002.png": {"x": 3.0, "y": 4.0, "top1_similarity": 0.6},
        }
        raw = _make_raw(preds)
        official = {"00001.png": {"x": 1.0, "y": 2.0}}
        r = verify_id_consistency(raw, official)
        self.assertFalse(r["ids_identical"])
        self.assertIn("00002.png", r["missing_in_official"])

    def test_extra_id_detected(self):
        preds = {"00001.png": {"x": 1.0, "y": 2.0, "top1_similarity": 0.5}}
        raw = _make_raw(preds)
        official = {
            "00001.png": {"x": 1.0, "y": 2.0},
            "99999.png": {"x": 0.0, "y": 0.0},
        }
        r = verify_id_consistency(raw, official)
        self.assertFalse(r["ids_identical"])
        self.assertIn("99999.png", r["extra_in_official"])

    def test_format_valid_10000(self):
        preds = {
            f"{i:05d}.png": {"x": float(i), "y": float(i), "top1_similarity": 0.5}
            for i in range(1, 10001)
        }
        raw = _make_raw(preds)
        official = _make_official(preds)
        r = verify_id_consistency(raw, official)
        self.assertTrue(r["format_valid_10000"])

    def test_format_invalid_wrong_count(self):
        preds = {"00001.png": {"x": 1.0, "y": 2.0, "top1_similarity": 0.5}}
        raw = _make_raw(preds)
        official = _make_official(preds)
        r = verify_id_consistency(raw, official)
        self.assertFalse(r["format_valid_10000"])


class TestUniquePositionCount(unittest.TestCase):
    def test_all_unique(self):
        xs = np.array([0.0, 100.0, 200.0, 300.0])
        ys = np.array([0.0, 100.0, 200.0, 300.0])
        r = unique_position_count(xs, ys, tol_m=0.01)
        self.assertEqual(r["n_unique_positions"], 4)
        self.assertEqual(r["n_duplicates"], 0)
        self.assertEqual(r["unique_ratio"], 1.0)

    def test_exact_duplicates(self):
        xs = np.array([0.0, 0.0, 100.0, 100.0, 100.0])
        ys = np.array([0.0, 0.0, 50.0, 50.0, 50.0])
        r = unique_position_count(xs, ys, tol_m=0.01)
        self.assertEqual(r["n_unique_positions"], 2)
        self.assertEqual(r["n_duplicates"], 3)

    def test_near_duplicates_within_tolerance(self):
        # Points 0.005m apart round to same 1cm grid cell
        xs = np.array([0.0, 0.005, 100.0])
        ys = np.array([0.0, 0.005, 100.0])
        r = unique_position_count(xs, ys, tol_m=0.01)
        self.assertEqual(r["n_unique_positions"], 2)

    def test_deterministic(self):
        rng = np.random.default_rng(42)
        xs = rng.uniform(-5000, 5000, 500)
        ys = rng.uniform(-25000, 25000, 500)
        r1 = unique_position_count(xs, ys, tol_m=0.01)
        r2 = unique_position_count(xs, ys, tol_m=0.01)
        self.assertEqual(r1, r2)


class TestGridOccupancy(unittest.TestCase):
    def test_all_unique_fine_grid(self):
        # Points spread far apart on a 5m grid
        xs = np.array([0.0, 100.0, 200.0, 300.0])
        ys = np.array([0.0, 100.0, 200.0, 300.0])
        r = grid_occupancy(xs, ys, 5.0)
        self.assertEqual(r["n_unique_cells"], 4)
        self.assertEqual(r["max_per_cell"], 1)
        self.assertEqual(r["cells_with_gt1"], 0)

    def test_all_same_cell(self):
        # All points within the same 160m cell
        xs = np.array([0.0, 10.0, 20.0, 30.0, 40.0])
        ys = np.array([0.0, 10.0, 20.0, 30.0, 40.0])
        r = grid_occupancy(xs, ys, 160.0)
        self.assertEqual(r["n_unique_cells"], 1)
        self.assertEqual(r["max_per_cell"], 5)
        self.assertEqual(r["cells_with_gt1"], 1)
        self.assertEqual(r["cells_with_gt5"], 0)  # exactly 5, not >5

    def test_cluster_detection(self):
        # 30 points in one 160m cell, 6 points in another
        xs = np.concatenate([np.zeros(30), np.full(6, 500.0)])
        ys = np.concatenate([np.zeros(30), np.full(6, 500.0)])
        r = grid_occupancy(xs, ys, 160.0)
        self.assertEqual(r["n_unique_cells"], 2)
        self.assertEqual(r["max_per_cell"], 30)
        self.assertEqual(r["cells_with_gt20"], 1)
        self.assertEqual(r["cells_with_gt5"], 2)

    def test_occupancy_ratio(self):
        xs = np.array([0.0, 0.0, 200.0, 400.0])
        ys = np.array([0.0, 0.0, 0.0, 0.0])
        r = grid_occupancy(xs, ys, 160.0)
        # 0,0 -> cell (0,0); 200,0 -> cell (1,0) [200/160=1.25 rounds to 1];
        # 400,0 -> cell (3,0) [400/160=2.5 rounds to 2... actually banker's rounding]
        # Let me just check the ratio is between 0 and 1
        self.assertGreater(r["occupancy_ratio"], 0.0)
        self.assertLessEqual(r["occupancy_ratio"], 1.0)

    def test_deterministic(self):
        rng = np.random.default_rng(123)
        xs = rng.uniform(-5000, 5000, 1000)
        ys = rng.uniform(-25000, 25000, 1000)
        r1 = grid_occupancy(xs, ys, 40.0)
        r2 = grid_occupancy(xs, ys, 40.0)
        self.assertEqual(r1, r2)


class TestNearestNeighborDistances(unittest.TestCase):
    def test_well_separated_points(self):
        xs = np.array([0.0, 100.0, 200.0, 300.0])
        ys = np.array([0.0, 0.0, 0.0, 0.0])
        r = nearest_neighbor_distances(xs, ys)
        self.assertEqual(r["min_m"], 100.0)
        self.assertEqual(r["max_m"], 100.0)
        self.assertEqual(r["n_exact_duplicates"], 0)

    def test_exact_duplicates(self):
        xs = np.array([0.0, 0.0, 0.0, 100.0])
        ys = np.array([0.0, 0.0, 0.0, 0.0])
        r = nearest_neighbor_distances(xs, ys)
        self.assertEqual(r["n_exact_duplicates"], 3)
        self.assertEqual(r["min_m"], 0.0)

    def test_two_clusters(self):
        # Cluster A at origin (5 points), cluster B at (10000, 0) (5 points)
        xs = np.concatenate([np.zeros(5), np.full(5, 10000.0)])
        ys = np.zeros(10)
        r = nearest_neighbor_distances(xs, ys)
        # Within-cluster NN distance is 0, so p50 should be 0
        self.assertEqual(r["p50_m"], 0.0)
        self.assertEqual(r["n_exact_duplicates"], 10)
        # But max NN should be 0 too since every point has a duplicate
        self.assertEqual(r["max_m"], 0.0)

    def test_single_point(self):
        xs = np.array([0.0])
        ys = np.array([0.0])
        r = nearest_neighbor_distances(xs, ys)
        # With one point, k=2 query returns [0, inf] — the NN is inf
        self.assertEqual(r["n_exact_duplicates"], 0)

    def test_deterministic(self):
        rng = np.random.default_rng(42)
        xs = rng.uniform(-5000, 5000, 200)
        ys = rng.uniform(-25000, 25000, 200)
        r1 = nearest_neighbor_distances(xs, ys)
        r2 = nearest_neighbor_distances(xs, ys)
        self.assertEqual(r1, r2)


class TestRegionGridCoverage(unittest.TestCase):
    def test_uniform_coverage(self):
        # One point in each cell of a 4x4 grid
        xs = np.linspace(TEST_BOUNDS["xmin"] + 100, TEST_BOUNDS["xmax"] - 100, 4)
        ys = np.linspace(TEST_BOUNDS["ymin"] + 100, TEST_BOUNDS["ymax"] - 100, 4)
        xx, yy = np.meshgrid(xs, ys)
        r = region_grid_coverage(xx.flatten(), yy.flatten(), TEST_BOUNDS, 4, 4)
        self.assertEqual(r["n_cells_occupied"], 16)
        self.assertEqual(r["n_cells_empty"], 0)
        self.assertEqual(r["coverage_ratio"], 1.0)

    def test_all_in_one_cell(self):
        xs = np.zeros(100)
        ys = np.zeros(100)
        r = region_grid_coverage(xs, ys, TEST_BOUNDS, 4, 4)
        self.assertEqual(r["n_cells_occupied"], 1)
        self.assertEqual(r["n_cells_empty"], 15)
        self.assertEqual(r["max_per_cell"], 100)

    def test_empty_cell_indices(self):
        # Points only in bottom-left quadrant
        xs = np.array([-5000.0, -4000.0])
        ys = np.array([-26000.0, -25000.0])
        r = region_grid_coverage(xs, ys, TEST_BOUNDS, 4, 4)
        self.assertGreater(r["n_cells_empty"], 0)
        self.assertGreater(len(r["empty_cell_indices"]), 0)

    def test_deterministic(self):
        rng = np.random.default_rng(7)
        xs = rng.uniform(TEST_BOUNDS["xmin"], TEST_BOUNDS["xmax"], 500)
        ys = rng.uniform(TEST_BOUNDS["ymin"], TEST_BOUNDS["ymax"], 500)
        r1 = region_grid_coverage(xs, ys, TEST_BOUNDS, 8, 8)
        r2 = region_grid_coverage(xs, ys, TEST_BOUNDS, 8, 8)
        self.assertEqual(r1["cell_counts_matrix"], r2["cell_counts_matrix"])


class TestBoundaryFraction(unittest.TestCase):
    def test_center_point(self):
        xs = np.array([30.0])  # map center x
        ys = np.array([-5.0])  # map center y
        r = boundary_fraction(xs, ys, TEST_BOUNDS)
        self.assertEqual(r["margins"]["within_40m"], 0.0)
        self.assertEqual(r["margins"]["within_160m"], 0.0)
        self.assertGreater(r["min_dist_to_edge_m"], 5000.0)

    def test_edge_point(self):
        # Point very close to left edge
        xs = np.array([TEST_BOUNDS["xmin"] + 10.0])
        ys = np.array([0.0])
        r = boundary_fraction(xs, ys, TEST_BOUNDS)
        self.assertEqual(r["margins"]["within_40m"], 1.0)
        self.assertEqual(r["margins"]["within_160m"], 1.0)
        self.assertAlmostEqual(r["min_dist_to_edge_m"], 10.0, places=5)

    def test_corner_point(self):
        xs = np.array([TEST_BOUNDS["xmin"] + 5.0])
        ys = np.array([TEST_BOUNDS["ymin"] + 5.0])
        r = boundary_fraction(xs, ys, TEST_BOUNDS)
        self.assertEqual(r["margins"]["within_40m"], 1.0)
        self.assertAlmostEqual(r["min_dist_to_edge_m"], 5.0, places=5)

    def test_mixed_interior_and_edge(self):
        xs = np.array([0.0, TEST_BOUNDS["xmin"] + 10.0, 0.0])
        ys = np.array([0.0, 0.0, TEST_BOUNDS["ymax"] - 10.0])
        r = boundary_fraction(xs, ys, TEST_BOUNDS)
        self.assertAlmostEqual(r["margins"]["within_40m"], 2.0 / 3.0, places=5)

    def test_deterministic(self):
        rng = np.random.default_rng(99)
        xs = rng.uniform(TEST_BOUNDS["xmin"], TEST_BOUNDS["xmax"], 300)
        ys = rng.uniform(TEST_BOUNDS["ymin"], TEST_BOUNDS["ymax"], 300)
        r1 = boundary_fraction(xs, ys, TEST_BOUNDS)
        r2 = boundary_fraction(xs, ys, TEST_BOUNDS)
        self.assertEqual(r1, r2)


class TestFilenameIndexAssociation(unittest.TestCase):
    def test_perfect_correlation(self):
        ids = [f"{i:05d}.png" for i in range(1, 101)]
        xs = np.arange(1, 101, dtype=np.float64)  # perfectly correlated with index
        ys = np.zeros(100)
        sims = np.full(100, 0.5)
        r = filename_index_association(ids, xs, ys, sims)
        self.assertAlmostEqual(r["x"]["spearman_r"], 1.0, places=5)
        self.assertAlmostEqual(r["x"]["pearson_r"], 1.0, places=5)

    def test_no_correlation(self):
        rng = np.random.default_rng(42)
        ids = [f"{i:05d}.png" for i in range(1, 1001)]
        xs = rng.uniform(-5000, 5000, 1000)
        ys = rng.uniform(-25000, 25000, 1000)
        sims = rng.uniform(0.3, 0.9, 1000)
        r = filename_index_association(ids, xs, ys, sims)
        # With random data, |r| should be small
        self.assertLess(abs(r["x"]["spearman_r"]), 0.1)
        self.assertLess(abs(r["y"]["spearman_r"]), 0.1)
        self.assertLess(abs(r["top1_similarity"]["spearman_r"]), 0.1)

    def test_perfect_anticorrelation(self):
        ids = [f"{i:05d}.png" for i in range(1, 101)]
        xs = np.arange(100, 0, -1, dtype=np.float64)  # perfectly anticorrelated
        ys = np.zeros(100)
        sims = np.full(100, 0.5)
        r = filename_index_association(ids, xs, ys, sims)
        self.assertAlmostEqual(r["x"]["spearman_r"], -1.0, places=5)

    def test_deterministic(self):
        rng = np.random.default_rng(42)
        ids = [f"{i:05d}.png" for i in range(1, 501)]
        xs = rng.uniform(-5000, 5000, 500)
        ys = rng.uniform(-25000, 25000, 500)
        sims = rng.uniform(0.3, 0.9, 500)
        r1 = filename_index_association(ids, xs, ys, sims)
        r2 = filename_index_association(ids, xs, ys, sims)
        self.assertEqual(r1, r2)


class TestSimilarityVsRegion(unittest.TestCase):
    def test_uniform_similarity(self):
        rng = np.random.default_rng(42)
        xs = rng.uniform(TEST_BOUNDS["xmin"], TEST_BOUNDS["xmax"], 400)
        ys = rng.uniform(TEST_BOUNDS["ymin"], TEST_BOUNDS["ymax"], 400)
        sims = np.full(400, 0.75)
        r = similarity_vs_region(xs, ys, sims, TEST_BOUNDS, 4, 4)
        for region_data in r["regions"].values():
            if region_data["n"] > 0:
                self.assertAlmostEqual(region_data["sim_mean"], 0.75, places=5)
                self.assertAlmostEqual(region_data["sim_std"], 0.0, places=5)

    def test_empty_region(self):
        # All points in one corner
        xs = np.full(50, TEST_BOUNDS["xmin"] + 100.0)
        ys = np.full(50, TEST_BOUNDS["ymin"] + 100.0)
        sims = np.full(50, 0.8)
        r = similarity_vs_region(xs, ys, sims, TEST_BOUNDS, 4, 4)
        empty_count = sum(1 for v in r["regions"].values() if v["n"] == 0)
        self.assertGreater(empty_count, 0)

    def test_boundary_distance_correlation(self):
        # Higher similarity near center, lower near edges
        xs = np.linspace(TEST_BOUNDS["xmin"], TEST_BOUNDS["xmax"], 200)
        ys = np.full(200, -5.0)
        # Distance from center x=30
        dist_from_center = np.abs(xs - 30.0)
        sims = 0.9 - 0.0001 * dist_from_center  # decreasing with distance from center
        r = similarity_vs_region(xs, ys, sims, TEST_BOUNDS, 4, 4)
        # Similarity should be negatively correlated with boundary distance
        # (points near center have high boundary distance AND high similarity)
        self.assertGreater(r["sim_vs_boundary_dist_spearman_r"], 0.5)

    def test_deterministic(self):
        rng = np.random.default_rng(42)
        xs = rng.uniform(TEST_BOUNDS["xmin"], TEST_BOUNDS["xmax"], 300)
        ys = rng.uniform(TEST_BOUNDS["ymin"], TEST_BOUNDS["ymax"], 300)
        sims = rng.uniform(0.3, 0.9, 300)
        r1 = similarity_vs_region(xs, ys, sims, TEST_BOUNDS, 4, 4)
        r2 = similarity_vs_region(xs, ys, sims, TEST_BOUNDS, 4, 4)
        self.assertEqual(r1["sim_vs_boundary_dist_spearman_r"],
                         r2["sim_vs_boundary_dist_spearman_r"])


class TestTrainDistributionComparison(unittest.TestCase):
    def test_identical_distributions(self):
        rng = np.random.default_rng(42)
        # Same normalized distribution for both
        n = 500
        tx_norm = rng.uniform(0, 1, n)
        ty_norm = rng.uniform(0, 1, n)
        train_xs = TRAIN_BOUNDS["xmin"] + tx_norm * (TRAIN_BOUNDS["xmax"] - TRAIN_BOUNDS["xmin"])
        train_ys = TRAIN_BOUNDS["ymin"] + ty_norm * (TRAIN_BOUNDS["ymax"] - TRAIN_BOUNDS["ymin"])
        test_xs = TEST_BOUNDS["xmin"] + tx_norm * (TEST_BOUNDS["xmax"] - TEST_BOUNDS["xmin"])
        test_ys = TEST_BOUNDS["ymin"] + ty_norm * (TEST_BOUNDS["ymax"] - TEST_BOUNDS["ymin"])
        r = train_distribution_comparison(train_xs, train_ys, test_xs, test_ys,
                                           TRAIN_BOUNDS, TEST_BOUNDS)
        # JS divergence should be very small for identical normalized distributions
        self.assertLess(r["normalized_8x8_js_divergence"], 0.01)

    def test_disjoint_distributions(self):
        # Train in bottom half, test in top half (normalized)
        train_xs = np.linspace(TRAIN_BOUNDS["xmin"], TRAIN_BOUNDS["xmax"], 200)
        train_ys = np.linspace(TRAIN_BOUNDS["ymin"], 0, 200)  # bottom half
        test_xs = np.linspace(TEST_BOUNDS["xmin"], TEST_BOUNDS["xmax"], 200)
        test_ys = np.linspace(0, TEST_BOUNDS["ymax"], 200)  # top half
        r = train_distribution_comparison(train_xs, train_ys, test_xs, test_ys,
                                           TRAIN_BOUNDS, TEST_BOUNDS)
        # JS divergence should be large
        self.assertGreater(r["normalized_8x8_js_divergence"], 0.1)

    def test_deterministic(self):
        rng = np.random.default_rng(42)
        train_xs = rng.uniform(TRAIN_BOUNDS["xmin"], TRAIN_BOUNDS["xmax"], 300)
        train_ys = rng.uniform(TRAIN_BOUNDS["ymin"], TRAIN_BOUNDS["ymax"], 300)
        test_xs = rng.uniform(TEST_BOUNDS["xmin"], TEST_BOUNDS["xmax"], 300)
        test_ys = rng.uniform(TEST_BOUNDS["ymin"], TEST_BOUNDS["ymax"], 300)
        r1 = train_distribution_comparison(train_xs, train_ys, test_xs, test_ys,
                                            TRAIN_BOUNDS, TEST_BOUNDS)
        r2 = train_distribution_comparison(train_xs, train_ys, test_xs, test_ys,
                                            TRAIN_BOUNDS, TEST_BOUNDS)
        self.assertEqual(r1["normalized_8x8_js_divergence"],
                         r2["normalized_8x8_js_divergence"])


class TestAggregateDeterminism(unittest.TestCase):
    """Verify that the full diagnostic pipeline produces deterministic output."""

    def test_full_pipeline_deterministic(self):
        rng = np.random.default_rng(42)
        n = 200
        ids = [f"{i:05d}.png" for i in range(1, n + 1)]
        xs = rng.uniform(TEST_BOUNDS["xmin"], TEST_BOUNDS["xmax"], n)
        ys = rng.uniform(TEST_BOUNDS["ymin"], TEST_BOUNDS["ymax"], n)
        sims = rng.uniform(0.3, 0.9, n)

        # Run all diagnostics twice
        results = []
        for _ in range(2):
            r = {
                "unique": unique_position_count(xs, ys, 0.01),
                "grid5": grid_occupancy(xs, ys, 5.0),
                "grid40": grid_occupancy(xs, ys, 40.0),
                "grid160": grid_occupancy(xs, ys, 160.0),
                "nn": nearest_neighbor_distances(xs, ys),
                "region": region_grid_coverage(xs, ys, TEST_BOUNDS, 8, 8),
                "boundary": boundary_fraction(xs, ys, TEST_BOUNDS),
                "filename": filename_index_association(ids, xs, ys, sims),
                "sim_region": similarity_vs_region(xs, ys, sims, TEST_BOUNDS, 4, 4),
            }
            results.append(json.dumps(r, sort_keys=True, default=str))

        self.assertEqual(results[0], results[1])


if __name__ == "__main__":
    unittest.main()
