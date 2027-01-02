"""Unit tests for scripts/diagnose_val_confirmation_spatial_bias.py.

Synthetic tests covering:
- JS divergence (identical/disjoint/symmetric histograms)
- official penalty (free radius, max radius, mid-range formula, monotonicity)
- mean signed bias (dx/dy) detection
- paired radial (center-pull) bias detection
- region-grid occupancy (4x4/8x8 cell counts, empty cells)
- normalized histogram JS (pred vs true)
- regional error table (per-true-cell medians/penalties, empty cells)
- conditional region coverage (full/none/partial, empty conditioning set,
  threshold geometry for top-20%-y / right-15%-x regions)
- softmax effective-sample-size (uniform vs concentrated weights)
- ID/label row alignment through the prediction pipeline (exact-match
  synthetic embeddings; row-shuffled labels must destroy the metric)
- local prediction functions (top-1 argmax; soft centroid uniform vs
  concentrated weighting)
- deterministic aggregate outputs (same input -> byte-identical JSON)

Run with: .venv/Scripts/python.exe -m unittest tests.test_val_confirmation_spatial_bias -v
"""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from diagnose_val_confirmation_spatial_bias import (  # noqa: E402
    ROI3_BOUNDS,
    analyze_predictions,
    conditional_coverage,
    js_divergence,
    mean_bias,
    normalized_hist_js,
    occupancy_grid,
    official_penalty,
    paired_radial_bias,
    predict_soft_centroid,
    predict_top1,
    region_threshold,
    regional_error_table,
    similarity_summary,
    softmax_ess,
)

BOUNDS = dict(ROI3_BOUNDS)
CENTER = [(BOUNDS["xmin"] + BOUNDS["xmax"]) / 2.0,
          (BOUNDS["ymin"] + BOUNDS["ymax"]) / 2.0]


def _grid_xy(nx=4, ny=4, n_per_cell=3):
    """True positions spread evenly over an nx-by-ny grid of map cells."""
    xs, ys = [], []
    for j in range(ny):
        for i in range(nx):
            for _ in range(n_per_cell):
                fx = (i + 0.5) / nx
                fy = (j + 0.5) / ny
                xs.append(BOUNDS["xmin"] + fx * (BOUNDS["xmax"] - BOUNDS["xmin"]))
                ys.append(BOUNDS["ymin"] + fy * (BOUNDS["ymax"] - BOUNDS["ymin"]))
    return np.column_stack([xs, ys])


class TestJsDivergence(unittest.TestCase):
    def test_identical_histograms_zero(self):
        h = np.arange(1, 17, dtype=float)
        self.assertAlmostEqual(js_divergence(h, h), 0.0, places=12)

    def test_disjoint_histograms_max(self):
        p = np.array([1.0, 0.0])
        q = np.array([0.0, 1.0])
        self.assertAlmostEqual(js_divergence(p, q), np.log(2), places=9)

    def test_symmetric(self):
        p = np.array([3.0, 1.0, 2.0])
        q = np.array([1.0, 4.0, 1.0])
        self.assertAlmostEqual(js_divergence(p, q), js_divergence(q, p), places=12)

    def test_scale_invariant(self):
        p = np.array([3.0, 1.0, 2.0])
        q = np.array([1.0, 4.0, 1.0])
        self.assertAlmostEqual(js_divergence(p * 100, q * 7),
                               js_divergence(p, q), places=9)


class TestOfficialPenalty(unittest.TestCase):
    def test_free_radius(self):
        self.assertEqual(float(official_penalty(np.array([0.0, 5.0]))[0]), 0.0)
        self.assertTrue(np.all(official_penalty(np.array([0.0, 3.0, 5.0])) == 0.0))

    def test_max_radius(self):
        self.assertTrue(np.all(official_penalty(np.array([100.0, 500.0, 1e6])) == 1.0))

    def test_mid_range_formula(self):
        import math
        e = np.array([50.0])
        beta = math.log(100) / 160
        expected = ((1.0 - math.exp(-beta * (50.0 - 5.0)))
                    / (1.0 - math.exp(-beta * (100.0 - 5.0))))
        self.assertAlmostEqual(float(official_penalty(e)[0]), expected, places=12)

    def test_monotonic(self):
        e = np.linspace(0, 200, 401)
        p = official_penalty(e)
        self.assertTrue(np.all(np.diff(p) >= -1e-12))


class TestMeanBias(unittest.TestCase):
    def test_known_shift(self):
        true_xy = _grid_xy()
        pred = true_xy + np.array([100.0, -250.0])
        r = mean_bias(pred, true_xy)
        self.assertAlmostEqual(r["mean_dx_m"], 100.0, places=9)
        self.assertAlmostEqual(r["mean_dy_m"], -250.0, places=9)
        self.assertAlmostEqual(r["mean_error_m"],
                               float(np.hypot(100.0, 250.0)), places=6)

    def test_zero_bias(self):
        true_xy = _grid_xy()
        r = mean_bias(true_xy, true_xy)
        self.assertAlmostEqual(r["mean_dx_m"], 0.0, places=12)
        self.assertAlmostEqual(r["mean_dy_m"], 0.0, places=12)
        self.assertAlmostEqual(r["official_score_mean"], 0.0, places=12)


class TestPairedRadialBias(unittest.TestCase):
    def test_no_pull_when_identical(self):
        true_xy = _grid_xy()
        r = paired_radial_bias(true_xy, true_xy, CENTER)
        self.assertAlmostEqual(r["mean_radial_diff_m"], 0.0, places=9)
        self.assertAlmostEqual(r["frac_pulled_inward"], 0.0, places=12)

    def test_center_pull_detected(self):
        true_xy = _grid_xy()
        c = np.array(CENTER)
        pred = c + 0.5 * (true_xy - c)  # every prediction halfway to center
        r = paired_radial_bias(pred, true_xy, CENTER)
        self.assertLess(r["mean_radial_diff_m"], 0.0)
        self.assertAlmostEqual(r["frac_pulled_inward"], 1.0, places=12)
        # radial distance halves => diff = -0.5 * true radius
        expected = float((-0.5 * np.linalg.norm(true_xy - c, axis=1)).mean())
        self.assertAlmostEqual(r["mean_radial_diff_m"], expected, places=6)

    def test_outward_push_detected(self):
        true_xy = _grid_xy()
        c = np.array(CENTER)
        pred = c + 2.0 * (true_xy - c)
        r = paired_radial_bias(pred, true_xy, CENTER)
        self.assertGreater(r["mean_radial_diff_m"], 0.0)
        self.assertAlmostEqual(r["frac_pulled_inward"], 0.0, places=12)


class TestOccupancyGrid(unittest.TestCase):
    def test_known_cell_counts(self):
        true_xy = _grid_xy(nx=4, ny=4, n_per_cell=3)
        r = occupancy_grid(true_xy, BOUNDS, 4, 4)
        self.assertEqual(r["n_cells_occupied"], 16)
        self.assertEqual(r["n_cells_empty"], 0)
        self.assertEqual(r["max_per_cell"], 3)
        self.assertEqual(sum(sum(row) for row in r["cell_counts_matrix"]),
                         len(true_xy))

    def test_empty_cells_reported(self):
        # all points inside the bottom-left quadrant only (away from cell edges)
        xs = np.linspace(BOUNDS["xmin"] + 100.0, -500.0, 5)
        ys = np.linspace(BOUNDS["ymin"] + 100.0, -500.0, 5)
        gx, gy = np.meshgrid(xs, ys)
        xy = np.column_stack([gx.ravel(), gy.ravel()])
        r = occupancy_grid(xy, BOUNDS, 4, 4)
        self.assertEqual(r["n_cells_occupied"], 4)
        self.assertEqual(r["n_cells_empty"], 12)
        self.assertEqual(len(r["empty_cells"]), 12)

    def test_8x8_grid(self):
        true_xy = _grid_xy(nx=8, ny=8, n_per_cell=1)
        r = occupancy_grid(true_xy, BOUNDS, 8, 8)
        self.assertEqual(r["n_cells_occupied"], 64)
        self.assertEqual(r["max_per_cell"], 1)


class TestNormalizedHistJs(unittest.TestCase):
    def test_identical_distributions_zero_js(self):
        true_xy = _grid_xy()
        r = normalized_hist_js(true_xy, true_xy, BOUNDS, 8)
        self.assertAlmostEqual(r["js_divergence"], 0.0, places=12)
        self.assertEqual(r["pred_x_marginal"], r["true_x_marginal"])
        self.assertEqual(r["pred_y_marginal"], r["true_y_marginal"])

    def test_shifted_distribution_positive_js(self):
        true_xy = _grid_xy()
        pred = true_xy + np.array([800.0, -800.0])  # stays inside map bounds
        r = normalized_hist_js(pred, true_xy, BOUNDS, 8)
        self.assertGreater(r["js_divergence"], 0.0)
        # marginals must sum to n
        self.assertEqual(sum(r["pred_x_marginal"]), len(true_xy))
        self.assertEqual(sum(r["true_y_marginal"]), len(true_xy))


class TestRegionalErrorTable(unittest.TestCase):
    def test_known_errors_per_cell(self):
        true_xy = _grid_xy(nx=4, ny=4, n_per_cell=2)
        pred = true_xy.copy()
        # cell x0_y0 (bottom-left): shift by exactly 10 m in x
        nx = (true_xy[:, 0] - BOUNDS["xmin"]) / (BOUNDS["xmax"] - BOUNDS["xmin"])
        ny = (true_xy[:, 1] - BOUNDS["ymin"]) / (BOUNDS["ymax"] - BOUNDS["ymin"])
        mask = (nx < 0.25) & (ny < 0.25)
        pred[mask, 0] += 10.0
        table = regional_error_table(pred, true_xy, BOUNDS, 4, 4)
        self.assertEqual(len(table), 16)
        by_cell = {e["cell"]: e for e in table}
        e0 = by_cell["x0_y0"]
        self.assertEqual(e0["n"], 2)
        self.assertAlmostEqual(e0["median_error_m"], 10.0, places=9)
        self.assertAlmostEqual(e0["mean_dx_m"], 10.0, places=9)
        self.assertAlmostEqual(e0["mean_official_penalty"],
                               float(official_penalty(np.array([10.0]))[0]), places=12)
        # untouched cell has zero error
        e1 = by_cell["x3_y3"]
        self.assertAlmostEqual(e1["median_error_m"], 0.0, places=12)

    def test_empty_cells_have_n_zero(self):
        xs = np.linspace(BOUNDS["xmin"] + 100.0, -500.0, 5)
        ys = np.linspace(BOUNDS["ymin"] + 100.0, -500.0, 5)
        gx, gy = np.meshgrid(xs, ys)
        xy = np.column_stack([gx.ravel(), gy.ravel()])
        table = regional_error_table(xy, xy, BOUNDS, 4, 4)
        empty = [e for e in table if e["n"] == 0]
        self.assertEqual(len(empty), 12)
        for e in empty:
            self.assertNotIn("median_error_m", e)


class TestRegionThreshold(unittest.TestCase):
    def test_top20pct_y(self):
        thr = region_threshold(BOUNDS, "y", 0.20, "top")
        expected = BOUNDS["ymin"] + 0.80 * (BOUNDS["ymax"] - BOUNDS["ymin"])
        self.assertAlmostEqual(thr, expected, places=9)
        self.assertAlmostEqual(thr, 5913.0, places=6)

    def test_right15pct_x(self):
        thr = region_threshold(BOUNDS, "x", 0.15, "right")
        expected = BOUNDS["xmin"] + 0.85 * (BOUNDS["xmax"] - BOUNDS["xmin"])
        self.assertAlmostEqual(thr, expected, places=9)
        self.assertAlmostEqual(thr, 2784.5, places=6)

    def test_bottom_left(self):
        thr_b = region_threshold(BOUNDS, "y", 0.20, "bottom")
        self.assertAlmostEqual(
            thr_b, BOUNDS["ymin"] + 0.20 * (BOUNDS["ymax"] - BOUNDS["ymin"]), places=9)


class TestConditionalCoverage(unittest.TestCase):
    def _region_points(self, axis, frac, side, n=10):
        """Points inside the requested edge region."""
        thr = region_threshold(BOUNDS, axis, frac, side)
        if axis == "y":
            ys = np.linspace(thr + 1.0, BOUNDS["ymax"] - 1.0, n)
            xs = np.full(n, 0.0)
        else:
            xs = np.linspace(thr + 1.0, BOUNDS["xmax"] - 1.0, n)
            ys = np.full(n, 0.0)
        return np.column_stack([xs, ys])

    def test_full_coverage(self):
        true_xy = self._region_points("y", 0.20, "top")
        r = conditional_coverage(true_xy, true_xy, BOUNDS, "y", 0.20, "top")
        self.assertEqual(r["n_true_in_region"], len(true_xy))
        self.assertAlmostEqual(r["coverage_pred_given_true"], 1.0, places=12)
        self.assertAlmostEqual(r["precision_true_given_pred"], 1.0, places=12)

    def test_zero_coverage(self):
        true_xy = self._region_points("y", 0.20, "top")
        pred = true_xy.copy()
        pred[:, 1] = BOUNDS["ymin"] + 1.0  # all predicted at the bottom
        r = conditional_coverage(pred, true_xy, BOUNDS, "y", 0.20, "top")
        self.assertAlmostEqual(r["coverage_pred_given_true"], 0.0, places=12)
        self.assertAlmostEqual(r["frac_pred_in_region"], 0.0, places=12)
        self.assertIsNone(r["precision_true_given_pred"])  # no preds in region

    def test_partial_coverage(self):
        true_xy = self._region_points("x", 0.15, "right", n=10)
        pred = true_xy.copy()
        pred[:5, 0] = BOUNDS["xmin"] + 1.0  # half pulled out of the region
        r = conditional_coverage(pred, true_xy, BOUNDS, "x", 0.15, "right")
        self.assertEqual(r["n_true_in_region"], 10)
        self.assertAlmostEqual(r["coverage_pred_given_true"], 0.5, places=12)
        self.assertAlmostEqual(r["frac_true_in_region"], 1.0, places=12)
        self.assertAlmostEqual(r["frac_pred_in_region"], 0.5, places=12)

    def test_empty_conditioning_set(self):
        # no true queries in the right-15% x region (mirrors the val split)
        true_xy = _grid_xy(nx=4, ny=4, n_per_cell=2)
        true_xy[:, 0] = np.clip(true_xy[:, 0], BOUNDS["xmin"], 0.0)
        pred = true_xy.copy()
        r = conditional_coverage(pred, true_xy, BOUNDS, "x", 0.15, "right")
        self.assertEqual(r["n_true_in_region"], 0)
        self.assertIsNone(r["coverage_pred_given_true"])


class TestSoftmaxEss(unittest.TestCase):
    def test_uniform_weights_ess_equals_k(self):
        sims = np.tile(np.array([[0.5] * 10]), (5, 1))
        r = softmax_ess(sims, k=10, tau=0.05)
        self.assertAlmostEqual(r["ess_mean"], 10.0, places=9)

    def test_concentrated_weights_ess_near_one(self):
        sims = np.tile(np.array([[1.0] + [0.0] * 9]), (5, 1))
        r = softmax_ess(sims, k=10, tau=0.05)
        self.assertAlmostEqual(r["ess_mean"], 1.0, places=6)


class TestSimilaritySummary(unittest.TestCase):
    def test_basic_stats(self):
        s = np.linspace(0.1, 0.9, 100)
        r = similarity_summary(s)
        self.assertAlmostEqual(r["mean"], 0.5, places=12)
        self.assertAlmostEqual(r["min"], 0.1, places=12)
        self.assertAlmostEqual(r["max"], 0.9, places=12)
        self.assertEqual(r["frac_above_0.99"], 0.0)
        self.assertEqual(r["frac_below_0.10"], 0.0)


class TestPredictionFunctions(unittest.TestCase):
    def _synthetic_gallery(self, n_g=60, d=64, seed=0):
        rng = np.random.default_rng(seed)
        g = rng.normal(size=(n_g, d))
        g /= np.linalg.norm(g, axis=1, keepdims=True)
        pos = np.column_stack([
            np.linspace(BOUNDS["xmin"] + 100, BOUNDS["xmax"] - 100, n_g),
            np.linspace(BOUNDS["ymin"] + 100, BOUNDS["ymax"] - 100, n_g),
        ])
        return g, pos

    def test_top1_exact_match_alignment(self):
        """ID/label alignment: query row i must pair with true_xy row i."""
        g, pos = self._synthetic_gallery()
        rng = np.random.default_rng(1)
        perm = rng.permutation(len(g))[:20]
        query = g[perm]                      # query i is an exact copy of gallery[perm[i]]
        true_xy = pos[perm]                  # label row i corresponds to query row i
        pred, sims = predict_top1(query, g, pos)
        np.testing.assert_allclose(pred, true_xy, atol=1e-9)
        np.testing.assert_allclose(sims, np.ones(len(perm)), atol=1e-9)

    def test_top1_row_shuffle_breaks_alignment(self):
        """Negative control: shuffling label rows must destroy the metric."""
        g, pos = self._synthetic_gallery()
        rng = np.random.default_rng(2)
        perm = rng.permutation(len(g))[:20]
        query = g[perm]
        true_xy = pos[perm]
        shuffled = true_xy[rng.permutation(len(true_xy))]
        pred, _ = predict_top1(query, g, pos)
        err_aligned = np.linalg.norm(pred - true_xy, axis=1).mean()
        err_shuffled = np.linalg.norm(pred - shuffled, axis=1).mean()
        self.assertAlmostEqual(err_aligned, 0.0, places=9)
        self.assertGreater(err_shuffled, 1000.0)

    def test_soft_centroid_concentrated_equals_top1(self):
        g, pos = self._synthetic_gallery()
        query = g[[0, 5, 11]]
        pred = predict_soft_centroid(query, g, pos, k=10, tau=1e-6)
        top1, _ = predict_top1(query, g, pos)
        np.testing.assert_allclose(pred, top1, atol=1e-6)

    def test_soft_centroid_uniform_equals_topk_mean(self):
        g, pos = self._synthetic_gallery()
        query = g[[0, 5, 11]]
        pred = predict_soft_centroid(query, g, pos, k=10, tau=1e6)
        # near-uniform weights => mean of the top-10 gallery positions
        sims = query @ g.T
        topk_idx = np.argsort(-sims, axis=1)[:, :10]
        expected = pos[topk_idx].mean(axis=1)
        np.testing.assert_allclose(pred, expected, atol=1e-3)


class TestDeterministicAggregates(unittest.TestCase):
    def test_analyze_predictions_deterministic(self):
        rng = np.random.default_rng(7)
        true_xy = _grid_xy(nx=4, ny=4, n_per_cell=4)
        pred = true_xy + rng.normal(scale=300.0, size=true_xy.shape)
        a1 = analyze_predictions(pred, true_xy, BOUNDS, CENTER)
        a2 = analyze_predictions(pred, true_xy, BOUNDS, CENTER)
        self.assertEqual(json.dumps(a1, sort_keys=True),
                         json.dumps(a2, sort_keys=True))

    def test_analyze_predictions_required_keys(self):
        true_xy = _grid_xy(nx=4, ny=4, n_per_cell=2)
        a = analyze_predictions(true_xy, true_xy, BOUNDS, CENTER)
        for key in ["mean_bias", "paired_radial_bias", "occupancy_pred_4x4",
                    "occupancy_true_4x4", "occupancy_pred_8x8", "occupancy_true_8x8",
                    "hist_js_4x4", "hist_js_8x8", "regional_error_4x4",
                    "coverage_top20pct_y", "coverage_right15pct_x"]:
            self.assertIn(key, a)
        # identical pred/true => zero JS, zero bias, full coverage where n>0
        self.assertAlmostEqual(a["hist_js_8x8"]["js_divergence"], 0.0, places=12)
        self.assertAlmostEqual(a["mean_bias"]["mean_dx_m"], 0.0, places=12)
        json.dumps(a)  # must be JSON-serializable

    def test_center_pull_signature_in_aggregate(self):
        """A center-pulled prediction set must show negative radial bias and
        reduced edge-region coverage in the aggregate analysis."""
        true_xy = _grid_xy(nx=4, ny=4, n_per_cell=5)
        c = np.array(CENTER)
        pred = c + 0.6 * (true_xy - c)
        a = analyze_predictions(pred, true_xy, BOUNDS, CENTER)
        self.assertLess(a["paired_radial_bias"]["mean_radial_diff_m"], 0.0)
        self.assertGreater(a["paired_radial_bias"]["frac_pulled_inward"], 0.9)
        cov = a["coverage_top20pct_y"]
        if cov["n_true_in_region"]:
            self.assertLess(cov["coverage_pred_given_true"], 1.0)


if __name__ == "__main__":
    unittest.main()
