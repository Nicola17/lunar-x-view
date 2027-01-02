"""Unit tests for scripts/evaluate_val_readout_families.py.

Focused synthetic tests for the new validation-only read-out-family
evaluation code, covering:
- the frozen candidate list (families + documented default params, baselines)
- local error metrics (free/max/mid-range penalty, within-5m/100m fractions)
- candidate spatial metrics: center-pull (paired radial) calculations and
  regional conditional-coverage calculations (top-20%-y with support,
  right-15%-x without validation support -> None)
- center-pull reduction sign conventions vs a baseline
- per-baseline comparison deltas
- candidate evaluation driver with stub read-outs (finite / non-finite /
  wrong-shape estimates) and the comparison-table assembly

Run with: .venv/Scripts/python.exe -m unittest tests.test_val_readout_family_evaluation -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from diagnose_val_confirmation_spatial_bias import (  # noqa: E402
    ROI3_BOUNDS,
    region_threshold,
)
from evaluate_val_readout_families import (  # noqa: E402
    BASELINE_LABELS,
    CANDIDATES,
    build_comparison_table,
    candidate_spatial_metrics,
    center_pull_reduction_m,
    compare_to_baseline,
    error_metrics_local,
    evaluate_candidates,
)

BOUNDS = dict(ROI3_BOUNDS)
CENTER = [(BOUNDS["xmin"] + BOUNDS["xmax"]) / 2.0,
          (BOUNDS["ymin"] + BOUNDS["ymax"]) / 2.0]

# Documented default parameter set from PR #10's committed test suite
# (prototypes/test_readout_optimizer.py, TestReadoutFamilies), fixed before
# any candidate was scored.
DOCUMENTED_DEFAULTS = {
    "top1": {},
    "soft_centroid": {"k": 10, "tau": 0.05},
    "trimmed": {"k": 10, "tau": 0.05, "radius": 100.0},
    "geom_median": {"k": 10, "tau": 0.05},
    "consensus": {"k": 10, "radius": 100.0},
    "dist_decay": {"k": 10, "tau": 0.05, "sigma": 50.0},
}


def _true_grid(n_per_cell=2):
    """True positions on a 4x4 grid of map cells (spread over the map)."""
    xs, ys = [], []
    for j in range(4):
        for i in range(4):
            for _ in range(n_per_cell):
                fx = (i + 0.5) / 4
                fy = (j + 0.5) / 4
                xs.append(BOUNDS["xmin"] + fx * (BOUNDS["xmax"] - BOUNDS["xmin"]))
                ys.append(BOUNDS["ymin"] + fy * (BOUNDS["ymax"] - BOUNDS["ymin"]))
    return np.column_stack([xs, ys])


class TestCandidateFreeze(unittest.TestCase):
    def test_candidate_labels_unique(self):
        labels = [c[0] for c in CANDIDATES]
        self.assertEqual(len(labels), len(set(labels)))

    def test_families_match_documented_set(self):
        families = {c[1] for c in CANDIDATES}
        self.assertEqual(families, set(DOCUMENTED_DEFAULTS))

    def test_params_match_documented_defaults(self):
        for label, family, params in CANDIDATES:
            self.assertEqual(params, DOCUMENTED_DEFAULTS[family],
                             f"{label}: params drifted from documented defaults")

    def test_baselines_present(self):
        labels = [c[0] for c in CANDIDATES]
        for b in BASELINE_LABELS:
            self.assertIn(b, labels)
        self.assertEqual(BASELINE_LABELS, ["top1", "soft_centroid_k10_tau0.05"])

    def test_no_extra_hyperparameter_variants(self):
        # exactly one configuration per family: no tuning/grid-search creep
        families = [c[1] for c in CANDIDATES]
        self.assertEqual(len(families), len(set(families)))


class TestErrorMetricsLocal(unittest.TestCase):
    def test_zero_error(self):
        xy = np.array([[0.0, 0.0], [100.0, -50.0]])
        m = error_metrics_local(xy, xy)
        self.assertEqual(m["official_score_mean"], 0.0)
        self.assertEqual(m["median_error_m"], 0.0)
        self.assertEqual(m["frac_within_5m"], 1.0)
        self.assertEqual(m["frac_within_100m"], 1.0)

    def test_beyond_100m_full_penalty(self):
        est = np.array([[0.0, 0.0]])
        true = np.array([[200.0, 0.0]])
        m = error_metrics_local(est, true)
        self.assertEqual(m["official_score_mean"], 1.0)
        self.assertEqual(m["frac_within_100m"], 0.0)
        self.assertEqual(m["mean_error_m"], 200.0)

    def test_within_5m_free(self):
        est = np.array([[0.0, 0.0], [0.0, 0.0]])
        true = np.array([[3.0, 4.0], [0.0, 5.0]])  # errors exactly 5 m
        m = error_metrics_local(est, true)
        self.assertEqual(m["official_score_mean"], 0.0)
        self.assertEqual(m["frac_within_5m"], 1.0)

    def test_mid_range_monotonic(self):
        est = np.zeros((3, 2))
        true = np.array([[10.0, 0.0], [50.0, 0.0], [99.0, 0.0]])
        m = error_metrics_local(est, true)
        # mean penalty of 10/50/99 m errors must lie strictly between 0 and 1
        self.assertGreater(m["official_score_mean"], 0.0)
        self.assertLess(m["official_score_mean"], 1.0)
        self.assertEqual(m["frac_within_100m"], 1.0)
        self.assertEqual(m["frac_within_5m"], 0.0)

    def test_known_median_mean(self):
        est = np.zeros((4, 2))
        true = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [100.0, 0.0]])
        m = error_metrics_local(est, true)
        self.assertAlmostEqual(m["median_error_m"], 2.5)
        self.assertAlmostEqual(m["mean_error_m"], 26.5)


class TestCandidateSpatialMetricsCenterPull(unittest.TestCase):
    def test_no_pull_when_identical(self):
        true = _true_grid()
        m = candidate_spatial_metrics(true, true, BOUNDS, CENTER)
        r = m["paired_radial_bias"]
        self.assertAlmostEqual(r["mean_radial_diff_m"], 0.0, places=9)
        self.assertAlmostEqual(r["median_radial_diff_m"], 0.0, places=9)
        self.assertEqual(r["frac_pulled_inward"], 0.0)

    def test_center_pull_detected_known_magnitude(self):
        # every prediction moved 100 m straight toward the map center
        true = _true_grid()
        direction = CENTER - true
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        est = true + 100.0 * direction
        m = candidate_spatial_metrics(est, true, BOUNDS, CENTER)
        r = m["paired_radial_bias"]
        self.assertAlmostEqual(r["mean_radial_diff_m"], -100.0, places=6)
        self.assertAlmostEqual(r["median_radial_diff_m"], -100.0, places=6)
        self.assertEqual(r["frac_pulled_inward"], 1.0)

    def test_outward_push_detected(self):
        true = _true_grid()
        direction = true - CENTER
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        est = true + 50.0 * direction
        m = candidate_spatial_metrics(est, true, BOUNDS, CENTER)
        r = m["paired_radial_bias"]
        self.assertAlmostEqual(r["mean_radial_diff_m"], 50.0, places=6)
        self.assertEqual(r["frac_pulled_inward"], 0.0)

    def test_pull_toward_gallery_centroid_signature(self):
        # soft-centroid failure mode: predictions collapse to the gallery
        # centroid (near map center) -> strong inward pull for outer queries
        true = _true_grid()
        gallery_centroid = np.array([-67.5, 12.5])
        est = np.tile(gallery_centroid, (true.shape[0], 1))
        m = candidate_spatial_metrics(est, true, BOUNDS, CENTER)
        r = m["paired_radial_bias"]
        self.assertLess(r["mean_radial_diff_m"], -1000.0)
        self.assertGreater(r["frac_pulled_inward"], 0.9)


class TestCandidateSpatialMetricsRegionalCoverage(unittest.TestCase):
    def test_top20pct_y_full_coverage(self):
        thr = region_threshold(BOUNDS, "y", 0.20, "top")
        # 4 true queries inside the top-20%-y region, all predicted inside
        true = np.array([[0.0, thr + 100.0], [100.0, thr + 500.0],
                         [-500.0, thr + 1000.0], [500.0, thr + 2000.0]])
        est = true.copy()
        m = candidate_spatial_metrics(est, true, BOUNDS, CENTER)
        cov = m["coverage_top20pct_y"]
        self.assertEqual(cov["n_true_in_region"], 4)
        self.assertEqual(cov["coverage_pred_given_true"], 1.0)

    def test_top20pct_y_zero_coverage(self):
        thr = region_threshold(BOUNDS, "y", 0.20, "top")
        true = np.array([[0.0, thr + 100.0], [100.0, thr + 500.0]])
        # predictions pulled below the threshold (center-pull signature)
        est = np.array([[0.0, thr - 100.0], [100.0, thr - 500.0]])
        m = candidate_spatial_metrics(est, true, BOUNDS, CENTER)
        cov = m["coverage_top20pct_y"]
        self.assertEqual(cov["n_true_in_region"], 2)
        self.assertEqual(cov["coverage_pred_given_true"], 0.0)

    def test_top20pct_y_partial_coverage(self):
        thr = region_threshold(BOUNDS, "y", 0.20, "top")
        true = np.array([[0.0, thr + 100.0], [100.0, thr + 500.0],
                         [-500.0, thr + 1000.0], [500.0, thr + 2000.0]])
        est = true.copy()
        est[0, 1] = thr - 1.0  # one of four predicted outside
        m = candidate_spatial_metrics(est, true, BOUNDS, CENTER)
        cov = m["coverage_top20pct_y"]
        self.assertEqual(cov["coverage_pred_given_true"], 0.75)

    def test_right15pct_x_no_validation_support(self):
        # val-split situation: no true query in the right-15%-x region
        # -> conditional coverage must be None, not 0.0
        true = _true_grid()
        true[:, 0] = np.clip(true[:, 0], BOUNDS["xmin"], 0.0)  # all x <= 0
        est = true.copy()
        m = candidate_spatial_metrics(est, true, BOUNDS, CENTER)
        cov = m["coverage_right15pct_x"]
        self.assertEqual(cov["n_true_in_region"], 0)
        self.assertIsNone(cov["coverage_pred_given_true"])

    def test_right15pct_x_with_support(self):
        thr = region_threshold(BOUNDS, "x", 0.15, "right")
        true = np.array([[thr + 100.0, 0.0], [thr + 500.0, 100.0],
                         [0.0, 0.0], [-100.0, 50.0]])
        est = true.copy()
        est[0, 0] = thr - 1.0  # one of two in-region queries predicted outside
        m = candidate_spatial_metrics(est, true, BOUNDS, CENTER)
        cov = m["coverage_right15pct_x"]
        self.assertEqual(cov["n_true_in_region"], 2)
        self.assertEqual(cov["coverage_pred_given_true"], 0.5)


class TestCenterPullReduction(unittest.TestCase):
    def test_positive_means_less_inward_pull(self):
        # baseline -1334 m (measured soft-centroid val pull), candidate -100 m
        self.assertAlmostEqual(center_pull_reduction_m(-100.0, -1334.0), 1234.0)

    def test_zero_when_equal(self):
        self.assertEqual(center_pull_reduction_m(-500.0, -500.0), 0.0)

    def test_negative_means_more_inward_pull(self):
        self.assertAlmostEqual(center_pull_reduction_m(-2000.0, -1334.0), -666.0)

    def test_top1_like_candidate_vs_soft_baseline(self):
        # top-1 shows ~no pull (-18 m); reduction vs soft baseline ~ +1316 m
        red = center_pull_reduction_m(-18.4, -1334.3)
        self.assertGreater(red, 1300.0)


class TestCompareToBaseline(unittest.TestCase):
    def _metrics(self, official, median_err, radial_mean, inward, cov_y, cov_x):
        return {
            "official_score_mean": official,
            "median_error_m": median_err,
            "mean_error_m": median_err * 1.5,
            "frac_within_100m": 0.05,
            "paired_radial_bias": {
                "mean_radial_diff_m": radial_mean,
                "median_radial_diff_m": radial_mean,
                "frac_pulled_inward": inward,
            },
            "coverage_top20pct_y": {"coverage_pred_given_true": cov_y},
            "coverage_right15pct_x": {"coverage_pred_given_true": cov_x},
        }

    def test_deltas_and_reduction(self):
        baseline = self._metrics(0.9995, 2129.7, -1334.3, 0.672, 0.571, None)
        cand = self._metrics(0.9937, 2350.4, -18.4, 0.456, 0.701, None)
        d = compare_to_baseline(cand, baseline)
        self.assertAlmostEqual(d["delta_official_score_mean"], -0.0058, places=4)
        self.assertAlmostEqual(d["delta_median_error_m"], 220.7, places=1)
        self.assertAlmostEqual(d["center_pull_reduction_m"], 1315.9, places=1)
        self.assertAlmostEqual(d["delta_frac_pulled_inward"], -0.216, places=3)
        self.assertAlmostEqual(d["delta_coverage_top20pct_y"], 0.130, places=3)
        self.assertIsNone(d["delta_coverage_right15pct_x"])  # no val support

    def test_coverage_delta_none_when_either_side_missing(self):
        baseline = self._metrics(0.99, 100.0, -10.0, 0.5, None, 0.3)
        cand = self._metrics(0.98, 90.0, -5.0, 0.4, 0.6, None)
        d = compare_to_baseline(cand, baseline)
        self.assertIsNone(d["delta_coverage_top20pct_y"])
        self.assertIsNone(d["delta_coverage_right15pct_x"])


class TestEvaluateCandidates(unittest.TestCase):
    def _stub_readouts(self):
        true = _true_grid()

        def good(topk_sims, topk_idx, gallery_pos, params):
            return true.copy()  # perfect predictions

        def nonfinite(topk_sims, topk_idx, gallery_pos, params):
            out = true.copy()
            out[0, 0] = np.nan
            return out

        def wrong_shape(topk_sims, topk_idx, gallery_pos, params):
            return true[:3].copy()

        return {"good": good, "nonfinite": nonfinite, "wrong_shape": wrong_shape}, true

    def test_finite_candidate_metrics_computed(self):
        readouts, true = self._stub_readouts()
        cands = [("good_cand", "good", {})]
        res = evaluate_candidates(None, None, None, true, BOUNDS, readouts,
                                  cands, CENTER)
        m = res["good_cand"]["metrics"]
        self.assertEqual(m["official_score_mean"], 0.0)
        self.assertAlmostEqual(m["paired_radial_bias"]["mean_radial_diff_m"],
                               0.0, places=9)

    def test_nonfinite_candidate_recorded_as_error(self):
        readouts, true = self._stub_readouts()
        cands = [("bad_cand", "nonfinite", {})]
        res = evaluate_candidates(None, None, None, true, BOUNDS, readouts,
                                  cands, CENTER)
        self.assertIn("error", res["bad_cand"])
        self.assertNotIn("metrics", res["bad_cand"])

    def test_wrong_shape_candidate_recorded_as_error(self):
        readouts, true = self._stub_readouts()
        cands = [("shape_cand", "wrong_shape", {})]
        res = evaluate_candidates(None, None, None, true, BOUNDS, readouts,
                                  cands, CENTER)
        self.assertIn("error", res["shape_cand"])

    def test_params_passed_through(self):
        seen = {}

        def spy(topk_sims, topk_idx, gallery_pos, params):
            seen.update(params)
            return _true_grid()

        true = _true_grid()
        cands = [("spy_cand", "spy", {"k": 10, "tau": 0.05})]
        evaluate_candidates(None, None, None, true, BOUNDS, {"spy": spy},
                            cands, CENTER)
        self.assertEqual(seen, {"k": 10, "tau": 0.05})


class TestBuildComparisonTable(unittest.TestCase):
    def _fake_results(self):
        def m(official, radial):
            return {
                "official_score_mean": official,
                "median_error_m": 100.0,
                "mean_error_m": 150.0,
                "frac_within_100m": 0.1,
                "paired_radial_bias": {"mean_radial_diff_m": radial,
                                       "median_radial_diff_m": radial,
                                       "frac_pulled_inward": 0.5},
                "coverage_top20pct_y": {"coverage_pred_given_true": 0.5},
                "coverage_right15pct_x": {"coverage_pred_given_true": None},
            }
        return {
            "top1": {"family": "top1", "params": {}, "metrics": m(0.99, -18.0)},
            "soft_centroid_k10_tau0.05": {"family": "soft_centroid",
                                          "params": {"k": 10, "tau": 0.05},
                                          "metrics": m(0.999, -1334.0)},
            "trimmed_k10_tau0.05_r100": {"family": "trimmed",
                                         "params": {"k": 10, "tau": 0.05,
                                                    "radius": 100.0},
                                         "metrics": m(0.998, -800.0)},
            "broken": {"family": "consensus", "params": {},
                       "error": "non_finite_or_wrong_shape_estimate"},
        }

    def test_compares_against_both_baselines(self):
        table = build_comparison_table(self._fake_results(), BASELINE_LABELS)
        entry = table["trimmed_k10_tau0.05_r100"]
        self.assertIn("vs_top1", entry)
        self.assertIn("vs_soft_centroid_k10_tau0.05", entry)

    def test_baseline_not_compared_against_itself(self):
        table = build_comparison_table(self._fake_results(), BASELINE_LABELS)
        self.assertNotIn("vs_top1", table["top1"])
        self.assertNotIn("vs_soft_centroid_k10_tau0.05",
                         table["soft_centroid_k10_tau0.05"])

    def test_errored_candidate_excluded(self):
        table = build_comparison_table(self._fake_results(), BASELINE_LABELS)
        self.assertIn("error", table["broken"])

    def test_center_pull_reduction_values(self):
        table = build_comparison_table(self._fake_results(), BASELINE_LABELS)
        entry = table["trimmed_k10_tau0.05_r100"]
        # candidate -800 vs soft baseline -1334 -> +534 m less inward pull
        self.assertAlmostEqual(
            entry["vs_soft_centroid_k10_tau0.05"]["center_pull_reduction_m"],
            534.0)
        # candidate -800 vs top-1 -18 -> -782 m (more inward pull than top-1)
        self.assertAlmostEqual(
            entry["vs_top1"]["center_pull_reduction_m"], -782.0)


if __name__ == "__main__":
    unittest.main()
