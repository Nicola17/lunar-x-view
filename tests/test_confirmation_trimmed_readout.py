"""Unit tests for scripts/evaluate_confirmation_trimmed_readout.py.

Focused synthetic tests for the one-time seed-123 confirmation evaluation
code, covering:
- the frozen candidate list (ONLY trimmed + top-1 + soft-centroid baselines;
  no geom_median/consensus/dist_decay/new variants)
- the pre-fixed guard thresholds (constants fixed before scoring)
- Guard 1 (center pull) pass/fail boundaries: radial ratio at exactly 0.25,
  inward-fraction diff at exactly 0.10
- Guard 2 (right-15%-x restoration) pass/fail boundaries: coverage at exactly
  0.40, predicted mass at exactly 0.09 and 0.16 (inclusive), None coverage
- Guard 3 (localization) pass/fail boundaries: official at exactly
  top-1 + 0.0005, median ratio at exactly 1.10
- overall verdict aggregation (all three must pass)
- published-reference cross-check (match / mismatch / missing / None coverage)
- local error metrics and candidate spatial metrics on synthetic data

Run with: uv run --with numpy python -m unittest tests.test_confirmation_trimmed_readout -v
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
from evaluate_confirmation_trimmed_readout import (  # noqa: E402
    BASELINE_LABELS,
    CANDIDATES,
    CANDIDATE_LABEL,
    G1_INWARD_DIFF_MAX,
    G1_RADIAL_RATIO_MAX,
    G2_COVERAGE_MIN,
    G2_MASS_HI,
    G2_MASS_LO,
    G3_MEDIAN_RATIO_MAX,
    G3_OFFICIAL_SLACK,
    candidate_spatial_metrics,
    crosscheck_published_references,
    error_metrics_local,
    evaluate_all_guards,
    evaluate_guard_1_center_pull,
    evaluate_guard_2_right_region,
    evaluate_guard_3_localization,
)

BOUNDS = dict(ROI3_BOUNDS)
CENTER = [(BOUNDS["xmin"] + BOUNDS["xmax"]) / 2.0,
          (BOUNDS["ymin"] + BOUNDS["ymax"]) / 2.0]


def _make_metrics(official=0.99, median_err=2000.0, mean_err=3000.0,
                  radial_mean=0.0, inward=0.5,
                  cov_y=0.7, cov_x=0.5, mass_x=0.12, n_true_x=146,
                  true_mass_x=0.123):
    """Build a synthetic metrics dict matching candidate_spatial_metrics."""
    return {
        "official_score_mean": official,
        "median_error_m": median_err,
        "mean_error_m": mean_err,
        "p90_error_m": mean_err * 2,
        "max_error_m": mean_err * 5,
        "frac_within_5m": 0.001,
        "frac_within_100m": 0.04,
        "paired_radial_bias": {
            "center": CENTER,
            "mean_radial_diff_m": radial_mean,
            "median_radial_diff_m": radial_mean,
            "p25_radial_diff_m": radial_mean,
            "p75_radial_diff_m": radial_mean,
            "frac_pulled_inward": inward,
        },
        "coverage_top20pct_y": {
            "axis": "y", "frac": 0.20, "side": "top",
            "threshold_m": 5913.0,
            "n_true_in_region": 248,
            "frac_true_in_region": 0.209,
            "n_pred_in_region": 300,
            "frac_pred_in_region": 0.25,
            "coverage_pred_given_true": cov_y,
            "precision_true_given_pred": 0.6,
        },
        "coverage_right15pct_x": {
            "axis": "x", "frac": 0.15, "side": "right",
            "threshold_m": 2784.5,
            "n_true_in_region": n_true_x,
            "frac_true_in_region": true_mass_x,
            "n_pred_in_region": 140,
            "frac_pred_in_region": mass_x,
            "coverage_pred_given_true": cov_x,
            "precision_true_given_pred": 0.5,
        },
        "regional_error_4x4": [],
    }


# Reference baseline metrics matching the published confirmation values.
TOP1_REF = _make_metrics(official=0.987046, median_err=2444.3,
                         radial_mean=319.9, inward=0.489,
                         cov_x=0.4726, mass_x=0.117)
SOFT_REF = _make_metrics(official=0.999106, median_err=2109.2,
                         radial_mean=-1262.0, inward=0.751,
                         cov_x=0.1164, mass_x=0.014)


class TestCandidateFreeze(unittest.TestCase):
    """The candidate freeze must contain ONLY trimmed + the two baselines."""

    def test_exactly_three_entries(self):
        self.assertEqual(len(CANDIDATES), 3)

    def test_labels(self):
        labels = [c[0] for c in CANDIDATES]
        self.assertEqual(labels, ["top1", "soft_centroid_k10_tau0.05",
                                  "trimmed_k10_tau0.05_r100"])

    def test_no_forbidden_families(self):
        families = {c[1] for c in CANDIDATES}
        for forbidden in ("geom_median", "consensus", "dist_decay",
                          "uniform_topk", "power"):
            self.assertNotIn(forbidden, families)

    def test_trimmed_params_frozen(self):
        trimmed = [c for c in CANDIDATES if c[1] == "trimmed"]
        self.assertEqual(len(trimmed), 1)
        _, _, params = trimmed[0]
        self.assertEqual(params, {"k": 10, "tau": 0.05, "radius": 100.0})

    def test_candidate_label_matches(self):
        labels = [c[0] for c in CANDIDATES]
        self.assertIn(CANDIDATE_LABEL, labels)
        self.assertEqual(CANDIDATE_LABEL, "trimmed_k10_tau0.05_r100")

    def test_baseline_labels(self):
        self.assertEqual(BASELINE_LABELS,
                         ["top1", "soft_centroid_k10_tau0.05"])


class TestGuardThresholds(unittest.TestCase):
    """Guard thresholds are the pre-fixed constants (do not move)."""

    def test_guard_1_thresholds(self):
        self.assertEqual(G1_RADIAL_RATIO_MAX, 0.25)
        self.assertEqual(G1_INWARD_DIFF_MAX, 0.10)

    def test_guard_2_thresholds(self):
        self.assertEqual(G2_COVERAGE_MIN, 0.40)
        self.assertEqual(G2_MASS_LO, 0.09)
        self.assertEqual(G2_MASS_HI, 0.16)

    def test_guard_3_thresholds(self):
        self.assertEqual(G3_OFFICIAL_SLACK, 0.0005)
        self.assertEqual(G3_MEDIAN_RATIO_MAX, 1.10)


class TestGuard1CenterPull(unittest.TestCase):
    """Guard 1: abs(trimmed radial) <= 0.25*abs(soft radial) AND
    abs(trimmed inward - top1 inward) <= 0.10."""

    def _trimmed(self, radial, inward):
        return _make_metrics(radial_mean=radial, inward=inward)

    def test_pass_typical_debiased(self):
        # trimmed radial -20 vs soft -1262 -> ratio 0.016 << 0.25;
        # inward 0.456 vs top1 0.489 -> diff 0.033 <= 0.10
        t = self._trimmed(radial=-20.5, inward=0.456)
        g = evaluate_guard_1_center_pull(t, SOFT_REF, TOP1_REF)
        self.assertTrue(g["pass"])
        self.assertTrue(g["checks"]["radial_ok"])
        self.assertTrue(g["checks"]["inward_ok"])

    def test_fail_radial_ratio_above_threshold(self):
        # trimmed radial -400 vs soft -1262 -> ratio 0.317 > 0.25
        t = self._trimmed(radial=-400.0, inward=0.489)
        g = evaluate_guard_1_center_pull(t, SOFT_REF, TOP1_REF)
        self.assertFalse(g["pass"])
        self.assertFalse(g["checks"]["radial_ok"])
        self.assertTrue(g["checks"]["inward_ok"])

    def test_pass_radial_ratio_exactly_at_threshold(self):
        # ratio exactly 0.25 -> boundary is inclusive (<=)
        soft_rad = abs(SOFT_REF["paired_radial_bias"]["mean_radial_diff_m"])
        boundary = G1_RADIAL_RATIO_MAX * soft_rad  # 0.25 * 1262.0 = 315.5
        t = self._trimmed(radial=-boundary, inward=0.489)
        g = evaluate_guard_1_center_pull(t, SOFT_REF, TOP1_REF)
        self.assertTrue(g["checks"]["radial_ok"])

    def test_fail_radial_ratio_just_above_threshold(self):
        soft_rad = abs(SOFT_REF["paired_radial_bias"]["mean_radial_diff_m"])
        just_above = G1_RADIAL_RATIO_MAX * soft_rad + 0.001
        t = self._trimmed(radial=-just_above, inward=0.489)
        g = evaluate_guard_1_center_pull(t, SOFT_REF, TOP1_REF)
        self.assertFalse(g["checks"]["radial_ok"])

    def test_fail_inward_diff_above_threshold(self):
        # inward diff 0.15 > 0.10 even though radial is fine
        t = self._trimmed(radial=-20.0, inward=0.489 + 0.15)
        g = evaluate_guard_1_center_pull(t, SOFT_REF, TOP1_REF)
        self.assertFalse(g["pass"])
        self.assertTrue(g["checks"]["radial_ok"])
        self.assertFalse(g["checks"]["inward_ok"])

    def test_pass_inward_diff_exactly_at_threshold(self):
        # diff exactly 0.10 -> boundary is inclusive (<=)
        top1_in = TOP1_REF["paired_radial_bias"]["frac_pulled_inward"]
        t = self._trimmed(radial=-20.0, inward=top1_in + G1_INWARD_DIFF_MAX)
        g = evaluate_guard_1_center_pull(t, SOFT_REF, TOP1_REF)
        self.assertTrue(g["checks"]["inward_ok"])

    def test_fail_inward_diff_just_above_threshold(self):
        top1_in = TOP1_REF["paired_radial_bias"]["frac_pulled_inward"]
        t = self._trimmed(radial=-20.0,
                          inward=top1_in + G1_INWARD_DIFF_MAX + 1e-9)
        g = evaluate_guard_1_center_pull(t, SOFT_REF, TOP1_REF)
        self.assertFalse(g["checks"]["inward_ok"])

    def test_fail_both_subchecks(self):
        t = self._trimmed(radial=-900.0, inward=0.9)
        g = evaluate_guard_1_center_pull(t, SOFT_REF, TOP1_REF)
        self.assertFalse(g["pass"])
        self.assertFalse(g["checks"]["radial_ok"])
        self.assertFalse(g["checks"]["inward_ok"])

    def test_outward_radial_uses_abs(self):
        # a large OUTWARD pull also fails: abs() is applied
        t = self._trimmed(radial=+500.0, inward=0.489)
        g = evaluate_guard_1_center_pull(t, SOFT_REF, TOP1_REF)
        self.assertFalse(g["checks"]["radial_ok"])


class TestGuard2RightRegion(unittest.TestCase):
    """Guard 2: coverage >= 0.40 AND predicted mass within [0.09, 0.16]."""

    def _trimmed(self, cov_x, mass_x):
        return _make_metrics(cov_x=cov_x, mass_x=mass_x)

    def test_pass_typical_restored(self):
        t = self._trimmed(cov_x=0.47, mass_x=0.115)
        g = evaluate_guard_2_right_region(t)
        self.assertTrue(g["pass"])

    def test_fail_coverage_below_threshold(self):
        t = self._trimmed(cov_x=0.39, mass_x=0.12)
        g = evaluate_guard_2_right_region(t)
        self.assertFalse(g["pass"])
        self.assertFalse(g["checks"]["coverage_ok"])
        self.assertTrue(g["checks"]["mass_ok"])

    def test_pass_coverage_exactly_at_threshold(self):
        t = self._trimmed(cov_x=G2_COVERAGE_MIN, mass_x=0.12)
        g = evaluate_guard_2_right_region(t)
        self.assertTrue(g["checks"]["coverage_ok"])

    def test_fail_coverage_just_below_threshold(self):
        t = self._trimmed(cov_x=G2_COVERAGE_MIN - 1e-9, mass_x=0.12)
        g = evaluate_guard_2_right_region(t)
        self.assertFalse(g["checks"]["coverage_ok"])

    def test_fail_coverage_none(self):
        t = self._trimmed(cov_x=None, mass_x=0.12)
        g = evaluate_guard_2_right_region(t)
        self.assertFalse(g["pass"])
        self.assertFalse(g["checks"]["coverage_ok"])

    def test_fail_mass_below_range(self):
        t = self._trimmed(cov_x=0.47, mass_x=0.08)
        g = evaluate_guard_2_right_region(t)
        self.assertFalse(g["pass"])
        self.assertTrue(g["checks"]["coverage_ok"])
        self.assertFalse(g["checks"]["mass_ok"])

    def test_fail_mass_above_range(self):
        t = self._trimmed(cov_x=0.47, mass_x=0.17)
        g = evaluate_guard_2_right_region(t)
        self.assertFalse(g["pass"])
        self.assertFalse(g["checks"]["mass_ok"])

    def test_pass_mass_at_lower_boundary_inclusive(self):
        t = self._trimmed(cov_x=0.47, mass_x=G2_MASS_LO)
        g = evaluate_guard_2_right_region(t)
        self.assertTrue(g["checks"]["mass_ok"])

    def test_pass_mass_at_upper_boundary_inclusive(self):
        t = self._trimmed(cov_x=0.47, mass_x=G2_MASS_HI)
        g = evaluate_guard_2_right_region(t)
        self.assertTrue(g["checks"]["mass_ok"])

    def test_fail_mass_just_below_lower_boundary(self):
        t = self._trimmed(cov_x=0.47, mass_x=G2_MASS_LO - 1e-9)
        g = evaluate_guard_2_right_region(t)
        self.assertFalse(g["checks"]["mass_ok"])

    def test_fail_mass_just_above_upper_boundary(self):
        t = self._trimmed(cov_x=0.47, mass_x=G2_MASS_HI + 1e-9)
        g = evaluate_guard_2_right_region(t)
        self.assertFalse(g["checks"]["mass_ok"])

    def test_soft_centroid_would_fail(self):
        # the current soft-centroid baseline (coverage 0.1164, mass 0.014)
        # must fail this guard — it is the bias being replaced
        g = evaluate_guard_2_right_region(SOFT_REF)
        self.assertFalse(g["pass"])


class TestGuard3Localization(unittest.TestCase):
    """Guard 3: trimmed official <= top1 official + 0.0005 AND
    trimmed median <= 1.10 * top1 median."""

    def _trimmed(self, official, median_err):
        return _make_metrics(official=official, median_err=median_err)

    def test_pass_typical(self):
        t = self._trimmed(official=0.9870, median_err=2400.0)
        g = evaluate_guard_3_localization(t, TOP1_REF)
        self.assertTrue(g["pass"])

    def test_fail_official_above_slack(self):
        top1_off = TOP1_REF["official_score_mean"]
        t = self._trimmed(official=top1_off + G3_OFFICIAL_SLACK + 1e-9,
                          median_err=2400.0)
        g = evaluate_guard_3_localization(t, TOP1_REF)
        self.assertFalse(g["pass"])
        self.assertFalse(g["checks"]["official_ok"])
        self.assertTrue(g["checks"]["median_ok"])

    def test_pass_official_exactly_at_slack(self):
        top1_off = TOP1_REF["official_score_mean"]
        t = self._trimmed(official=top1_off + G3_OFFICIAL_SLACK,
                          median_err=2400.0)
        g = evaluate_guard_3_localization(t, TOP1_REF)
        self.assertTrue(g["checks"]["official_ok"])

    def test_fail_median_ratio_above_threshold(self):
        top1_med = TOP1_REF["median_error_m"]
        t = self._trimmed(official=0.9870,
                          median_err=G3_MEDIAN_RATIO_MAX * top1_med + 0.01)
        g = evaluate_guard_3_localization(t, TOP1_REF)
        self.assertFalse(g["pass"])
        self.assertTrue(g["checks"]["official_ok"])
        self.assertFalse(g["checks"]["median_ok"])

    def test_pass_median_ratio_exactly_at_threshold(self):
        top1_med = TOP1_REF["median_error_m"]
        t = self._trimmed(official=0.9870,
                          median_err=G3_MEDIAN_RATIO_MAX * top1_med)
        g = evaluate_guard_3_localization(t, TOP1_REF)
        self.assertTrue(g["checks"]["median_ok"])

    def test_soft_centroid_fails_official(self):
        # soft official 0.999106 >> top1 0.987046 + 0.0005
        g = evaluate_guard_3_localization(SOFT_REF, TOP1_REF)
        self.assertFalse(g["checks"]["official_ok"])


class TestEvaluateAllGuards(unittest.TestCase):
    def test_all_pass_gives_pass_verdict(self):
        trimmed = _make_metrics(official=0.9870, median_err=2400.0,
                                radial_mean=-20.0, inward=0.489,
                                cov_x=0.47, mass_x=0.115)
        r = evaluate_all_guards(trimmed, SOFT_REF, TOP1_REF)
        self.assertTrue(r["all_pass"])
        self.assertIn("PASSED", r["verdict"])
        self.assertEqual(len(r["guards"]), 3)

    def test_any_single_failure_fails_overall(self):
        # guard 1 fails only
        trimmed = _make_metrics(official=0.9870, median_err=2400.0,
                                radial_mean=-900.0, inward=0.489,
                                cov_x=0.47, mass_x=0.115)
        r = evaluate_all_guards(trimmed, SOFT_REF, TOP1_REF)
        self.assertFalse(r["all_pass"])
        self.assertIn("HOLD", r["verdict"])
        self.assertFalse(r["guards"][0]["pass"])
        self.assertTrue(r["guards"][1]["pass"])
        self.assertTrue(r["guards"][2]["pass"])

    def test_guard2_failure_fails_overall(self):
        trimmed = _make_metrics(official=0.9870, median_err=2400.0,
                                radial_mean=-20.0, inward=0.489,
                                cov_x=0.30, mass_x=0.115)
        r = evaluate_all_guards(trimmed, SOFT_REF, TOP1_REF)
        self.assertFalse(r["all_pass"])
        self.assertTrue(r["guards"][0]["pass"])
        self.assertFalse(r["guards"][1]["pass"])
        self.assertTrue(r["guards"][2]["pass"])

    def test_guard3_failure_fails_overall(self):
        trimmed = _make_metrics(official=0.9950, median_err=2400.0,
                                radial_mean=-20.0, inward=0.489,
                                cov_x=0.47, mass_x=0.115)
        r = evaluate_all_guards(trimmed, SOFT_REF, TOP1_REF)
        self.assertFalse(r["all_pass"])
        self.assertTrue(r["guards"][0]["pass"])
        self.assertTrue(r["guards"][1]["pass"])
        self.assertFalse(r["guards"][2]["pass"])


class TestCrosscheckPublishedReferences(unittest.TestCase):
    def test_all_match_on_reference_values(self):
        metrics = {"top1": TOP1_REF, "soft_centroid_k10_tau0.05": SOFT_REF}
        r = crosscheck_published_references(metrics)
        self.assertTrue(r["all_match"])
        self.assertEqual(len(r["mismatches"]), 0)

    def test_mismatch_detected(self):
        bad_top1 = _make_metrics(official=0.5, median_err=2444.3,
                                 radial_mean=319.9, inward=0.489,
                                 cov_x=0.4726, mass_x=0.117)
        metrics = {"top1": bad_top1, "soft_centroid_k10_tau0.05": SOFT_REF}
        r = crosscheck_published_references(metrics)
        self.assertFalse(r["all_match"])
        self.assertTrue(any("top1.official_score_mean" in m
                            for m in r["mismatches"]))

    def test_missing_label_detected(self):
        metrics = {"top1": TOP1_REF}  # soft baseline missing
        r = crosscheck_published_references(metrics)
        self.assertFalse(r["all_match"])

    def test_none_coverage_detected(self):
        bad = _make_metrics(official=0.987046, median_err=2444.3,
                            radial_mean=319.9, inward=0.489,
                            cov_x=None, mass_x=0.117)
        metrics = {"top1": bad, "soft_centroid_k10_tau0.05": SOFT_REF}
        r = crosscheck_published_references(metrics)
        self.assertFalse(r["all_match"])


class TestErrorMetricsLocal(unittest.TestCase):
    def test_zero_error(self):
        xy = np.array([[0.0, 0.0], [100.0, -50.0]])
        m = error_metrics_local(xy, xy)
        self.assertEqual(m["official_score_mean"], 0.0)
        self.assertEqual(m["frac_within_5m"], 1.0)
        self.assertEqual(m["frac_within_100m"], 1.0)

    def test_beyond_100m_full_penalty(self):
        est = np.array([[0.0, 0.0]])
        true = np.array([[200.0, 0.0]])
        m = error_metrics_local(est, true)
        self.assertEqual(m["official_score_mean"], 1.0)
        self.assertEqual(m["frac_within_100m"], 0.0)

    def test_known_median_mean(self):
        est = np.zeros((4, 2))
        true = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [100.0, 0.0]])
        m = error_metrics_local(est, true)
        self.assertAlmostEqual(m["median_error_m"], 2.5)
        self.assertAlmostEqual(m["mean_error_m"], 26.5)


class TestCandidateSpatialMetrics(unittest.TestCase):
    def _true_grid(self, n_per_cell=2):
        xs, ys = [], []
        for j in range(4):
            for i in range(4):
                for _ in range(n_per_cell):
                    fx = (i + 0.5) / 4
                    fy = (j + 0.5) / 4
                    xs.append(BOUNDS["xmin"] + fx * (BOUNDS["xmax"] - BOUNDS["xmin"]))
                    ys.append(BOUNDS["ymin"] + fy * (BOUNDS["ymax"] - BOUNDS["ymin"]))
        return np.column_stack([xs, ys])

    def test_identical_predictions_zero_bias(self):
        true = self._true_grid()
        m = candidate_spatial_metrics(true, true, BOUNDS, CENTER)
        r = m["paired_radial_bias"]
        self.assertAlmostEqual(r["mean_radial_diff_m"], 0.0, places=9)
        self.assertEqual(r["frac_pulled_inward"], 0.0)
        self.assertEqual(m["official_score_mean"], 0.0)

    def test_center_pull_detected(self):
        true = self._true_grid()
        direction = CENTER - true
        direction = np.asarray(direction, dtype=np.float64)
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        est = true + 100.0 * direction
        m = candidate_spatial_metrics(est, true, BOUNDS, CENTER)
        r = m["paired_radial_bias"]
        self.assertAlmostEqual(r["mean_radial_diff_m"], -100.0, places=6)
        self.assertEqual(r["frac_pulled_inward"], 1.0)

    def test_right15x_coverage_with_support(self):
        thr = region_threshold(BOUNDS, "x", 0.15, "right")
        true = np.array([[thr + 100.0, 0.0], [thr + 500.0, 100.0],
                         [0.0, 0.0], [-100.0, 50.0]])
        est = true.copy()
        est[0, 0] = thr - 1.0  # one of two in-region queries predicted outside
        m = candidate_spatial_metrics(est, true, BOUNDS, CENTER)
        cov = m["coverage_right15pct_x"]
        self.assertEqual(cov["n_true_in_region"], 2)
        self.assertEqual(cov["coverage_pred_given_true"], 0.5)
        self.assertAlmostEqual(cov["frac_pred_in_region"], 0.25)

    def test_regional_table_present(self):
        true = self._true_grid()
        m = candidate_spatial_metrics(true, true, BOUNDS, CENTER)
        self.assertIn("regional_error_4x4", m)
        self.assertEqual(len(m["regional_error_4x4"]), 16)
        # every cell of the uniform grid has n_per_cell=2 true queries
        for e in m["regional_error_4x4"]:
            self.assertEqual(e["n"], 2)


if __name__ == "__main__":
    unittest.main()
