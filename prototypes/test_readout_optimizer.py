#!/usr/bin/env python3
"""Tests for prototypes/readout_optimizer.py.

Run from the workspace root with the project venv:

    C:/Users/nicol/lunar-x-view/solution/.venv/Scripts/python.exe \
        -m unittest discover -s prototypes -p "test_*.py" -v

Coverage:
- penalty_array is equivalent to src/scoring.py: penalty (official metric).
- readout_soft_centroid is equivalent to src/localization.py: knn_localize
  (the current production read-out) on synthetic inputs.
- error_metrics is equivalent to src/localization.py: localization_metrics.
- Every read-out family returns finite (Q, 2) positions; top1 == argmax.
- The current default (soft centroid k=10, tau=0.05) reproduces the PR #7
  measured baseline on the frozen exp1 val split (test skips if the gitignored
  cache/ .npz is absent).
- run_search is deterministic under a fixed seed.
- Ceiling scores are consistent (ceilings no worse than... i.e. penalty <=
  baseline penalty is NOT required — ceilings are oracle bounds and must be
  <= any real read-out's penalty; we assert ceiling <= baseline + eps).
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE / "src"))
sys.path.insert(0, str(WORKSPACE / "prototypes"))

import readout_optimizer as ro  # noqa: E402

# src modules (torch-based reference implementations)
from scoring import penalty as ref_penalty  # noqa: E402
from localization import knn_localize, localization_metrics  # noqa: E402

import torch  # noqa: E402


class _FakeGallery:
    """Minimal stand-in for MapGallery for knn_localize."""

    def __init__(self, embeddings, positions_m):
        self.embeddings = torch.from_numpy(np.asarray(embeddings, dtype=np.float32))
        self.positions_m = np.asarray(positions_m, dtype=np.float64)

    @property
    def positions_t(self):
        return torch.from_numpy(self.positions_m).float()


def _synthetic_frozen(seed=0, q=37, n=211, d=16):
    rng = np.random.default_rng(seed)
    q_emb = rng.normal(size=(q, d)).astype(np.float32)
    g_emb = rng.normal(size=(n, d)).astype(np.float32)
    q_emb /= np.linalg.norm(q_emb, axis=1, keepdims=True)
    g_emb /= np.linalg.norm(g_emb, axis=1, keepdims=True)
    g_pos = rng.uniform(-4000, 4000, size=(n, 2))
    true_xy = rng.uniform(-4000, 4000, size=(q, 2))
    return q_emb, g_emb, g_pos, true_xy


class TestPenaltyEquivalence(unittest.TestCase):
    def test_penalty_array_matches_src_scoring(self):
        errors = np.array([0.0, 1.0, 4.99, 5.0, 5.01, 6.0, 10.0, 20.0, 30.0,
                           50.0, 75.0, 99.9, 100.0, 150.0, 1000.0])
        mine = ro.penalty_array(errors)
        ref = np.array([ref_penalty(float(e)) for e in errors])
        self.assertEqual(float(np.abs(mine - ref).max()), 0.0)

    def test_penalty_gates(self):
        self.assertEqual(ro.penalty_array(np.array([5.0]))[0], 0.0)
        self.assertEqual(ro.penalty_array(np.array([100.0]))[0], 1.0)
        self.assertEqual(ro.penalty_array(np.array([500.0]))[0], 1.0)


class TestReadoutEquivalence(unittest.TestCase):
    def test_soft_centroid_matches_knn_localize(self):
        q_emb, g_emb, g_pos, _ = _synthetic_frozen()
        topk_sims, topk_idx = ro.precompute_topk(q_emb, g_emb, k_max=64)
        for k, tau in ((10, 0.05), (3, 0.2), (64, 0.01), (1, 0.05)):
            est_mine = ro.readout_soft_centroid(
                topk_sims, topk_idx, g_pos, {"k": k, "tau": tau})
            gal = _FakeGallery(g_emb, g_pos)
            ref = knn_localize(torch.from_numpy(q_emb), gal, top_k=k,
                               temperature=tau)
            est_ref = ref["est_xy"].numpy().astype(np.float64)
            # float32 (torch) vs float64 (numpy) tolerance, as in PR #7
            self.assertLess(float(np.abs(est_mine - est_ref).max()), 0.1,
                            f"k={k} tau={tau}")
            # top-1 argmax positions must match up to float32 position rounding
            # (knn_localize casts gallery positions to float32; at ~4 km
            # coordinates that is ~1e-4 m, far below the 5 m free radius)
            top1_mine = ro.readout_top1(topk_sims, topk_idx, g_pos, {})
            top1_ref = ref["top1_xy"].numpy().astype(np.float64)
            self.assertLess(float(np.abs(top1_mine - top1_ref).max()), 0.01,
                            f"k={k} tau={tau}")

    def test_error_metrics_match_localization_metrics(self):
        rng = np.random.default_rng(1)
        est = rng.uniform(-1000, 1000, size=(50, 2))
        true = rng.uniform(-1000, 1000, size=(50, 2))
        mine = ro.error_metrics(est, true)
        ref = localization_metrics(est, true)
        for key in ("median_error_m", "mean_error_m", "p90_error_m",
                    "frac_within_5m", "frac_within_100m", "official_score_mean"):
            self.assertAlmostEqual(mine[key], ref[key], places=9, msg=key)


class TestReadoutFamilies(unittest.TestCase):
    def test_all_families_finite_and_shaped(self):
        q_emb, g_emb, g_pos, _ = _synthetic_frozen()
        topk_sims, topk_idx = ro.precompute_topk(q_emb, g_emb, k_max=64)
        cases = {
            "top1": {},
            "soft_centroid": {"k": 10, "tau": 0.05},
            "uniform_topk": {"k": 10},
            "power": {"k": 10, "p": 2.0},
            "trimmed": {"k": 10, "tau": 0.05, "radius": 100.0},
            "geom_median": {"k": 10, "tau": 0.05},
            "consensus": {"k": 10, "radius": 100.0},
            "dist_decay": {"k": 10, "tau": 0.05, "sigma": 50.0},
        }
        for family, params in cases.items():
            est = ro.READOUTS[family](topk_sims, topk_idx, g_pos, params)
            self.assertEqual(est.shape, (q_emb.shape[0], 2), family)
            self.assertTrue(np.all(np.isfinite(est)), family)

    def test_top1_is_argmax(self):
        q_emb, g_emb, g_pos, _ = _synthetic_frozen()
        topk_sims, topk_idx = ro.precompute_topk(q_emb, g_emb, k_max=64)
        est = ro.readout_top1(topk_sims, topk_idx, g_pos, {})
        sims = q_emb.astype(np.float64) @ g_emb.astype(np.float64).T
        argmax_pos = g_pos[sims.argmax(axis=1)]
        self.assertEqual(float(np.abs(est - argmax_pos).max()), 0.0)

    def test_trimmed_keeps_top1(self):
        # with a tiny radius only the top-1 position survives -> equals top1
        q_emb, g_emb, g_pos, _ = _synthetic_frozen()
        topk_sims, topk_idx = ro.precompute_topk(q_emb, g_emb, k_max=64)
        est_t = ro.readout_trimmed(topk_sims, topk_idx, g_pos,
                                   {"k": 10, "tau": 0.05, "radius": 1e-9})
        est_1 = ro.readout_top1(topk_sims, topk_idx, g_pos, {})
        self.assertLess(float(np.abs(est_t - est_1).max()), 1e-6)


class TestFrozenBaseline(unittest.TestCase):
    """Reproduce the PR #7 measured baseline on the frozen exp1 val split."""

    NPZ = WORKSPACE / "cache" / "exp1_frozen_val.npz"

    def setUp(self):
        if not self.NPZ.is_file():
            self.skipTest(f"gitignored frozen embeddings not present: {self.NPZ}")

    def test_current_default_reproduces_pr7_baseline(self):
        d = np.load(self.NPZ)
        topk_sims, topk_idx = ro.precompute_topk(d["query_emb"], d["gallery_emb"])
        est = ro.readout_soft_centroid(topk_sims, topk_idx, d["gallery_pos"],
                                       {"k": 10, "tau": 0.05})
        m = ro.error_metrics(est, d["true_xy"])
        # PR #7 phase-1 measured (openevolve-integration README, 2027-01-02):
        # official_score_mean = 0.99976792, median_error_m = 2496.34
        self.assertAlmostEqual(m["official_score_mean"], 0.99976792, places=4)
        self.assertAlmostEqual(m["median_error_m"], 2496.34, delta=1.0)
        self.assertEqual(m["frac_within_5m"], 0.0)

    def test_diagnostics_and_ceilings_sane(self):
        d = np.load(self.NPZ)
        topk_sims, topk_idx = ro.precompute_topk(d["query_emb"], d["gallery_emb"])
        diag = ro.oracle_diagnostics(topk_sims, topk_idx, d["gallery_pos"],
                                     d["true_xy"])
        # grid floor: nearest gallery center is within ~113 m (160 m stride)
        self.assertLess(diag["nearest_gallery_dist_p90_m"], 120.0)
        self.assertGreater(diag["nearest_gallery_dist_median_m"], 0.0)
        # oracle ranks are within [0, TOP_K_MAX]
        self.assertGreaterEqual(diag["oracle_rank_median"], 0.0)
        self.assertLessEqual(diag["oracle_rank_p90"], float(ro.TOP_K_MAX))
        # ceilings must be no worse (<=) than the real baseline penalty
        ceil = ro.ceiling_oracle_topk_centroid(d["gallery_pos"], d["true_xy"])
        base = ro.error_metrics(
            ro.readout_soft_centroid(topk_sims, topk_idx, d["gallery_pos"],
                                     {"k": 10, "tau": 0.05}),
            d["true_xy"])["official_score_mean"]
        for k, v in ceil.items():
            if k.endswith("official_score_mean"):
                self.assertLessEqual(v, base + 1e-9, k)


class TestSearchDeterminism(unittest.TestCase):
    NPZ = WORKSPACE / "cache" / "exp1_frozen_val.npz"

    def setUp(self):
        if not self.NPZ.is_file():
            self.skipTest(f"gitignored frozen embeddings not present: {self.NPZ}")

    def test_same_seed_same_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            out1 = Path(tmp) / "a.json"
            out2 = Path(tmp) / "b.json"
            r1 = ro.run_search(self.NPZ, None, out1, seed=7, n_random=30,
                               n_refine=10, top_report=3)
            r2 = ro.run_search(self.NPZ, None, out2, seed=7, n_random=30,
                               n_refine=10, top_report=3)
            self.assertEqual(r1["best"], r2["best"])
            self.assertEqual(len(r1["candidates"]), len(r2["candidates"]))
            # different seed should (almost surely) explore different candidates
            r3 = ro.run_search(self.NPZ, None, Path(tmp) / "c.json", seed=8,
                               n_random=30, n_refine=10, top_report=3)
            self.assertNotEqual(r1["best"], r3["best"])

    def test_search_finds_no_worse_than_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = ro.run_search(self.NPZ, None, Path(tmp) / "a.json", seed=3,
                              n_random=40, n_refine=15, top_report=3)
            base = r["baselines"]["soft_centroid({'k': 10, 'tau': 0.05})"]
            self.assertIsNotNone(r["best"])
            self.assertLessEqual(r["best"]["val"]["official_score_mean"],
                                 base["official_score_mean"] + 1e-12)


if __name__ == "__main__":
    unittest.main()
