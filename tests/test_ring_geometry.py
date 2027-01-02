"""Exact 2D patch-overlap geometry for ring negative mining (64 px = 320 m patches).

Locks the corrected diagonal/worst-case analysis of docs/ring-negative-experiment.md §3:

- A radial floor of 160 m does NOT keep negative centers out of the positive
  patch: at bearing 45° a center at 160 m sits at (113.1, 113.1) m, strictly
  inside the 320 m x 320 m patch. The exact center-outside threshold is
  160*sqrt(2) ≈ 226.27 m (the patch half-diagonal).
- 320 m does NOT guarantee zero patch overlap: at bearing 45° the overlap is
  still ≈ 8.6%. Zero overlap for every bearing requires 320*sqrt(2) ≈ 452.55 m.
- The configured default floor (227 m) guarantees center-outside for every
  bearing; the residual overlap is quantified here, not denied.

Run with the project venv:
  C:/Users/nicol/lunar-x-view/solution/.venv/Scripts/python.exe -m unittest tests.test_ring_geometry -v
"""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from data_loading import LunarMap  # noqa: E402
from pair_dataset import PanoMapPairDataset  # noqa: E402

RES = 5.0                    # m/px
PATCH_PX = 64
PATCH_M = PATCH_PX * RES     # 320 m patch side
HALF_M = PATCH_M / 2         # 160 m half-width
CENTER_OUTSIDE_FLOOR_M = HALF_M * math.sqrt(2)   # 226.274... exact threshold
ZERO_OVERLAP_FLOOR_M = PATCH_M * math.sqrt(2)    # 452.548... exact threshold
CROSSOVER_M = 2 * PATCH_M * (math.sqrt(2) - 1)   # 265.06 m: axis<->diagonal worst bearing


def overlap_fraction(dx, dy, side=PATCH_M):
    """Exact area-overlap fraction of two axis-aligned side x side squares
    whose centers are offset by (dx, dy) meters."""
    w = max(0.0, side - abs(dx))
    h = max(0.0, side - abs(dy))
    return (w * h) / (side * side)


def center_inside_patch(dx, dy, half=HALF_M):
    """True iff offset (dx, dy) lies strictly inside the positive patch."""
    return abs(dx) < half and abs(dy) < half


def bearing_sweep(r, n=4096):
    """Yield (dx, dy) over a fine uniform bearing sweep at radial distance r."""
    for i in range(n):
        th = 2.0 * math.pi * i / n
        yield r * math.cos(th), r * math.sin(th)


def worst_case_overlap(r, n=4096):
    """Maximum overlap fraction over a fine bearing sweep at distance r."""
    return max(overlap_fraction(dx, dy) for dx, dy in bearing_sweep(r, n))


def analytic_worst_overlap(r):
    """Closed-form worst case over bearings: max(axis bearing, diagonal bearing).

    Verified against 20 000-bearing sweeps for r in [1, 460] m (max deviation
    ~7e-17, i.e. machine precision): below CROSSOVER_M the axis bearing is
    worst, above it the diagonal bearing is worst.
    """
    axis = max(0.0, (PATCH_M - r) / PATCH_M)
    diag = max(0.0, 1.0 - r / (PATCH_M * math.sqrt(2))) ** 2
    return max(axis, diag)


def worst_bearing_folded_deg(r, n=8192):
    """Bearing of the worst-case overlap, folded into [0, 90): ~0 = axis, ~45 = diagonal."""
    best_o, best_th = -1.0, 0.0
    for i in range(n):
        th = 2.0 * math.pi * i / n
        o = overlap_fraction(r * math.cos(th), r * math.sin(th))
        if o > best_o:
            best_o, best_th = o, th
    return math.degrees(best_th) % 90.0


def _load_ringneg_config():
    import yaml
    cfg_path = REPO_ROOT / "configs" / "ringneg_resnet18_infonce_800x81.yaml"
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


class TestExactThresholds(unittest.TestCase):
    """The two exact radial thresholds and the falsified axis-aligned claims."""

    def test_160m_floor_allows_center_inside_at_diagonal(self):
        """The superseded claim (160 m floor keeps centers out) is false at 45°."""
        dx = dy = 160.0 / math.sqrt(2)  # (113.14, 113.14) m
        self.assertLess(abs(dx), HALF_M)
        self.assertLess(abs(dy), HALF_M)
        self.assertTrue(center_inside_patch(dx, dy))

    def test_center_outside_threshold_is_half_diagonal(self):
        # Just below 160*sqrt(2): some bearing puts the center strictly inside.
        r_below = CENTER_OUTSIDE_FLOOR_M - 0.01
        self.assertTrue(any(center_inside_patch(dx, dy) for dx, dy in bearing_sweep(r_below)))
        # At the threshold the diagonal center is exactly on the corner (boundary).
        dx = dy = CENTER_OUTSIDE_FLOOR_M / math.sqrt(2)
        self.assertAlmostEqual(dx, HALF_M, places=9)
        self.assertFalse(center_inside_patch(dx, dy))
        # Above the threshold: no bearing inside (fine sweep).
        r_above = CENTER_OUTSIDE_FLOOR_M + 0.01
        self.assertFalse(any(center_inside_patch(dx, dy) for dx, dy in bearing_sweep(r_above)))

    def test_320m_does_not_guarantee_zero_overlap(self):
        """Axis bearing: patches just touch (0%). Diagonal bearing: still ~8.6%."""
        self.assertEqual(overlap_fraction(320.0, 0.0), 0.0)
        diag = overlap_fraction(320.0 / math.sqrt(2), 320.0 / math.sqrt(2))
        self.assertAlmostEqual(diag, (1.0 - 1.0 / math.sqrt(2)) ** 2, places=12)
        self.assertGreater(diag, 0.08)

    def test_zero_overlap_threshold_is_full_diagonal(self):
        # Clearly below 320*sqrt(2): some bearing overlaps.
        self.assertGreater(worst_case_overlap(ZERO_OVERLAP_FLOOR_M - 5.0), 1e-6)
        # At and above the threshold: zero overlap for every bearing.
        self.assertLess(worst_case_overlap(ZERO_OVERLAP_FLOOR_M), 1e-9)
        self.assertEqual(worst_case_overlap(ZERO_OVERLAP_FLOOR_M + 1.0), 0.0)


class TestWorstCaseTable(unittest.TestCase):
    """Worst-case overlap over bearings matches the closed form; worst bearing switches."""

    def test_worst_case_matches_closed_form(self):
        for r in (10.0, 50.0, 100.0, 160.0, 200.0, 227.0, 265.06, 320.0, 400.0, 452.55):
            self.assertAlmostEqual(
                worst_case_overlap(r, n=8192), analytic_worst_overlap(r),
                places=6, msg=f"r={r} m")

    def test_reference_values(self):
        """Numbers quoted in docs/ring-negative-experiment.md §3.2."""
        self.assertAlmostEqual(analytic_worst_overlap(160.0), 0.50, places=9)
        self.assertAlmostEqual(analytic_worst_overlap(227.0), 0.290625, places=9)
        self.assertAlmostEqual(analytic_worst_overlap(320.0), 0.0857864, places=6)
        self.assertAlmostEqual(analytic_worst_overlap(400.0), 0.0134830, places=6)
        self.assertEqual(analytic_worst_overlap(452.55), 0.0)

    def test_worst_bearing_switches_at_crossover(self):
        # Below CROSSOVER_M (~265.06 m) the axis bearing (~0°) is worst;
        # above it the diagonal bearing (~45°) is worst.
        self.assertLessEqual(worst_bearing_folded_deg(200.0), 2.0)
        self.assertLessEqual(worst_bearing_folded_deg(227.0), 2.0)
        self.assertGreaterEqual(worst_bearing_folded_deg(320.0), 43.0)
        self.assertGreaterEqual(worst_bearing_folded_deg(400.0), 43.0)


class TestConfigDefaultGeometry(unittest.TestCase):
    """The shipped ringneg config matches the corrected geometry."""

    def test_floor_guarantees_center_outside_not_zero_overlap(self):
        cfg = _load_ringneg_config()
        floor = float(cfg["data"]["min_negative_distance_m"])
        # Hard guarantee: no negative center inside the 320 m patch, any bearing.
        self.assertGreaterEqual(floor, CENTER_OUTSIDE_FLOOR_M)
        # Zero overlap is explicitly NOT claimed (documented risk-based
        # allowance in docs/ring-negative-experiment.md §3.4): a zero-overlap
        # floor would be >= 452.55 m and would void the ablation.
        self.assertLess(floor, ZERO_OVERLAP_FLOOR_M)

    def test_rings_respect_floor_and_strategy(self):
        cfg = _load_ringneg_config()
        data = cfg["data"]
        self.assertEqual(data["negative_mining_strategy"], "ring")
        floor = float(data["min_negative_distance_m"])
        rings = [[float(lo), float(hi)] for lo, hi in data["ring_ranges_m"]]
        self.assertGreaterEqual(len(rings), 1)
        for lo, hi in rings:
            self.assertGreaterEqual(lo, floor - 1e-9, f"ring [{lo},{hi}] below floor {floor}")
            self.assertLess(lo, hi)


class TestSamplerCenterOutsideGuarantee(unittest.TestCase):
    """End-to-end: the dataset sampler with the shipped config never places a
    negative center strictly inside the positive 320 m patch (map-center label,
    where the bounds clamp cannot interfere)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        map_dir = self.root / "map"
        map_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(0)
        # 400x400 px at 5 m/px -> 2000 m x 2000 m map
        Image.fromarray(rng.integers(0, 255, (400, 400), dtype=np.uint8)).save(map_dir / "map.png")
        meta = {
            "bounds_metres": {"xmin": 0.0, "xmax": 2000.0, "ymin": 0.0, "ymax": 2000.0},
            "resolution_metres_per_pixel": {"x": RES, "y": RES},
        }
        (map_dir / "map_metadata.json").write_text(json.dumps(meta))
        pano_dir = self.root / "panoramas"
        pano_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(0, 255, (8, 16), dtype=np.uint8)).save(pano_dir / "00001.png")
        pd.DataFrame([("00001.png", 1000.0, 1000.0)],
                     columns=["panorama_id", "x", "y"]).to_csv(self.root / "labels.csv", index=False)
        self.lmap = LunarMap(map_dir)

    def tearDown(self):
        self.tmp.cleanup()

    def _make_ds(self, **kwargs):
        cfg = _load_ringneg_config()
        defaults = dict(
            pano_dir=self.root / "panoramas",
            labels_csv=self.root / "labels.csv",
            lunar_map=self.lmap,
            patch_size=PATCH_PX,
            downscale=1,
            hard_negatives=4,
            seed=42,
            negative_mining_strategy=cfg["data"]["negative_mining_strategy"],
            ring_ranges_m=cfg["data"]["ring_ranges_m"],
            min_negative_distance_m=float(cfg["data"]["min_negative_distance_m"]),
        )
        defaults.update(kwargs)
        return PanoMapPairDataset(**defaults)

    def test_no_center_inside_patch_over_many_samples(self):
        ds = self._make_ds()
        for _ in range(500):
            nx, ny = ds._negative_xy(1000.0, 1000.0)
            dx, dy = nx - 1000.0, ny - 1000.0
            self.assertFalse(
                center_inside_patch(dx, dy),
                f"negative center ({dx:.1f}, {dy:.1f}) m inside the 320 m positive patch")

    def test_samples_reach_diagonal_bearings(self):
        """The guarantee is exercised at the worst-case (diagonal) bearings too."""
        ds = self._make_ds()
        near_diagonal = 0
        for _ in range(500):
            nx, ny = ds._negative_xy(1000.0, 1000.0)
            dx, dy = nx - 1000.0, ny - 1000.0
            # Fold all four quadrants into [0, 90): diagonals -> ~45, axes -> ~0.
            bearing = math.degrees(math.atan2(dy, dx)) % 90.0
            if abs(bearing - 45.0) <= 5.0:
                near_diagonal += 1
        self.assertGreater(near_diagonal, 0, "no near-diagonal samples in 500 draws")


if __name__ == "__main__":
    unittest.main()
