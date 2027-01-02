"""Unit tests for polar_geometry module using synthetic scenes with known answers.

Run with: .venv/Scripts/python.exe -m unittest tests.test_polar_geometry -v
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from polar_geometry import (
    bearing_to_column,
    column_to_bearing,
    bearing_to_map_dir,
    depression_to_distance,
    distance_to_depression,
    estimate_vfov_from_aspect,
    row_to_depression_hypothesis,
    depression_to_row_hypothesis,
    PolarSamplingConfig,
    sample_polar_map,
    sample_polar_map_bilinear,
    extract_pano_bearing_profiles,
    extract_pano_profiles_direct,
    census_transform_1d,
    census_distance_1d,
    ncc_1d,
    ncc_1d_shifted,
    match_bearing_profiles,
    match_bearing_profiles_raw,
    score_candidates,
    refine_local,
    penalty,
    evaluate_oracle_local,
    evaluate_end_to_end,
    summarize_eval_results,
    CAMERA_HEIGHT_M,
    MAP_RESOLUTION_M_PER_PX,
)


# ---------------------------------------------------------------------------
# Coordinate convention tests
# ---------------------------------------------------------------------------

class TestBearingColumnConventions(unittest.TestCase):
    """Verify bearing↔column mapping matches official convention."""

    def test_center_column_is_north(self):
        # Center column = 0° (North)
        W = 6965
        c = bearing_to_column(0.0, W)
        self.assertAlmostEqual(c, W / 2, places=1)

    def test_left_quarter_is_90_deg(self):
        # Left quarter = 90° (East in compass, but leftward in pano)
        W = 6965
        c = bearing_to_column(90.0, W)
        self.assertAlmostEqual(c, W * 0.25, places=1)

    def test_edges_are_180_deg(self):
        W = 6965
        c = bearing_to_column(180.0, W)
        # 180° maps to column 0 (or W, same thing mod W)
        self.assertTrue(abs(c - 0.0) < 1.0 or abs(c - W) < 1.0)

    def test_right_three_quarter_is_270_deg(self):
        W = 6965
        c = bearing_to_column(270.0, W)
        self.assertAlmostEqual(c, W * 0.75, places=1)

    def test_roundtrip(self):
        W = 800
        for bearing in [0, 45, 90, 135, 180, 225, 270, 315]:
            c = bearing_to_column(bearing, W)
            b = column_to_bearing(c, W)
            self.assertAlmostEqual(b, bearing, places=3)

    def test_map_direction_north_is_up(self):
        dx, dy = bearing_to_map_dir(0.0)
        self.assertAlmostEqual(dx, 0.0, places=5)
        self.assertAlmostEqual(dy, 1.0, places=5)

    def test_map_direction_east_is_left(self):
        # 90° bearing = East = -X direction (left in image coords)
        dx, dy = bearing_to_map_dir(90.0)
        self.assertAlmostEqual(dx, -1.0, places=5)
        self.assertAlmostEqual(dy, 0.0, places=5)

    def test_map_direction_south_is_down(self):
        dx, dy = bearing_to_map_dir(180.0)
        self.assertAlmostEqual(dx, 0.0, places=5)
        self.assertAlmostEqual(dy, -1.0, places=5)

    def test_map_direction_west_is_right(self):
        dx, dy = bearing_to_map_dir(270.0)
        self.assertAlmostEqual(dx, 1.0, places=5)
        self.assertAlmostEqual(dy, 0.0, places=5)


# ---------------------------------------------------------------------------
# Depression ↔ distance tests (flat terrain)
# ---------------------------------------------------------------------------

class TestDepressionDistance(unittest.TestCase):
    """Verify flat-terrain depression angle ↔ distance mapping."""

    def test_horizon_is_infinite(self):
        d = depression_to_distance(0.0)
        self.assertEqual(d, float("inf"))

    def test_45_deg_gives_camera_height(self):
        d = depression_to_distance(45.0)
        self.assertAlmostEqual(d, CAMERA_HEIGHT_M, places=3)

    def test_small_angle_gives_large_distance(self):
        d = depression_to_distance(1.0)
        self.assertGreater(d, 100.0)

    def test_roundtrip(self):
        for dist in [10.0, 50.0, 100.0, 200.0]:
            dep = distance_to_depression(dist)
            d2 = depression_to_distance(dep)
            self.assertAlmostEqual(d2, dist, places=3)

    def test_known_values_from_report(self):
        # From first-principles report Table 1.1:
        # row 400 → -2.43° → 59m; row 500 → -7.60° → 18.7m
        # These are hypotheses to verify, not established facts.
        d_59m = depression_to_distance(2.43)
        self.assertAlmostEqual(d_59m, 59.0, delta=2.0)
        d_18m = depression_to_distance(7.60)
        self.assertAlmostEqual(d_18m, 18.7, delta=1.0)


# ---------------------------------------------------------------------------
# vFOV hypothesis tests
# ---------------------------------------------------------------------------

class TestVFovHypothesis(unittest.TestCase):
    """Test the vFOV-from-aspect-ratio hypothesis (NOT established fact)."""

    def test_full_res_vfov(self):
        vfov = estimate_vfov_from_aspect(6965, 706)
        self.assertAlmostEqual(vfov, 36.5, delta=0.1)

    def test_cache_vfov(self):
        # 800×81 has different aspect ratio than full res!
        # 81/800 = 0.10125 vs 706/6965 = 0.10137 -- very close but not identical
        vfov = estimate_vfov_from_aspect(800, 81)
        self.assertAlmostEqual(vfov, 36.45, delta=0.1)

    def test_row_depression_roundtrip(self):
        H, W = 706, 6965
        horizon = H / 2
        for row in [400, 450, 500, 600]:
            dep = row_to_depression_hypothesis(row, H, W, horizon)
            row2 = depression_to_row_hypothesis(dep, H, W, horizon)
            self.assertAlmostEqual(row2, row, places=3)


# ---------------------------------------------------------------------------
# Polar map sampling tests
# ---------------------------------------------------------------------------

class TestPolarMapSampling(unittest.TestCase):
    """Test polar map sampling with synthetic maps."""

    def setUp(self):
        # Create a 100×100 synthetic map with a known pattern
        # Bright cross at center, dark elsewhere
        self.map_size = 100
        self.map_img = np.zeros((self.map_size, self.map_size), dtype=np.uint8)
        center = self.map_size // 2
        # Bright horizontal line (East-West)
        self.map_img[center, :] = 200
        # Bright vertical line (North-South)
        self.map_img[:, center] = 200
        # Extra bright spot to the North
        self.map_img[center - 10, center] = 255

        self.xmin = 0.0
        self.ymax = float(self.map_size * MAP_RESOLUTION_M_PER_PX)
        self.resolution = MAP_RESOLUTION_M_PER_PX

    def test_sample_at_center_north_direction(self):
        config = PolarSamplingConfig(
            n_bearings=4,  # 0°, 90°, 180°, 270°
            n_distances=10,
            min_distance_m=5.0,
            max_distance_m=50.0,
            log_spacing=False,
        )
        center_col = self.map_size / 2 - 0.5
        center_row = self.map_size / 2 - 0.5

        result = sample_polar_map(
            self.map_img, center_col, center_row, config,
            self.xmin, self.ymax, self.resolution,
        )

        self.assertEqual(result.shape, (4, 10))
        # Bearing 0° (North) should hit the bright vertical line
        # The vertical line is at column=center, and North is -row direction
        # So sampling North from center should stay on the bright line
        north_profile = result[0]  # bearing 0°
        self.assertGreater(north_profile.max(), 100.0)

    def test_bilinear_sampling_smooth(self):
        config = PolarSamplingConfig(
            n_bearings=8,
            n_distances=16,
            min_distance_m=5.0,
            max_distance_m=100.0,
        )
        center_col = self.map_size / 2 - 0.5
        center_row = self.map_size / 2 - 0.5

        result = sample_polar_map_bilinear(
            self.map_img, center_col, center_row, config,
            self.xmin, self.ymax, self.resolution,
        )
        self.assertEqual(result.shape, (8, 16))
        # Bilinear should produce smoother transitions than nearest
        self.assertTrue(np.all(result >= 0))

    def test_out_of_bounds_is_zero(self):
        config = PolarSamplingConfig(
            n_bearings=4,
            n_distances=5,
            min_distance_m=5.0,
            max_distance_m=5000.0,  # way out of bounds
        )
        result = sample_polar_map(
            self.map_img, 0, 0, config,
            self.xmin, self.ymax, self.resolution,
        )
        # Most samples should be out of bounds (zero)
        self.assertGreater(np.mean(result == 0), 0.5)


# ---------------------------------------------------------------------------
# Pano profile extraction tests
# ---------------------------------------------------------------------------

class TestPanoProfileExtraction(unittest.TestCase):
    """Test pano bearing-profile extraction with synthetic panos."""

    def setUp(self):
        self.pano_width = 800
        self.pano_height = 81
        # Create a synthetic pano with a bright vertical stripe at column 200
        self.pano = np.zeros((self.pano_height, self.pano_width), dtype=np.uint8)
        self.pano[:, 200] = 255
        # Another stripe at column 600
        self.pano[:, 600] = 128

    def test_extract_profiles_direct(self):
        profiles = extract_pano_profiles_direct(self.pano, 360, self.pano_width)
        self.assertEqual(profiles.shape, (360, self.pano_height))

        # Find which bearing bin corresponds to column 200
        # column 200 in 800-wide pano: bearing = (0.5 - 200/800) * 360 = (0.5 - 0.25) * 360 = 90°
        # bearing 90° → bin index 90 (since bins are 0, 1, 2, ..., 359)
        # Actually bins are linspace(0, 360, 360, endpoint=False) = [0, 1, 2, ..., 359]
        # bearing 90 → bin 90
        col_200_bearing = column_to_bearing(200, self.pano_width)
        bin_idx = int(col_200_bearing)  # ~90
        # The profile at this bin should be bright (255)
        self.assertGreater(profiles[bin_idx].mean(), 200.0)

    def test_extract_bearing_profiles_distance_binned(self):
        config = PolarSamplingConfig(
            n_bearings=360,
            n_distances=32,
            min_distance_m=7.5,
            max_distance_m=320.0,
        )
        profiles = extract_pano_bearing_profiles(
            self.pano, config, self.pano_width, self.pano_height,
        )
        self.assertEqual(profiles.shape, (360, 32))


# ---------------------------------------------------------------------------
# Census transform tests
# ---------------------------------------------------------------------------

class TestCensusTransform(unittest.TestCase):
    """Test Census transform for illumination invariance."""

    def test_census_1d_basic(self):
        # Monotonically increasing signal
        profile = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=np.float32)
        census = census_transform_1d(profile, window=5)
        self.assertEqual(len(census), len(profile))

    def test_census_invariant_to_brightness_scale(self):
        # Census should be invariant to monotonic brightness changes
        profile1 = np.array([10, 20, 15, 30, 25], dtype=np.float32)
        profile2 = profile1 * 2.0 + 5.0  # brighter
        c1 = census_transform_1d(profile1, window=3)
        c2 = census_transform_1d(profile2, window=3)
        # Interior points should have same census pattern
        np.testing.assert_array_equal(c1[1:-1], c2[1:-1])

    def test_census_distance_identical(self):
        profile = np.random.default_rng(0).random(20).astype(np.float32)
        c = census_transform_1d(profile)
        dist = census_distance_1d(c, c)
        np.testing.assert_array_equal(dist, np.zeros(20))

    def test_census_distance_different(self):
        p1 = np.array([1, 2, 3, 4, 5], dtype=np.float32)
        p2 = np.array([5, 4, 3, 2, 1], dtype=np.float32)  # reversed
        c1 = census_transform_1d(p1)
        c2 = census_transform_1d(p2)
        dist = census_distance_1d(c1, c2)
        self.assertGreater(dist.sum(), 0)


# ---------------------------------------------------------------------------
# NCC tests
# ---------------------------------------------------------------------------

class TestNCC(unittest.TestCase):
    """Test normalized cross-correlation."""

    def test_ncc_identical(self):
        a = np.random.default_rng(0).random(50)
        score = ncc_1d(a, a)
        self.assertAlmostEqual(score, 1.0, places=5)

    def test_ncc_inverted(self):
        a = np.random.default_rng(0).random(50)
        score = ncc_1d(a, -a)
        self.assertAlmostEqual(score, -1.0, places=5)

    def test_ncc_uncorrelated(self):
        rng = np.random.default_rng(42)
        a = rng.random(100)
        b = rng.random(100)
        score = ncc_1d(a, b)
        self.assertLess(abs(score), 0.3)

    def test_ncc_shifted_finds_peak(self):
        # Create a signal with a distinctive peak
        a = np.zeros(30)
        a[10:15] = [1, 2, 3, 2, 1]
        # b is a shifted version (shifted right by 5)
        b = np.zeros(40)
        b[15:20] = [1, 2, 3, 2, 1]
        shifts, scores = ncc_1d_shifted(a, b, max_shift=10)
        best_idx = np.argmax(scores)
        self.assertEqual(shifts[best_idx], 5)


# ---------------------------------------------------------------------------
# Profile matching tests
# ---------------------------------------------------------------------------

class TestProfileMatching(unittest.TestCase):
    """Test bearing-profile matching with synthetic data."""

    def test_match_identical_profiles(self):
        rng = np.random.default_rng(0)
        profiles = rng.random((36, 32)).astype(np.float32)
        result = match_bearing_profiles(profiles, profiles, method="ncc")
        self.assertAlmostEqual(result.score, 1.0, places=3)

    def test_match_inverted_profiles(self):
        rng = np.random.default_rng(0)
        p1 = rng.random((36, 32)).astype(np.float32)
        p2 = 1.0 - p1  # inverted brightness
        result = match_bearing_profiles(p1, p2, method="ncc")
        self.assertLess(result.score, 0.0)

    def test_census_matching_robust_to_scale(self):
        rng = np.random.default_rng(0)
        p1 = rng.random((36, 32)).astype(np.float32) * 100
        p2 = p1 * 0.5 + 30  # darker but same pattern
        result = match_bearing_profiles(p1, p2, method="census")
        # Census should give high score despite brightness difference
        self.assertGreater(result.score, 0.5)


# ---------------------------------------------------------------------------
# Synthetic end-to-end scene test
# ---------------------------------------------------------------------------

class TestSyntheticScene(unittest.TestCase):
    """Full pipeline test on a synthetic scene with known ground truth."""

    def setUp(self):
        """Create a synthetic world: a map with distinctive structured features
        (ridges, spots) and a pano rendered from a known position (flat terrain)."""
        self.resolution = 5.0  # m/px
        self.map_h, self.map_w = 200, 200  # 1km × 1km
        self.xmin = 0.0
        self.ymax = float(self.map_h * self.resolution)

        # Create a map with structured features (not pure random noise)
        # Base: smooth gradient + structured features that create distinctive
        # bearing profiles from different positions
        rng = np.random.default_rng(42)
        self.map_img = np.zeros((self.map_h, self.map_w), dtype=np.uint8)

        # Add a smooth background gradient
        y_grad = np.linspace(50, 150, self.map_h)[:, np.newaxis]
        x_grad = np.linspace(30, 80, self.map_w)[np.newaxis, :]
        self.map_img = (y_grad + x_grad).astype(np.uint8)

        # Add distinctive "crater-like" features: bright rim + dark center
        def add_crater(cx, cy, radius, rim_brightness=255, center_brightness=30):
            for dy in range(-radius - 2, radius + 3):
                for dx in range(-radius - 2, radius + 3):
                    r = math.sqrt(dx * dx + dy * dy)
                    x, y = cx + dx, cy + dy
                    if 0 <= x < self.map_w and 0 <= y < self.map_h:
                        if abs(r - radius) < 1.5:
                            self.map_img[y, x] = rim_brightness
                        elif r < radius - 1.5:
                            self.map_img[y, x] = center_brightness

        # Place craters at asymmetric positions for distinctiveness
        add_crater(40, 60, 8, 255, 20)
        add_crater(160, 40, 12, 230, 40)
        add_crater(60, 160, 6, 255, 10)
        add_crater(140, 140, 10, 200, 60)
        add_crater(100, 100, 15, 240, 30)

        # Add a ridge (linear feature)
        for i in range(30, 170):
            self.map_img[80, i] = min(255, self.map_img[80, i] + 80)
            self.map_img[81, i] = min(255, self.map_img[81, i] + 60)

        # True camera position (in meters)
        self.true_x = 500.0  # center of map
        self.true_y = 500.0
        self.true_col = (self.true_x - self.xmin) / self.resolution - 0.5
        self.true_row = (self.ymax - self.true_y) / self.resolution - 0.5

        # Pano dimensions (use cache size for speed)
        self.pano_width = 800
        self.pano_height = 81
        self.horizon_row = self.pano_height / 2.0

        # Render a synthetic pano from the true position (flat terrain)
        self.pano = self._render_synthetic_pano()

    def _render_synthetic_pano(self) -> np.ndarray:
        """Render a synthetic pano by sampling the map along each bearing.

        For each pano column (bearing), for each pano row (depression angle),
        compute the ground distance and sample the map at that bearing/distance.
        """
        pano = np.zeros((self.pano_height, self.pano_width), dtype=np.uint8)
        vfov = estimate_vfov_from_aspect(self.pano_width, self.pano_height)
        deg_per_row = vfov / self.pano_height

        for col in range(self.pano_width):
            bearing = column_to_bearing(col, self.pano_width)
            dx, dy = bearing_to_map_dir(bearing)

            for row in range(self.pano_height):
                dep_deg = (row - self.horizon_row) * deg_per_row
                if dep_deg <= 0:
                    # Sky (above horizon)
                    pano[row, col] = 0
                    continue

                dist = depression_to_distance(dep_deg)
                if dist > 500.0:  # beyond map
                    pano[row, col] = 0
                    continue

                # Sample map at this bearing/distance from true position
                px_m = self.true_x + dist * dx
                py_m = self.true_y + dist * dy
                mc = int((px_m - self.xmin) / self.resolution)
                mr = int((self.ymax - py_m) / self.resolution)

                if 0 <= mc < self.map_w and 0 <= mr < self.map_h:
                    pano[row, col] = self.map_img[mr, mc]

        return pano

    def test_oracle_local_recovers_true_position(self):
        """ORACLE-LOCAL: search near true position, should find it."""
        config = PolarSamplingConfig(
            n_bearings=72,  # 5° resolution for speed
            n_distances=32,
            min_distance_m=10.0,
            max_distance_m=200.0,
        )

        result = evaluate_oracle_local(
            self.map_img, self.pano,
            self.true_x, self.true_y,
            config,
            self.xmin, self.ymax, self.resolution,
            self.pano_width, self.pano_height,
            oracle_radius_m=100.0,
            coarse_stride_px=2,
            method="ncc",
            horizon_row=self.horizon_row,
        )

        # Should localize within 20m (4 map pixels) on this synthetic scene
        self.assertLess(result.error_m, 20.0,
                        f"Oracle-local error {result.error_m:.1f}m exceeds 20m threshold")

    def test_end_to_end_finds_approximate_position(self):
        """END-TO-END: coarse grid over full map, should find approximate position.

        On a structured synthetic map, end-to-end should localize reasonably well.
        This tests the full pipeline mechanics (coarse grid → top-K → refine).
        """
        config = PolarSamplingConfig(
            n_bearings=72,  # 5° resolution
            n_distances=32,
            min_distance_m=10.0,
            max_distance_m=200.0,
        )

        result = evaluate_end_to_end(
            self.map_img, self.pano,
            self.true_x, self.true_y,
            config,
            self.xmin, self.ymax, self.resolution,
            self.pano_width, self.pano_height,
            self.map_w, self.map_h,
            coarse_stride_px=4,
            top_k=10,
            method="ncc",
            horizon_row=self.horizon_row,
        )

        # On a 1km×1km structured synthetic map, end-to-end should get within 150m
        self.assertLess(result.error_m, 150.0,
                        f"End-to-end error {result.error_m:.1f}m exceeds 150m threshold")

    def test_penalty_function(self):
        """Verify official penalty function."""
        self.assertEqual(penalty(0.0), 0.0)
        self.assertEqual(penalty(5.0), 0.0)
        self.assertEqual(penalty(100.0), 1.0)
        self.assertEqual(penalty(500.0), 1.0)
        # Mid-range should be between 0 and 1
        p = penalty(50.0)
        self.assertGreater(p, 0.0)
        self.assertLess(p, 1.0)

    def test_summarize_results(self):
        """Test result summarization."""
        from polar_geometry import EvalResult
        results = [
            EvalResult("p1", 0, 0, 3, 4, 5.0, 0.0, "oracle-local", 0.9),
            EvalResult("p2", 0, 0, 30, 40, 50.0, 0.5, "oracle-local", 0.7),
            EvalResult("p3", 0, 0, 300, 400, 500.0, 1.0, "oracle-local", 0.3),
        ]
        summary = summarize_eval_results(results)
        self.assertEqual(summary["n"], 3)
        self.assertEqual(summary["mode"], "oracle-local")
        self.assertAlmostEqual(summary["median_error_m"], 50.0)
        self.assertAlmostEqual(summary["frac_within_5m"], 1.0 / 3.0)
        self.assertAlmostEqual(summary["frac_within_100m"], 2.0 / 3.0)


# ---------------------------------------------------------------------------
# Distance bin tests
# ---------------------------------------------------------------------------

class TestDistanceBins(unittest.TestCase):
    """Test polar sampling distance bin generation."""

    def test_log_spacing(self):
        config = PolarSamplingConfig(
            n_distances=10,
            min_distance_m=10.0,
            max_distance_m=1000.0,
            log_spacing=True,
        )
        bins = config.distance_bins_m()
        self.assertEqual(len(bins), 10)
        self.assertAlmostEqual(bins[0], 10.0)
        self.assertAlmostEqual(bins[-1], 1000.0)
        # Log spacing: ratio between consecutive bins is constant
        ratios = bins[1:] / bins[:-1]
        np.testing.assert_array_almost_equal(ratios, np.full(9, ratios[0]))

    def test_linear_spacing(self):
        config = PolarSamplingConfig(
            n_distances=10,
            min_distance_m=10.0,
            max_distance_m=100.0,
            log_spacing=False,
        )
        bins = config.distance_bins_m()
        self.assertEqual(len(bins), 10)
        self.assertAlmostEqual(bins[0], 10.0)
        self.assertAlmostEqual(bins[-1], 100.0)
        # Linear spacing: difference between consecutive bins is constant
        diffs = np.diff(bins)
        np.testing.assert_array_almost_equal(diffs, np.full(9, diffs[0]))

    def test_bearing_bins(self):
        config = PolarSamplingConfig(n_bearings=360)
        bins = config.bearing_bins_deg()
        self.assertEqual(len(bins), 360)
        self.assertAlmostEqual(bins[0], 0.0)
        self.assertAlmostEqual(bins[1], 1.0)
        self.assertAlmostEqual(bins[-1], 359.0)


# ---------------------------------------------------------------------------
# Candidate scoring and refinement tests
# ---------------------------------------------------------------------------

class TestCandidateScoring(unittest.TestCase):
    """Test candidate scoring and local refinement."""

    def setUp(self):
        self.resolution = 5.0
        self.map_h, self.map_w = 100, 100
        self.xmin = 0.0
        self.ymax = float(self.map_h * self.resolution)

        rng = np.random.default_rng(123)
        self.map_img = (rng.random((self.map_h, self.map_w)) * 200).astype(np.uint8)

        self.pano_width = 800
        self.pano_height = 81
        self.pano = (rng.random((self.pano_height, self.pano_width)) * 200).astype(np.uint8)

        self.config = PolarSamplingConfig(
            n_bearings=36,
            n_distances=16,
            min_distance_m=10.0,
            max_distance_m=100.0,
        )

    def test_score_candidates_returns_sorted(self):
        pano_raw = extract_pano_profiles_direct(self.pano, self.config.n_bearings, self.pano_width)

        cols = np.array([10.0, 30.0, 50.0, 70.0])
        rows = np.array([10.0, 30.0, 50.0, 70.0])

        scores = score_candidates(
            self.map_img, pano_raw, cols, rows, self.config,
            self.xmin, self.ymax, self.resolution,
            self.pano_height, self.pano_width,
        )

        self.assertEqual(len(scores), 4)
        # Should be sorted by score descending
        for i in range(len(scores) - 1):
            self.assertGreaterEqual(scores[i].score, scores[i + 1].score)

    def test_refine_local_returns_candidate(self):
        pano_raw = extract_pano_profiles_direct(self.pano, self.config.n_bearings, self.pano_width)

        result = refine_local(
            self.map_img, pano_raw, 50.0, 50.0, self.config,
            self.xmin, self.ymax, self.resolution,
            self.pano_height, self.pano_width,
            search_radius_px=2,
            step_px=1.0,
        )

        self.assertIsNotNone(result)
        self.assertTrue(hasattr(result, "x_m"))
        self.assertTrue(hasattr(result, "y_m"))
        self.assertTrue(hasattr(result, "score"))


if __name__ == "__main__":
    unittest.main()
