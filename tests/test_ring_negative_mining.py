"""Deterministic tests for geography-aware ring negative mining in pair_dataset.py.

Covers:
- Ring range sampling: negatives fall within configured [min, max] meter ranges
- Round-robin distribution: negatives cycle through rings evenly
- Units: all distances in METERS (not pixels)
- Map bounds: negative centers stay inside valid map region
- min_negative_distance_m floor: enforced in both uniform and ring strategies
- Reproducibility: same seed -> identical negative positions
- Batch behavior: __getitem__ returns correct neg_patches shape with ring strategy
- Backward compatibility: default "uniform" strategy unchanged
- Invalid config: raises on bad ring ranges or unknown strategy

Run with the project venv:  .venv/Scripts/python.exe -m unittest tests.test_ring_negative_mining -v
"""

import json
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


class RingNegativeTestCase(unittest.TestCase):
    """Builds a large synthetic map (2000m x 2000m) for ring sampling tests."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        # 400x400 px at 5 m/px -> 2000m x 2000m map
        _write_map(self.root / "map", 400, 400, 0.0, 2000.0, 0.0, 2000.0)
        _write_panos(self.root / "panoramas", ["00001.png"])
        # center position: plenty of room in all directions
        _write_labels(self.root / "labels.csv", [("00001.png", 1000.0, 1000.0)])
        self.lmap = LunarMap(self.root / "map")

    def tearDown(self):
        self.tmp.cleanup()

    def _make_ds(self, **kwargs):
        defaults = dict(
            pano_dir=self.root / "panoramas",
            labels_csv=self.root / "labels.csv",
            lunar_map=self.lmap,
            patch_size=8,
            downscale=1,
            hard_negatives=4,
            seed=42,
        )
        defaults.update(kwargs)
        return PanoMapPairDataset(**defaults)


class TestRingRangeSampling(RingNegativeTestCase):
    """Negatives sampled with ring strategy fall within configured meter ranges."""

    def test_single_ring_distances_in_range(self):
        ds = self._make_ds(
            negative_mining_strategy="ring",
            ring_ranges_m=[[100.0, 200.0]],
        )
        for _ in range(50):
            nx, ny = ds._negative_xy(1000.0, 1000.0)
            dist = float(np.hypot(nx - 1000.0, ny - 1000.0))
            self.assertGreaterEqual(dist, 100.0 - 1e-6,
                                    f"distance {dist} below ring min 100m")
            self.assertLessEqual(dist, 200.0 + 1e-6,
                                 f"distance {dist} above ring max 200m")

    def test_multi_ring_distances_in_their_ranges(self):
        rings = [[10.0, 50.0], [50.0, 200.0], [200.0, 1000.0]]
        ds = self._make_ds(
            negative_mining_strategy="ring",
            ring_ranges_m=rings,
        )
        # Collect many samples and verify each falls in SOME ring
        for _ in range(100):
            nx, ny = ds._negative_xy(1000.0, 1000.0)
            dist = float(np.hypot(nx - 1000.0, ny - 1000.0))
            in_any_ring = any(lo - 1e-6 <= dist <= hi + 1e-6 for lo, hi in rings)
            self.assertTrue(in_any_ring,
                            f"distance {dist} not in any ring {rings}")

    def test_round_robin_distribution(self):
        """With 3 rings and 6 negatives, each ring gets exactly 2 samples."""
        rings = [[100.0, 150.0], [300.0, 350.0], [500.0, 550.0]]
        ds = self._make_ds(
            negative_mining_strategy="ring",
            ring_ranges_m=rings,
            hard_negatives=6,
        )
        # Reset counter for deterministic test
        ds._ring_counter = 0
        distances = []
        for _ in range(6):
            nx, ny = ds._negative_xy(1000.0, 1000.0)
            distances.append(float(np.hypot(nx - 1000.0, ny - 1000.0)))
        # Ring 0: [100,150], Ring 1: [300,350], Ring 2: [500,550]
        # Round-robin order: 0,1,2,0,1,2
        ring_counts = [0, 0, 0]
        for d in distances:
            for i, (lo, hi) in enumerate(rings):
                if lo - 1e-6 <= d <= hi + 1e-6:
                    ring_counts[i] += 1
                    break
        self.assertEqual(ring_counts, [2, 2, 2],
                         f"expected [2,2,2] round-robin, got {ring_counts} "
                         f"from distances {distances}")


class TestUnitsInMeters(RingNegativeTestCase):
    """All ring distances are in METERS, not pixels."""

    def test_ring_distances_are_meters_not_pixels(self):
        # Map is 400px = 2000m. A ring of [100, 200] in meters = [20, 40] in pixels.
        # If code confused units, distances would be ~5x off.
        ds = self._make_ds(
            negative_mining_strategy="ring",
            ring_ranges_m=[[100.0, 200.0]],
        )
        for _ in range(30):
            nx, ny = ds._negative_xy(1000.0, 1000.0)
            dist = float(np.hypot(nx - 1000.0, ny - 1000.0))
            # In meters: must be in [100, 200]
            self.assertGreaterEqual(dist, 100.0 - 1e-6)
            self.assertLessEqual(dist, 200.0 + 1e-6)
            # Sanity: if this were pixels, dist would be in [20, 40] "meters"
            # (since 100px * 5m/px = 500m, way outside [100,200])
            self.assertNotAlmostEqual(dist, dist / RES, places=0)


class TestMapBounds(RingNegativeTestCase):
    """Negative centers respect map bounds."""

    def test_negatives_inside_map_bounds(self):
        ds = self._make_ds(
            negative_mining_strategy="ring",
            ring_ranges_m=[[10.0, 50.0], [50.0, 200.0], [200.0, 1000.0]],
        )
        b = self.lmap.bounds
        # src_size for patch_size=8: ceil(8*1.5)=12, margin = 6*5 = 30m
        margin = (ds.src_size // 2) * RES
        for _ in range(50):
            nx, ny = ds._negative_xy(1000.0, 1000.0)
            self.assertGreaterEqual(nx, b["xmin"] + margin - 1e-6)
            self.assertLessEqual(nx, b["xmax"] - margin + 1e-6)
            self.assertGreaterEqual(ny, b["ymin"] + margin - 1e-6)
            self.assertLessEqual(ny, b["ymax"] - margin + 1e-6)

    def test_negatives_near_edge_clamped_inside(self):
        # Position near the map edge
        _write_labels(self.root / "labels.csv", [("00001.png", 50.0, 50.0)])
        ds = self._make_ds(
            negative_mining_strategy="ring",
            ring_ranges_m=[[500.0, 1000.0]],  # large ring near edge
        )
        b = self.lmap.bounds
        margin = (ds.src_size // 2) * RES
        for _ in range(30):
            nx, ny = ds._negative_xy(50.0, 50.0)
            # Must be clamped inside valid center range
            self.assertGreaterEqual(nx, b["xmin"] + margin - 1e-6)
            self.assertLessEqual(nx, b["xmax"] - margin + 1e-6)
            self.assertGreaterEqual(ny, b["ymin"] + margin - 1e-6)
            self.assertLessEqual(ny, b["ymax"] - margin + 1e-6)


class TestMinDistanceFloor(RingNegativeTestCase):
    """min_negative_distance_m floor is enforced in both strategies."""

    def test_floor_enforced_in_ring_strategy(self):
        ds = self._make_ds(
            negative_mining_strategy="ring",
            ring_ranges_m=[[10.0, 50.0]],  # ring starts at 10m
            min_negative_distance_m=30.0,   # floor at 30m
        )
        for _ in range(30):
            nx, ny = ds._negative_xy(1000.0, 1000.0)
            dist = float(np.hypot(nx - 1000.0, ny - 1000.0))
            self.assertGreaterEqual(dist, 30.0 - 1e-6,
                                    f"distance {dist} below floor 30m")
            self.assertLessEqual(dist, 50.0 + 1e-6)

    def test_floor_enforced_in_uniform_strategy(self):
        ds = self._make_ds(
            negative_mining_strategy="uniform",
            hard_negative_range=(10.0, 50.0),
            min_negative_distance_m=30.0,
        )
        for _ in range(30):
            nx, ny = ds._negative_xy(1000.0, 1000.0)
            dist = float(np.hypot(nx - 1000.0, ny - 1000.0))
            self.assertGreaterEqual(dist, 30.0 - 1e-6)
            self.assertLessEqual(dist, 50.0 + 1e-6)

    def test_zero_floor_is_noop(self):
        """Default floor of 0.0 doesn't change sampling."""
        ds = self._make_ds(
            negative_mining_strategy="ring",
            ring_ranges_m=[[10.0, 50.0]],
            min_negative_distance_m=0.0,
        )
        for _ in range(20):
            nx, ny = ds._negative_xy(1000.0, 1000.0)
            dist = float(np.hypot(nx - 1000.0, ny - 1000.0))
            self.assertGreaterEqual(dist, 10.0 - 1e-6)
            self.assertLessEqual(dist, 50.0 + 1e-6)


class TestReproducibility(RingNegativeTestCase):
    """Same seed produces identical negative positions."""

    def test_same_seed_same_positions(self):
        kwargs = dict(
            negative_mining_strategy="ring",
            ring_ranges_m=[[10.0, 50.0], [50.0, 200.0], [200.0, 1000.0]],
            hard_negatives=6,
            seed=123,
        )
        ds1 = self._make_ds(**kwargs)
        ds2 = self._make_ds(**kwargs)
        positions1 = [ds1._negative_xy(1000.0, 1000.0) for _ in range(20)]
        positions2 = [ds2._negative_xy(1000.0, 1000.0) for _ in range(20)]
        for (x1, y1), (x2, y2) in zip(positions1, positions2):
            self.assertAlmostEqual(x1, x2, places=10)
            self.assertAlmostEqual(y1, y2, places=10)

    def test_different_seed_different_positions(self):
        base = dict(
            negative_mining_strategy="ring",
            ring_ranges_m=[[10.0, 50.0], [50.0, 200.0], [200.0, 1000.0]],
        )
        ds1 = self._make_ds(**base, seed=1)
        ds2 = self._make_ds(**base, seed=2)
        pos1 = [ds1._negative_xy(1000.0, 1000.0) for _ in range(10)]
        pos2 = [ds2._negative_xy(1000.0, 1000.0) for _ in range(10)]
        # At least some positions should differ
        any_diff = any(
            abs(x1 - x2) > 1e-6 or abs(y1 - y2) > 1e-6
            for (x1, y1), (x2, y2) in zip(pos1, pos2)
        )
        self.assertTrue(any_diff, "different seeds produced identical positions")


class TestBatchBehavior(RingNegativeTestCase):
    """__getitem__ returns correct shapes with ring strategy."""

    def test_getitem_returns_neg_patches_with_ring_strategy(self):
        ds = self._make_ds(
            negative_mining_strategy="ring",
            ring_ranges_m=[[10.0, 50.0], [50.0, 200.0], [200.0, 1000.0]],
            hard_negatives=4,
        )
        item = ds[0]
        self.assertIn("neg_patches", item)
        self.assertEqual(tuple(item["neg_patches"].shape), (4, 1, 8, 8))
        self.assertIn("pano", item)
        self.assertIn("patch", item)
        self.assertIn("xy", item)

    def test_getitem_no_negatives_when_hard_negatives_zero(self):
        ds = self._make_ds(
            negative_mining_strategy="ring",
            ring_ranges_m=[[10.0, 50.0]],
            hard_negatives=0,
        )
        item = ds[0]
        self.assertNotIn("neg_patches", item)


class TestBackwardCompatibility(RingNegativeTestCase):
    """Default 'uniform' strategy is unchanged from original behavior."""

    def test_uniform_strategy_default(self):
        # No negative_mining_strategy specified -> defaults to "uniform"
        ds = self._make_ds(hard_negative_range=(100.0, 400.0))
        self.assertEqual(ds.negative_mining_strategy, "uniform")
        for _ in range(30):
            nx, ny = ds._negative_xy(1000.0, 1000.0)
            dist = float(np.hypot(nx - 1000.0, ny - 1000.0))
            self.assertGreaterEqual(dist, 100.0 - 1e-6)
            self.assertLessEqual(dist, 400.0 + 1e-6)

    def test_uniform_explicit(self):
        ds = self._make_ds(
            negative_mining_strategy="uniform",
            hard_negative_range=(100.0, 400.0),
        )
        for _ in range(30):
            nx, ny = ds._negative_xy(1000.0, 1000.0)
            dist = float(np.hypot(nx - 1000.0, ny - 1000.0))
            self.assertGreaterEqual(dist, 100.0 - 1e-6)
            self.assertLessEqual(dist, 400.0 + 1e-6)


class TestInvalidConfig(RingNegativeTestCase):
    """Invalid configurations raise clear errors."""

    def test_ring_strategy_requires_ring_ranges(self):
        with self.assertRaises(ValueError):
            self._make_ds(negative_mining_strategy="ring", ring_ranges_m=None)

    def test_ring_strategy_requires_nonempty_ring_ranges(self):
        with self.assertRaises(ValueError):
            self._make_ds(negative_mining_strategy="ring", ring_ranges_m=[])

    def test_invalid_ring_range_negative(self):
        with self.assertRaises(ValueError):
            self._make_ds(
                negative_mining_strategy="ring",
                ring_ranges_m=[[-10.0, 50.0]],
            )

    def test_invalid_ring_range_inverted(self):
        with self.assertRaises(ValueError):
            self._make_ds(
                negative_mining_strategy="ring",
                ring_ranges_m=[[100.0, 50.0]],  # min > max
            )

    def test_invalid_ring_range_equal(self):
        with self.assertRaises(ValueError):
            self._make_ds(
                negative_mining_strategy="ring",
                ring_ranges_m=[[50.0, 50.0]],  # min == max
            )

    def test_unknown_strategy(self):
        with self.assertRaises(ValueError):
            self._make_ds(negative_mining_strategy="bogus")


if __name__ == "__main__":
    unittest.main()
