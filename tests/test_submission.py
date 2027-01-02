"""Unit tests for src/submission.py — official JSON submission writer/validator.

Covers (per task requirements):
- golden example (known-good submission passes, byte-deterministic write)
- coordinate round-trips (meters -> pixel -> meters on real map metadata)
- missing / extra / duplicate IDs
- NaN / inf coordinates
- out-of-bounds points (using verified test map bounds)
- malformed JSON

Run:  python -m unittest tests.test_submission -v
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from submission import (  # noqa: E402
    EXPECTED_TEST_PANORAMAS,
    SubmissionValidationError,
    build_submission,
    check_bounds,
    coordinate_roundtrip_check,
    expected_test_ids,
    format_validation_report,
    validate_submission,
    write_submission,
)

# Verified test map bounds (test_map_metadata.json, ROI4, fetched 2027-01-02)
TEST_BOUNDS = {"xmin": -5310.0, "xmax": 5370.0, "ymin": -26990.0, "ymax": 26980.0}
# Verified train map bounds (train_map_metadata.json, ROI3)
TRAIN_BOUNDS = {"xmin": -3990.0, "xmax": 3980.0, "ymin": -9855.0, "ymax": 9855.0}


def _tiny_ids(n=3):
    return [f"{i:05d}.png" for i in range(1, n + 1)]


def _good_submission(ids):
    return {pid: {"x": 0.0, "y": 0.0} for pid in ids}


class TestGoldenExample(unittest.TestCase):
    """A known-good small submission validates cleanly and writes deterministically."""

    def test_golden_dict_validates(self):
        ids = _tiny_ids(3)
        sub = {
            "00001.png": {"x": -5307.5, "y": 26977.5},
            "00002.png": {"x": 30.0, "y": -5.0},
            "00003.png": {"x": 5367.5, "y": -26987.5},
        }
        issues = validate_submission(sub, ids, bounds=TEST_BOUNDS)
        self.assertEqual(issues, [])

    def test_golden_json_string_validates(self):
        ids = _tiny_ids(2)
        text = json.dumps({
            "00001.png": {"x": 1.5, "y": -2.5},
            "00002.png": {"x": 3.5, "y": -4.5},
        })
        issues = validate_submission(text, ids, bounds=TEST_BOUNDS)
        self.assertEqual(issues, [])

    def test_write_is_byte_deterministic(self):
        ids = _tiny_ids(3)
        sub = _good_submission(ids)
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "a.json"
            p2 = Path(tmp) / "b.json"
            write_submission(sub, p1)
            write_submission(dict(reversed(list(sub.items()))), p2)  # different insertion order
            self.assertEqual(p1.read_bytes(), p2.read_bytes())

    def test_write_then_validate_roundtrip(self):
        ids = _tiny_ids(4)
        sub = {pid: {"x": float(i), "y": float(-i)} for i, pid in enumerate(ids)}
        with tempfile.TemporaryDirectory() as tmp:
            p = write_submission(sub, Path(tmp) / "sub.json")
            issues = validate_submission(p, ids, bounds=TEST_BOUNDS)
            self.assertEqual(issues, [])

    def test_build_submission_golden(self):
        ids = _tiny_ids(2)
        preds = {"00001.png": (10.0, 20.0), "00002.png": (-30.0, 40.0)}
        sub = build_submission(preds, ids)
        self.assertEqual(sub["00001.png"], {"x": 10.0, "y": 20.0})
        self.assertEqual(sub["00002.png"], {"x": -30.0, "y": 40.0})
        self.assertEqual(list(sub.keys()), ids)  # expected order preserved

    def test_official_format_shape(self):
        """Top level is one JSON object mapping ID -> {'x': float, 'y': float}."""
        ids = _tiny_ids(1)
        sub = build_submission({"00001.png": (1.25, -2.5)}, ids)
        text = json.dumps(sub)
        parsed = json.loads(text)
        self.assertIsInstance(parsed, dict)
        self.assertEqual(set(parsed["00001.png"].keys()), {"x", "y"})
        self.assertIsInstance(parsed["00001.png"]["x"], float)
        self.assertIsInstance(parsed["00001.png"]["y"], float)


class TestCoordinateRoundTrips(unittest.TestCase):
    """meters -> pixel -> meters must round-trip on the real map geometries."""

    class _FakeMap:
        """Minimal LunarMap stand-in using the verified metadata formulas."""

        def __init__(self, bounds, res=5.0):
            self.bounds = bounds
            self.resolution = res

        def meters_to_pixel(self, x_m, y_m):
            col = (x_m - self.bounds["xmin"]) / self.resolution - 0.5
            row = (self.bounds["ymax"] - y_m) / self.resolution - 0.5
            return col, row

        def pixel_to_meters(self, col, row):
            x_m = self.bounds["xmin"] + (col + 0.5) * self.resolution
            y_m = self.bounds["ymax"] - (row + 0.5) * self.resolution
            return x_m, y_m

    def test_test_map_roundtrip_exact(self):
        lmap = self._FakeMap(TEST_BOUNDS)
        # corner pixel centres
        for col, row in [(0, 0), (2135, 0), (0, 10793), (2135, 10793), (1067, 5397)]:
            x, y = lmap.pixel_to_meters(col, row)
            c2, r2 = lmap.meters_to_pixel(x, y)
            self.assertAlmostEqual(c2, col, places=9)
            self.assertAlmostEqual(r2, row, places=9)

    def test_test_map_formula_matches_metadata(self):
        """x=-5310+(col+0.5)*5, y=26980-(row+0.5)*5 — the documented test transform."""
        lmap = self._FakeMap(TEST_BOUNDS)
        x, y = lmap.pixel_to_meters(0, 0)
        self.assertAlmostEqual(x, -5310 + 0.5 * 5)
        self.assertAlmostEqual(y, 26980 - 0.5 * 5)
        x, y = lmap.pixel_to_meters(2135, 10793)
        self.assertAlmostEqual(x, -5310 + 2135.5 * 5)
        self.assertAlmostEqual(y, 26980 - 10793.5 * 5)

    def test_train_map_formula_matches_metadata(self):
        """x=-3990+(col+0.5)*5, y=9855-(row+0.5)*5 — the documented train transform."""
        lmap = self._FakeMap(TRAIN_BOUNDS)
        x, y = lmap.pixel_to_meters(0, 0)
        self.assertAlmostEqual(x, -3990 + 0.5 * 5)
        self.assertAlmostEqual(y, 9855 - 0.5 * 5)

    def test_roundtrip_check_function(self):
        lmap = self._FakeMap(TEST_BOUNDS)
        diag = coordinate_roundtrip_check(lmap, n_samples=32, seed=7)
        self.assertEqual(diag["n_samples"], 32)
        self.assertLess(diag["max_abs_err_x_m"], 1e-9)
        self.assertLess(diag["max_abs_err_y_m"], 1e-9)

    def test_real_lunar_map_roundtrip(self):
        """Round-trip through the actual LunarMap class with synthetic metadata."""
        import numpy as np
        from PIL import Image
        from data_loading import LunarMap

        with tempfile.TemporaryDirectory() as tmp:
            map_dir = Path(tmp) / "map"
            map_dir.mkdir()
            rng = np.random.default_rng(0)
            Image.fromarray(rng.integers(0, 255, (10, 20), dtype=np.uint8)).save(map_dir / "map.png")
            meta = {
                "bounds_metres": dict(TEST_BOUNDS),
                "resolution_metres_per_pixel": {"x": 5, "y": 5},
            }
            (map_dir / "test_map_metadata.json").write_text(json.dumps(meta))
            lmap = LunarMap(map_dir)
            diag = coordinate_roundtrip_check(lmap, n_samples=16, seed=3)
            self.assertLess(diag["max_abs_err_x_m"], 1e-9)
            self.assertLess(diag["max_abs_err_y_m"], 1e-9)


class TestMissingExtraDuplicateIds(unittest.TestCase):
    def test_missing_id_detected(self):
        ids = _tiny_ids(3)
        sub = _good_submission(ids[:2])  # missing 00003.png
        issues = validate_submission(sub, ids)
        self.assertTrue(any("missing" in i for i in issues))

    def test_extra_id_detected(self):
        ids = _tiny_ids(2)
        sub = _good_submission(ids + ["99999.png"])
        issues = validate_submission(sub, ids)
        self.assertTrue(any("unexpected" in i for i in issues))

    def test_build_submission_raises_on_missing(self):
        ids = _tiny_ids(3)
        with self.assertRaises(SubmissionValidationError) as ctx:
            build_submission({"00001.png": (0.0, 0.0)}, ids)
        self.assertTrue(any("missing" in i for i in ctx.exception.issues))

    def test_build_submission_raises_on_extra(self):
        ids = _tiny_ids(1)
        with self.assertRaises(SubmissionValidationError) as ctx:
            build_submission({"00001.png": (0.0, 0.0), "00002.png": (1.0, 1.0)}, ids)
        self.assertTrue(any("unexpected" in i for i in ctx.exception.issues))

    def test_empty_submission_detected(self):
        issues = validate_submission({}, _tiny_ids(2))
        self.assertTrue(any("empty" in i for i in issues))
        self.assertTrue(any("missing" in i for i in issues))

    def test_wrong_entry_keys_detected(self):
        ids = _tiny_ids(1)
        sub = {"00001.png": {"x": 1.0, "y": 2.0, "z": 3.0}}
        issues = validate_submission(sub, ids)
        self.assertTrue(any("keys" in i for i in issues))

    def test_non_dict_entry_detected(self):
        ids = _tiny_ids(1)
        sub = {"00001.png": [1.0, 2.0]}
        issues = validate_submission(sub, ids)
        self.assertTrue(any("must be an object" in i for i in issues))


class TestNaNInf(unittest.TestCase):
    def test_nan_detected(self):
        ids = _tiny_ids(1)
        sub = {"00001.png": {"x": float("nan"), "y": 0.0}}
        issues = validate_submission(sub, ids)
        self.assertTrue(any("non-finite" in i for i in issues))

    def test_inf_detected(self):
        ids = _tiny_ids(1)
        sub = {"00001.png": {"x": 0.0, "y": float("inf")}}
        issues = validate_submission(sub, ids)
        self.assertTrue(any("non-finite" in i for i in issues))

    def test_neg_inf_detected(self):
        ids = _tiny_ids(1)
        sub = {"00001.png": {"x": float("-inf"), "y": 0.0}}
        issues = validate_submission(sub, ids)
        self.assertTrue(any("non-finite" in i for i in issues))

    def test_nan_in_json_string_detected(self):
        ids = _tiny_ids(1)
        # json.loads accepts NaN/Infinity by default — validator must catch them
        text = '{"00001.png": {"x": NaN, "y": 0.0}}'
        issues = validate_submission(text, ids)
        self.assertTrue(any("non-finite" in i for i in issues))

    def test_build_submission_raises_on_nan(self):
        ids = _tiny_ids(1)
        with self.assertRaises(SubmissionValidationError) as ctx:
            build_submission({"00001.png": (float("nan"), 0.0)}, ids)
        self.assertTrue(any("non-finite" in i for i in ctx.exception.issues))

    def test_write_rejects_nan(self):
        ids = _tiny_ids(1)
        sub = {"00001.png": {"x": float("nan"), "y": 0.0}}
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                write_submission(sub, Path(tmp) / "sub.json")

    def test_non_numeric_detected(self):
        ids = _tiny_ids(1)
        sub = {"00001.png": {"x": "abc", "y": 0.0}}
        issues = validate_submission(sub, ids)
        self.assertTrue(any("non-numeric" in i for i in issues))

    def test_bool_detected(self):
        ids = _tiny_ids(1)
        sub = {"00001.png": {"x": True, "y": 0.0}}
        issues = validate_submission(sub, ids)
        self.assertTrue(any("boolean" in i for i in issues))


class TestOutOfBounds(unittest.TestCase):
    def test_out_of_bounds_x(self):
        ids = _tiny_ids(1)
        sub = {"00001.png": {"x": 99999.0, "y": 0.0}}
        issues = validate_submission(sub, ids, bounds=TEST_BOUNDS)
        self.assertTrue(any("outside" in i for i in issues))

    def test_out_of_bounds_y(self):
        ids = _tiny_ids(1)
        sub = {"00001.png": {"x": 0.0, "y": -99999.0}}
        issues = validate_submission(sub, ids, bounds=TEST_BOUNDS)
        self.assertTrue(any("outside" in i for i in issues))

    def test_boundary_values_accepted(self):
        """Points exactly on the bounds are inside (closed interval)."""
        ids = _tiny_ids(4)
        sub = {
            "00001.png": {"x": TEST_BOUNDS["xmin"], "y": TEST_BOUNDS["ymin"]},
            "00002.png": {"x": TEST_BOUNDS["xmax"], "y": TEST_BOUNDS["ymax"]},
            "00003.png": {"x": TEST_BOUNDS["xmin"], "y": TEST_BOUNDS["ymax"]},
            "00004.png": {"x": TEST_BOUNDS["xmax"], "y": TEST_BOUNDS["ymin"]},
        }
        issues = validate_submission(sub, ids, bounds=TEST_BOUNDS)
        self.assertEqual(issues, [])

    def test_just_outside_detected(self):
        ids = _tiny_ids(1)
        sub = {"00001.png": {"x": TEST_BOUNDS["xmax"] + 0.001, "y": 0.0}}
        issues = validate_submission(sub, ids, bounds=TEST_BOUNDS)
        self.assertTrue(any("outside" in i for i in issues))

    def test_check_bounds_function(self):
        sub = {"a.png": {"x": 0.0, "y": 0.0}, "b.png": {"x": 1e9, "y": 0.0}}
        issues = check_bounds(sub, -5310, 5370, -26990, 26980)
        self.assertEqual(len(issues), 1)
        self.assertIn("b.png", issues[0])

    def test_no_bounds_check_when_not_provided(self):
        ids = _tiny_ids(1)
        sub = {"00001.png": {"x": 1e9, "y": 1e9}}
        issues = validate_submission(sub, ids)  # no bounds arg
        self.assertEqual(issues, [])


class TestMalformedJson(unittest.TestCase):
    def test_malformed_json_string(self):
        issues = validate_submission("{not valid json", _tiny_ids(1))
        self.assertTrue(any("malformed JSON" in i for i in issues))

    def test_truncated_json_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.json"
            p.write_text('{"00001.png": {"x": 1.0, "y": 2.0}')  # missing closing brace
            issues = validate_submission(p, _tiny_ids(1))
            self.assertTrue(any("malformed JSON" in i for i in issues))

    def test_top_level_array_rejected(self):
        issues = validate_submission("[1, 2, 3]", _tiny_ids(1))
        self.assertTrue(any("must be an object" in i for i in issues))

    def test_top_level_string_rejected(self):
        issues = validate_submission('"hello"', _tiny_ids(1))
        self.assertTrue(any("must be an object" in i for i in issues))

    def test_nonexistent_file_treated_as_json_string(self):
        # A path that doesn't exist is treated as a raw JSON string (and fails parse)
        issues = validate_submission(Path("/nonexistent/sub.json"), _tiny_ids(1))
        self.assertTrue(len(issues) > 0)


class TestExpectedIds(unittest.TestCase):
    def test_default_count(self):
        ids = expected_test_ids()
        self.assertEqual(len(ids), EXPECTED_TEST_PANORAMAS)
        self.assertEqual(ids[0], "00001.png")
        self.assertEqual(ids[-1], "10000.png")

    def test_from_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for name in ["00003.png", "00001.png", "00002.png"]:
                (d / name).write_bytes(b"")
            ids = expected_test_ids(d)
            self.assertEqual(ids, ["00001.png", "00002.png", "00003.png"])


class TestValidationReport(unittest.TestCase):
    def test_valid_report(self):
        report = format_validation_report([], n_entries=10000, n_expected=10000, source="test.json")
        self.assertIn("VALID", report)
        self.assertIn("HUMAN-ONLY", report)

    def test_invalid_report_lists_issues(self):
        report = format_validation_report(
            ["missing 2 expected ID(s)", "x=99999 outside bounds"],
            n_entries=9998, n_expected=10000, source="test.json")
        self.assertIn("INVALID", report)
        self.assertIn("missing 2", report)
        self.assertIn("outside bounds", report)


if __name__ == "__main__":
    unittest.main()
