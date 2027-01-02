"""Tests for scripts/ram_guard.py (enforceable free-RAM guard wrapper).

Covers:
- Threshold resolution and validation (launch > stop > 0)
- Launch gate: blocks below min-launch, allows at/above
- Stop guard: trips below min-stop, passes at/above
- Simulated memory pressure: child terminated when free RAM drops
- Simulated healthy run: child completes, exit code propagated
- Argument parsing (child command after '--')

All tests use simulated memory (injected free_ram_fn) and mock/subprocess
children — no real memory pressure is created.

Run with the project venv:
    .venv/Scripts/python.exe -m unittest tests.test_ram_guard -v
"""

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))


def _load_ram_guard():
    spec = importlib.util.spec_from_file_location(
        "ram_guard", REPO_ROOT / "scripts" / "ram_guard.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GB = 1024 ** 3


class TestResolveThresholds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_ram_guard()

    def test_default_thresholds(self):
        launch, stop = self.mod.resolve_thresholds(6.0, 3.0)
        self.assertEqual(launch, 6 * GB)
        self.assertEqual(stop, 3 * GB)

    def test_stop_must_be_below_launch(self):
        with self.assertRaises(ValueError):
            self.mod.resolve_thresholds(3.0, 6.0)  # stop > launch

    def test_stop_must_be_positive(self):
        with self.assertRaises(ValueError):
            self.mod.resolve_thresholds(6.0, 0.0)

    def test_equal_thresholds_rejected(self):
        with self.assertRaises(ValueError):
            self.mod.resolve_thresholds(4.0, 4.0)


class TestLaunchGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_ram_guard()

    def test_blocks_below_threshold(self):
        ok, msg = self.mod.check_launch_gate(4 * GB, 6 * GB)
        self.assertFalse(ok)
        self.assertIn("BLOCKED", msg)

    def test_allows_at_threshold(self):
        ok, msg = self.mod.check_launch_gate(6 * GB, 6 * GB)
        self.assertTrue(ok)
        self.assertIn("OK", msg)

    def test_allows_above_threshold(self):
        ok, msg = self.mod.check_launch_gate(8 * GB, 6 * GB)
        self.assertTrue(ok)

    def test_blocks_at_just_below(self):
        ok, _ = self.mod.check_launch_gate(6 * GB - 1, 6 * GB)
        self.assertFalse(ok)


class TestStopGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_ram_guard()

    def test_trips_below_threshold(self):
        ok, msg = self.mod.check_stop_guard(2 * GB, 3 * GB)
        self.assertFalse(ok)
        self.assertIn("TRIPPED", msg)

    def test_passes_at_threshold(self):
        ok, msg = self.mod.check_stop_guard(3 * GB, 3 * GB)
        self.assertTrue(ok)

    def test_passes_above_threshold(self):
        ok, _ = self.mod.check_stop_guard(5 * GB, 3 * GB)
        self.assertTrue(ok)

    def test_trips_at_just_below(self):
        ok, _ = self.mod.check_stop_guard(3 * GB - 1, 3 * GB)
        self.assertFalse(ok)


class TestRunGuardedSimulated(unittest.TestCase):
    """Test the full guard loop with simulated memory and a mock child."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_ram_guard()

    def _run_with_simulated_ram(self, ram_sequence, child_argv=None):
        """Run run_guarded with a scripted free-RAM sequence and a mock child."""
        if child_argv is None:
            child_argv = [sys.executable, "-c", "pass"]

        ram_iter = iter(ram_sequence)

        def fake_free_ram():
            return next(ram_iter, ram_sequence[-1])  # hold last value

        class FakeProc:
            def __init__(self, argv, max_polls=20):
                self.pid = 12345
                self._poll_count = 0
                self._max_polls = max_polls
                self._terminated = False

            def poll(self):
                # Stay "running" (None) until max_polls, then exit 0
                self._poll_count += 1
                if self._terminated:
                    return -1
                return None if self._poll_count <= self._max_polls else 0

            def wait(self, timeout=None):
                return -1 if self._terminated else 0

            def terminate(self):
                self._terminated = True

            def kill(self):
                self._terminated = True

        captured = {}

        def fake_popen(argv):
            captured["argv"] = argv
            proc = FakeProc(argv)
            captured["proc"] = proc
            return proc

        with mock.patch.object(self.mod.subprocess, "Popen", side_effect=fake_popen), \
             mock.patch.object(self.mod, "_terminate_tree") as mock_term, \
             mock.patch.object(self.mod.time, "sleep"):
            # Make _terminate_tree mark the proc as terminated
            def term_side_effect(proc):
                proc._terminated = True
            mock_term.side_effect = term_side_effect

            rc = self.mod.run_guarded(
                child_argv,
                min_launch_bytes=6 * GB,
                min_stop_bytes=3 * GB,
                poll_interval_s=0.01,
                free_ram_fn=fake_free_ram,
            )
        return rc, captured

    def test_launch_blocked_returns_2(self):
        """Free RAM below launch gate -> exit 2, child never started."""
        rc, captured = self._run_with_simulated_ram([4 * GB])
        self.assertEqual(rc, 2)
        self.assertNotIn("proc", captured)  # child never launched

    def test_healthy_run_propagates_exit_code(self):
        """Free RAM stays healthy -> child completes, exit 0 propagated."""
        rc, captured = self._run_with_simulated_ram(
            [7 * GB, 6.5 * GB, 6 * GB, 5.5 * GB, 5 * GB])
        self.assertEqual(rc, 0)
        self.assertIn("proc", captured)

    def test_stop_guard_terminates_child(self):
        """Free RAM drops below stop line mid-run -> child terminated, exit 3."""
        rc, captured = self._run_with_simulated_ram(
            [7 * GB,  # launch OK
             5 * GB,  # poll 1: OK
             2 * GB,  # poll 2: TRIPPED -> terminate
             ])
        self.assertEqual(rc, 3)
        self.assertTrue(captured["proc"]._terminated)

    def test_stop_guard_at_boundary(self):
        """Free RAM exactly at stop line -> NOT tripped (>= passes)."""
        rc, captured = self._run_with_simulated_ram(
            [7 * GB, 3 * GB, 3 * GB, 3 * GB, 3 * GB])
        self.assertEqual(rc, 0)  # never dropped below 3 GiB
        self.assertFalse(captured["proc"]._terminated)


class TestParseArgs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_ram_guard()

    def test_child_after_double_dash(self):
        args = self.mod.parse_args(["--", "python", "train.py", "data.num_workers=0"])
        self.assertEqual(args.child, ["python", "train.py", "data.num_workers=0"])

    def test_default_thresholds(self):
        args = self.mod.parse_args(["--", "echo", "hi"])
        self.assertEqual(args.min_launch_gb, 6.0)
        self.assertEqual(args.min_stop_gb, 3.0)
        self.assertEqual(args.poll_interval_s, 5.0)

    def test_custom_thresholds(self):
        args = self.mod.parse_args([
            "--min-launch-gb", "8", "--min-stop-gb", "4",
            "--poll-interval-s", "2", "--", "echo", "hi"])
        self.assertEqual(args.min_launch_gb, 8.0)
        self.assertEqual(args.min_stop_gb, 4.0)
        self.assertEqual(args.poll_interval_s, 2.0)

    def test_no_child_errors(self):
        with self.assertRaises(SystemExit):
            self.mod.parse_args([])


class TestReadFreeRam(unittest.TestCase):
    """Smoke-test the platform free-RAM reader (returns a positive int)."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_ram_guard()

    def test_read_free_ram_returns_positive_bytes(self):
        free = self.mod.read_free_ram_bytes()
        self.assertIsInstance(free, int)
        self.assertGreater(free, 0)
        # Sanity: should be less than 1 TiB
        self.assertLess(free, 1024 ** 4)


if __name__ == "__main__":
    unittest.main()
