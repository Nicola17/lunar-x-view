"""CPU/mock tests for scripts/gpu_memory_smoke_1600x162.py (Gate 1).

The GPU smoke itself is NOT executed during CPU-only preparation. These tests
cover the pure/validation logic without requiring a GPU:
- Argument validation (batch size, accum, effective-batch preservation)
- VRAM threshold behavior (pass/abort at boundary)
- Fallback semantics (batch 16 + accum 2 = effective 32)
- --validate-args mode (exits 0 without GPU)
- Exit code mapping

Run with the project venv:
    .venv/Scripts/python.exe -m unittest tests.test_gpu_memory_smoke -v
"""

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))


def _load_smoke():
    spec = importlib.util.spec_from_file_location(
        "gpu_memory_smoke_1600x162",
        REPO_ROOT / "scripts" / "gpu_memory_smoke_1600x162.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GB = 1024 ** 3


class TestValidateArgs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_smoke()

    def test_default_batch32_accum1_valid(self):
        ok, msg = self.mod.validate_args(32, 1, 10.0)
        self.assertTrue(ok)
        self.assertIn("effective=32", msg)

    def test_fallback_batch16_accum2_valid(self):
        ok, msg = self.mod.validate_args(16, 2, 10.0)
        self.assertTrue(ok)
        self.assertIn("effective=32", msg)

    def test_batch16_accum1_rejected(self):
        """batch 16 + accum 1 = effective 16 != 32 — must be rejected."""
        ok, msg = self.mod.validate_args(16, 1, 10.0)
        self.assertFalse(ok)
        self.assertIn("effective batch 16", msg)

    def test_batch32_accum2_rejected(self):
        """batch 32 + accum 2 = effective 64 != 32 — must be rejected."""
        ok, msg = self.mod.validate_args(32, 2, 10.0)
        self.assertFalse(ok)
        self.assertIn("effective batch 64", msg)

    def test_zero_batch_rejected(self):
        ok, msg = self.mod.validate_args(0, 1, 10.0)
        self.assertFalse(ok)
        self.assertIn("batch_size", msg)

    def test_negative_accum_rejected(self):
        ok, msg = self.mod.validate_args(32, -1, 10.0)
        self.assertFalse(ok)
        self.assertIn("accumulate_grad_batches", msg)

    def test_zero_threshold_rejected(self):
        ok, msg = self.mod.validate_args(32, 1, 0.0)
        self.assertFalse(ok)
        self.assertIn("vram_threshold", msg)

    def test_batch8_accum4_valid(self):
        """Any combo preserving effective batch 32 is valid."""
        ok, msg = self.mod.validate_args(8, 4, 10.0)
        self.assertTrue(ok)
        self.assertIn("effective=32", msg)


class TestCheckVramThreshold(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_smoke()

    def test_within_threshold_passes(self):
        ok, msg = self.mod.check_vram_threshold(4 * GB, 10.0)
        self.assertTrue(ok)
        self.assertIn("PASS", msg)

    def test_at_threshold_passes(self):
        ok, msg = self.mod.check_vram_threshold(10 * GB, 10.0)
        self.assertTrue(ok)

    def test_above_threshold_aborts(self):
        ok, msg = self.mod.check_vram_threshold(11 * GB, 10.0)
        self.assertFalse(ok)
        self.assertIn("ABORT", msg)
        self.assertIn("fallback", msg.lower())

    def test_just_above_threshold_aborts(self):
        ok, msg = self.mod.check_vram_threshold(10 * GB + 1, 10.0)
        self.assertFalse(ok)

    def test_abort_message_names_fallback(self):
        """The abort message must name the batch-16 + accum-2 fallback."""
        ok, msg = self.mod.check_vram_threshold(12 * GB, 10.0)
        self.assertFalse(ok)
        self.assertIn("16", msg)
        self.assertIn("2", msg)


class TestEffectiveBatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_smoke()

    def test_batch32_accum1(self):
        self.assertEqual(self.mod.effective_batch(32, 1), 32)

    def test_batch16_accum2(self):
        self.assertEqual(self.mod.effective_batch(16, 2), 32)

    def test_batch8_accum4(self):
        self.assertEqual(self.mod.effective_batch(8, 4), 32)


class TestFallbackConfiguration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_smoke()

    def test_batch16_accum2_is_fallback(self):
        self.assertTrue(self.mod.is_fallback_configuration(16, 2))

    def test_batch32_accum1_is_not_fallback(self):
        self.assertFalse(self.mod.is_fallback_configuration(32, 1))

    def test_batch8_accum4_is_not_named_fallback(self):
        """Only batch-16 + accum-2 is the documented named fallback."""
        self.assertFalse(self.mod.is_fallback_configuration(8, 4))


class TestConstants(unittest.TestCase):
    """Verify the Gate-1 constants match the execution doc."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_smoke()

    def test_default_threshold_10gb(self):
        self.assertEqual(self.mod.DEFAULT_VRAM_THRESHOLD_GB, 10.0)

    def test_default_batch_32(self):
        self.assertEqual(self.mod.DEFAULT_BATCH_SIZE, 32)

    def test_fallback_batch_16_accum_2(self):
        self.assertEqual(self.mod.FALLBACK_BATCH_SIZE, 16)
        self.assertEqual(self.mod.FALLBACK_ACCUM, 2)

    def test_target_effective_batch_32(self):
        self.assertEqual(self.mod.TARGET_EFFECTIVE_BATCH, 32)

    def test_input_hw_1600x162(self):
        self.assertEqual(self.mod.INPUT_HW, (162, 1600))

    def test_min_launch_ram_6gb(self):
        self.assertEqual(self.mod.MIN_LAUNCH_RAM_GB, 6.0)


class TestParseArgs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_smoke()

    def test_defaults(self):
        args = self.mod.parse_args([])
        self.assertEqual(args.batch_size, 32)
        self.assertEqual(args.accumulate_grad_batches, 1)
        self.assertEqual(args.vram_threshold_gb, 10.0)
        self.assertFalse(args.validate_args)

    def test_fallback_args(self):
        args = self.mod.parse_args(["--batch-size", "16", "--accumulate-grad-batches", "2"])
        self.assertEqual(args.batch_size, 16)
        self.assertEqual(args.accumulate_grad_batches, 2)

    def test_validate_args_flag(self):
        args = self.mod.parse_args(["--validate-args"])
        self.assertTrue(args.validate_args)


class TestValidateArgsMode(unittest.TestCase):
    """--validate-args must exit 0 on valid args, 2 on invalid, without GPU."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_smoke()

    def _run_validate(self, argv):
        args = self.mod.parse_args(argv + ["--validate-args"])
        # Mock out the GPU-dependent parts; validate_args path never reaches them
        return self.mod.run_smoke(args)

    def test_validate_args_valid_exits_0(self):
        rc = self._run_validate(["--batch-size", "32"])
        self.assertEqual(rc, 0)

    def test_validate_args_fallback_exits_0(self):
        rc = self._run_validate(["--batch-size", "16", "--accumulate-grad-batches", "2"])
        self.assertEqual(rc, 0)

    def test_validate_args_invalid_exits_2(self):
        rc = self._run_validate(["--batch-size", "16"])  # effective 16 != 32
        self.assertEqual(rc, 2)

    def test_validate_args_bad_effective_batch_exits_2(self):
        rc = self._run_validate(["--batch-size", "32", "--accumulate-grad-batches", "2"])
        self.assertEqual(rc, 2)


class TestCudaUnavailableExitCode(unittest.TestCase):
    """When CUDA is unavailable and not in --validate-args mode, exit 5."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_smoke()

    def test_cuda_unavailable_exits_5(self):
        args = self.mod.parse_args(["--skip-ram-check"])
        with mock.patch.dict(sys.modules, {"torch": mock.MagicMock()}):
            import torch
            torch.cuda.is_available.return_value = False
            # run_smoke imports torch inside the function; patch at module level
            with mock.patch.object(self.mod, "run_smoke", wraps=self.mod.run_smoke):
                # We need to patch the torch import inside run_smoke.
                # Simplest: patch sys.modules before calling.
                pass
        # Direct approach: patch the import by injecting a fake torch
        fake_torch = mock.MagicMock()
        fake_torch.cuda.is_available.return_value = False
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            rc = self.mod.run_smoke(args)
        self.assertEqual(rc, 5)


if __name__ == "__main__":
    unittest.main()
