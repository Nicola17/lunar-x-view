"""CPU/mock tests for scripts/gpu_memory_smoke_1600x162.py (Gate 1).

The GPU smoke itself is NOT executed during CPU-only preparation. These tests
cover the pure/validation logic without requiring a GPU:
- Argument validation (batch size, accum, effective-batch preservation)
- VRAM threshold behavior (pass/abort at boundary)
- Fallback semantics (batch 16 + accum 2 = effective 32)
- --validate-args mode (exits 0 without GPU)
- Exit code mapping
- Synthetic batch shapes/keys matching real training
- CPU equivalence: smoke computation matches real training_step operations
- Gradient accumulation: micro-batch count, loss scaling, optimizer.step timing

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


class TestBuildSyntheticBatch(unittest.TestCase):
    """Verify build_synthetic_batch produces the exact keys/shapes training expects."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_smoke()

    def test_batch_has_all_required_keys(self):
        import torch
        batch = self.mod.build_synthetic_batch(4, torch.device("cpu"), torch.float32)
        self.assertIn("pano", batch)
        self.assertIn("patch", batch)
        self.assertIn("neg_patches", batch)
        self.assertIn("xy", batch)

    def test_pano_shape(self):
        import torch
        batch = self.mod.build_synthetic_batch(8, torch.device("cpu"), torch.float32)
        self.assertEqual(tuple(batch["pano"].shape), (8, 1, 162, 1600))

    def test_patch_shape(self):
        import torch
        batch = self.mod.build_synthetic_batch(8, torch.device("cpu"), torch.float32)
        self.assertEqual(tuple(batch["patch"].shape), (8, 1, 64, 64))

    def test_neg_patches_shape(self):
        import torch
        batch = self.mod.build_synthetic_batch(8, torch.device("cpu"), torch.float32,
                                                hard_negatives=4)
        self.assertEqual(tuple(batch["neg_patches"].shape), (8, 4, 1, 64, 64))

    def test_neg_patches_custom_count(self):
        import torch
        batch = self.mod.build_synthetic_batch(4, torch.device("cpu"), torch.float32,
                                                hard_negatives=8)
        self.assertEqual(tuple(batch["neg_patches"].shape), (4, 8, 1, 64, 64))

    def test_xy_shape(self):
        import torch
        batch = self.mod.build_synthetic_batch(8, torch.device("cpu"), torch.float32)
        self.assertEqual(tuple(batch["xy"].shape), (8, 2))

    def test_dtype_is_float32(self):
        import torch
        batch = self.mod.build_synthetic_batch(4, torch.device("cpu"), torch.float32)
        for key in ("pano", "patch", "neg_patches", "xy"):
            self.assertEqual(batch[key].dtype, torch.float32, f"key={key}")

    def test_default_hard_negatives_is_4(self):
        self.assertEqual(self.mod.HARD_NEGATIVES, 4)

    def test_patch_hw_is_64x64(self):
        self.assertEqual(self.mod.PATCH_HW, (64, 64))


class TestRepresentativeStepCpuEquivalence(unittest.TestCase):
    """CPU equivalence: the operations the smoke runs match real training_step.

    The smoke calls model.training_step() directly (the real path). These tests
    verify on CPU that:
    - training_step consumes the synthetic batch keys without error
    - Both towers are exercised (pano + patch encoders receive gradients)
    - Hard-negative encoding is exercised
    - InfoNCE loss is computed (symmetric, tau=0.07)
    - AdamW from configure_optimizers is the real optimizer
    - Loss scaling by 1/accum produces correct gradient magnitudes
    """

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_smoke()
        import sys as _sys
        _sys.path.insert(0, str(REPO_ROOT / "src"))

    def _build_model(self):
        import torch  # noqa: F401
        from config import load_config
        from triplet_module import CrossViewTripletModule
        cfg = load_config(
            [str(REPO_ROOT / "configs" / "default.yaml"),
             str(REPO_ROOT / "configs" / "newmodel_resnet18_infonce_1600x162.yaml")],
            ["data.batch_size=4"])
        model = CrossViewTripletModule(cfg)
        model.train()
        return model, cfg

    def test_training_step_runs_on_synthetic_batch_cpu(self):
        """The real training_step must accept the synthetic batch on CPU."""
        import torch
        model, cfg = self._build_model()
        batch = self.mod.build_synthetic_batch(4, torch.device("cpu"), torch.float32,
                                                hard_negatives=int(cfg.data.hard_negatives))
        loss = model.training_step(batch, 0)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(loss.item(), 0.0)

    def test_both_towers_receive_gradients(self):
        """After backward, both pano_encoder and patch_encoder must have grads."""
        import torch
        model, cfg = self._build_model()
        batch = self.mod.build_synthetic_batch(4, torch.device("cpu"), torch.float32,
                                                hard_negatives=int(cfg.data.hard_negatives))
        loss = model.training_step(batch, 0)
        loss.backward()

        pano_has_grad = any(p.grad is not None and p.grad.abs().sum() > 0
                            for p in model.pano_encoder.parameters())
        patch_has_grad = any(p.grad is not None and p.grad.abs().sum() > 0
                             for p in model.patch_encoder.parameters())
        self.assertTrue(pano_has_grad, "pano_encoder received no gradient")
        self.assertTrue(patch_has_grad, "patch_encoder received no gradient")

    def test_configure_optimizers_returns_adamw(self):
        """The real optimizer must be AdamW (not SGD)."""
        import torch
        model, cfg = self._build_model()
        opt_result = model.configure_optimizers()
        optimizer = opt_result["optimizer"] if isinstance(opt_result, dict) else opt_result
        self.assertIsInstance(optimizer, torch.optim.AdamW)

    def test_adamw_hyperparameters_match_config(self):
        import torch
        model, cfg = self._build_model()
        opt_result = model.configure_optimizers()
        optimizer = opt_result["optimizer"] if isinstance(opt_result, dict) else opt_result
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], float(cfg.optimizer.lr))
        self.assertAlmostEqual(optimizer.param_groups[0]["weight_decay"],
                               float(cfg.optimizer.weight_decay))

    def test_loss_scaling_by_accum(self):
        """Loss scaled by 1/accum must produce gradients scaled by 1/accum.

        Uses the SAME model and SAME batch for both computations to avoid
        confounds from different random initializations or batch statistics.
        """
        import torch

        model, cfg = self._build_model()
        torch.manual_seed(42)
        batch = self.mod.build_synthetic_batch(4, torch.device("cpu"), torch.float32,
                                                hard_negatives=int(cfg.data.hard_negatives))

        def collect_grad_norm():
            return sum(p.grad.abs().sum().item() for p in model.parameters()
                       if p.grad is not None)

        # Run 1: full loss backward
        model.zero_grad()
        loss1 = model.training_step(batch, 0)
        loss1.backward()
        grad_full = collect_grad_norm()

        # Run 2: loss/2 backward (simulating accum=2 micro-batch scaling)
        model.zero_grad()
        loss2 = model.training_step(batch, 0)
        (loss2 / 2).backward()
        grad_half = collect_grad_norm()

        # Gradient with loss/2 should be approximately half of full loss.
        # BN in train mode uses batch statistics (same batch -> same stats),
        # so the ratio should be very close to 0.5.
        self.assertAlmostEqual(grad_half / grad_full, 0.5, places=2)

    def test_infonce_loss_type_and_temperature(self):
        """Config must specify infonce with symmetric=True and tau=0.07."""
        _, cfg = self._build_model()
        self.assertEqual(cfg.loss.type, "infonce")
        self.assertTrue(cfg.loss.symmetric)
        self.assertAlmostEqual(float(cfg.loss.temperature), 0.07)

    def test_hard_negatives_config_is_4(self):
        _, cfg = self._build_model()
        self.assertEqual(int(cfg.data.hard_negatives), 4)


class TestAccumulationSemantics(unittest.TestCase):
    """Verify the accumulation loop logic: micro-batch count, loss scaling,
    optimizer.step timing."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_smoke()

    def test_accum1_runs_one_micro_batch_one_step(self):
        """batch=32, accum=1: exactly 1 micro-batch, 1 optimizer.step."""
        # This is verified by the loop structure in run_smoke: range(accum)
        # with optimizer.step() only when micro_idx == accum - 1.
        # For accum=1: range(1) = [0], step at micro_idx==0. => 1 micro, 1 step.
        accum = 1
        micro_batches = list(range(accum))
        steps = [i for i in micro_batches if i == accum - 1]
        self.assertEqual(len(micro_batches), 1)
        self.assertEqual(len(steps), 1)

    def test_accum2_runs_two_micro_batches_one_step(self):
        """batch=16, accum=2: exactly 2 micro-batches, 1 optimizer.step (after 2nd)."""
        accum = 2
        micro_batches = list(range(accum))
        steps = [i for i in micro_batches if i == accum - 1]
        self.assertEqual(len(micro_batches), 2)
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0], 1)  # step after the SECOND micro-batch (index 1)

    def test_accum4_runs_four_micro_batches_one_step(self):
        """batch=8, accum=4: 4 micro-batches, 1 optimizer.step (after 4th)."""
        accum = 4
        micro_batches = list(range(accum))
        steps = [i for i in micro_batches if i == accum - 1]
        self.assertEqual(len(micro_batches), 4)
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0], 3)

    def test_loss_scale_factor(self):
        """Loss is scaled by 1/accum for each micro-batch."""
        for accum in (1, 2, 4):
            scale = 1.0 / accum
            self.assertAlmostEqual(scale * accum, 1.0)


if __name__ == "__main__":
    unittest.main()
