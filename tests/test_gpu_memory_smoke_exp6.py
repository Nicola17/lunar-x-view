"""CPU/mock tests for scripts/gpu_memory_smoke_exp6.py (exp6 Gate 1).

The GPU smoke itself is NOT executed during CPU-only preparation. These tests
cover the pure/validation logic without requiring a GPU or real weights:
- Argument validation (batch size must equal exp6 config value 8; no auto-reduce)
- VRAM threshold behavior (pass/abort at boundary)
- --validate-args mode (exits 0 without GPU, without weights)
- Exit code mapping
- Synthetic batch shapes/keys matching real exp6 training geometry
- CPU equivalence: smoke computation matches real training_step operations
  with a mocked DINOv3 hub (no downloads)

Run with the project venv:
    .venv/Scripts/python.exe -m unittest tests.test_gpu_memory_smoke_exp6 -v
"""

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))


def _load_smoke():
    spec = importlib.util.spec_from_file_location(
        "gpu_memory_smoke_exp6",
        REPO_ROOT / "scripts" / "gpu_memory_smoke_exp6.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GB = 1024 ** 3


class TestValidateArgs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_smoke()

    def test_default_batch8_valid(self):
        ok, msg = self.mod.validate_args(8, 10.0, "/fake/weights.pth")
        self.assertTrue(ok)
        self.assertIn("batch=8", msg)

    def test_batch4_rejected_as_confound(self):
        """batch 4 != config value 8 — must be rejected (new InfoNCE confound)."""
        ok, msg = self.mod.validate_args(4, 10.0, "/fake/weights.pth")
        self.assertFalse(ok)
        self.assertIn("confound", msg.lower())
        self.assertIn("pre-registration", msg.lower())

    def test_batch16_rejected_as_confound(self):
        ok, msg = self.mod.validate_args(16, 10.0, "/fake/weights.pth")
        self.assertFalse(ok)
        self.assertIn("confound", msg.lower())

    def test_zero_batch_rejected(self):
        ok, msg = self.mod.validate_args(0, 10.0, "/fake/weights.pth")
        self.assertFalse(ok)
        self.assertIn("batch_size", msg)

    def test_zero_threshold_rejected(self):
        ok, msg = self.mod.validate_args(8, 0.0, "/fake/weights.pth")
        self.assertFalse(ok)
        self.assertIn("vram_threshold", msg)

    def test_empty_weights_rejected(self):
        ok, msg = self.mod.validate_args(8, 10.0, "")
        self.assertFalse(ok)
        self.assertIn("weights_path", msg)


class TestCheckVramThreshold(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_smoke()

    def test_within_threshold_passes(self):
        ok, msg = self.mod.check_vram_threshold(7 * GB, 10.0)
        self.assertTrue(ok)
        self.assertIn("PASS", msg)

    def test_at_threshold_passes(self):
        ok, msg = self.mod.check_vram_threshold(10 * GB, 10.0)
        self.assertTrue(ok)

    def test_above_threshold_aborts(self):
        ok, msg = self.mod.check_vram_threshold(11 * GB, 10.0)
        self.assertFalse(ok)
        self.assertIn("ABORT", msg)

    def test_abort_message_says_no_auto_reduce(self):
        """The abort message must explicitly forbid auto-reducing batch."""
        ok, msg = self.mod.check_vram_threshold(12 * GB, 10.0)
        self.assertFalse(ok)
        self.assertIn("DO NOT auto-reduce", msg)
        self.assertIn("confound", msg.lower())

    def test_just_above_threshold_aborts(self):
        ok, msg = self.mod.check_vram_threshold(10 * GB + 1, 10.0)
        self.assertFalse(ok)


class TestConstants(unittest.TestCase):
    """Verify the exp6 Gate-1 constants match the config and docs."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_smoke()

    def test_default_threshold_10gb(self):
        self.assertEqual(self.mod.DEFAULT_VRAM_THRESHOLD_GB, 10.0)

    def test_default_batch_8(self):
        """Default batch must be 8 (the exp6 config value), not 32."""
        self.assertEqual(self.mod.DEFAULT_BATCH_SIZE, 8)

    def test_input_hw_800x81(self):
        self.assertEqual(self.mod.INPUT_HW, (81, 800))

    def test_patch_hw_64x64(self):
        self.assertEqual(self.mod.PATCH_HW, (64, 64))

    def test_patch_target_hw_224(self):
        self.assertEqual(self.mod.PATCH_TARGET_HW, (224, 224))

    def test_hard_negatives_4(self):
        self.assertEqual(self.mod.HARD_NEGATIVES, 4)

    def test_min_launch_ram_6gb(self):
        self.assertEqual(self.mod.MIN_LAUNCH_RAM_GB, 6.0)


class TestParseArgs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_smoke()

    def test_defaults(self):
        args = self.mod.parse_args([])
        self.assertEqual(args.batch_size, 8)
        self.assertEqual(args.vram_threshold_gb, 10.0)
        self.assertFalse(args.validate_args)
        self.assertTrue(args.weights)  # has a default path

    def test_validate_args_flag(self):
        args = self.mod.parse_args(["--validate-args"])
        self.assertTrue(args.validate_args)

    def test_custom_weights(self):
        args = self.mod.parse_args(["--weights", "/custom/path.pth"])
        self.assertEqual(args.weights, "/custom/path.pth")


class TestValidateArgsMode(unittest.TestCase):
    """--validate-args must exit 0 on valid args, 2 on invalid, without GPU/weights."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_smoke()

    def _run_validate(self, argv):
        args = self.mod.parse_args(argv + ["--validate-args"])
        return self.mod.run_smoke(args)

    def test_validate_args_valid_exits_0(self):
        rc = self._run_validate(["--batch-size", "8", "--weights", "/fake/p.pth"])
        self.assertEqual(rc, 0)

    def test_validate_args_batch4_exits_2(self):
        rc = self._run_validate(["--batch-size", "4", "--weights", "/fake/p.pth"])
        self.assertEqual(rc, 2)

    def test_validate_args_no_weights_exits_2(self):
        rc = self._run_validate(["--batch-size", "8", "--weights", ""])
        self.assertEqual(rc, 2)


class TestCudaUnavailableExitCode(unittest.TestCase):
    """When CUDA is unavailable and not in --validate-args mode, exit 5."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_smoke()

    def test_cuda_unavailable_exits_5(self):
        args = self.mod.parse_args(["--skip-ram-check", "--weights", "/fake/p.pth"])
        fake_torch = mock.MagicMock()
        fake_torch.cuda.is_available.return_value = False
        # Also need Path.is_file to return True for the fake weights
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            with mock.patch.object(Path, "is_file", return_value=True):
                rc = self.mod.run_smoke(args)
        self.assertEqual(rc, 5)


class TestWeightsMissingExitCode(unittest.TestCase):
    """When weights file doesn't exist (and not --validate-args), exit 6."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_smoke()

    def test_weights_missing_exits_6(self):
        args = self.mod.parse_args(["--skip-ram-check", "--weights", "/nonexistent/p.pth"])
        rc = self.mod.run_smoke(args)
        self.assertEqual(rc, 6)


class TestBuildSyntheticBatch(unittest.TestCase):
    """Verify build_synthetic_batch produces the exact exp6 keys/shapes."""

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

    def test_pano_shape_81x800(self):
        import torch
        batch = self.mod.build_synthetic_batch(8, torch.device("cpu"), torch.float32)
        self.assertEqual(tuple(batch["pano"].shape), (8, 1, 81, 800))

    def test_patch_shape_64x64(self):
        import torch
        batch = self.mod.build_synthetic_batch(8, torch.device("cpu"), torch.float32)
        self.assertEqual(tuple(batch["patch"].shape), (8, 1, 64, 64))

    def test_neg_patches_shape(self):
        import torch
        batch = self.mod.build_synthetic_batch(8, torch.device("cpu"), torch.float32,
                                                hard_negatives=4)
        self.assertEqual(tuple(batch["neg_patches"].shape), (8, 4, 1, 64, 64))

    def test_xy_shape(self):
        import torch
        batch = self.mod.build_synthetic_batch(8, torch.device("cpu"), torch.float32)
        self.assertEqual(tuple(batch["xy"].shape), (8, 2))

    def test_dtype_is_float32(self):
        import torch
        batch = self.mod.build_synthetic_batch(4, torch.device("cpu"), torch.float32)
        for key in ("pano", "patch", "neg_patches", "xy"):
            self.assertEqual(batch[key].dtype, torch.float32, f"key={key}")


class TestRepresentativeStepCpuEquivalence(unittest.TestCase):
    """CPU equivalence: the operations the smoke runs match real exp6 training_step.

    Uses a mocked DINOv3 hub (no downloads, no real weights). Verifies:
    - training_step consumes the synthetic batch keys without error
    - Both DINO towers are exercised (pano + patch encoders receive gradients)
    - Hard-negative encoding is exercised
    - InfoNCE loss is computed (symmetric, tau=0.07)
    - AdamW from configure_optimizers is the real optimizer
    """

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_smoke()

    def _build_model(self):
        import torch
        import torch.nn.functional as F
        from torch import nn
        from config import load_config
        from triplet_module import CrossViewTripletModule

        class MockHubBackbone(nn.Module):
            def __init__(self, feat_dim):
                super().__init__()
                self.proj = nn.Linear(3 * 4 * 4, feat_dim)

            def forward(self, x):
                return self.proj(F.adaptive_avg_pool2d(x, (4, 4)).flatten(1))

        def fake_hub_load(repo, arch, **kwargs):
            dims = {"dinov3_convnext_tiny": 768, "dinov3_vits16": 384}
            return MockHubBackbone(dims[arch])

        cfg = load_config(
            [str(REPO_ROOT / "configs" / "default.yaml"),
             str(REPO_ROOT / "configs" / "exp6_dinov3_convnext_tiny.yaml")],
            ["data.batch_size=4", "data.num_workers=0"])
        with mock.patch("torch.hub.load", side_effect=fake_hub_load):
            model = CrossViewTripletModule(cfg)
        model.train()
        return model, cfg

    def test_training_step_runs_on_synthetic_batch_cpu(self):
        import torch
        model, cfg = self._build_model()
        batch = self.mod.build_synthetic_batch(4, torch.device("cpu"), torch.float32,
                                                hard_negatives=int(cfg.data.hard_negatives))
        loss = model.training_step(batch, 0)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(loss.item(), 0.0)

    def test_both_towers_receive_gradients(self):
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

    def test_infonce_loss_type_and_temperature(self):
        _, cfg = self._build_model()
        self.assertEqual(cfg.loss.type, "infonce")
        self.assertTrue(cfg.loss.symmetric)
        self.assertAlmostEqual(float(cfg.loss.temperature), 0.07)

    def test_hard_negatives_config_is_4(self):
        _, cfg = self._build_model()
        self.assertEqual(int(cfg.data.hard_negatives), 4)

    def test_num_workers_is_0(self):
        """exp6 config must resolve num_workers=0 (matches executed baseline)."""
        _, cfg = self._build_model()
        self.assertEqual(int(cfg.data.num_workers), 0)

    def test_batch_size_config_is_8(self):
        """exp6 ConvNeXt config must resolve batch_size=8."""
        from config import load_config
        cfg = load_config(
            [str(REPO_ROOT / "configs" / "default.yaml"),
             str(REPO_ROOT / "configs" / "exp6_dinov3_convnext_tiny.yaml")],
            [])
        self.assertEqual(int(cfg.data.batch_size), 8)

    def test_dual_towers_are_independent(self):
        """The two DINO towers must be separate modules (non-shared weights)."""
        model, _ = self._build_model()
        self.assertIsNot(model.pano_encoder, model.patch_encoder)
        self.assertIsNot(model.pano_encoder.backbone, model.patch_encoder.backbone)


if __name__ == "__main__":
    unittest.main()
