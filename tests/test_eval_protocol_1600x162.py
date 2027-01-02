"""Regression tests for the 1600x162 evaluation protocol on this branch.

Verifies the behaviors the controlled ablation depends on (all present on
Nicola17/newmodel-backbone and preserved on newmodel-1600x162-fixes):

1. scripts/train.py loads the BEST checkpoint (checkpoint_best.best_model_path)
   via load_model_from_checkpoint before run_evaluation — not the final weights.
2. scripts/evaluate.py supports --device auto|cpu|cuda|mps and --ema.
3. src/evaluate.py::resolve_device handles auto/cpu/cuda/mps correctly.
4. src/evaluate.py::load_model_from_checkpoint loads online weights by default
   and EMA shadow only when use_ema=True.
5. The 1600x162 controlled config keeps EMA off (ema_decay=0.0) so post-training
   eval uses online weights.

Run with the project venv:
    .venv/Scripts/python.exe -m unittest tests.test_eval_protocol_1600x162 -v
"""

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from config import load_config  # noqa: E402
from evaluate import load_model_from_checkpoint, resolve_device  # noqa: E402

DEFAULT = REPO_ROOT / "configs" / "default.yaml"
CONTROLLED = REPO_ROOT / "configs" / "newmodel_resnet18_infonce_1600x162.yaml"


def _load_script(name):
    spec = importlib.util.spec_from_file_location(
        name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestBestCheckpointEvalPath(unittest.TestCase):
    """train.py must load the BEST checkpoint before post-training eval."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_script("train")

    def test_train_source_references_best_model_path(self):
        """The train.py source must reference checkpoint_best.best_model_path."""
        src = (REPO_ROOT / "scripts" / "train.py").read_text()
        self.assertIn("checkpoint_best.best_model_path", src,
                      "train.py must load the best checkpoint for post-training eval")
        self.assertIn("load_model_from_checkpoint", src,
                      "train.py must call load_model_from_checkpoint")

    def test_train_source_loads_before_run_evaluation(self):
        """load_model_from_checkpoint must appear before run_evaluation in the eval block."""
        src = (REPO_ROOT / "scripts" / "train.py").read_text()
        # Find the post-training eval block
        idx_load = src.find("load_model_from_checkpoint(model, best_path")
        idx_eval = src.find("run_evaluation(model, datamodule, cfg")
        self.assertGreater(idx_load, 0, "load_model_from_checkpoint call not found")
        self.assertGreater(idx_eval, 0, "run_evaluation call not found")
        self.assertLess(idx_load, idx_eval,
                        "best checkpoint must be loaded BEFORE run_evaluation")

    def test_train_source_uses_resolve_device(self):
        src = (REPO_ROOT / "scripts" / "train.py").read_text()
        self.assertIn("resolve_device", src,
                      "train.py post-training eval must resolve device")


class TestEvaluateScriptDeviceFlag(unittest.TestCase):
    """scripts/evaluate.py must support --device auto|cpu|cuda|mps and --ema."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_script("evaluate")

    def _parse(self, argv):
        with mock.patch.object(sys, "argv", ["evaluate.py"] + argv):
            return self.mod.parse_args()

    def test_device_flag_exists(self):
        args = self._parse(["--checkpoint", "x.ckpt", "--device", "auto"])
        self.assertEqual(args.device, "auto")

    def test_device_choices(self):
        for d in ["auto", "cpu", "cuda", "mps"]:
            args = self._parse(["--checkpoint", "x.ckpt", "--device", d])
            self.assertEqual(args.device, d)

    def test_device_default_is_cpu(self):
        args = self._parse(["--checkpoint", "x.ckpt"])
        self.assertEqual(args.device, "cpu")

    def test_ema_flag_exists(self):
        args = self._parse(["--checkpoint", "x.ckpt", "--ema"])
        self.assertTrue(args.ema)

    def test_ema_default_off(self):
        args = self._parse(["--checkpoint", "x.ckpt"])
        self.assertFalse(args.ema)


class TestResolveDevice(unittest.TestCase):
    """src/evaluate.py::resolve_device behavior."""

    def test_cpu(self):
        self.assertEqual(resolve_device("cpu"), torch.device("cpu"))

    def test_auto_prefers_cuda(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=True):
            self.assertEqual(resolve_device("auto"), torch.device("cuda"))

    def test_auto_falls_back_to_cpu(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=False), \
             mock.patch.object(torch.backends, "mps",
                               mock.Mock(is_available=lambda: False)):
            self.assertEqual(resolve_device("auto"), torch.device("cpu"))

    def test_explicit_cuda_unavailable_raises(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaises(RuntimeError):
                resolve_device("cuda")

    def test_unknown_device_raises(self):
        with self.assertRaises(ValueError):
            resolve_device("tpu")


class TestLoadModelFromCheckpoint(unittest.TestCase):
    """src/evaluate.py::load_model_from_checkpoint online vs EMA weights."""

    def setUp(self):
        torch.manual_seed(0)
        self.model = nn.Linear(4, 2)
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.ckpt_path = Path(self.tmp.name) / "test.ckpt"

    def tearDown(self):
        self.tmp.cleanup()

    def test_loads_online_weights_by_default(self):
        torch.save({"state_dict": self.model.state_dict(), "epoch": 3},
                   self.ckpt_path)
        fresh = nn.Linear(4, 2)
        with torch.no_grad():
            for p in fresh.parameters():
                p.zero_()
        load_model_from_checkpoint(fresh, self.ckpt_path, device="cpu")
        for (n1, p1), (n2, p2) in zip(self.model.named_parameters(),
                                       fresh.named_parameters()):
            self.assertTrue(torch.allclose(p1, p2), n1)

    def test_ema_shadow_only_when_requested(self):
        shadow = nn.Linear(4, 2)
        with torch.no_grad():
            for p in shadow.parameters():
                p.add_(5.0)
        torch.save({
            "state_dict": self.model.state_dict(),
            "ema": {"decay": 0.9, "shadow": shadow.state_dict()},
        }, self.ckpt_path)
        # Default: online weights
        fresh1 = nn.Linear(4, 2)
        load_model_from_checkpoint(fresh1, self.ckpt_path, device="cpu", use_ema=False)
        self.assertTrue(torch.allclose(fresh1.weight, self.model.weight))
        # use_ema=True: shadow weights
        fresh2 = nn.Linear(4, 2)
        load_model_from_checkpoint(fresh2, self.ckpt_path, device="cpu", use_ema=True)
        self.assertTrue(torch.allclose(fresh2.weight, shadow.weight))


class TestControlledConfigEvalProtocol(unittest.TestCase):
    """The 1600x162 controlled config must keep EMA off and eval on."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config([str(DEFAULT), str(CONTROLLED)])

    def test_ema_off(self):
        self.assertAlmostEqual(float(self.cfg.trainer.ema_decay), 0.0)

    def test_eval_run_after_training(self):
        self.assertTrue(bool(self.cfg.eval.run_after_training))

    def test_checkpoint_monitor_is_val_median_error(self):
        self.assertEqual(str(self.cfg.trainer.checkpoint_monitor),
                         "val/median_error_m")
        self.assertEqual(str(self.cfg.trainer.checkpoint_mode), "min")

    def test_gallery_stride_32(self):
        self.assertEqual(int(self.cfg.eval.gallery_stride_px), 32)

    def test_accumulate_grad_batches_default_1(self):
        self.assertEqual(int(self.cfg.trainer.accumulate_grad_batches), 1)


if __name__ == "__main__":
    unittest.main()
