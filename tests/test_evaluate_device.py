"""Tests for the scripts/evaluate.py device flag and checkpoint loading.

Covers src/evaluate.py::resolve_device (auto/cpu/cuda/mps selection and
availability errors, with CUDA/MPS availability mocked) and
load_model_from_checkpoint (online weights vs EMA shadow weights, missing-EMA
error, device move), plus a parser smoke test for the new --device/--ema
flags of scripts/evaluate.py.

Run with the project venv:
    .venv/Scripts/python.exe -m unittest tests.test_evaluate_device -v
"""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from evaluate import load_model_from_checkpoint, resolve_device  # noqa: E402


def _mps_available(value):
    return mock.patch.object(torch.backends, "mps", mock.Mock(is_available=lambda: value))


class ResolveDeviceTest(unittest.TestCase):
    def test_cpu(self):
        self.assertEqual(resolve_device("cpu"), torch.device("cpu"))
        self.assertEqual(resolve_device(""), torch.device("cpu"))
        self.assertEqual(resolve_device(None), torch.device("cpu"))

    def test_auto_prefers_cuda(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=True):
            self.assertEqual(resolve_device("auto"), torch.device("cuda"))

    def test_auto_falls_back_to_mps_then_cpu(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            with _mps_available(True):
                self.assertEqual(resolve_device("auto"), torch.device("mps"))
            with _mps_available(False):
                self.assertEqual(resolve_device("auto"), torch.device("cpu"))

    def test_explicit_cuda_available(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=True):
            self.assertEqual(resolve_device("cuda"), torch.device("cuda"))

    def test_explicit_cuda_unavailable_raises(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaises(RuntimeError):
                resolve_device("cuda")

    def test_explicit_mps_unavailable_raises(self):
        with _mps_available(False):
            with self.assertRaises(RuntimeError):
                resolve_device("mps")

    def test_unknown_device_raises(self):
        with self.assertRaises(ValueError):
            resolve_device("tpu")


class LoadModelFromCheckpointTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = nn.Linear(4, 2)
        self.tmp = tempfile.TemporaryDirectory()
        self.ckpt_path = Path(self.tmp.name) / "test.ckpt"

    def tearDown(self):
        self.tmp.cleanup()

    def _save(self, state):
        torch.save(state, self.ckpt_path)

    def test_loads_online_state_dict(self):
        self._save({"state_dict": self.model.state_dict(), "epoch": 7})
        fresh = nn.Linear(4, 2)
        with torch.no_grad():
            for p in fresh.parameters():
                p.zero_()
        state = load_model_from_checkpoint(fresh, self.ckpt_path, device="cpu")
        self.assertEqual(state["epoch"], 7)
        for (n1, p1), (n2, p2) in zip(self.model.named_parameters(),
                                      fresh.named_parameters()):
            self.assertEqual(n1, n2)
            self.assertTrue(torch.allclose(p1, p2), n1)
        self.assertFalse(fresh.training)

    def test_loads_ema_shadow_when_requested(self):
        shadow_model = nn.Linear(4, 2)
        with torch.no_grad():
            for p in shadow_model.parameters():
                p.add_(3.0)
        self._save({
            "state_dict": self.model.state_dict(),
            "ema": {"decay": 0.5, "shadow": shadow_model.state_dict()},
        })
        fresh = nn.Linear(4, 2)
        load_model_from_checkpoint(fresh, self.ckpt_path, device="cpu", use_ema=True)
        for (n1, p1), (n2, p2) in zip(shadow_model.named_parameters(),
                                      fresh.named_parameters()):
            self.assertTrue(torch.allclose(p1, p2), n1)
        # and it must NOT have loaded the online weights
        self.assertFalse(torch.allclose(fresh.weight, self.model.weight))

    def test_ema_requested_but_missing_raises(self):
        self._save({"state_dict": self.model.state_dict()})
        with self.assertRaises(KeyError):
            load_model_from_checkpoint(nn.Linear(4, 2), self.ckpt_path,
                                       device="cpu", use_ema=True)

    def test_moves_model_to_requested_device(self):
        self._save({"state_dict": self.model.state_dict()})
        fresh = nn.Linear(4, 2)
        load_model_from_checkpoint(fresh, self.ckpt_path, device="cpu")
        self.assertEqual(next(fresh.parameters()).device, torch.device("cpu"))


class EvaluateScriptParserTest(unittest.TestCase):
    """The new --device/--ema flags parse and default correctly."""

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            "evaluate_script", REPO_ROOT / "scripts" / "evaluate.py")
        cls.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.mod)

    def _parse(self, argv):
        with mock.patch.object(sys, "argv", ["evaluate.py"] + argv):
            return self.mod.parse_args()

    def test_defaults_preserve_previous_behavior(self):
        args = self._parse(["--checkpoint", "x.ckpt"])
        self.assertEqual(args.device, "cpu")
        self.assertFalse(args.ema)

    def test_device_and_ema_flags(self):
        args = self._parse(["--checkpoint", "x.ckpt", "--device", "auto", "--ema",
                            "--no-mlflow", "eval.top_k=5"])
        self.assertEqual(args.device, "auto")
        self.assertTrue(args.ema)
        self.assertTrue(args.no_mlflow)
        self.assertEqual(args.overrides, ["eval.top_k=5"])


if __name__ == "__main__":
    unittest.main()
