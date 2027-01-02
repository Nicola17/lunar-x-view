"""Tests for trainer.accumulate_grad_batches plumbing (default.yaml -> train.py -> pl.Trainer).

Covers:
- default.yaml defines trainer.accumulate_grad_batches: 1
- load_config resolves the key from default + layer + CLI override
- scripts/train.py passes accumulate_grad_batches to pl.Trainer (mocked)
- default 1 preserves existing behavior (pl.Trainer default is also 1)
- batch_size=16 + accumulate_grad_batches=2 documents effective batch 32

Run with the project venv:
    .venv/Scripts/python.exe -m unittest tests.test_grad_accumulation -v
"""

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from config import load_config  # noqa: E402

DEFAULT = REPO_ROOT / "configs" / "default.yaml"


def _load_train_script():
    spec = importlib.util.spec_from_file_location(
        "train_script", REPO_ROOT / "scripts" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestDefaultConfigKey(unittest.TestCase):
    def test_default_yaml_has_accumulate_grad_batches_1(self):
        cfg = load_config([str(DEFAULT)])
        self.assertIn("accumulate_grad_batches", cfg.trainer)
        self.assertEqual(int(cfg.trainer.accumulate_grad_batches), 1)

    def test_cli_override_reaches_resolved_config(self):
        cfg = load_config([str(DEFAULT)], ["trainer.accumulate_grad_batches=2"])
        self.assertEqual(int(cfg.trainer.accumulate_grad_batches), 2)

    def test_layer_override_reaches_resolved_config(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            layer = Path(tmp) / "layer.yaml"
            layer.write_text("trainer:\n  accumulate_grad_batches: 4\n")
            cfg = load_config([str(DEFAULT), str(layer)])
            self.assertEqual(int(cfg.trainer.accumulate_grad_batches), 4)

    def test_cli_beats_layer(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            layer = Path(tmp) / "layer.yaml"
            layer.write_text("trainer:\n  accumulate_grad_batches: 4\n")
            cfg = load_config([str(DEFAULT), str(layer)],
                              ["trainer.accumulate_grad_batches=2"])
            self.assertEqual(int(cfg.trainer.accumulate_grad_batches), 2)


class TestTrainScriptPassesThrough(unittest.TestCase):
    """Verify scripts/train.py forwards accumulate_grad_batches to pl.Trainer."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_train_script()

    def _run_main_with_mocked_trainer(self, overrides):
        """Run train.py main() with pl.Trainer mocked; return the Trainer kwargs."""
        captured = {}

        class FakeTrainer:
            def __init__(self, **kwargs):
                captured.update(kwargs)
                self.global_step = 0

            def fit(self, *a, **k):
                pass

        fake_cfg = load_config([str(DEFAULT)], overrides)
        # Minimal config so main() doesn't need real data/MLFlow
        fake_cfg.run.name = "test-grad-accum"
        fake_cfg.mlflow.tracking_uri = "sqlite:///" + str(
            REPO_ROOT / "cache" / "test_grad_accum_mlflow.db")
        fake_cfg.eval.run_after_training = False

        with mock.patch.object(self.mod.pl, "Trainer", FakeTrainer), \
             mock.patch.object(self.mod, "load_config", return_value=fake_cfg), \
             mock.patch.object(self.mod, "MLFlowLogger") as mock_logger, \
             mock.patch.object(self.mod, "CrossViewTripletModule"), \
             mock.patch.object(self.mod, "PairDataModule"), \
             mock.patch.object(self.mod, "ModelCheckpoint"), \
             mock.patch.object(self.mod, "LearningRateMonitor"), \
             mock.patch.object(self.mod, "EMACallback"), \
             mock.patch.object(self.mod.pl, "seed_everything"), \
             mock.patch.object(sys, "argv", ["train.py"] + overrides):
            mock_logger.return_value.experiment = mock.MagicMock()
            mock_logger.return_value.run_id = "test-run-id"
            try:
                self.mod.main()
            except Exception:
                pass  # we only care about the Trainer kwargs captured above
        return captured

    def test_default_passes_1(self):
        kwargs = self._run_main_with_mocked_trainer([])
        self.assertEqual(kwargs.get("accumulate_grad_batches"), 1)

    def test_override_passes_2(self):
        kwargs = self._run_main_with_mocked_trainer(
            ["trainer.accumulate_grad_batches=2"])
        self.assertEqual(kwargs.get("accumulate_grad_batches"), 2)

    def test_override_passes_4(self):
        kwargs = self._run_main_with_mocked_trainer(
            ["trainer.accumulate_grad_batches=4"])
        self.assertEqual(kwargs.get("accumulate_grad_batches"), 4)


class TestEffectiveBatchDocumentation(unittest.TestCase):
    """Document the effective-batch semantics for the Gate-1 fallback."""

    def test_batch16_accum2_effective_32(self):
        cfg = load_config([str(DEFAULT)], [
            "data.batch_size=16",
            "trainer.accumulate_grad_batches=2",
        ])
        effective = int(cfg.data.batch_size) * int(cfg.trainer.accumulate_grad_batches)
        self.assertEqual(effective, 32)

    def test_batch32_accum1_effective_32(self):
        cfg = load_config([str(DEFAULT)], [
            "data.batch_size=32",
            "trainer.accumulate_grad_batches=1",
        ])
        effective = int(cfg.data.batch_size) * int(cfg.trainer.accumulate_grad_batches)
        self.assertEqual(effective, 32)


if __name__ == "__main__":
    unittest.main()
