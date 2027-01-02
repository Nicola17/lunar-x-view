"""Regression test pinning the ring-negative experiment config.

Every key specified for configs/ringneg_resnet18_infonce_800x81.yaml is
asserted after merging with configs/default.yaml (the way scripts/train.py
and scripts/evaluate.py load it), so accidental edits to the experiment
spec are caught by the test suite.

This config is aligned with the EXECUTED newmodel-backbone baseline
(run d066103badfd44ef9d4b729b7d25c4fb, best-epoch=11) — same code path
(BEST-checkpoint eval, --device/--ema flags), same num_workers=0 runtime
override, same model/optimizer values. The ONLY variable is the negative
mining strategy.

Run with the project venv:
    .venv/Scripts/python.exe -m unittest tests.test_ringneg_config -v
"""

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from config import load_config  # noqa: E402

CONFIG = REPO_ROOT / "configs" / "ringneg_resnet18_infonce_800x81.yaml"
DEFAULT = REPO_ROOT / "configs" / "default.yaml"


class RingnegConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config([str(DEFAULT), str(CONFIG)])

    def test_run_and_seed(self):
        self.assertEqual(str(self.cfg.run.name),
                         "ringneg-resnet18-infonce-800x81")
        self.assertEqual(int(self.cfg.seed), 42)

    def test_model(self):
        m = self.cfg.model
        self.assertEqual(str(m.backbone), "resnet18")
        self.assertTrue(bool(m.pretrained))
        self.assertTrue(bool(m.imagenet_norm))
        self.assertTrue(bool(m.bn_neck))
        self.assertEqual(int(m.embed_dim), 128)
        self.assertEqual([int(v) for v in m.pano.input_hw], [81, 800])

    def test_loss(self):
        self.assertEqual(str(self.cfg.loss.type), "infonce")
        self.assertTrue(bool(self.cfg.loss.symmetric))
        self.assertAlmostEqual(float(self.cfg.loss.temperature), 0.07)

    def test_data(self):
        d = self.cfg.data
        self.assertEqual(str(d.pano_dirname), "panoramas_800x81")
        self.assertEqual(int(d.patch_size), 64)
        self.assertEqual(int(d.batch_size), 32)
        # num_workers=0 MUST match the executed baseline's RAM-safety override
        # (run d066103badfd44ef9d4b729b7d25c4fb used data.num_workers=0).
        self.assertEqual(int(d.num_workers), 0)
        self.assertEqual(int(d.hard_negatives), 4)

    def test_ring_negative_mining_keys(self):
        """The ONE variable being tested: ring strategy + 227m floor + rings."""
        d = self.cfg.data
        self.assertEqual(str(d.negative_mining_strategy), "ring")
        self.assertEqual([float(v) for v in d.min_negative_distance_m], 227.0)
        rings = [[float(lo), float(hi)] for lo, hi in d.ring_ranges_m]
        self.assertEqual(rings, [[227.0, 320.0], [320.0, 640.0], [640.0, 1000.0]])

    def test_optimizer(self):
        o = self.cfg.optimizer
        self.assertAlmostEqual(float(o.lr), 5.0e-4)
        self.assertAlmostEqual(float(o.weight_decay), 1.0e-4)
        self.assertEqual(str(o.scheduler), "cosine")

    def test_trainer(self):
        t = self.cfg.trainer
        self.assertEqual(int(t.max_epochs), 30)
        self.assertEqual(str(t.checkpoint_monitor), "val/median_error_m")
        self.assertEqual(str(t.checkpoint_mode), "min")
        self.assertEqual(str(t.precision), "32-true")

    def test_ema_defaults_off(self):
        """EMA disabled by default — keeps ring vs non-EMA baseline controlled.

        The executed baseline (run d066103badfd44ef9d4b729b7d25c4fb) was
        trained without EMA. Enabling EMA here would introduce a second
        variable into the ablation.
        """
        self.assertAlmostEqual(float(self.cfg.trainer.get("ema_decay", 0.0)), 0.0)

    def test_eval(self):
        self.assertTrue(bool(self.cfg.eval.run_after_training))
        self.assertEqual(int(self.cfg.eval.gallery_stride_px), 32)

    def test_default_yaml_has_ema_decay_key(self):
        """configs/default.yaml must define trainer.ema_decay so the ring
        config and the PR #11 EMA infrastructure coexist."""
        import yaml
        default = yaml.safe_load(DEFAULT.read_text(encoding="utf-8"))
        self.assertIn("ema_decay", default.get("trainer", {}),
                      "default.yaml trainer section must define ema_decay")

    def test_default_yaml_has_ring_negative_keys(self):
        """configs/default.yaml must define the ring-negative data keys so
        both feature sets coexist after the cherry-pick."""
        import yaml
        default = yaml.safe_load(DEFAULT.read_text(encoding="utf-8"))
        data = default.get("data", {})
        self.assertIn("negative_mining_strategy", data)
        self.assertIn("ring_ranges_m", data)
        self.assertIn("min_negative_distance_m", data)


if __name__ == "__main__":
    unittest.main()
