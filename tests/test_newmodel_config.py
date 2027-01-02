"""Regression test pinning the newmodel-backbone experiment config.

Every key specified for configs/newmodel_resnet18_infonce_800x81_lr5e4.yaml
is asserted after merging with configs/default.yaml (the way scripts/train.py
and scripts/evaluate.py load it), so accidental edits to the experiment
spec are caught by the test suite.

Run with the project venv:
    .venv/Scripts/python.exe -m unittest tests.test_newmodel_config -v
"""

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from config import load_config  # noqa: E402

CONFIG = REPO_ROOT / "configs" / "newmodel_resnet18_infonce_800x81_lr5e4.yaml"
DEFAULT = REPO_ROOT / "configs" / "default.yaml"


class NewmodelConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config([str(DEFAULT), str(CONFIG)])

    def test_run_and_seed(self):
        self.assertEqual(str(self.cfg.run.name),
                         "newmodel-resnet18-infonce-800x81-lr5e4")
        self.assertEqual(int(self.cfg.seed), 42)

    def test_model(self):
        m = self.cfg.model
        self.assertEqual(str(m.backbone), "resnet18")
        self.assertTrue(bool(m.pretrained))
        self.assertTrue(bool(m.imagenet_norm))
        self.assertTrue(bool(m.bn_neck))
        self.assertEqual(int(m.embed_dim), 128)

    def test_loss(self):
        self.assertEqual(str(self.cfg.loss.type), "infonce")
        self.assertTrue(bool(self.cfg.loss.symmetric))
        self.assertAlmostEqual(float(self.cfg.loss.temperature), 0.07)

    def test_data(self):
        d = self.cfg.data
        self.assertEqual(str(d.pano_dirname), "panoramas_800x81")
        self.assertEqual(int(d.patch_size), 64)
        self.assertEqual(int(d.batch_size), 32)
        self.assertEqual(int(d.num_workers), 2)
        self.assertEqual(int(d.hard_negatives), 4)
        self.assertEqual([float(v) for v in d.hard_negative_range_m],
                         [400.0, 1000.0])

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
        self.assertEqual(str(t.accelerator), "auto")

    def test_eval(self):
        self.assertTrue(bool(self.cfg.eval.run_after_training))
        self.assertEqual(int(self.cfg.eval.gallery_stride_px), 32)

    def test_ema_defaults_off(self):
        # EMA is optional infrastructure; this controlled config inherits the
        # disabled default so the exp5 comparison stays controlled.
        self.assertAlmostEqual(float(self.cfg.trainer.get("ema_decay", 0.0)), 0.0)


if __name__ == "__main__":
    unittest.main()
