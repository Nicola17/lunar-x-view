"""Resolved-config diff test: 1600x162 vs 800x81 baseline.

Proves that, after resolving both configs through this branch's config system
(default.yaml base + layer), the ONLY model/data change from
newmodel_resnet18_infonce_800x81_lr5e4.yaml to
newmodel_resnet18_infonce_1600x162.yaml is:

    data.pano_dirname:  panoramas_800x81 -> panoramas_1600x162

Everything else that affects training behavior must be identical:
patch 64, negatives, backbone, loss, optimizer, epochs, seed, EMA off,
BEST-checkpoint monitor, eval protocol. Run metadata (run.name, run.tags) and
documentation-only shape (model.pano.input_hw) may differ; the
behavior-preserving accumulation default (trainer.accumulate_grad_batches=1)
is also allowed to appear explicitly.

Run with the project venv:
    .venv/Scripts/python.exe -m unittest tests.test_1600x162_config -v
"""

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from config import load_config  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

DEFAULT = REPO_ROOT / "configs" / "default.yaml"
BASELINE = REPO_ROOT / "configs" / "newmodel_resnet18_infonce_800x81_lr5e4.yaml"
CONTROLLED = REPO_ROOT / "configs" / "newmodel_resnet18_infonce_1600x162.yaml"

# Keys allowed to differ between the two resolved configs.
# - run.* : run metadata (name, tags) — not training behavior
# - model.pano.input_hw : documentation-only for ResNet (fully convolutional + GAP)
# - trainer.accumulate_grad_batches : behavior-preserving default (1 == pl.Trainer default)
ALLOWED_DIFFS = {
    "run.name",
    "run.tags",
    "model.pano.input_hw",
    "trainer.accumulate_grad_batches",
}

# The ONE controlled change.
EXPECTED_DIFFS = {
    "data.pano_dirname": ("panoramas_800x81", "panoramas_1600x162"),
}


def _flatten(cfg, prefix=""):
    """Flatten a DictConfig to {dotted.key: value} for diffing."""
    out = {}
    for k, v in cfg.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if OmegaConf.is_config(v) and isinstance(v, type(cfg)):
            out.update(_flatten(v, key))
        else:
            out[key] = v
    return out


class Test1600x162ControlledConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline = load_config([str(DEFAULT), str(BASELINE)])
        cls.controlled = load_config([str(DEFAULT), str(CONTROLLED)])
        cls.base_flat = _flatten(cls.baseline)
        cls.ctrl_flat = _flatten(cls.controlled)

    def test_data_pano_dirname_is_the_only_model_data_change(self):
        diffs = {}
        all_keys = set(self.base_flat) | set(self.ctrl_flat)
        for k in sorted(all_keys):
            a = self.base_flat.get(k, "<MISSING>")
            b = self.ctrl_flat.get(k, "<MISSING>")
            if a != b:
                diffs[k] = (a, b)
        # Every diff must be either the expected controlled change or an allowed diff.
        # run.tags.* subkeys are all allowed (run metadata).
        def _is_allowed(k):
            if k in ALLOWED_DIFFS or k in EXPECTED_DIFFS:
                return True
            if k.startswith("run.tags."):
                return True
            return False
        unexpected = {k: v for k, v in diffs.items() if not _is_allowed(k)}
        self.assertEqual(unexpected, {},
                         f"Unexpected config diffs: {unexpected}")
        # The controlled change must be present and correct
        for k, (expected_a, expected_b) in EXPECTED_DIFFS.items():
            self.assertIn(k, diffs, f"Expected diff {k} not found")
            a, b = diffs[k]
            self.assertEqual(str(a), expected_a)
            self.assertEqual(str(b), expected_b)

    def test_patch_size_fixed(self):
        self.assertEqual(int(self.controlled.data.patch_size), 64)
        self.assertEqual(int(self.controlled.data.patch_size),
                         int(self.baseline.data.patch_size))

    def test_hard_negatives_fixed(self):
        self.assertEqual(int(self.controlled.data.hard_negatives), 4)
        self.assertEqual([float(v) for v in self.controlled.data.hard_negative_range_m],
                         [400.0, 1000.0])
        self.assertEqual(int(self.controlled.data.hard_negatives),
                         int(self.baseline.data.hard_negatives))

    def test_backbone_fixed(self):
        m = self.controlled.model
        self.assertEqual(str(m.backbone), "resnet18")
        self.assertTrue(bool(m.pretrained))
        self.assertTrue(bool(m.imagenet_norm))
        self.assertTrue(bool(m.bn_neck))
        self.assertEqual(int(m.embed_dim), 128)

    def test_loss_fixed(self):
        l = self.controlled.loss
        self.assertEqual(str(l.type), "infonce")
        self.assertTrue(bool(l.symmetric))
        self.assertAlmostEqual(float(l.temperature), 0.07)

    def test_optimizer_fixed(self):
        o = self.controlled.optimizer
        self.assertAlmostEqual(float(o.lr), 5.0e-4)
        self.assertAlmostEqual(float(o.weight_decay), 1.0e-4)
        self.assertEqual(str(o.scheduler), "cosine")

    def test_epochs_and_seed_fixed(self):
        self.assertEqual(int(self.controlled.trainer.max_epochs), 30)
        self.assertEqual(int(self.controlled.seed), 42)

    def test_ema_explicitly_off(self):
        # Must be explicitly present (not just inherited) and 0.0
        self.assertIn("ema_decay", self.controlled.trainer)
        self.assertAlmostEqual(float(self.controlled.trainer.ema_decay), 0.0)

    def test_accumulate_grad_batches_explicit_default(self):
        self.assertIn("accumulate_grad_batches", self.controlled.trainer)
        self.assertEqual(int(self.controlled.trainer.accumulate_grad_batches), 1)

    def test_best_checkpoint_monitor_fixed(self):
        t = self.controlled.trainer
        self.assertEqual(str(t.checkpoint_monitor), "val/median_error_m")
        self.assertEqual(str(t.checkpoint_mode), "min")

    def test_eval_protocol_fixed(self):
        e = self.controlled.eval
        self.assertTrue(bool(e.run_after_training))
        self.assertEqual(int(e.gallery_stride_px), 32)

    def test_batch_size_and_num_workers_fixed(self):
        self.assertEqual(int(self.controlled.data.batch_size), 32)
        self.assertEqual(int(self.controlled.data.num_workers), 2)

    def test_run_name_distinct_from_baseline(self):
        self.assertEqual(str(self.controlled.run.name),
                         "newmodel-resnet18-infonce-1600x162")
        self.assertNotEqual(str(self.controlled.run.name),
                            str(self.baseline.run.name))


if __name__ == "__main__":
    unittest.main()
