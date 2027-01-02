"""Tests for the exp6 DINOv3 configs and their wiring into the LightningModule.

Spec regression tests pin every controlled key of configs/exp6_dinov3_*.yaml
(backbone swap vs the ResNet baseline must stay the ONLY intended change), and
an end-to-end test builds CrossViewTripletModule with a MOCKED torch.hub.load
(no network, no weights) and runs encode + symmetric InfoNCE + backward on a
synthetic batch. Run with the project venv:
    .venv/Scripts/python.exe -m unittest tests.test_exp6_config -v
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F
from torch import nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from config import load_config
from triplet_module import CrossViewTripletModule

CONVNEXT_CFG = REPO_ROOT / "configs" / "exp6_dinov3_convnext_tiny.yaml"
VITS16_CFG = REPO_ROOT / "configs" / "exp6_dinov3_vits16.yaml"
DEFAULT_CFG = REPO_ROOT / "configs" / "default.yaml"

# keys that must stay IDENTICAL to the ResNet baseline experiment (the
# controlled comparison): only the backbone + its input geometry may differ
CONTROLLED_KEYS = [
    "seed",
    "model.embed_dim", "model.bn_neck", "model.imagenet_norm",
    "loss.type", "loss.symmetric", "loss.temperature",
    "data.pano_dirname", "data.patch_size", "data.hard_negatives",
    "data.hard_negative_range_m",
    "optimizer.lr", "optimizer.weight_decay", "optimizer.scheduler",
    "trainer.max_epochs", "trainer.precision",
    "trainer.checkpoint_monitor", "trainer.checkpoint_mode",
    "eval.run_after_training", "eval.gallery_stride_px",
]


def load_exp6(path, overrides=None):
    return load_config([str(DEFAULT_CFG), str(path)], overrides)


def get(cfg, dotted):
    node = cfg
    for part in dotted.split("."):
        node = node[part]
    return node


class MockHubBackbone(nn.Module):
    """Tiny hub stand-in returning (B, feat_dim) from a pooled linear."""

    def __init__(self, feat_dim):
        super().__init__()
        self.proj = nn.Linear(3 * 4 * 4, feat_dim)

    def forward(self, x):
        return self.proj(F.adaptive_avg_pool2d(x, (4, 4)).flatten(1))


def fake_hub_load(repo, arch, **kwargs):
    dims = {"dinov3_convnext_tiny": 768, "dinov3_vits16": 384}
    assert repo == "facebookresearch/dinov3", repo
    return MockHubBackbone(dims[arch])


class TestConvNeXtConfigSpec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_exp6(CONVNEXT_CFG)

    def test_backbone_and_neck(self):
        cfg = self.cfg
        self.assertEqual(cfg.model.backbone, "dinov3_convnext_tiny")
        self.assertTrue(cfg.model.pretrained)
        self.assertEqual(int(cfg.model.embed_dim), 128)
        self.assertTrue(bool(cfg.model.bn_neck))
        self.assertFalse(bool(cfg.model.dinov3.frozen))  # fine-tune baseline
        self.assertEqual(str(cfg.model.dinov3.weights_path), "")

    def test_input_geometry(self):
        cfg = self.cfg
        self.assertEqual(cfg.model.pano.geometry.mode, "native")
        self.assertEqual(cfg.model.patch.geometry.mode, "resize")
        self.assertEqual(list(cfg.model.patch.geometry.target_hw), [224, 224])

    def test_loss_and_negatives_fixed(self):
        cfg = self.cfg
        self.assertEqual(cfg.loss.type, "infonce")
        self.assertTrue(bool(cfg.loss.symmetric))
        self.assertAlmostEqual(float(cfg.loss.temperature), 0.07)
        self.assertEqual(int(cfg.data.hard_negatives), 4)
        self.assertEqual([float(v) for v in cfg.data.hard_negative_range_m],
                         [400.0, 1000.0])

    def test_data_and_resources(self):
        cfg = self.cfg
        self.assertEqual(cfg.data.pano_dirname, "panoramas_800x81")
        self.assertEqual(int(cfg.data.patch_size), 64)
        self.assertEqual(int(cfg.data.batch_size), 8)   # measured ~7 GB on 12 GB GPU
        self.assertEqual(int(cfg.data.num_workers), 0)  # matches executed baseline d066103 exactly

    def test_optimizer_and_eval(self):
        cfg = self.cfg
        self.assertAlmostEqual(float(cfg.optimizer.lr), 5.0e-4)
        self.assertEqual(int(cfg.trainer.max_epochs), 30)
        self.assertTrue(bool(cfg.eval.run_after_training))
        self.assertEqual(int(cfg.eval.gallery_stride_px), 32)
        self.assertEqual(int(cfg.seed), 42)


class TestViT16ConfigSpec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_exp6(VITS16_CFG)

    def test_backbone_and_geometry(self):
        cfg = self.cfg
        self.assertEqual(cfg.model.backbone, "dinov3_vits16")
        self.assertEqual(cfg.model.pano.geometry.mode, "resize_pad")
        self.assertEqual(list(cfg.model.pano.geometry.target_hw), [96, 800])
        self.assertEqual(cfg.model.patch.geometry.mode, "resize")
        self.assertEqual(list(cfg.model.patch.geometry.target_hw), [224, 224])

    def test_resources(self):
        cfg = self.cfg
        self.assertEqual(int(cfg.data.batch_size), 16)  # measured ~8.7 GB on 12 GB GPU
        self.assertEqual(int(cfg.data.num_workers), 0)   # matches executed baseline d066103 exactly

    def test_loss_and_negatives_fixed(self):
        cfg = self.cfg
        self.assertEqual(cfg.loss.type, "infonce")
        self.assertAlmostEqual(float(cfg.loss.temperature), 0.07)
        self.assertEqual([float(v) for v in cfg.data.hard_negative_range_m],
                         [400.0, 1000.0])


class TestControlledComparison(unittest.TestCase):
    """The two exp6 configs may differ ONLY in backbone-specific keys."""

    def test_controlled_keys_match_between_variants(self):
        a = load_exp6(CONVNEXT_CFG)
        b = load_exp6(VITS16_CFG)
        for key in CONTROLLED_KEYS:
            va, vb = get(a, key), get(b, key)
            if hasattr(va, "__iter__") and not isinstance(va, str):
                va, vb = list(va), list(vb)
            self.assertEqual(va, vb, f"controlled key {key} differs between exp6 variants")

    def test_controlled_keys_match_resnet_baseline_values(self):
        # values pinned to the PR #11 ResNet baseline config
        cfg = load_exp6(CONVNEXT_CFG)
        self.assertAlmostEqual(float(get(cfg, "optimizer.lr")), 5.0e-4)
        self.assertEqual(int(get(cfg, "trainer.max_epochs")), 30)
        self.assertEqual([float(v) for v in get(cfg, "data.hard_negative_range_m")],
                         [400.0, 1000.0])
        self.assertEqual(get(cfg, "data.pano_dirname"), "panoramas_800x81")
        self.assertAlmostEqual(float(get(cfg, "loss.temperature")), 0.07)
        self.assertEqual(int(get(cfg, "model.embed_dim")), 128)


class TestModuleWiring(unittest.TestCase):
    """End-to-end build + forward/backward with a mocked hub (no downloads)."""

    def _build(self, cfg_path, overrides=None):
        cfg = load_exp6(cfg_path, overrides)
        with mock.patch("torch.hub.load", side_effect=fake_hub_load):
            module = CrossViewTripletModule(cfg)
        return module

    def _synthetic_batch(self, b=2, nneg=4):
        return {
            "pano": torch.rand(b, 1, 81, 800),
            "patch": torch.rand(b, 1, 64, 64),
            "neg_patches": torch.rand(b, nneg, 1, 64, 64),
            "xy": torch.rand(b, 2),
        }

    def test_convnext_module_forward_backward(self):
        module = self._build(CONVNEXT_CFG)
        self.assertEqual(module.pano_encoder.arch, "dinov3_convnext_tiny")
        self.assertEqual(module.patch_encoder.arch, "dinov3_convnext_tiny")
        # dual NON-shared towers
        self.assertIsNot(module.pano_encoder, module.patch_encoder)
        self.assertIsNot(module.pano_encoder.backbone, module.patch_encoder.backbone)

        batch = self._synthetic_batch()
        z_pano_raw, z_pano = module.encode_pano(batch["pano"])
        z_pos_raw, z_pos = module.encode_patch(batch["patch"])
        z_negs = module._encode_negs(batch)
        self.assertEqual(tuple(z_pano.shape), (2, 128))
        self.assertEqual(tuple(z_pos.shape), (2, 128))
        self.assertEqual(tuple(z_negs.shape), (2, 4, 128))
        # L2-normalized by the module
        self.assertTrue(torch.allclose(z_pano.norm(dim=1), torch.ones(2), atol=1e-5))
        loss = module._infonce_loss(z_pano, z_pos, z_negs)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(module.pano_encoder.fc.weight.grad)
        self.assertIsNotNone(module.patch_encoder.fc.weight.grad)

    def test_vits16_module_forward_backward(self):
        module = self._build(VITS16_CFG)
        self.assertEqual(module.pano_encoder.arch, "dinov3_vits16")
        batch = self._synthetic_batch()
        _, z_pano = module.encode_pano(batch["pano"])
        _, z_pos = module.encode_patch(batch["patch"])
        loss = module._infonce_loss(z_pano, z_pos, module._encode_negs(batch))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_frozen_override(self):
        module = self._build(CONVNEXT_CFG, ["model.dinov3.frozen=true"])
        self.assertTrue(module.pano_encoder.frozen)
        self.assertTrue(module.patch_encoder.frozen)
        for p in module.pano_encoder.backbone.parameters():
            self.assertFalse(p.requires_grad)

    def test_geometry_override_square_ablation(self):
        # the square-squash pano ablation must be expressible as an override
        module = self._build(CONVNEXT_CFG, [
            "model.pano.geometry.mode=resize",
            "model.pano.geometry.target_hw=[224,224]",
        ])
        batch = self._synthetic_batch(b=2, nneg=1)
        _, z_pano = module.encode_pano(batch["pano"])
        self.assertEqual(tuple(z_pano.shape), (2, 128))

    def test_geometry_override_tile_ablation(self):
        module = self._build(CONVNEXT_CFG, [
            "model.pano.geometry.mode=tile",
            "model.pano.geometry.tile_hw=[96,200]",
            "model.pano.geometry.max_tile_w=200",
        ])
        batch = self._synthetic_batch(b=2, nneg=1)
        _, z_pano = module.encode_pano(batch["pano"])
        self.assertEqual(tuple(z_pano.shape), (2, 128))
        self.assertTrue(torch.isfinite(z_pano).all())


if __name__ == "__main__":
    unittest.main()
