"""Tests for src/dinov3_encoder.py (DINOv3 backbone wrapper).

All tests inject tiny mock backbones — NO torch.hub call, NO weight
download, NO network. Run with the project venv:
    .venv/Scripts/python.exe -m unittest tests.test_dinov3_encoder -v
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

from dinov3_encoder import DinoV3Encoder


class MockBackbone(nn.Module):
    """Tiny stand-in for a hub backbone: pooled-input linear -> (B, feat_dim).

    Records the last input it saw so tests can verify preprocessing
    (channel repeat, ImageNet normalization, geometry) exactly.
    """

    def __init__(self, feat_dim=768):
        super().__init__()
        self.proj = nn.Linear(3 * 4 * 4, feat_dim)
        self.feat_dim = feat_dim
        self.last_input = None

    def forward(self, x):
        self.last_input = x.detach().clone()
        pooled = F.adaptive_avg_pool2d(x, (4, 4)).flatten(1)
        return self.proj(pooled)


class MeanBackbone(nn.Module):
    """Returns the per-channel mean of its input: (B, 3). Used to verify
    tile descriptor averaging with hand-computable values."""

    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.last_input = None

    def forward(self, x):
        self.last_input = x.detach().clone()
        return x.mean(dim=(2, 3))


def make_encoder(**kwargs):
    kwargs.setdefault("backbone", MockBackbone())
    return DinoV3Encoder(**kwargs)


class TestConstruction(unittest.TestCase):
    def test_unknown_arch_raises(self):
        with self.assertRaises(ValueError):
            DinoV3Encoder(arch="dinov3_vit7b16", backbone=MockBackbone())

    def test_bad_in_ch_raises(self):
        with self.assertRaises(ValueError):
            make_encoder(in_ch=2)

    def test_output_shape_and_neck(self):
        enc = make_encoder(embed_dim=128, bn_neck=True)
        z = enc(torch.rand(3, 1, 81, 800))
        self.assertEqual(tuple(z.shape), (3, 128))
        self.assertIsNotNone(enc.bn_neck)

    def test_no_bn_neck(self):
        enc = make_encoder(embed_dim=64, bn_neck=False)
        self.assertIsNone(enc.bn_neck)
        z = enc(torch.rand(2, 1, 64, 64))
        self.assertEqual(tuple(z.shape), (2, 64))

    def test_backbone_dim_mismatch_raises(self):
        enc = make_encoder(backbone_dim=999)  # mock returns 768
        with self.assertRaises(RuntimeError):
            enc(torch.rand(1, 1, 8, 8))

    def test_hub_failure_raises_license_guidance(self):
        with mock.patch("torch.hub.load", side_effect=RuntimeError("403 AccessDenied")):
            with self.assertRaises(RuntimeError) as ctx:
                DinoV3Encoder(arch="dinov3_convnext_tiny", pretrained=True)
        msg = str(ctx.exception)
        self.assertIn("DINOv3 License", msg)
        self.assertIn("weights_path", msg)
        self.assertIn("403", msg)

    def test_hub_kwargs_passthrough(self):
        with mock.patch("torch.hub.load", return_value=MockBackbone()) as hub:
            DinoV3Encoder(arch="dinov3_vits16", pretrained=True,
                          weights_path="/tmp/weights.pth")
        _, kwargs = hub.call_args
        self.assertEqual(hub.call_args[0][0], "facebookresearch/dinov3")
        self.assertEqual(hub.call_args[0][1], "dinov3_vits16")
        self.assertTrue(kwargs["pretrained"])
        self.assertEqual(kwargs["weights"], "/tmp/weights.pth")

    def test_hub_default_no_weights_key(self):
        with mock.patch("torch.hub.load", return_value=MockBackbone()) as hub:
            DinoV3Encoder(arch="dinov3_convnext_tiny", pretrained=False)
        _, kwargs = hub.call_args
        self.assertFalse(kwargs["pretrained"])
        self.assertNotIn("weights", kwargs)


class TestPreprocessing(unittest.TestCase):
    def test_grayscale_repeat_and_imagenet_norm(self):
        enc = make_encoder()
        x = torch.full((2, 1, 8, 8), 0.5)
        enc(x)
        seen = enc.backbone.last_input
        self.assertEqual(tuple(seen.shape), (2, 3, 8, 8))
        for c, (m, s) in enumerate(zip(DinoV3Encoder.IMAGENET_MEAN, DinoV3Encoder.IMAGENET_STD)):
            expected = (0.5 - m) / s
            self.assertTrue(torch.allclose(seen[:, c], torch.full_like(seen[:, c], expected)))

    def test_imagenet_norm_disabled(self):
        enc = make_encoder(imagenet_norm=False)
        x = torch.full((2, 1, 4, 4), 0.25)
        enc(x)
        seen = enc.backbone.last_input
        self.assertTrue(torch.allclose(seen, torch.full_like(seen, 0.25)))

    def test_three_channel_input_accepted(self):
        enc = make_encoder(in_ch=3)
        z = enc(torch.rand(2, 3, 16, 16))
        self.assertEqual(tuple(z.shape), (2, 128))

    def test_wrong_channel_count_raises(self):
        enc = make_encoder(in_ch=1)
        with self.assertRaises(ValueError):
            enc(torch.rand(2, 3, 8, 8))
        with self.assertRaises(ValueError):
            enc(torch.rand(2, 8, 8))  # not BCHW

    def test_native_geometry_passthrough_shape(self):
        enc = make_encoder(geometry={"mode": "native"})
        enc(torch.rand(2, 1, 81, 800))
        self.assertEqual(tuple(enc.backbone.last_input.shape), (2, 3, 81, 800))

    def test_resize_pad_geometry_applied(self):
        enc = make_encoder(geometry={"mode": "resize_pad", "target_hw": [96, 800]})
        enc(torch.rand(2, 1, 81, 800))
        seen = enc.backbone.last_input
        self.assertEqual(tuple(seen.shape), (2, 3, 96, 800))
        # padding is applied AFTER normalization with value 0.0, which equals
        # the ImageNet mean color in raw [0, 1] space
        self.assertTrue(torch.all(seen[:, :, 81:, :] == 0.0))
        self.assertFalse(torch.all(seen[:, :, :81, :] == 0.0))

    def test_patch_resize_geometry(self):
        enc = make_encoder(geometry={"mode": "resize", "target_hw": [224, 224]})
        enc(torch.rand(2, 1, 64, 64))
        self.assertEqual(tuple(enc.backbone.last_input.shape), (2, 3, 224, 224))


class TestTilePooling(unittest.TestCase):
    def test_tile_descriptors_averaged_before_neck(self):
        # MeanBackbone returns per-channel means; with tile geometry the
        # encoder must average the T tile vectors, then apply fc (+BN).
        torch.manual_seed(0)
        enc = DinoV3Encoder(arch="dinov3_convnext_tiny", backbone=MeanBackbone(),
                            backbone_dim=3, embed_dim=8, bn_neck=False,
                            geometry={"mode": "tile", "tile_hw": [96, 200],
                                      "max_tile_w": 200})
        enc.eval()
        x = torch.rand(2, 1, 81, 800)
        z = enc(x)
        self.assertEqual(tuple(z.shape), (2, 8))
        # hand-computed expectation: normalize -> 4 tiles of 200 px, each
        # padded 81->96 rows with 0.0 (normalized space) -> MeanBackbone averages
        # over all 96 rows, so each tile vector = content_mean * 81/96 ->
        # average over tiles -> fc
        xn = (x.repeat(1, 3, 1, 1) - enc.input_mean) / enc.input_std
        content_means = xn.reshape(2, 3, 81, 4, 200).mean(dim=(2, 4))  # (2, 3, 4)
        tile_vectors = content_means * (81.0 / 96.0)
        expected = enc.fc(tile_vectors.mean(dim=-1))
        self.assertTrue(torch.allclose(z, expected, atol=1e-5))

    def test_tile_batch_and_count(self):
        enc = DinoV3Encoder(arch="dinov3_convnext_tiny", backbone=MeanBackbone(),
                            backbone_dim=3, embed_dim=8, bn_neck=False,
                            geometry={"mode": "tile", "tile_hw": [96, 200],
                                      "max_tile_w": 200})
        enc(torch.rand(3, 1, 81, 800))
        self.assertEqual(tuple(enc.backbone.last_input.shape), (12, 3, 96, 200))


class TestFrozenVsFinetune(unittest.TestCase):
    def test_frozen_backbone_params_and_mode(self):
        backbone = MockBackbone()
        enc = DinoV3Encoder(arch="dinov3_convnext_tiny", backbone=backbone,
                            frozen=True)
        self.assertTrue(all(not p.requires_grad for p in backbone.parameters()))
        self.assertTrue(all(p.requires_grad for p in enc.fc.parameters()))
        enc.train()
        self.assertFalse(backbone.training)  # kept in eval mode while training
        self.assertTrue(enc.training)

    def test_frozen_backward_only_updates_neck(self):
        enc = make_encoder(frozen=True)
        enc.train()
        loss = enc(torch.rand(4, 1, 32, 32)).pow(2).mean()
        loss.backward()
        self.assertTrue(all(p.grad is None for p in enc.backbone.parameters()))
        self.assertTrue(all(p.grad is not None for p in enc.fc.parameters()))

    def test_finetune_backward_reaches_backbone(self):
        enc = make_encoder(frozen=False)
        enc.train()
        loss = enc(torch.rand(4, 1, 32, 32)).pow(2).mean()
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in enc.backbone.parameters()))

    def test_finetune_backbone_trains_mode(self):
        backbone = MockBackbone()
        enc = DinoV3Encoder(arch="dinov3_convnext_tiny", backbone=backbone,
                            frozen=False)
        enc.train()
        self.assertTrue(backbone.training)


class TestInterfaceParity(unittest.TestCase):
    def test_pooled_returns_backbone_dim(self):
        enc = make_encoder()
        p = enc.pooled(torch.rand(2, 1, 81, 800))
        self.assertEqual(tuple(p.shape), (2, 768))

    def test_state_dict_roundtrip(self):
        enc = make_encoder()
        clone = make_encoder()
        clone.load_state_dict(enc.state_dict(), strict=True)
        x = torch.rand(2, 1, 64, 64)
        enc.eval(); clone.eval()
        self.assertTrue(torch.allclose(enc(x), clone(x)))

    def test_arch_table_matches_verified_dims(self):
        self.assertEqual(DinoV3Encoder.ARCHITECTURES["dinov3_convnext_tiny"], 768)
        self.assertEqual(DinoV3Encoder.ARCHITECTURES["dinov3_vits16"], 384)


if __name__ == "__main__":
    unittest.main()
