"""Focused tests for configurable torchvision ResNet cross-view encoders."""

import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from config import load_config  # noqa: E402
from encoders import ConvEncoder, ResNetEncoder  # noqa: E402
from triplet_module import CrossViewTripletModule  # noqa: E402


class ResNetEncoderTest(unittest.TestCase):
    def test_grayscale_is_repeated_without_normalization(self):
        encoder = ResNetEncoder(
            arch="resnet18", pretrained=False, imagenet_norm=False, embed_dim=16)
        x = torch.rand(2, 1, 5, 7)
        prepared = encoder._prepare_input(x)
        self.assertEqual(prepared.shape, (2, 3, 5, 7))
        for channel in range(3):
            self.assertTrue(torch.equal(prepared[:, channel], x[:, 0]))

    def test_imagenet_normalization_is_per_channel(self):
        encoder = ResNetEncoder(
            arch="resnet18", pretrained=False, imagenet_norm=True, embed_dim=16)
        x = torch.rand(2, 1, 5, 7)
        prepared = encoder._prepare_input(x)
        repeated = x.repeat(1, 3, 1, 1)
        expected = (repeated - encoder.input_mean) / encoder.input_std
        self.assertTrue(torch.allclose(prepared, expected))

    def test_forward_backward_and_state_dict_roundtrip(self):
        torch.manual_seed(0)
        encoder = ResNetEncoder(
            arch="resnet18", pretrained=False, embed_dim=16, bn_neck=True)
        x = torch.rand(2, 1, 64, 64)
        z = encoder(x)
        self.assertEqual(z.shape, (2, 16))
        self.assertTrue(torch.isfinite(z).all())
        z.square().mean().backward()
        self.assertIsNotNone(encoder.features[0].weight.grad)

        restored = ResNetEncoder(
            arch="resnet18", pretrained=False, embed_dim=16, bn_neck=True)
        restored.load_state_dict(encoder.state_dict(), strict=True)
        restored.eval()
        encoder.eval()
        with torch.no_grad():
            self.assertTrue(torch.allclose(restored(x), encoder(x)))

    def test_panorama_input_shape(self):
        encoder = ResNetEncoder(
            arch="resnet18", pretrained=False, embed_dim=16).eval()
        with torch.no_grad():
            z = encoder(torch.rand(2, 1, 81, 200))
        self.assertEqual(z.shape, (2, 16))
        self.assertTrue(torch.isfinite(z).all())


class BackboneConfigTest(unittest.TestCase):
    def setUp(self):
        self.default_config = str(REPO_ROOT / "configs" / "default.yaml")

    def test_default_remains_conv_encoder(self):
        cfg = load_config([self.default_config])
        module = CrossViewTripletModule(cfg)
        self.assertIsInstance(module.pano_encoder, ConvEncoder)
        self.assertIsInstance(module.patch_encoder, ConvEncoder)

    def test_resnet_factory_builds_both_towers(self):
        cfg = load_config([self.default_config], [
            "loss.type=infonce",
            "model.backbone=resnet18",
            "model.pretrained=false",
            "model.embed_dim=16",
        ])
        module = CrossViewTripletModule(cfg)
        self.assertIsInstance(module.pano_encoder, ResNetEncoder)
        self.assertIsInstance(module.patch_encoder, ResNetEncoder)
        self.assertEqual(module.pano_encoder.embed_dim, 16)
        self.assertEqual(module.patch_encoder.embed_dim, 16)
        self.assertFalse(module.pano_encoder.pretrained)

    def test_vae_rejects_resnet_backbone_clearly(self):
        cfg = load_config([self.default_config], [
            "loss.type=vae",
            "model.backbone=resnet18",
            "model.pretrained=false",
        ])
        with self.assertRaisesRegex(ValueError, "VAE losses currently require"):
            CrossViewTripletModule(cfg)


if __name__ == "__main__":
    unittest.main()
