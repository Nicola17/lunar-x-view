"""Integration tests: DINOv3 encoder + test-inference pipeline + submission validator.

Covers the full path from DINOv3 config -> CrossViewTripletModule ->
encode_pano/encode_patch -> test inference -> official JSON submission
validation, all with MOCKED hub backbones (no network, no weight downloads).

Run:  python -m unittest tests.test_dinov3_test_inference -v
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from config import load_config  # noqa: E402
from triplet_module import CrossViewTripletModule  # noqa: E402

DEFAULT_CFG = REPO_ROOT / "configs" / "default.yaml"
CONVNEXT_CFG = REPO_ROOT / "configs" / "exp6_dinov3_convnext_tiny.yaml"
VITS16_CFG = REPO_ROOT / "configs" / "exp6_dinov3_vits16.yaml"

# Verified test map bounds (test_map_metadata.json, ROI4)
TEST_BOUNDS = {"xmin": -5310.0, "xmax": 5370.0, "ymin": -26990.0, "ymax": 26980.0}


class MockHubBackbone(nn.Module):
    """Tiny hub stand-in: pooled-input linear -> (B, feat_dim). Records input."""

    def __init__(self, feat_dim):
        super().__init__()
        self.proj = nn.Linear(3 * 4 * 4, feat_dim)
        self.feat_dim = feat_dim
        self.last_input = None

    def forward(self, x):
        self.last_input = x.detach().clone()
        return self.proj(F.adaptive_avg_pool2d(x, (4, 4)).flatten(1))


def fake_hub_load(repo, arch, **kwargs):
    dims = {"dinov3_convnext_tiny": 768, "dinov3_vits16": 384}
    assert repo == "facebookresearch/dinov3", repo
    return MockHubBackbone(dims[arch])


def build_module(cfg_path, overrides=None):
    """Build a CrossViewTripletModule with a mocked torch.hub.load."""
    cfg = load_config([str(DEFAULT_CFG), str(cfg_path)], overrides)
    with mock.patch("torch.hub.load", side_effect=fake_hub_load):
        module = CrossViewTripletModule(cfg)
    return module, cfg


def write_synthetic_dinov3_checkpoint(root: Path, cfg_path, overrides=None):
    """Create a synthetic Lightning checkpoint for a DINOv3 model (mocked hub)."""
    module, cfg = build_module(cfg_path, overrides)
    ckpt = root / "synthetic_dinov3.ckpt"
    torch.save({"state_dict": module.state_dict(), "epoch": 0}, ckpt)
    return ckpt, cfg


def write_synthetic_test_region(root: Path, n_panos=4, pano_w=800, pano_h=81,
                                 map_w=40, map_h=30, seed=0):
    """Create a synthetic test region: map + metadata + pano cache dir."""
    from PIL import Image
    rng = np.random.default_rng(seed)
    map_dir = root / "map"
    map_dir.mkdir(parents=True)
    Image.fromarray(rng.integers(0, 255, (map_h, map_w), dtype=np.uint8)).save(
        map_dir / "map.png")
    meta = {
        "bounds_metres": {"xmin": -5310.0, "xmax": -5310.0 + map_w * 5,
                           "ymin": 26980.0 - map_h * 5, "ymax": 26980.0},
        "resolution_metres_per_pixel": {"x": 5, "y": 5},
    }
    (map_dir / "test_map_metadata.json").write_text(json.dumps(meta))

    pano_dir = root / "panos"
    pano_dir.mkdir()
    ids = []
    for i in range(1, n_panos + 1):
        pid = f"{i:05d}.png"
        Image.fromarray(rng.integers(0, 255, (pano_h, pano_w), dtype=np.uint8)).save(
            pano_dir / pid)
        ids.append(pid)
    return map_dir, pano_dir, ids


class TestDinoV3ModelConstruction(unittest.TestCase):
    """Model construction from DINOv3 configs with mocked hub."""

    def test_convnext_module_builds(self):
        module, cfg = build_module(CONVNEXT_CFG)
        self.assertEqual(module.pano_encoder.arch, "dinov3_convnext_tiny")
        self.assertEqual(module.patch_encoder.arch, "dinov3_convnext_tiny")
        self.assertIsNot(module.pano_encoder, module.patch_encoder)
        self.assertIsNot(module.pano_encoder.backbone, module.patch_encoder.backbone)

    def test_vits16_module_builds(self):
        module, cfg = build_module(VITS16_CFG)
        self.assertEqual(module.pano_encoder.arch, "dinov3_vits16")
        self.assertEqual(module.patch_encoder.arch, "dinov3_vits16")

    def test_unknown_backbone_raises(self):
        cfg = load_config([str(DEFAULT_CFG)], ["model.backbone=dinov3_vit7b16"])
        with self.assertRaises(ValueError) as ctx:
            CrossViewTripletModule(cfg)
        self.assertIn("unknown model.backbone", str(ctx.exception))

    def test_dinov3_vae_loss_rejected(self):
        cfg = load_config([str(DEFAULT_CFG), str(CONVNEXT_CFG)],
                          ["loss.type=vae"])
        with self.assertRaises(ValueError) as ctx:
            CrossViewTripletModule(cfg)
        self.assertIn("VAE", str(ctx.exception))


class TestEncodePanoPatchContract(unittest.TestCase):
    """encode_pano/encode_patch shapes, normalization, and geometry."""

    def test_convnext_encode_shapes(self):
        module, _ = build_module(CONVNEXT_CFG)
        module.eval()
        pano = torch.rand(2, 1, 81, 800)
        patch = torch.rand(2, 1, 64, 64)
        raw_p, z_p = module.encode_pano(pano)
        raw_m, z_m = module.encode_patch(patch)
        self.assertEqual(tuple(raw_p.shape), (2, 128))
        self.assertEqual(tuple(z_p.shape), (2, 128))
        self.assertEqual(tuple(raw_m.shape), (2, 128))
        self.assertEqual(tuple(z_m.shape), (2, 128))
        # L2-normalized outputs
        self.assertTrue(torch.allclose(z_p.norm(dim=1), torch.ones(2), atol=1e-5))
        self.assertTrue(torch.allclose(z_m.norm(dim=1), torch.ones(2), atol=1e-5))

    def test_vits16_encode_shapes(self):
        module, _ = build_module(VITS16_CFG)
        module.eval()
        pano = torch.rand(2, 1, 81, 800)
        patch = torch.rand(2, 1, 64, 64)
        _, z_p = module.encode_pano(pano)
        _, z_m = module.encode_patch(patch)
        self.assertEqual(tuple(z_p.shape), (2, 128))
        self.assertEqual(tuple(z_m.shape), (2, 128))

    def test_convnext_native_geometry_passthrough(self):
        """ConvNeXt-T pano geometry is native: backbone sees 81x800 directly."""
        module, _ = build_module(CONVNEXT_CFG)
        module.eval()
        pano = torch.rand(1, 1, 81, 800)
        module.encode_pano(pano)
        seen = module.pano_encoder.backbone.last_input
        # native: 3 channels (grayscale repeated), 81x800 preserved
        self.assertEqual(tuple(seen.shape), (1, 3, 81, 800))

    def test_vits16_resize_pad_geometry(self):
        """ViT-S/16 pano geometry is resize_pad 96x800: pad-only, no resample."""
        module, _ = build_module(VITS16_CFG)
        module.eval()
        pano = torch.rand(1, 1, 81, 800)
        module.encode_pano(pano)
        seen = module.pano_encoder.backbone.last_input
        self.assertEqual(tuple(seen.shape), (1, 3, 96, 800))
        # rows 81..95 are padding (0.0 in normalized space = ImageNet mean)
        self.assertTrue(torch.all(seen[:, :, 81:, :] == 0.0))
        self.assertFalse(torch.all(seen[:, :, :81, :] == 0.0))

    def test_patch_resize_to_224(self):
        """Map patches 64x64 -> 224x224 for both architectures."""
        for cfg_path in (CONVNEXT_CFG, VITS16_CFG):
            module, _ = build_module(cfg_path)
            module.eval()
            patch = torch.rand(1, 1, 64, 64)
            module.encode_patch(patch)
            seen = module.patch_encoder.backbone.last_input
            self.assertEqual(tuple(seen.shape), (1, 3, 224, 224),
                             f"patch geometry wrong for {cfg_path.name}")

    def test_imagenet_normalization_applied(self):
        module, _ = build_module(CONVNEXT_CFG)
        module.eval()
        x = torch.full((1, 1, 8, 8), 0.5)
        module.pano_encoder(x)
        seen = module.pano_encoder.backbone.last_input
        from dinov3_encoder import DinoV3Encoder
        for c, (m, s) in enumerate(zip(DinoV3Encoder.IMAGENET_MEAN,
                                       DinoV3Encoder.IMAGENET_STD)):
            expected = (0.5 - m) / s
            self.assertTrue(torch.allclose(
                seen[:, c], torch.full_like(seen[:, c], expected)))

    def test_tile_geometry_ablation(self):
        """Tile geometry works through the full module."""
        module, _ = build_module(CONVNEXT_CFG, [
            "model.pano.geometry.mode=tile",
            "model.pano.geometry.tile_hw=[96,200]",
            "model.pano.geometry.max_tile_w=200",
        ])
        module.eval()
        pano = torch.rand(2, 1, 81, 800)
        _, z_p = module.encode_pano(pano)
        self.assertEqual(tuple(z_p.shape), (2, 128))
        self.assertTrue(torch.isfinite(z_p).all())

    def test_square_squash_ablation(self):
        """Square-squash (resize to 224x224) works as an explicit ablation."""
        module, _ = build_module(CONVNEXT_CFG, [
            "model.pano.geometry.mode=resize",
            "model.pano.geometry.target_hw=[224,224]",
        ])
        module.eval()
        pano = torch.rand(2, 1, 81, 800)
        module.encode_pano(pano)
        seen = module.pano_encoder.backbone.last_input
        self.assertEqual(tuple(seen.shape), (2, 3, 224, 224))


class TestFrozenGradients(unittest.TestCase):
    """Frozen vs fine-tune gradient flow through the module."""

    def test_frozen_backbone_no_grad(self):
        module, _ = build_module(CONVNEXT_CFG, ["model.dinov3.frozen=true"])
        for enc in (module.pano_encoder, module.patch_encoder):
            self.assertTrue(enc.frozen)
            self.assertTrue(all(not p.requires_grad
                                for p in enc.backbone.parameters()))
            self.assertTrue(all(p.requires_grad for p in enc.fc.parameters()))

    def test_frozen_backward_only_updates_neck(self):
        module, _ = build_module(CONVNEXT_CFG, ["model.dinov3.frozen=true"])
        module.train()
        pano = torch.rand(2, 1, 81, 800)
        patch = torch.rand(2, 1, 64, 64)
        _, z_p = module.encode_pano(pano)
        _, z_m = module.encode_patch(patch)
        loss = module._infonce_loss(z_p, z_m)
        loss.backward()
        for enc in (module.pano_encoder, module.patch_encoder):
            self.assertTrue(all(p.grad is None for p in enc.backbone.parameters()))
            self.assertTrue(all(p.grad is not None for p in enc.fc.parameters()))

    def test_finetune_backward_reaches_backbone(self):
        module, _ = build_module(CONVNEXT_CFG, ["model.dinov3.frozen=false"])
        module.train()
        pano = torch.rand(2, 1, 81, 800)
        patch = torch.rand(2, 1, 64, 64)
        _, z_p = module.encode_pano(pano)
        _, z_m = module.encode_patch(patch)
        loss = module._infonce_loss(z_p, z_m)
        loss.backward()
        for enc in (module.pano_encoder, module.patch_encoder):
            self.assertTrue(all(p.grad is not None
                                for p in enc.backbone.parameters()))


class TestCheckpointRoundTrip(unittest.TestCase):
    """State-dict round-trip and config/checkpoint mismatch detection."""

    def test_state_dict_roundtrip(self):
        module1, _ = build_module(CONVNEXT_CFG)
        module2, _ = build_module(CONVNEXT_CFG)
        module2.load_state_dict(module1.state_dict(), strict=True)
        module1.eval()
        module2.eval()
        x = torch.rand(2, 1, 81, 800)
        self.assertTrue(torch.allclose(
            module1.encode_pano(x)[1], module2.encode_pano(x)[1]))

    def test_checkpoint_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ckpt, _ = write_synthetic_dinov3_checkpoint(tmp, CONVNEXT_CFG)
            from test_inference import load_model_from_checkpoint
            with mock.patch("torch.hub.load", side_effect=fake_hub_load):
                model, cfg, epoch = load_model_from_checkpoint(
                    ckpt, [DEFAULT_CFG, CONVNEXT_CFG], device="cpu")
            self.assertEqual(epoch, 0)
            self.assertFalse(model.training)
            self.assertEqual(model.pano_encoder.arch, "dinov3_convnext_tiny")

    def test_config_checkpoint_mismatch_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ckpt, _ = write_synthetic_dinov3_checkpoint(tmp, CONVNEXT_CFG)
            from test_inference import load_model_from_checkpoint
            # Try loading a ConvNeXt checkpoint with the ViT-S/16 config
            with mock.patch("torch.hub.load", side_effect=fake_hub_load):
                with self.assertRaises(Exception):
                    load_model_from_checkpoint(
                        ckpt, [DEFAULT_CFG, VITS16_CFG], device="cpu")

    def test_embed_dim_mismatch_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ckpt, _ = write_synthetic_dinov3_checkpoint(tmp, CONVNEXT_CFG)
            from test_inference import load_model_from_checkpoint
            with mock.patch("torch.hub.load", side_effect=fake_hub_load):
                with self.assertRaises(Exception):
                    load_model_from_checkpoint(
                        ckpt, [DEFAULT_CFG, CONVNEXT_CFG],
                        overrides=["model.embed_dim=999"], device="cpu")


class TestEndToEndInference(unittest.TestCase):
    """Full test-inference pipeline with a DINOv3 model (mocked hub)."""

    def test_convnext_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            # Map must be large enough for 64px gallery patches
            map_dir, pano_dir, ids = write_synthetic_test_region(
                tmp, n_panos=4, pano_w=800, pano_h=81, map_w=200, map_h=200)
            ckpt, _ = write_synthetic_dinov3_checkpoint(tmp, CONVNEXT_CFG)

            from test_inference import run_test_inference
            with mock.patch("torch.hub.load", side_effect=fake_hub_load):
                result = run_test_inference(
                    checkpoint_path=ckpt,
                    config_paths=[DEFAULT_CFG, CONVNEXT_CFG],
                    test_map_dir=map_dir,
                    pano_cache_dir=pano_dir,
                    output_dir=tmp / "out",
                    device="cpu",
                    batch_size=2,
                    max_panoramas=4,
                    gallery_stride_px=32,
                    gallery_patch_size=64,
                    top_k=3,
                )

            preds = result["predictions"]
            self.assertEqual(set(preds.keys()), set(ids))
            b = result["summary"]["map_bounds_m"]
            for pid, p in preds.items():
                self.assertTrue(np.isfinite(p["x"]) and np.isfinite(p["y"]))
                self.assertTrue(b["xmin"] <= p["x"] <= b["xmax"])
                self.assertTrue(b["ymin"] <= p["y"] <= b["ymax"])

    def test_vits16_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            map_dir, pano_dir, ids = write_synthetic_test_region(
                tmp, n_panos=2, pano_w=800, pano_h=81, map_w=200, map_h=200)
            ckpt, _ = write_synthetic_dinov3_checkpoint(tmp, VITS16_CFG)

            from test_inference import run_test_inference
            with mock.patch("torch.hub.load", side_effect=fake_hub_load):
                result = run_test_inference(
                    checkpoint_path=ckpt,
                    config_paths=[DEFAULT_CFG, VITS16_CFG],
                    test_map_dir=map_dir,
                    pano_cache_dir=pano_dir,
                    output_dir=tmp / "out",
                    device="cpu",
                    batch_size=2,
                    max_panoramas=2,
                    gallery_stride_px=32,
                    gallery_patch_size=64,
                    top_k=3,
                )
            self.assertEqual(len(result["predictions"]), 2)


class TestSubmissionValidatorIntegration(unittest.TestCase):
    """Synthetic DINOv3 predictions through the official 10,000-entry validator."""

    def test_synthetic_10k_predictions_valid(self):
        """10,000 synthetic in-bounds predictions pass the official validator."""
        from submission import expected_test_ids, validate_submission

        ids = expected_test_ids()  # canonical 00001.png..10000.png
        self.assertEqual(len(ids), 10000)

        rng = np.random.default_rng(42)
        sub = {}
        for pid in ids:
            sub[pid] = {
                "x": float(rng.uniform(TEST_BOUNDS["xmin"], TEST_BOUNDS["xmax"])),
                "y": float(rng.uniform(TEST_BOUNDS["ymin"], TEST_BOUNDS["ymax"])),
            }

        issues = validate_submission(sub, ids, bounds=TEST_BOUNDS)
        self.assertEqual(issues, [], f"validation failed: {issues[:5]}")

    def test_incomplete_predictions_rejected(self):
        """Fewer than 10,000 entries are correctly rejected."""
        from submission import expected_test_ids, validate_submission

        all_ids = expected_test_ids()
        ids = all_ids[:8]
        sub = {pid: {"x": 0.0, "y": 0.0} for pid in ids}
        issues = validate_submission(sub, all_ids, bounds=TEST_BOUNDS)
        self.assertTrue(len(issues) > 0)
        self.assertTrue(any("missing" in issue.lower() for issue in issues))

    def test_out_of_bounds_coordinates_rejected(self):
        """Coordinates outside the test map bounds are rejected."""
        from submission import expected_test_ids, validate_submission

        ids = expected_test_ids()
        sub = {pid: {"x": 99999.0, "y": 0.0} for pid in ids}
        issues = validate_submission(sub, ids, bounds=TEST_BOUNDS)
        self.assertTrue(len(issues) > 0)
        self.assertTrue(any("outside" in issue.lower() for issue in issues))

    def test_dinov3_predictions_flow_to_validator(self):
        """End-to-end: DINOv3 model -> inference -> raw preds -> official validator."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            map_dir, pano_dir, ids = write_synthetic_test_region(
                tmp, n_panos=4, pano_w=800, pano_h=81, map_w=200, map_h=200)
            ckpt, _ = write_synthetic_dinov3_checkpoint(tmp, CONVNEXT_CFG)

            from test_inference import run_test_inference
            with mock.patch("torch.hub.load", side_effect=fake_hub_load):
                result = run_test_inference(
                    checkpoint_path=ckpt,
                    config_paths=[DEFAULT_CFG, CONVNEXT_CFG],
                    test_map_dir=map_dir,
                    pano_cache_dir=pano_dir,
                    output_dir=tmp / "out",
                    device="cpu",
                    batch_size=2,
                    max_panoramas=4,
                    gallery_stride_px=32,
                    gallery_patch_size=64,
                    top_k=3,
                )

            # Extract (x, y) from raw predictions and validate against the
            # synthetic region's expected IDs and bounds
            from submission import validate_submission
            preds = result["predictions"]
            sub = {pid: {"x": p["x"], "y": p["y"]} for pid, p in preds.items()}
            b = result["summary"]["map_bounds_m"]
            issues = validate_submission(sub, ids, bounds=b)
            self.assertEqual(issues, [], f"DINOv3 predictions failed validation: {issues}")


if __name__ == "__main__":
    unittest.main()
