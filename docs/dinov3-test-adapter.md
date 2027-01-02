# DINOv3 Test-Inference Adapter

**Branch:** `dinov3-test-adapter` (stacked on `test-inference-pipeline` @ `d8c4d32`, PR #15)
**Date:** 2027-01-02
**Status:** Integration complete, all tests pass. **BLOCKED on DINOv3 license/weights** — no weight download has occurred.

---

## 1. Purpose

Integrate the DINOv3 foundation-model encoders (PR #14, branch `dinov3-exp6` @ `f6a6ba0`) with the test-inference and official JSON submission pipeline (PR #15, branch `test-inference-pipeline` @ `d8c4d32`), so that when the owner supplies license-approved DINOv3 weights, the full pipeline works without another implementation blocker.

This PR is **stacked on PR #15** — it branches from `test-inference-pipeline` and preserves all of PR #15's tested inference/submission code unchanged. PR #14 (`dinov3-exp6`) and PR #9 are also preserved untouched.

---

## 2. What changed

### 2.1 Files added (from PR #14 / `origin/dinov3-exp6`)

| File | Purpose |
|------|---------|
| `src/dinov3_encoder.py` | `DinoV3Encoder` — DINOv3 backbone → descriptor → linear head → optional BN neck. Mirrors `ResNetEncoder` interface exactly. |
| `src/input_geometry.py` | Aspect-preserving input geometry: `native`, `resize`, `resize_pad`, `tile` modes. |
| `configs/exp6_dinov3_convnext_tiny.yaml` | ConvNeXt-T experiment config (native 800×81 pano, 64→224 patch). |
| `configs/exp6_dinov3_vits16.yaml` | ViT-S/16 experiment config (pad-only 96×800 pano, 64→224 patch). |
| `tests/test_dinov3_encoder.py` | 25 unit tests for the encoder wrapper (mocked hub, no downloads). |
| `tests/test_input_geometry.py` | 20 unit tests for the geometry module. |
| `tests/test_exp6_config.py` | 19 config-spec and module-wiring tests. |

### 2.2 Files modified

| File | Change |
|------|--------|
| `src/triplet_module.py` | Added `DinoV3Encoder` import and DINOv3 branch in `_build_view_encoder`. No other changes. |
| `configs/default.yaml` | Added `model.dinov3.{weights_path,frozen,hub_repo}` and `model.{pano,patch}.geometry` config keys. No other changes. |
| `docs/test-inference-pipeline.md` | Corrected §7.2 (DINOv3 does NOT require 224×224 square inputs; both hub architectures accept arbitrary sizes, verified by PR #14). Updated §3, §6.1, §9.2 accordingly. |

### 2.3 Files added (new in this PR)

| File | Purpose |
|------|---------|
| `tests/test_dinov3_test_inference.py` | 25 integration tests: DINOv3 model construction, encode_pano/encode_patch contract, native/pad/tile geometry, frozen gradients, config/checkpoint mismatch, state-dict round-trip, end-to-end inference, and synthetic 10,000-entry submission validation. |
| `docs/dinov3-test-adapter.md` | This document. |

---

## 3. Integration decisions

### 3.1 Reuse, not rewrite

The actual PR #14 implementation (`src/dinov3_encoder.py`, `src/input_geometry.py`) is used verbatim — no second incompatible adapter was written. The `_build_view_encoder` function in `src/triplet_module.py` was extended with the exact DINOv3 branch from PR #14.

### 3.2 Preserved behavior

- **ConvNeXt-T**: native 800×81 pano (fully convolutional, zero geometric distortion) + 64→224 map patches (square→square, aspect preserved).
- **ViT-S/16**: pad-only 96×800 pano (resize_pad with scale=1.0, only pads height 81→96) + 64→224 map patches.
- **Frozen/fine-tune**: `model.dinov3.frozen` controls backbone `requires_grad` and eval-mode behavior.
- **ImageNet normalization**: grayscale → 3-channel repeat → ImageNet mean/std normalization (DINOv3 official preprocessing).
- **State-dict loading**: standard Lightning `state_dict` with `pano_encoder.*` / `patch_encoder.*` keys, same as all other backbones.
- **`encode_pano`/`encode_patch` contract**: unchanged — `(raw, l2_normalized)` tuples consumed by `MapGallery` and `knn_localize`.

### 3.3 What was NOT brought in from `dinov3-exp6`

The `dinov3-exp6` branch also contains EMA (`src/ema.py`), device-resolution changes (`src/evaluate.py`, `scripts/evaluate.py`, `scripts/train.py`), and docs changes. These are **separate concerns** and were deliberately excluded to keep this PR focused on the DINOv3 ↔ test-inference integration.

---

## 4. Correction to docs/test-inference-pipeline.md §7.2

The previous §7.2 stated that "DINOv3 expects square ~224×224 inputs" and prescribed a 224×224 cache + a new encoder adapter. **This was incorrect.**

PR #14 verified against the official hub models (`pretrained=False`) that **both** architectures accept **arbitrary input sizes**:

- `dinov3_convnext_tiny` (ConvNeXt-T): fully convolutional — verified at 81×800, 96×800, 224×224.
- `dinov3_vits16` (ViT-S/16): RoPE positional embeddings computed from actual H, W — verified at 81×800, 96×800, 224×224.

**Square 224×224 is NOT a general DINOv3 requirement.** Square-squash (`geometry: {mode: "resize", target_hw: [224, 224]}` on a 10:1 panorama) is only an explicit ablation. No 224×224 cache is needed — the same 800×81 cache used by the ResNet track works for DINOv3 because the geometry transform happens inside the encoder.

---

## 5. Test evidence (2027-01-02, CPU, this workspace)

### 5.1 Test counts

| Suite | Tests | Status |
|-------|-------|--------|
| Pre-existing (PR #15 + earlier) | 80 | PASS |
| `tests/test_dinov3_encoder.py` | 25 | PASS |
| `tests/test_input_geometry.py` | 20 | PASS |
| `tests/test_exp6_config.py` | 19 | PASS |
| `tests/test_dinov3_test_inference.py` (new) | 25 | PASS |
| **Total** | **169** | **ALL PASS** |

### 5.2 Integration test coverage

`tests/test_dinov3_test_inference.py` covers:

- **Model construction**: ConvNeXt-T and ViT-S/16 modules build from config with mocked hub; unknown backbone raises; VAE loss + DINOv3 rejected.
- **encode_pano/encode_patch contract**: output shapes (B, 128), L2 normalization, raw + normalized tuples.
- **Native geometry**: ConvNeXt-T pano backbone sees (B, 3, 81, 800) — no resize.
- **Pad geometry**: ViT-S/16 pano backbone sees (B, 3, 96, 800) — pad-only, rows 81–95 are 0.0 (ImageNet mean in normalized space).
- **Patch geometry**: both architectures resize 64×64 patches to 224×224.
- **ImageNet normalization**: verified channel-wise against `DinoV3Encoder.IMAGENET_MEAN/STD`.
- **Tile ablation**: tile geometry produces finite (B, 128) embeddings.
- **Square-squash ablation**: resize to 224×224 works as an explicit override.
- **Frozen gradients**: frozen backbone gets no gradients; fc/bn_neck do. Fine-tune reaches backbone.
- **State-dict round-trip**: `load_state_dict(strict=True)` produces identical outputs.
- **Checkpoint round-trip**: synthetic Lightning checkpoint loads via `load_model_from_checkpoint`.
- **Config/checkpoint mismatch**: ConvNeXt checkpoint + ViT-S/16 config raises; wrong `embed_dim` raises.
- **End-to-end inference**: full `run_test_inference` with DINOv3 model produces in-bounds predictions.
- **Submission validator**: 10,000 synthetic in-bounds predictions pass; 8/10,000 rejected (missing IDs); out-of-bounds coordinates rejected; DINOv3 inference output flows through the validator cleanly.

### 5.3 py_compile

All source, script, and test files compile cleanly:
```
py_compile OK: src/dinov3_encoder.py src/input_geometry.py src/triplet_module.py
  src/test_inference.py src/submission.py src/pano_cache.py
  scripts/build_test_cache.py scripts/test_inference.py scripts/make_submission.py
  tests/test_dinov3_encoder.py tests/test_input_geometry.py tests/test_exp6_config.py
  tests/test_dinov3_test_inference.py tests/test_test_inference.py
  tests/test_submission.py tests/test_pano_cache.py
```

### 5.4 Resource usage

- CPU-only, `num_workers=0`, no GPU work.
- Free RAM during testing: ~3.3–3.6 GB (threshold: stop below 2.5 GB — never approached).
- No real-hub `pretrained=False` shape smoke was run (free RAM did not exceed 5 GB). PR #14's already-verified real-architecture checks (both hub models at 81×800, 96×800, 224×224) are relied upon instead.

---

## 6. Remaining blocker: DINOv3 license / weights

**DINOv3 weights have NOT been downloaded.** The direct `dl.fbaipublicfiles.com` URLs return 403 AccessDenied without accepting Meta's license-acceptance form (verified 2027-01-02 by PR #14).

To unblock:

1. **Accept the license** at https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/
2. **Download** the `.pth` locally (NOT into this repo):
   - ConvNeXt-T: `dinov3_convnext_tiny_pretrain_lvd1689m-*.pth`
   - ViT-S/16: `dinov3_vits16_pretrain_lvd1689m-*.pth`
3. **Install termcolor** into this workspace's gitignored `cache/pydeps` (the hub repo clone needs it):
   ```bash
   pip install --target cache/pydeps termcolor
   # Then prefix commands with:
   PYTHONPATH=cache/pydeps ...
   ```
   Never modify the shared project venv.

---

## 7. Gated commands (after weights + resources are available)

### 7.1 8-pano smoke (DINOv3 ConvNeXt-T)

```bash
# (a) Build 8-image test cache at 800x81 (same as ResNet track — no separate cache needed)
PYTHONPATH=cache/pydeps python scripts/build_test_cache.py \
    --input  /c/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/test_extracted/test/panoramas \
    --output cache/test_panoramas_800x81 \
    --max-dim 800 --aniso 1 --resample box --limit 8

# (b) Run 8-pano inference with a DINOv3 ConvNeXt-T checkpoint
PYTHONPATH=cache/pydeps python scripts/test_inference.py \
    --checkpoint checkpoints/exp6-dinov3-convnext-tiny/best-epoch=NN.ckpt \
    --config configs/exp6_dinov3_convnext_tiny.yaml \
    --config configs/test_inference.yaml \
    --test-map-dir /c/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/test_extracted/test/map \
    --pano-cache-dir cache/test_panoramas_800x81 \
    --output-dir cache/test_inference_dinov3_smoke \
    --max-panoramas 8 --device cpu --batch-size 8 \
    --gallery-stride-px 32 --gallery-patch-size 64 --gallery-max-positions 500 \
    model.dinov3.weights_path=/absolute/path/to/dinov3_convnext_tiny_pretrain_lvd1689m.pth

# (c) Build + validate official submission JSON from the raw predictions
PYTHONPATH=cache/pydeps python scripts/make_submission.py \
    --predictions cache/test_inference_dinov3_smoke/test_predictions_raw.json \
    --test-pano-dir /c/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/test_extracted/test/panoramas \
    --test-map-dir  /c/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/test_extracted/test/map \
    --output cache/submission_dinov3_smoke.json
```

### 7.2 Full run (10,000 panos, gated behind coordinator signal)

```bash
# (A) FULL test cache — 10,000 images, 800x81 (~247 MB, ~6 min CPU)
PYTHONPATH=cache/pydeps python scripts/build_test_cache.py \
    --input  /c/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/test_extracted/test/panoramas \
    --output cache/test_panoramas_800x81 \
    --max-dim 800 --aniso 1 --resample box --limit 10000 --allow-full

# (B) FULL test inference — 10,000 panos, stride-32 gallery (~21,840 pos)
PYTHONPATH=cache/pydeps python scripts/test_inference.py \
    --checkpoint checkpoints/exp6-dinov3-convnext-tiny/best-epoch=NN.ckpt \
    --config configs/exp6_dinov3_convnext_tiny.yaml \
    --config configs/test_inference.yaml \
    --test-map-dir /c/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/test_extracted/test/map \
    --pano-cache-dir cache/test_panoramas_800x81 \
    --output-dir cache/test_inference_dinov3_full \
    --max-panoramas 10000 --allow-full --device cpu --batch-size 64 \
    --gallery-stride-px 32 --gallery-patch-size 64 --top-k 10 \
    model.dinov3.weights_path=/absolute/path/to/dinov3_convnext_tiny_pretrain_lvd1689m.pth

# (C) Build + validate the official submission JSON (never submits)
PYTHONPATH=cache/pydeps python scripts/make_submission.py \
    --predictions cache/test_inference_dinov3_full/test_predictions_raw.json \
    --test-pano-dir /c/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/test_extracted/test/panoramas \
    --test-map-dir  /c/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/test_extracted/test/map \
    --output cache/submission_dinov3_official.json
```

For ViT-S/16, replace `configs/exp6_dinov3_convnext_tiny.yaml` with `configs/exp6_dinov3_vits16.yaml` and use the ViT-S/16 weights path.

---

## 8. Compatibility limits

- **Lightning checkpoints store no hyperparameters** — the training config must be passed at inference (same limitation as all other backbones, verified with exp5).
- **DINOv3 + VAE losses**: rejected at model construction (`VAE losses currently require model.backbone=conv`).
- **termcolor**: required by the DINOv3 hub repo clone. Install into `cache/pydeps` with `pip --target`; never modify the shared venv.
- **No real-hub smoke in this PR**: free RAM (~3.5 GB) did not exceed the 5 GB threshold for an optional `pretrained=False` real-hub shape smoke. PR #14's verified real-architecture checks are relied upon.

---

## 9. What is deliberately NOT in this PR

- No weights, images, caches, checkpoints, predictions, logs, secrets, or MLFlow artifacts in Git (all generated outputs are in gitignored `cache/`).
- No weight downloads (license gate not yet accepted by the owner).
- No full 10,000-image runs (gated, §7.2).
- No GPU work, no training, no pseudo-labeling, no paid APIs, no writes to the live checkout or Synology.
- No submission to Kelvins (human-only).
- No merge / no "ready for review" marking (draft PR only, stacked on PR #15).
- No EMA, device-resolution, or other unrelated changes from `dinov3-exp6`.

---

## 10. Stacked-PR relationship

```
origin/main (aecebea)
  └── PR #9 / PR #13 (preserved, untouched)
        └── test-inference-pipeline (d8c4d32) — PR #15 (draft)
              └── dinov3-test-adapter (this branch) — PR #XX (draft, stacked on #15)
                    └── integrates: dinov3-exp6 (f6a6ba0) — PR #14 (preserved, untouched)
```

This PR branches from `test-inference-pipeline` and adds only DINOv3 integration code, configs, tests, and docs. All PR #15 code is preserved unchanged. PR #14 and PR #9 are not modified.
