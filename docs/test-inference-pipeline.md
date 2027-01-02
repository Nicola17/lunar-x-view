# Test-Inference Pipeline & Official Submission Packaging

**Branch:** `test-inference-pipeline` (from `origin/main` @ `aecebea`)
**Date:** 2027-01-02
**Status:** Smoke-tested. Full 10,000-image runs are **GATED** — they require a
separate coordinator signal after disk/RAM review.

---

## 1. What this adds

Removes the remaining test-data and submission-format blockers for every model
track (DINOv3, ring-negative, ResNet baseline, later geometry models):

| Component | File | Purpose |
|-----------|------|---------|
| Submission writer/validator | `src/submission.py` | Official Kelvins JSON format: build, validate, write deterministically |
| Shared cache resampling | `src/pano_cache.py` | EXACT BOX area-average logic extracted from the verified `scripts/convert_panoramas.py` |
| Test-cache CLI | `scripts/build_test_cache.py` | Generate downscaled test caches; smoke-gated at 8 images; train-equivalence verification |
| Test inference module | `src/test_inference.py` | Model-agnostic inference: config+checkpoint+device → raw predictions + report |
| Test inference CLI | `scripts/test_inference.py` | Smoke-gated CLI; outputs confined to gitignored `cache/` |
| Submission builder CLI | `scripts/make_submission.py` | Raw predictions → validated official JSON (never submits) |
| Tests | `tests/test_submission.py`, `tests/test_pano_cache.py`, `tests/test_test_inference.py` | 68 new unit tests (80 total suite) |

**Nothing in this PR submits anything to Kelvins.** Submission is a human-only
action (see §8).

---

## 2. Verified official format and sources

All facts below were re-verified against primary sources on 2027-01-02, not
copied blindly from prior reports.

### 2.1 Submission format (https://kelvins.esa.int/lunar-x-view/submission-rules/)

- **ONE JSON object** — not CSV. The legacy `src/inference.py` wrote CSV; that
  is wrong for the official submission and is superseded by `src/submission.py`.
- **Exactly one entry per test panorama** (10,000 entries).
- Shape: `{"00001.png": {"x": 23.24, "y": 35.23}, ...}` — keys are the panorama
  filenames; each value is an object with exactly `x` and `y`.
- **Coordinates in metres** (PANGU model Cartesian), not pixels.

### 2.2 Test map metadata (verified from `test_map_metadata.json`, ROI4)

| Property | Value |
|----------|-------|
| Image size | 2136 × 10794 px |
| Resolution | 5 m/px (x and y) |
| Bounds | x ∈ [−5310, 5370], y ∈ [−26990, 26980] (metres) |
| Extent | 10680 × 53970 m |
| Pixel→model | `x = -5310 + (column + 0.5) * 5`, `y = 26980 - (row + 0.5) * 5` |
| Model→pixel | `column = (x - (-5310)) / 5 - 0.5`, `row = (26980 - y) / 5 - 0.5` |

This matches the report's recorded formula `x=-5310+5(u+0.5), y=26980-5(v+0.5)`
(where u=column, v=row). The `LunarMap` class in `src/data_loading.py` implements
exactly these transforms from the metadata file — `src/submission.py` uses
`LunarMap` directly so there is one source of truth.

### 2.3 Train map metadata (verified from `train_map_metadata.json`, ROI3)

| Property | Value |
|----------|-------|
| Image size | 1594 × 3942 px |
| Bounds | x ∈ [−3990, 3980], y ∈ [−9855, 9855] (metres) |
| Pixel→model | `x = -3990 + (column + 0.5) * 5`, `y = 9855 - (row + 0.5) * 5` |

### 2.4 Test panoramas

- 10,000 full-resolution 6965×706 8-bit grayscale PNGs, **no labels**, at
  `…/lunar-x-view/test_extracted/test/panoramas/` (verified: `00001.png` …
  `10000.png`). Source is **strictly read-only**.

### 2.5 Rules that do not change

- Submission limit: 1 per 24 h per team.
- **AI agents may NOT make submissions or post to discussions.** A human
  companion takes full responsibility.
- **Mandatory AI disclosure** on Discussion #121 (name+version of all backend
  models and coding harnesses) is required for final ranking eligibility.

---

## 3. Cache equivalence evidence

`src/pano_cache.py` extracts the **exact** resize logic from the verified
`scripts/convert_panoramas.py` (same `target_size` formula, same
`Image.Resampling.BOX`, same atomic-write pattern). Equivalence was verified
empirically, not assumed:

```
$ python scripts/build_test_cache.py --verify-train-equivalence \
    --train-cache …/train_extracted/train/panoramas_800x81 \
    --train-full  …/train_extracted/train/panoramas \
    --max-dim 800 --aniso 1 --resample box --limit 8
```

Result (2027-01-02): **8/8 PASS** — for each sampled train panorama the
re-converted output is **byte-identical** (file SHA-256), pixel-array identical
(SHA-256 of array bytes), representative-pixel identical, and dimension-identical
to the existing verified train cache. The same check passes for the 200×81 cache
(`--max-dim 200 --aniso 4`): **8/8 PASS**.

Unit tests in `tests/test_pano_cache.py` additionally assert byte-identity
against a reference implementation of the original script on synthetic inputs,
determinism (same input → same SHA-256 across runs), atomic writes (no `.tmp`
files left), and the `target_size` geometries (6965×706 → 200×81 at
max_dim=200/aniso=4; → 800×81 at max_dim=800/aniso=1).

### Configurable output size

- `--max-dim N --aniso A` reproduces any train-cache geometry.
- `--out-width W --out-height H` gives an explicit size for aspect-preserving /
  backbone-native inputs. The BOX area-average resampling is identical; only
  the target geometry changes. (DINOv3 tracks use the standard 800×81 cache —
  geometry transforms happen inside the encoder, see §7.2.)

---

## 4. Smoke evidence (2027-01-02, CPU, this workspace)

### 4.1 Test-cache smoke (8 images, 800×81)

```
$ python scripts/build_test_cache.py \
    --input  /c/Users/nicol/Synology/.../test_extracted/test/panoramas \
    --output cache/test_panoramas_800x81 \
    --max-dim 800 --aniso 1 --resample box --limit 8
```

**PASS** — 8/8 converted in 0.3 s; all shapes (81, 800) mode L; determinism
confirmed (re-convert → identical SHA-256); output ID set matches input
selection. Source Synology directory untouched (read-only).

### 4.2 Test-inference smoke (8 panos, live exp5 best checkpoint, read-only)

```
$ python scripts/test_inference.py \
    --checkpoint "C:/Users/nicol/lunar-x-view/solution/checkpoints/exp5-resnet18-infonce-800x81/best-epoch=11.ckpt" \
    --config configs/exp5_resnet18_infonce_800x81.yaml \
    --test-map-dir /c/Users/nicol/Synology/.../test_extracted/test/map \
    --pano-cache-dir cache/test_panoramas_800x81 \
    --output-dir cache/test_inference_smoke \
    --max-panoramas 8 --device cpu --batch-size 8 \
    --gallery-stride-px 32 --gallery-patch-size 64 --gallery-max-positions 500
```

**PASS** — checkpoint loads (epoch 11, ResNet-18 towers, embed_dim=128,
BN neck); test map loads (2136×10794 px, bounds x=[−5310, 5370],
y=[−26990, 26980]); 500-position gallery built in 1.4 s; 8 panos encoded in
0.2 s (batch 8, num_workers=0); **8/8 predictions inside map bounds**; top-1
similarity mean 0.787 (min 0.733, max 0.850 — healthy, not collapsed); total
7.0 s CPU. Raw predictions + report written to `cache/test_inference_smoke/`.

### 4.3 Submission validator smoke

- 8-pano predictions → **correctly REJECTED**: "missing 9992 expected ID(s)".
- Synthetic 10,000-entry predictions → **VALID**: 10000/10000 entries, 0 issues,
  deterministic byte-identical output, format `{"00001.png": {"x": …, "y": …}}`.

### 4.4 Gate enforcement (all verified to fire)

| Attempt | Result |
|---------|--------|
| `--limit 100` on cache build | GATED (exit 1) |
| `--max-panoramas 100` on inference | GATED (exit 1) |
| `--output-dir` outside `cache/` | REFUSED (exit 1) |

---

## 5. True test inference vs train/val proxy metrics

**Test panoramas have no labels.** No error, penalty, or accuracy metric can be
computed on the test region. Consequently:

- `src/test_inference.py` reports **prediction statistics only** (coordinate
  ranges, bounds compliance, similarity distributions, gallery coverage). Its
  report explicitly states that no accuracy claims are made.
- Any median-error / official-penalty number comes from **train/val proxy
  evaluation** (`scripts/evaluate.py` on the spatially-blocked val split). Those
  numbers measure train-region generalization, **not** test performance — the
  test region (ROI4) is a different geographic area with a different map.
- Do not quote val metrics as expected test performance in any submission
  narrative.

---

## 6. Resource / disk estimates (measured on this machine, CPU)

### 6.1 Disk

| Item | Size |
|------|------|
| Test cache 800×81 (10,000 imgs) | **~247 MB** (measured 24.7 KB/img × 10,000) |
| Test cache 200×81 (10,000 imgs) | ~15 MB (extrapolated) |
| Full-res test panos (source, read-only) | ~27 GB (2.7 MB/img, already on Synology) |
| Test map PNG | 14.5 MB |
| Gallery embeddings (float32, 128-d) | stride 32: ~11 MB; stride 8: ~178 MB |
| Raw predictions JSON (10,000) | ~5 MB |
| Official submission JSON (10,000) | ~1 MB |

All generated artifacts stay in this workspace's gitignored `cache/`.

### 6.2 Compute (CPU, ResNet-18 exp5 checkpoint, measured)

| Operation | Rate | Full-run estimate |
|-----------|------|-------------------|
| Cache conversion (BOX, 800×81) | ~27 imgs/s (8 in 0.3 s) | 10,000 imgs ≈ **6 min** |
| Gallery build, batch 64 | ~548 pos/s | stride 32 (21,840 pos) ≈ **40 s**; stride 16 (87,230) ≈ **160 s**; stride 8 (348,920) ≈ **11 min** |
| Pano encoding, batch ≤64 | ~46 panos/s | 10,000 panos ≈ **3.6 min** |
| kNN localization | fast (matrix multiply) | seconds |

RAM: test map as uint8 array ≈ 23 MB; gallery embeddings ≤ ~178 MB (stride 8);
peak well under 2 GB for any stride ≥ 8. GPU would reduce gallery/encoding times
by ~10–50×.

### 6.3 Gallery position counts (test map 2136×10794, patch 64 px)

| Stride | Grid | Positions | Spacing |
|--------|------|-----------|---------|
| 8 px | 260 × 1342 | 348,920 | 40 m |
| 16 px | 130 × 671 | 87,230 | 80 m |
| 32 px | 65 × 336 | 21,840 | 160 m |
| 64 px | 33 × 168 | 5,544 | 320 m |

---

## 7. Checkpoint adapter notes

### 7.1 Currently supported (no adapter needed)

Any `CrossViewTripletModule` checkpoint trained with `scripts/train.py` whose
architecture is expressible in the config system — backbones `conv`,
`resnet18`, `resnet34` — loads directly via `load_model_from_checkpoint`:
the config determines the architecture, the Lightning `state_dict` provides the
weights (keys `pano_encoder.*` / `patch_encoder.*`). **Pass the same config
file(s) the checkpoint was trained with** (e.g. `configs/exp5_resnet18_infonce_800x81.yaml`
for the exp5 checkpoint). Verified with the live exp5 best checkpoint (§4.2).

The inference contract is two methods:
```
model.encode_pano(bchw_float_[0,1])  -> (raw, l2_normalized)
model.encode_patch(bchw_float_[0,1]) -> (raw, l2_normalized)
```
`MapGallery` and `knn_localize` consume exactly this interface.

### 7.2 DINOv3 backbones (integrated — no adapter needed)

**Correction (2027-01-02):** PR #14 (branch `dinov3-exp6` @ `f6a6ba0`) verified
that **both** real DINOv3 hub architectures accept **arbitrary input sizes**:

- `dinov3_convnext_tiny` (ConvNeXt-T) is fully convolutional — verified at
  81×800, 96×800, 224×224 with the official hub model (`pretrained=False`).
- `dinov3_vits16` (ViT-S/16) uses RoPE positional embeddings computed from the
  actual H, W — verified at 81×800, 96×800, 224×224.

**Square 224×224 is NOT a general DINOv3 requirement.** Square-squash
(`geometry: {mode: "resize", target_hw: [224, 224]}` on a 10:1 panorama) is
only an explicit ablation, not a mandate. No 224×224 cache is needed.

The DINOv3 encoder (`src/dinov3_encoder.py`) and aspect-preserving input
geometry (`src/input_geometry.py`) are now integrated into the same config
system. To run test inference with a DINOv3 track:

1. **Config**: use `configs/exp6_dinov3_convnext_tiny.yaml` or
   `configs/exp6_dinov3_vits16.yaml` (layered on `configs/default.yaml`).
   These set `model.backbone: dinov3_convnext_tiny` (or `dinov3_vits16`)
   with native/aspect-preserving geometry:
   - ConvNeXt-T: pano 800×81 **native** (fully convolutional, zero distortion);
     map patches 64×64 → 224×224 (square→square, aspect preserved).
   - ViT-S/16: pano 800×81 → **resize_pad** 96×800 (pad-only, no resample);
     map patches 64×64 → 224×224.
2. **Weights**: set `model.dinov3.weights_path=/absolute/path/to/model.pth`
   after accepting Meta's DINOv3 License (see `docs/dinov3-exp6.md`). The hub
   clone needs `termcolor` (install into `cache/pydeps` with
   `pip install --target cache/pydeps termcolor` and set
   `PYTHONPATH=cache/pydeps`; never modify the shared venv).
3. **Cache**: use the **same** 800×81 test cache as the ResNet track
   (`--max-dim 800 --aniso 1 --resample box`). The geometry transform happens
   inside the encoder, so no separate cache is needed.
4. **Inference**: unchanged — `scripts/test_inference.py` works as soon as the
   config builds the model, because it goes through the same config system.

See `docs/dinov3-test-adapter.md` for the full integration documentation,
gated commands, and the remaining license/weight blocker.

### 7.3 Compatibility limits observed

- Lightning checkpoints store **no hyperparameters** in the exp5 checkpoint
  (verified: top-level keys are `epoch`, `global_step`,
  `pytorch-lightning_version`, `state_dict`, `loops`, `callbacks`,
  `optimizer_states`, `lr_schedulers`). The training config **must** be supplied
  at inference time or the architecture will not match.
- A config/checkpoint architecture mismatch raises a `load_state_dict` error
  (covered by `tests/test_test_inference.py::test_architecture_mismatch_raises`).
- The legacy `src/inference.py` (`CrossViewMatcher`/`CoarseToFineLocalizer`)
  is a different, older model family and is **not** compatible with the
  Lightning checkpoints; use `scripts/test_inference.py` instead.

---

## 8. Human checklist — final validation, AI disclosure, submission

**AI agents may not perform any of these steps.** They are listed so the human
companion can execute them.

### 8.1 Pre-submission validation (human)

- [ ] Full test cache built and verified (dimensions, IDs, determinism,
      train-equivalence spot check).
- [ ] Full test inference completed; raw predictions reviewed in
      `cache/<run>/test_predictions_raw.json`.
- [ ] Inference report checked: `within map bounds` = 10000/10000; top-1
      similarity distribution sane (not collapsed near 1.0, not near 0).
- [ ] Official submission built: `scripts/make_submission.py` → validation
      report shows **VALID**, 10000/10000 entries, 0 issues.
- [ ] Submission JSON spot-checked: format `{"00001.png": {"x": …, "y": …}}`,
      coordinates in metres, inside test map bounds
      x ∈ [−5310, 5370], y ∈ [−26990, 26980].
- [ ] Coordinate round-trip sanity: pick 3 predictions, convert m→px→m with
      `LunarMap`, confirm exact round-trip (see
      `coordinate_roundtrip_check` in `src/submission.py`).

### 8.2 AI disclosure (human, mandatory)

- [ ] Post on Kelvins Discussion #121 naming **all** backend models and coding
      harnesses used (e.g. "Mistral Vibe CLI (Mistral AI) — code authoring;
      ResNet-18 / DINOv3 ConvNeXt-T — image encoders; …"). Incomplete
      disclosure = fraud, may lead to disqualification.

### 8.3 Submission (human only)

- [ ] Submit the validated JSON on https://kelvins.esa.int/lunar-x-view/
      (1 submission per 24 h).
- [ ] Record the submission time and public score in `docs/project-notes.md`.

---

## 9. Exact commands

### 9.1 Smoke (safe to re-run anytime; ≤ 8 images/panos; CPU)

```bash
# (a) Verify new cache code reproduces the verified train caches byte-for-byte
python scripts/build_test_cache.py --verify-train-equivalence \
    --train-cache /c/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/train_extracted/train/panoramas_800x81 \
    --train-full  /c/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/train_extracted/train/panoramas \
    --max-dim 800 --aniso 1 --resample box --limit 8

# (b) Build an 8-image test cache at 800x81 (exp5 geometry)
python scripts/build_test_cache.py \
    --input  /c/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/test_extracted/test/panoramas \
    --output cache/test_panoramas_800x81 \
    --max-dim 800 --aniso 1 --resample box --limit 8

# (c) Run 8-pano inference with the live exp5 best checkpoint (read-only)
python scripts/test_inference.py \
    --checkpoint "C:/Users/nicol/lunar-x-view/solution/checkpoints/exp5-resnet18-infonce-800x81/best-epoch=11.ckpt" \
    --config configs/exp5_resnet18_infonce_800x81.yaml \
    --test-map-dir /c/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/test_extracted/test/map \
    --pano-cache-dir cache/test_panoramas_800x81 \
    --output-dir cache/test_inference_smoke \
    --max-panoramas 8 --device cpu --batch-size 8 \
    --gallery-stride-px 32 --gallery-patch-size 64 --gallery-max-positions 500

# (d) Unit tests + compile check
python -m unittest discover -s tests -p "test_*.py"
python -m py_compile src/submission.py src/pano_cache.py src/test_inference.py \
    scripts/build_test_cache.py scripts/test_inference.py scripts/make_submission.py
```

### 9.2 GATED full runs (require coordinator signal + fresh resource check)

```bash
# (A) FULL test cache — 10,000 images, 800x81 (~247 MB, ~6 min CPU)
python scripts/build_test_cache.py \
    --input  /c/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/test_extracted/test/panoramas \
    --output cache/test_panoramas_800x81 \
    --max-dim 800 --aniso 1 --resample box --limit 10000 --allow-full

# (B) FULL test inference — 10,000 panos, stride-32 gallery (~21,840 pos)
#     Estimated CPU time: gallery ~40 s + encoding ~4 min + kNN seconds.
#     Use --gallery-stride-px 16 (87,230 pos, ~3 min) or 8 (348,920 pos, ~11 min)
#     for finer read-out once the model track justifies it.
python scripts/test_inference.py \
    --checkpoint "C:/Users/nicol/lunar-x-view/solution/checkpoints/exp5-resnet18-infonce-800x81/best-epoch=11.ckpt" \
    --config configs/exp5_resnet18_infonce_800x81.yaml \
    --test-map-dir /c/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/test_extracted/test/map \
    --pano-cache-dir cache/test_panoramas_800x81 \
    --output-dir cache/test_inference_full \
    --max-panoramas 10000 --allow-full --device cpu --batch-size 64 \
    --gallery-stride-px 32 --gallery-patch-size 64 --top-k 10

# (C) Build + validate the official submission JSON (never submits)
python scripts/make_submission.py \
    --predictions cache/test_inference_full/test_predictions_raw.json \
    --test-pano-dir /c/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/test_extracted/test/panoramas \
    --test-map-dir  /c/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/test_extracted/test/map \
    --output cache/submission_official.json
```

For a DINOv3 track, use the **same** 800×81 cache (step A above) and replace
the config with `configs/exp6_dinov3_convnext_tiny.yaml` (or
`configs/exp6_dinov3_vits16.yaml`) plus
`model.dinov3.weights_path=/abs/path/to/weights.pth`. See §7.2 and
`docs/dinov3-test-adapter.md`.

---

## 10. What is deliberately NOT in this PR

- No images, caches, checkpoints, weights, predictions, logs, secrets, or
  MLFlow artifacts in Git (all generated outputs are in gitignored `cache/`;
  verified with `git check-ignore`).
- No full 10,000-image runs (gated, §9.2).
- No pseudo-labeling, no held-out-label derivation, no leakage exploitation,
  no paid APIs, no writes to the live checkout or Synology.
- No submission to Kelvins (human-only, §8).
- No merge / no "ready for review" marking (draft PR only).
