# DINOv3 exp6 — experiment plan (PREPARED, not launched)

Branch `dinov3-exp6` (from `origin/main` @ `aecebea` + cherry-picked EMA /
best-checkpoint-device-eval commits from draft PR #11). Draft PR: code,
configs, tests, docs only — no data, weights, checkpoints, caches, logs or
MLFlow artifacts. **Training has NOT been launched**; it waits for the
coordinator's separate execution signal after a fresh CPU/RAM/GPU check.

## 1. Why DINOv3 (evidence and sources)

- Verified literature review (`lunar-xview-report.md`, re-checked against the
  live pages on 2027-01-02): the current **top-5 teams all score 0.0**
  (star, Argus, devtofu, ATLAS, iLunatici; The-Dawgs 0.047) — every public
  pano within 5 m. Older "~55–177" leaderboard figures in
  `docs/implementation-plan.md` §8 and `docs/algorithm-assessment.md` §4.3
  were stale and are corrected in this PR; `docs/project-notes.md` §14 was
  already current.
- Kelvins discussion #121 (AI disclosure thread): **Argus** (0.0) uses
  pretrained ResNet + **DINOv3 ViT-S/16 and ConvNeXt-T**; **The-Dawgs**
  (0.047) uses **DINOv3 ConvNeXt-T** under the DINOv3 License; **Vidina**
  uses **DINOv3 ConvNeXt-Tiny (LVD-1689M), fine-tuned on the challenge
  data**. DINOv3 pretrained features are the single strongest common thread
  among top teams.
- Official sources: https://github.com/facebookresearch/dinov3 (code, hubconf,
  LICENSE.md — all fetched and read for this plan), paper arXiv:2508.10104,
  https://kelvins.esa.int/lunar-x-view/discussion/121/.
- exp5 lesson (pre-registered caveat): pair-recall gains did NOT transfer to
  gallery localization (stride-8 val top-1 median 2145 m, 0.016 within 100 m,
  official mean penalty ~0.996). **Pair recall alone is not success** — all
  success criteria below are gallery-localization metrics.

## 2. License and attribution compliance (read before running)

DINOv3 code AND weights are distributed under the custom **DINOv3 License**
(`LICENSE.md` in the official repo, last updated 2025-08-19; full text read
for this plan). Key conditions:

- Royalty-free, worldwide license to use, reproduce, modify and create
  derivative works (§1a).
- **Redistribution only under the same license**, with a copy of the
  agreement (§1b.i); **publications must acknowledge DINOv3** (§1b.ii) —
  this document and any run tags/publications carry that attribution.
- Restricted-use clauses (§1b.v): no ITAR/military/warfare, nuclear,
  espionage or weapons end uses; export-control compliance. The lunar-x-view
  challenge (civilian ESA science competition) does not conflict with these.
- No warranty, California governing law (§§3–7).

Compliance measures in this repo:

- **No weights are committed or redistributed** — `.gitignore` already
  excludes large binaries; the configs reference weights only by local path.
- **Weight download is gated by Meta**: the README requires accepting the
  license at https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/
  (URLs arrive by e-mail); the direct `dl.fbaipublicfiles.com` URLs return
  **403 AccessDenied** (verified 2027-01-02 for both
  `dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth` and the ViT-S/16
  URL). We do **not** bypass this gate and do **not** use unofficial
  weights. **Exact blocker for execution**: a team member must accept the
  license, download `dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth`
  (ConvNeXt-T) and/or `dinov3_vits16_pretrain_lvd1689m-08c60483.pth`
  (ViT-S/16) to a local path outside the repo, and pass it as
  `model.dinov3.weights_path=...`. The hub repo clone also needs
  `pip install termcolor` in the running venv (imported by
  `dinov3.logging`; not currently installed).
- Until weights are available, all tests run with injected mock backbones
  (no network, no downloads) — see §8.

## 3. Verified facts (checked against the official repo, 2027-01-02)

| Fact | Value | Source |
|---|---|---|
| Hub entry points | `dinov3_convnext_tiny`, `dinov3_vits16` (also `dinov3_vits16plus`, ConvNeXt S/B/L, ViT B/L/H+/7B) | `hubconf.py`, `dinov3/hub/backbones.py` |
| ConvNeXt-T | 27.8M params, 768-d descriptor, **fully convolutional** | built via `torch.hub.load(..., pretrained=False)` |
| ViT-S/16 | 21.6M params, 384-d descriptor, **RoPE** computed from actual H, W | same; `dinov3/models/vision_transformer.py` |
| Input sizes | both accept arbitrary H×W (verified at 81×800, 96×800, 224×224, 64×64); ViT patch-embeds internally pad to multiples of 16 | live shape checks |
| Output | `forward(x)` returns pooled (B, D): ConvNeXt = GAP + final LayerNorm; ViT = normalized CLS token | `dinov3/models/convnext.py`, `vision_transformer.py` |
| Preprocessing | ImageNet mean (0.485, 0.456, 0.406) / std (0.229, 0.224, 0.225); official eval transform = resize-256 + center-crop-224 (natural images) | `dinov3/data/transforms.py` |
| Weight URLs | `https://dl.fbaipublicfiles.com/dinov3/<dir>/<file>.pth`, gated (403 without license acceptance) | `dinov3/hub/utils.py` + live HEAD/GET |
| Weight sets | LVD-1689M (web image, default) and SAT493M (satellite) exist | `dinov3/hub/backbones.py` `Weights` enum |
| PyPI | no `dinov3` package; install = torch.hub clone + `termcolor` | pypi.org (404), live import test |

## 4. Architecture (controlled change)

Dual **non-shared** towers (separate weights per view), exactly like the
ResNet baseline, with only the feature foundation swapped:

```
pano   (B,1,81,800) ──▶ geometry ──▶ DINOv3 backbone ──▶ Linear(D→128) ──▶ BN ──▶ raw emb ──▶ L2 norm
patch  (B,1,64,64)  ──▶ geometry ──▶ DINOv3 backbone ──▶ Linear(D→128) ──▶ BN ──▶ raw emb ──▶ L2 norm
loss: symmetric InfoNCE, temperature 0.07 (identical to baseline)
```

- `src/dinov3_encoder.py` (`DinoV3Encoder`) mirrors `ResNetEncoder`:
  grayscale→3-channel repeat, ImageNet normalization (DINOv3 official
  preprocessing), input geometry **inside** the encoder (so training,
  validation, gallery encoding and inference all match), backbone →
  128-d projection → optional BN neck. Raw embeddings returned; L2
  normalization stays in the LightningModule.
- **Frozen vs fine-tune**: `model.dinov3.frozen=true` freezes backbone
  params and keeps the backbone in `eval()` during training (cheap
  feature-smoke / linear-probe mode, much lower memory); `false`
  fine-tunes end-to-end. **The initial exp6 baseline fine-tunes**
  (Vidina, a disclosed top team, fine-tunes ConvNeXt-T on challenge data);
  frozen is the smoke test and a later ablation.
- Dual-tower parameter counts (measured by building the modules):
  ConvNeXt-T 55.8M, ViT-S/16 43.3M total.

## 5. Input geometry (rationale and chosen representations)

The panoramas are ~10:1 (800×81 cache; 6965×706 full res). DINOv3's official
preprocessing is square 224 crops of natural images; **blindly squashing the
panorama to 224×224 is an unverified hypothesis** (the starter kit, which
does exactly that with DeiT-S, scores 9999.49 — essentially random). All
geometry is implemented in `src/input_geometry.py` and applied inside the
encoder:

| Mode | Behavior | Use |
|---|---|---|
| `native` | passthrough | ConvNeXt-T pano baseline: fully convolutional, **zero geometric distortion** at 81×800 (verified with the real hub model) |
| `resize` | direct bilinear to `target_hw` | map patches 64×64→224×224 (square→square, aspect preserved); pano square-squash **ablation only** |
| `resize_pad` | aspect-preserving fit inside `target_hw` + ImageNet-mean pad | ViT-S/16 pano baseline: 81×800→96×800 is **pad-only** (scale 1.0, no resample; 96 and 800 divisible by patch 16) |
| `tile` | split width into ≤`max_tile_w` chunks, each `resize_pad` to `tile_hw`; tile descriptors averaged before the neck | ablation for full-resolution panos |

- **Initial exp6 baseline (ConvNeXt-T)**: pano native 800×81, patch
  64→224. **ViT-S/16 variant**: pano resize_pad 96×800 (pad-only), patch
  64→224.
- **On-the-fly full-resolution option (later)**: point `data.pano_dirname`
  at the full-resolution panorama directory with `data.pano_downscale=1`;
  all geometry modes adapt to any input size (`native` requires the
  fully-conv ConvNeXt). No code change needed.
- Padding value is 0.0 in normalized space = ImageNet mean color.

## 6. Controlled baseline vs ablations

Controlled comparison vs the ResNet-18 baseline of draft PR #11
(`configs/newmodel_resnet18_infonce_800x81_lr5e4.yaml`): identical 800×81
cache, 64×64 patches, symmetric InfoNCE τ=0.07, 128-d + BN neck, **400–1000 m
hard negatives (fixed — ring mining is a separate worker's one-variable
ablation)**, seed 42, lr 5e-4 cosine 30 epochs, best-checkpoint selection on
`val/median_error_m`, stride-32 gallery, same spatially-blocked val split
(same seed/grid/fraction ⇒ identical split). Batch size differs out of
necessity (memory, §7) and is documented as a confound.

One-variable ablations (each a separate run, only after the baseline):

| Ablation | Override |
|---|---|
| Square-squash pano (the unverified hypothesis, as comparison) | `model.pano.geometry.mode=resize model.pano.geometry.target_hw=[224,224]` |
| Pad-only pano (ConvNeXt) | `model.pano.geometry.mode=resize_pad model.pano.geometry.target_hw=[96,800]` |
| Tiled pano | `model.pano.geometry.mode=tile model.pano.geometry.tile_hw=[96,200] model.pano.geometry.max_tile_w=200` |
| Frozen backbone feature-smoke | `model.dinov3.frozen=true` (+ larger batch, §7) |
| ViT-S/16 backbone | `configs/exp6_dinov3_vits16.yaml` |
| Gallery fidelity | `eval.gallery_stride_px=8` on the same best checkpoint |
| EMA | `trainer.ema_decay=0.999` + `scripts/evaluate.py --ema` |
| Full-resolution panos (later) | `data.pano_dirname=<full-res dir> data.pano_downscale=1` |

## 7. Resources (MEASURED on RTX 4070 12.9 GB, torch 2.14.1+cu130, fp32)

Peak GPU memory for one training step (forward+backward+AdamW; pano tower
input + positive + 4 hard-negative patches through one tower; the second
tower adds ~0.5 GB params/grads/Adam states):

| Backbone | pano input | patch | batch 4 | batch 8 | batch 16 | batch 32 |
|---|---|---|---|---|---|---|
| ConvNeXt-T | 81×800 native | 224×224 | 3.1 GB | 6.3 GB | 12.2 GB | OOM |
| ViT-S/16 | 96×800 pad | 224×224 | — | 4.1 GB | 8.3 GB | 16.2 GB (OOM) |

- **ConvNeXt-T config: batch_size 8** (≈7 GB with both towers — fits 12 GB
  with headroom; batch 16 does not). **ViT-S/16 config: batch_size 16**
  (≈8.7 GB; batch 32 OOM).
- **Fallbacks**: `data.batch_size=4` (ConvNeXt) / `8` (ViT),
  `data.num_workers=0`. System RAM 16 GB: `num_workers=2` is safe with the
  small 800×81 cache; drop to 0 under RAM pressure. Frozen mode needs far
  less memory (no backbone activations) — batch 16+ is safe there.
- Gallery eval: stride-32 grid identical to the baseline; stride-8 ≈ 93,120
  positions — encode on GPU with `scripts/evaluate.py --device auto`
  (cherry-picked from PR #11); cap with `eval.gallery_max_positions` /
  `eval.gallery_region_px` if needed.

## 8. Testing (all CPU-only, no downloads)

101/101 tests pass (`python -m unittest discover -s tests`), plus
`py_compile` on all touched files. New: 25 geometry tests
(`tests/test_input_geometry.py`: fit math, aspect preservation, padding,
tile reconstruction, batching, errors), 24 encoder tests
(`tests/test_dinov3_encoder.py`: mock backbones — shapes, grayscale repeat,
ImageNet normalization values, geometry application, tile averaging vs
hand-computed values, frozen/finetune grads, hub-failure license message,
state-dict round-trip), 15 config/wiring tests (`tests/test_exp6_config.py`:
every controlled key pinned, both variants agree on all controlled keys,
end-to-end module build + encode + symmetric InfoNCE + backward with a
mocked hub, frozen/geometry overrides). Additionally verified manually
against the **real** hub architectures (`pretrained=False`, no weights):
both configs build, forward+backward on GPU at their configured geometries,
and all four ablation overrides run; frozen mode blocks backbone grads.

## 9. Pre-registered metrics and falsifiable success criteria

Evaluated on the **best checkpoint** (monitored `val/median_error_m`) with
the full gallery workflow, on **both splits**:

- **Val split**: spatially blocked, seed 42 (identical to training val and
  to the ResNet baseline) — via `scripts/evaluate.py` (pair metrics +
  stride-32 and stride-8 gallery localization).
- **Confirmation split**: spatially blocked, **seed 123** (same
  construction as `prototypes/extract_frozen.py` on branch
  `Nicola17/alternative-approaches`) — via `extract_frozen.py`
  (`<prefix>_frozen_val.npz` / `<prefix>_frozen_confirmation.npz`) +
  `readout_optimizer.py` read-out search.

Metrics (pre-registered): official penalty (`loc/*_official_score_mean`),
median/mean/p90 error, frac-within-5m/100m, top-1 vs soft-centroid read-out,
gallery ranking (`val/median_rank`, recall@1/5/10), on both splits.

Success criteria (falsifiable; anchors from exp5's best checkpoint:
stride-8 top-1 median 2145 m, frac≤100 m 0.0157, official mean penalty
~0.996, val median rank 15):

1. **Primary**: `loc/soft_median_error_m` (val, stride 32 and stride 8)
   below the ResNet baseline's best-checkpoint value, and below the 2145 m
   exp5 anchor.
2. `loc/soft_official_score_mean` below baseline and below ~0.996;
   `loc/soft_frac_within_100m` above baseline and above 0.0157.
3. Gallery ranking improves vs baseline (`val/median_rank` < 15 anchor).
4. Confirmation split (seed 123) shows the same direction of improvement;
   read-out search oracle-rank median drops below the current ≥128 anchor.
5. **Falsification**: if exp6 does not beat the ResNet baseline on
   criteria 1–2 on both splits, the "DINOv3 foundation closes the gap"
   hypothesis is rejected for this pipeline. Pair-recall improvements
   alone do NOT count as success (exp5 lesson).

## 10. Exact commands

```bash
PY=C:/Users/nicol/lunar-x-view/solution/.venv/Scripts/python.exe
# Prereq (once, by a human): accept the DINOv3 License at
#   https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/
# download the .pth locally (NOT into this repo), pip install termcolor

# 1) TRAIN ConvNeXt-T baseline (only after the coordinator's execution signal)
"$PY" scripts/train.py --config configs/exp6_dinov3_convnext_tiny.yaml \
  model.dinov3.weights_path=/absolute/path/to/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth
#    -> checkpoints/exp6-dinov3-convnext-tiny/{best-epoch=NN,last}.ckpt
#    -> automatic post-training gallery eval of the BEST checkpoint, stride 32

# 2) ViT-S/16 variant
"$PY" scripts/train.py --config configs/exp6_dinov3_vits16.yaml \
  model.dinov3.weights_path=/absolute/path/to/dinov3_vits16_pretrain_lvd1689m-08c60483.pth

# 3) Repeatable gallery evals of the best checkpoint (GPU encoding)
"$PY" scripts/evaluate.py --config configs/exp6_dinov3_convnext_tiny.yaml \
  --checkpoint checkpoints/exp6-dinov3-convnext-tiny/best-epoch=NN.ckpt \
  --device auto                                            # stride 32
"$PY" scripts/evaluate.py --config configs/exp6_dinov3_convnext_tiny.yaml \
  --checkpoint checkpoints/exp6-dinov3-convnext-tiny/best-epoch=NN.ckpt \
  --device auto eval.gallery_stride_px=8                   # stride-8 ablation

# 4) Ablations (one variable each; see §6 table), e.g. square-squash comparison
"$PY" scripts/train.py --config configs/exp6_dinov3_convnext_tiny.yaml \
  model.dinov3.weights_path=... run.name=exp6-convnext-square224 \
  model.pano.geometry.mode=resize model.pano.geometry.target_hw=[224,224]

# 5) Frozen feature-smoke (cheap; no backbone grads)
"$PY" scripts/train.py --config configs/exp6_dinov3_convnext_tiny.yaml \
  model.dinov3.weights_path=... model.dinov3.frozen=true data.batch_size=16 \
  run.name=exp6-convnext-frozen-smoke

# 6) Confirmation-split evaluation (tooling on branch
#    Nicola17/alternative-approaches; run from a checkout of that branch)
"$PY" prototypes/extract_frozen.py \
  --live-repo C:/Users/nicol/lunar-x-view/solution \
  --checkpoint <workspace>/checkpoints/exp6-dinov3-convnext-tiny/best-epoch=NN.ckpt \
  --config configs/exp6_dinov3_convnext_tiny.yaml \
  --output-dir cache --prefix exp6_convnext --determinism-check
"$PY" prototypes/readout_optimizer.py \
  --val cache/exp6_convnext_frozen_val.npz \
  --conf cache/exp6_convnext_frozen_confirmation.npz \
  --out cache/readout_search_exp6_convnext.json --seed 0 --n-random 400 --n-refine 200
```

Note for steps 1–6: the DINOv3 configs require `model.dinov3.weights_path`
(or hub-cached weights) and `termcolor` in the venv; without them the
encoder fails fast with license guidance (§2). `extract_frozen.py` builds
the model from the config, so the same prerequisites apply there.

## 11. Files changed in this PR

- `src/input_geometry.py` (new), `src/dinov3_encoder.py` (new),
  `src/triplet_module.py` (DINOv3 builder wiring)
- `configs/default.yaml` (new backbone options, `model.dinov3`, geometry
  docs), `configs/exp6_dinov3_convnext_tiny.yaml` (new),
  `configs/exp6_dinov3_vits16.yaml` (new)
- `tests/test_input_geometry.py`, `tests/test_dinov3_encoder.py`,
  `tests/test_exp6_config.py` (new)
- `docs/dinov3-exp6.md` (this file); stale leaderboard statements corrected
  in `docs/algorithm-assessment.md` §4.3 and `docs/implementation-plan.md` §8
- cherry-picked from PR #11: `src/ema.py`, `src/evaluate.py` device/checkpoint
  helpers, `scripts/train.py` best-checkpoint post-training eval,
  `scripts/evaluate.py` `--device`/`--ema`, `tests/test_ema.py`,
  `tests/test_evaluate_device.py`
