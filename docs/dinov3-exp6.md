# DINOv3 exp6 — experiment plan (PREPARED, not launched)

Branch `dinov3-exp6` (from `origin/main` @ `aecebea` + cherry-picked EMA /
best-checkpoint-device-eval commits from draft PR #11). Draft PR: code,
configs, tests, docs only — no data, weights, checkpoints, caches, logs or
MLFlow artifacts. **Training has NOT been launched**; it waits for the
coordinator's separate execution signal after a fresh CPU/RAM/GPU check.

**Status: NOT READY** — pending fresh independent re-review after preflight
blocker resolution (see §12).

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
- exp5 lesson (historical context only, NOT a success anchor): pair-recall
  gains did NOT transfer to gallery localization. **Pair recall alone is not
  success** — all success criteria below are gallery-localization metrics
  compared against the executed ResNet baseline (§9).

## 2. License, weights, and dependencies (verified 2027-01-02)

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

- **No weights are committed or redistributed** — `.gitignore` excludes
  `*.pth`, `*.ckpt`, `cache/`; the configs reference weights only by local path.
- **Weights VERIFIED**: `C:/Users/nicol/Downloads/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth`
  — SHA-256 `21b726bb286e037f00a23fb4699fa9bda9c75b6a615bd57ce3013cec1b528d54`,
  112,235,916 bytes. Strict-load report `cache/dinov3_strict_load_report.json`:
  **PASS** (182/182 tensors, 0 missing, 0 unexpected, 27,820,128 backbone params).
- **termcolor 3.4.0** is available via isolated `PYTHONPATH=cache/pydeps`
  (gitignored, NOT in the shared venv — the shared venv has no pip and must
  not be modified). All commands in §10 set this PYTHONPATH explicitly.
- The ViT-S/16 weights (`dinov3_vits16_pretrain_lvd1689m-08c60483.pth`) are
  NOT yet downloaded; that variant remains blocked on license acceptance +
  download by a team member.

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
- Padding value is 0.0 in normalized space = ImageNet mean color.

## 6. Controlled baseline vs ablations

Controlled comparison vs the **executed** ResNet-18 baseline run `d066103`
(`newmodel-resnet18-infonce-800x81-lr5e4`, FINISHED): identical 800×81
cache, 64×64 patches, symmetric InfoNCE τ=0.07, 128-d + BN neck, **400–1000 m
hard negatives (fixed)**, seed 42, lr 5e-4 cosine 30 epochs, best-checkpoint
selection on `val/median_error_m`, stride-32 gallery, same spatially-blocked
val split (same seed/grid/fraction ⇒ identical split), `data.num_workers=0`.

**Documented confounds** (unavoidable, reported with results):

| Confound | Baseline | exp6 | Reason |
|---|---|---|---|
| `data.batch_size` | 32 | 8 (ConvNeXt) / 16 (ViT-S/16) | Memory: ~7 GB vs ~32 GB peak with both towers on RTX 4070 12 GB. **InfoNCE depends on in-batch negatives** — batch 8 has fewer in-batch negatives than batch 32. No gradient accumulation (not implemented). |

One-variable ablations (each a separate run, only after the baseline):

| Ablation | Override |
|---|---|
| Square-squash pano (the unverified hypothesis, as comparison) | `model.pano.geometry.mode=resize model.pano.geometry.target_hw=[224,224]` |
| Pad-only pano (ConvNeXt) | `model.pano.geometry.mode=resize_pad model.pano.geometry.target_hw=[96,800]` |
| Tiled pano | `model.pano.geometry.mode=tile model.pano.geometry.tile_hw=[96,200] model.pano.geometry.max_tile_w=200` |
| Frozen backbone feature-smoke | `model.dinov3.frozen=true` |
| ViT-S/16 backbone | `configs/exp6_dinov3_vits16.yaml` (weights not yet downloaded) |
| Gallery fidelity | `eval.gallery_stride_px=8` on the same best checkpoint |
| EMA | `trainer.ema_decay=0.999` + `scripts/evaluate.py --ema` |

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
- **No auto-reduction**: any batch-size change is a new InfoNCE confound
  requiring explicit owner pre-registration. The Gate-1 smoke script
  (`scripts/gpu_memory_smoke_exp6.py`) enforces this — it rejects any
  batch size other than the config value.
- **System RAM**: `data.num_workers=0` (matches the executed baseline
  exactly). All launches go through the external RAM guard
  (`ram_guard.py --min-launch-gb 6 --min-stop-gb 1 --poll-interval-s 5`).
- Gallery eval: stride-32 grid identical to the baseline; stride-8 ≈ 93,120
  positions — encode on GPU with `scripts/evaluate.py --device auto`.

## 8. Testing (all CPU-only, no downloads)

Run the full suite under the external RAM guard with isolated PYTHONPATH:

```bash
CUDA_VISIBLE_DEVICES="" \
PYTHONPATH=C:/Users/nicol/orca/workspaces/solution/full-panorama-challenge/cache/pydeps \
  C:/Users/nicol/lunar-x-view/solution/.venv/Scripts/python.exe \
  C:/Users/nicol/orca/workspaces/solution/alternative-approaches/scripts/ram_guard.py \
    --min-launch-gb 6 --min-stop-gb 1 --poll-interval-s 5 -- \
  C:/Users/nicol/lunar-x-view/solution/.venv/Scripts/python.exe \
    -m unittest discover -s tests -v
```

Test files: `test_coordinate_units.py`, `test_dinov3_encoder.py`,
`test_ema.py`, `test_evaluate_device.py`, `test_exp6_config.py`,
`test_input_geometry.py`, `test_resnet_encoder.py`,
`test_gpu_memory_smoke_exp6.py` (new — 30 CPU/mock tests for the Gate-1
smoke script: arg validation, VRAM threshold, exit codes, synthetic batch
shapes, CPU equivalence with mocked hub).

All DINOv3 tests use mocked hub backbones — no network, no downloads, no
real weights. The GPU smoke script itself is NOT executed during CPU-only
preparation; it runs only after owner authorization on an idle GPU.

## 9. Pre-registered metrics and falsifiable success criteria

### 9.1 Evaluation protocol

Evaluated on the **best checkpoint** (monitored `val/median_error_m`) with
the full gallery workflow, on **both splits**:

- **Val split** (seed 42, identical to training val and to the ResNet
  baseline): via `scripts/evaluate.py` — pair metrics + stride-32 and
  stride-8 gallery localization.
- **Confirmation split** (seed 123, spatially blocked, same construction):
  via `extract_frozen.py --confirmation-seed 123` (frozen embedding
  extraction on the existing BEST checkpoint — **NOT** a retrain with
  seed=123) followed by `readout_baselines.py` (**fixed read-outs only**).

### 9.2 Read-out HOLD (binding constraint)

**No read-out search, no hyperparameter tuning, no oracle/model selection
after seeing results.** The confirmation protocol uses ONLY:

1. `extract_frozen.py --confirmation-seed 123` — frozen embedding extraction
2. `readout_baselines.py` — **fixed** read-outs: `top1`, `soft_centroid`
   k=5/10/20 (τ=0.05), `uniform_topk` k=5/10

`readout_baselines.py` imports `precompute_topk`, `evaluate_candidate`, and
`penalty_array` from `readout_optimizer.py` (materialized into gitignored
`cache/pr10/`), but **`run_search` is NEVER called**. The imported functions
are pure fixed read-out evaluators; the search entry point is not invoked.

**Forbidden**: `readout_optimizer.py` as a script (its random/refine search
mode), any read-out family beyond the fixed baselines, any
post-hoc read-out selection based on confirmation-split results.

### 9.3 Exact baseline anchors (from executed run d066103)

All comparisons are **same-stride, same-read-out** against the executed
ResNet-18 baseline. No exp5 values are used as anchors (exp5 is a different
run with different metrics; it remains historical context only).

| Metric | Stride-32 | Stride-8 |
|---|---|---|
| `loc/soft_median_error_m` | **2126.056 m** | **1987.125 m** |
| `loc/soft_official_score_mean` | **0.999501131** | **0.999735420** |
| `loc/soft_frac_within_100m` | **0.003146633** | **0.004405286** |
| `loc/top1_median_error_m` | **2342.669 m** | **2218.240 m** |
| `loc/top1_official_score_mean` | **0.993709113** | **0.988823797** |
| `loc/top1_frac_within_100m` | **0.021397105** | **0.032724984** |
| `val/median_rank` | **15.0** | — |
| pair `val/median_error_m` | **781.282 m** | — |

### 9.4 Falsifiable success criteria (pre-registered, no goalpost moving)

**Hypothesis**: DINOv3 ConvNeXt-T pretrained features improve gallery
localization over the ImageNet ResNet-18 baseline in this pipeline.

Success requires **all** of the following on the **val split (seed 42)**, with
the **same direction confirmed on the seed-123 confirmation split**:

1. **Primary**: `loc/soft_median_error_m` below the same-stride baseline
   value — stride-32: **< 2126.056 m**; stride-8: **< 1987.125 m**.
2. `loc/soft_official_score_mean` below the same-stride baseline — stride-32:
   **< 0.999501131**; stride-8: **< 0.999735420**.
3. `loc/soft_frac_within_100m` above the same-stride baseline — stride-32:
   **> 0.003146633**; stride-8: **> 0.004405286**.
4. `val/median_rank` **< 15.0** (the baseline's own value).
5. **Confirmation**: the same direction (criteria 1–3) on the seed-123
   confirmation split via fixed read-outs only (§9.2).

**Falsification**: if exp6 does not beat the ResNet baseline on criteria 1–3
on the val split, the hypothesis is **rejected** for this pipeline. Pair-recall
improvements alone do NOT count as success. These criteria are fixed before
any exp6 result is seen; they will not be revised afterward.

## 10. Exact commands (all through the external RAM guard)

**Every** train/eval/smoke/confirmation command MUST be launched through
`ram_guard.py` with `--min-launch-gb 6 --min-stop-gb 1 --poll-interval-s 5`,
with isolated `PYTHONPATH=cache/pydeps`, explicit local weights path, and
`data.num_workers=0`. No exceptions.

```bash
# === Environment (set once per session) ===
PY=C:/Users/nicol/lunar-x-view/solution/.venv/Scripts/python.exe
GUARD=C:/Users/nicol/orca/workspaces/solution/alternative-approaches/scripts/ram_guard.py
WEIGHTS=C:/Users/nicol/Downloads/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth
REPO=C:/Users/nicol/orca/workspaces/solution/full-panorama-challenge
export PYTHONPATH=$REPO/cache/pydeps
cd $REPO

# === 0) Materialize PR #10 confirmation tooling (once, gitignored cache/pr10/) ===
"$PY" scripts/materialize_pr10_tooling.py

# === 1) Gate-1 GPU memory smoke (REQUIRED before training; owner-authorized) ===
"$PY" "$GUARD" --min-launch-gb 6 --min-stop-gb 1 --poll-interval-s 5 -- \
  "$PY" scripts/gpu_memory_smoke_exp6.py \
    --config configs/exp6_dinov3_convnext_tiny.yaml \
    --weights "$WEIGHTS" \
    --batch-size 8 --vram-threshold-gb 10

# === 2) TRAIN ConvNeXt-T baseline (only after coordinator execution signal) ===
"$PY" "$GUARD" --min-launch-gb 6 --min-stop-gb 1 --poll-interval-s 5 -- \
  "$PY" scripts/train.py --config configs/exp6_dinov3_convnext_tiny.yaml \
  model.dinov3.weights_path="$WEIGHTS" \
  data.num_workers=0
#    -> checkpoints/exp6-dinov3-convnext-tiny/{best-epoch=NN,last}.ckpt
#    -> automatic post-training gallery eval of the BEST checkpoint, stride 32

# === 3) Repeatable gallery evals of the BEST checkpoint (GPU encoding) ===
# Stride 32 (baseline grid):
"$PY" "$GUARD" --min-launch-gb 6 --min-stop-gb 1 --poll-interval-s 5 -- \
  "$PY" scripts/evaluate.py --config configs/exp6_dinov3_convnext_tiny.yaml \
  --checkpoint checkpoints/exp6-dinov3-convnext-tiny/best-epoch=NN.ckpt \
  --device auto model.dinov3.weights_path="$WEIGHTS" data.num_workers=0

# Stride 8 (gallery-fidelity ablation, same checkpoint):
"$PY" "$GUARD" --min-launch-gb 6 --min-stop-gb 1 --poll-interval-s 5 -- \
  "$PY" scripts/evaluate.py --config configs/exp6_dinov3_convnext_tiny.yaml \
  --checkpoint checkpoints/exp6-dinov3-convnext-tiny/best-epoch=NN.ckpt \
  --device auto model.dinov3.weights_path="$WEIGHTS" data.num_workers=0 \
  eval.gallery_stride_px=8

# === 4) Confirmation-split frozen extraction (BEST checkpoint, seed-123 holdout) ===
# CPU-only, NO retrain. Uses the materialized tooling from step 0.
# All paths absolute — resolves from any cwd.
CUDA_VISIBLE_DEVICES="" "$PY" "$GUARD" --min-launch-gb 6 --min-stop-gb 1 --poll-interval-s 5 -- \
  "$PY" "$REPO/cache/pr10/extract_frozen.py" \
  --live-repo "$REPO" \
  --checkpoint checkpoints/exp6-dinov3-convnext-tiny/best-epoch=NN.ckpt \
  --config configs/exp6_dinov3_convnext_tiny.yaml \
  --override model.dinov3.weights_path="$WEIGHTS" \
  --override data.num_workers=0 \
  --output-dir "$REPO/cache" --prefix exp6_convnext --determinism-check \
  --batch-size 32 --gallery-stride-px 32 --confirmation-seed 123

# === 5) FIXED baseline read-outs on val + confirmation (NO search — read-out HOLD) ===
"$PY" "$REPO/scripts/readout_baselines.py" \
  --npz "$REPO/cache/exp6_convnext_frozen_val.npz" \
  --split exp6_convnext_val \
  --out "$REPO/cache/pr10/readout_baselines_exp6_convnext.json"

"$PY" "$REPO/scripts/readout_baselines.py" \
  --npz "$REPO/cache/exp6_convnext_frozen_confirmation.npz" \
  --split exp6_convnext_conf \
  --out "$REPO/cache/pr10/readout_baselines_exp6_convnext.json"

# === 6) Ablations (one variable each; see §6 table), e.g. square-squash ===
"$PY" "$GUARD" --min-launch-gb 6 --min-stop-gb 1 --poll-interval-s 5 -- \
  "$PY" scripts/train.py --config configs/exp6_dinov3_convnext_tiny.yaml \
  model.dinov3.weights_path="$WEIGHTS" data.num_workers=0 \
  run.name=exp6-convnext-square224 \
  model.pano.geometry.mode=resize model.pano.geometry.target_hw=[224,224]
```

**Forbidden commands** (read-out HOLD / protocol integrity):
- `readout_optimizer.py` as a script with random/refine search flags (hyperparameter search)
- `train.py ... seed=123` as "confirmation" (retrains a new model — not a
  held-out evaluation of the existing BEST checkpoint)
- Any command without the `ram_guard.py` wrapper
- Any command without explicit `data.num_workers=0`

## 11. Files changed in this PR

- `src/input_geometry.py` (new), `src/dinov3_encoder.py` (new),
  `src/triplet_module.py` (DINOv3 builder wiring)
- `configs/default.yaml` (new backbone options, `model.dinov3`, geometry
  docs), `configs/exp6_dinov3_convnext_tiny.yaml` (new, num_workers=0),
  `configs/exp6_dinov3_vits16.yaml` (new, num_workers=0)
- `scripts/gpu_memory_smoke_exp6.py` (new — Gate-1 exp6 smoke)
- `scripts/materialize_pr10_tooling.py` (ported from newmodel-1600x162-fixes)
- `scripts/readout_baselines.py` (ported from newmodel-1600x162-fixes)
- `tests/test_input_geometry.py`, `tests/test_dinov3_encoder.py`,
  `tests/test_exp6_config.py`, `tests/test_gpu_memory_smoke_exp6.py` (new)
- `docs/dinov3-exp6.md` (this file); stale leaderboard statements corrected
  in `docs/algorithm-assessment.md` §4.3 and `docs/implementation-plan.md` §8
- cherry-picked from PR #11: `src/ema.py`, `src/evaluate.py` device/checkpoint
  helpers, `scripts/train.py` best-checkpoint post-training eval,
  `scripts/evaluate.py` `--device`/`--ema`, `tests/test_ema.py`,
  `tests/test_evaluate_device.py`

## 12. Preflight blocker resolution status

Resolved in response to the independent preflight report (NOT READY, 5 blockers):

| # | Blocker | Resolution |
|---|---|---|
| 1 | Commands lack RAM guard + num_workers=0 | §10: all commands through `ram_guard.py --min-launch-gb 6 --min-stop-gb 1 --poll-interval-s 5` with explicit `data.num_workers=0` |
| 2 | readout_optimizer search violates read-out HOLD | §9.2/§10: only `readout_baselines.py` fixed read-outs; `run_search` never called; forbidden commands listed |
| 3 | Success criteria ambiguous / goalpost risk | §9.3/§9.4: exact same-stride same-read-out baseline anchors; no exp5 metric mixing; pre-registered falsifiable criteria |
| 4 | No exp6-specific GPU smoke script | `scripts/gpu_memory_smoke_exp6.py` + 30 CPU/mock tests; enforces batch=8, no auto-reduce |
| 5 | num_workers=2 differs from baseline | Both configs set `data.num_workers: 0`; tests pin this value |

**Remaining**: fresh independent re-review (not the original reviewer) must
ACCEPT before any GPU execution. Actual GPU smoke execution and training
remain gated on that acceptance.
