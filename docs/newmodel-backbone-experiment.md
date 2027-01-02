# New-backbone experiment — preparation & execution plan

Branch: `Nicola17/newmodel-backbone` (from `origin/main` @ `aecebea`).
Status: **prepared, NOT launched** — training waits for the coordinator's
execution signal after a fresh GPU/RAM resource check.

## 1. Purpose and hypothesis

Controlled follow-up to exp5 (`configs/exp5_resnet18_infonce_800x81.yaml`),
motivated by the alternative-approaches reassessment (draft PR #10,
`docs/alternative-approaches.md` on branch `Nicola17/alternative-approaches`):

- Pair-retrieval metrics saturate near 0.99 while the official gallery
  workflow saturates near the maximum penalty — the strategy is
  **matcher-limited, not read-out-limited** (oracle-rank diagnostics: true
  gallery position at median rank >= 128).
- exp4/exp5's pretrained-ResNet pair gains did **not** transfer to the
  official gallery metric, and exp5's own post-training eval (final weights)
  was worse than its best checkpoint — late-training instability at
  lr 1e-3 is a plausible contributor.

Hypothesis tested here: the same architecture trained at **lr 5e-4 with a
30-epoch cosine schedule**, with **model selection on the BEST checkpoint
evaluated through the full gallery workflow**, improves the official gallery
metrics over exp5. Everything else is identical to exp5 (pretrained ResNet-18
towers, InfoNCE sym tau=0.07, 800x81 panoramas, 64 px patches, batch 32,
4 hard negatives at 400-1000 m, seed 42, stride-32 gallery) so the comparison
isolates LR + schedule + selection rule.

## 2. Baselines (read from the live MLFlow DB, read-only)

`loc/*` = gallery workflow (kNN + soft top-k centroid, official penalty;
**lower official_score_mean = better**, 1.0 = max penalty beyond ~165 m).

| run | gallery | soft official | top1 official | top1 median err | top1 <=100m | val median rank |
|---|---|---|---|---|---|---|
| exp1-infonce (post-train, final) | 5 856 (stride 32) | 0.9996 | 0.9971 | 3 075 m | 0.0113 | 24 |
| exp4-resnet18-infonce (post-train, final) | 5 856 | 0.9998 | 0.9971 | 4 425 m | 0.0101 | 34 |
| exp5-resnet18-infonce-800x81 (post-train, final) | 5 856 | 0.9997 | 0.9990 | 3 164 m | 0.0038 | 43 |
| eval-exp4 best-epoch=06 | 93 120 (stride 8) | 0.9991 | 0.9955 | 2 382 m | 0.0132 | 24 |
| **eval-exp5 best-epoch=11 (current best)** | 93 120 (stride 8) | **0.9984** | **0.9959** | **2 145 m** | **0.0157** | **15** |

Because the official penalty saturates, the discriminating signals are
`loc/*_median_error_m`, `loc/*_frac_within_100m`, `val/median_rank` and the
4th decimal of `*_official_score_mean`.

## 3. What this branch changes

| file | change |
|---|---|
| `configs/newmodel_resnet18_infonce_800x81_lr5e4.yaml` | the experiment config (spec-pinned by `tests/test_newmodel_config.py`) |
| `src/ema.py` | optional weight EMA: `ModelEMA` + `EMACallback` (validation and best-checkpoint selection run on EMA weights when enabled; shadow stored in checkpoints under `"ema"`) |
| `src/evaluate.py` | `resolve_device()` + `load_model_from_checkpoint()` helpers |
| `scripts/evaluate.py` | `--device auto\|cpu\|cuda\|mps` (default `cpu` = previous behavior) so gallery/query encoding can run on GPU; `--ema` to evaluate EMA shadow weights |
| `scripts/train.py` | post-training gallery eval now loads the **BEST checkpoint** (monitored `val/median_error_m`) on the trainer device, with EMA weights when enabled, instead of the final in-memory weights; `EMACallback` wired **before** the `ModelCheckpoint` callbacks |
| `configs/default.yaml` | new `trainer.ema_decay: 0.0` (disabled default) |
| `tests/test_ema.py`, `tests/test_evaluate_device.py`, `tests/test_newmodel_config.py` | 33 new tests (45 total in `tests/`, all passing) |

EMA is implemented and tested but **disabled in this config**
(`trainer.ema_decay` inherits 0.0) to keep the exp5 comparison controlled;
the mitigation in effect for this run is lower LR + best-checkpoint
selection. Enable per-run with `trainer.ema_decay=0.999` and evaluate with
`--ema` if the coordinator wants the EMA variant.

## 4. Exact commands

Run from **this workspace root** (`C:\Users\nicol\orca\workspaces\solution\alternative-approaches`,
branch `Nicola17/newmodel-backbone`) with the project venv python. Checkpoints
and MLFlow then land in the workspace's own gitignored `checkpoints/` and
`mlruns/` — the live checkout `C:\Users\nicol\lunar-x-view\solution` and its
active MLFlow DB stay strictly read-only (data auto-resolves to
`C:\Users\nicol\lunar-x-view`, verified: 10 808 `panoramas_800x81` panoramas).
Do **not** run from the live checkout.

```sh
cd /c/Users/nicol/orca/workspaces/solution/alternative-approaches
git checkout Nicola17/newmodel-backbone
PY=C:/Users/nicol/lunar-x-view/solution/.venv/Scripts/python.exe

# 1) TRAIN (only after the coordinator's execution signal + resource check)
"$PY" scripts/train.py --config configs/newmodel_resnet18_infonce_800x81_lr5e4.yaml
#    -> checkpoints/newmodel-resnet18-infonce-800x81-lr5e4/{best-epoch=NN,last}.ckpt
#    -> automatic post-training gallery eval of the BEST checkpoint at stride 32
#       (on the trainer device; EMA weights too if ema_decay > 0)

# 2) Manual stride-32 gallery eval of the best checkpoint on GPU (repeatable)
"$PY" scripts/evaluate.py \
  --config configs/newmodel_resnet18_infonce_800x81_lr5e4.yaml \
  --checkpoint checkpoints/newmodel-resnet18-infonce-800x81-lr5e4/best-epoch=NN.ckpt \
  --device auto

# 3) Stride-8 gallery-fidelity ablation (same weights, 93 120 positions)
"$PY" scripts/evaluate.py \
  --config configs/newmodel_resnet18_infonce_800x81_lr5e4.yaml \
  --checkpoint checkpoints/newmodel-resnet18-infonce-800x81-lr5e4/best-epoch=NN.ckpt \
  --device auto eval.gallery_stride_px=8

# 4) Optional EMA variant (only if the coordinator asks for it)
"$PY" scripts/train.py --config configs/newmodel_resnet18_infonce_800x81_lr5e4.yaml \
  trainer.ema_decay=0.999 run.name=newmodel-resnet18-infonce-800x81-lr5e4-ema
"$PY" scripts/evaluate.py --config configs/newmodel_resnet18_infonce_800x81_lr5e4.yaml \
  --checkpoint checkpoints/newmodel-resnet18-infonce-800x81-lr5e4-ema/best-epoch=NN.ckpt \
  --device auto --ema
```

## 5. Model-selection rule (pre-registered)

1. Best checkpoint = min `val/median_error_m` (config `checkpoint_monitor`).
2. Report `loc/*` from the gallery eval of that best checkpoint (automatic
   post-training at stride 32, plus the manual stride-8 ablation) — never the
   final weights, never pair metrics alone.
3. Success = beat exp5 like-for-like: stride-32 best-checkpoint eval vs
   exp5's stride-32 numbers (soft official 0.9997 / top1 median 3 164 m) and
   stride-8 eval vs eval-exp5 best-epoch=11 (soft official 0.9984 / top1
   median 2 145 m / top1 <=100 m 0.0157 / val median rank 15).
4. If the official penalty stays saturated, decide on `loc/top1_median_error_m`,
   `loc/top1_frac_within_100m` and `val/median_rank` (more dynamic range).

## 6. Frozen-embedding re-baselining plan (after training)

Re-run the credential-free read-out analysis on the new matcher to see whether
the read-out ceiling moved (PR #10 tooling, branch
`Nicola17/alternative-approaches` — run from that worktree/branch, artifacts
into its gitignored `cache/`):

```sh
# extract fresh frozen embeddings of the new best checkpoint (CPU-only)
CUDA_VISIBLE_DEVICES="" "$PY" prototypes/extract_frozen.py \
  --live-repo C:/Users/nicol/lunar-x-view/solution \
  --checkpoint <workspace>/checkpoints/newmodel-resnet18-infonce-800x81-lr5e4/best-epoch=NN.ckpt \
  --config configs/newmodel_resnet18_infonce_800x81_lr5e4.yaml \
  --output-dir cache --prefix newmodel --determinism-check

# re-baseline the read-out search against the new frozen embeddings
"$PY" prototypes/readout_optimizer.py \
  --val cache/newmodel_frozen_val.npz --conf cache/newmodel_frozen_confirmation.npz \
  --out cache/readout_search_newmodel.json --seed 0 --n-random 400 --n-refine 200
```

Compare oracle ranks / ceilings / best read-out vs the exp1/exp4 baselines
already in `cache/` (e.g. `readout_search_exp4.json`). If the matcher improved,
the oracle-rank median should drop below the current >= 128.

## 7. Resource estimate (from `logs/queue.log` timings on this machine)

| stage | estimate | basis |
|---|---|---|
| training, 30 epochs | **~25-35 min** | exp5 (800x81, 20 epochs, batch 32, num_workers 2) took 16 min (01:05:17-01:21:29); ~48 s/epoch at 288 steps/epoch -> 30 epochs ~24 min + eval |
| post-training stride-32 eval (5 856 positions) | ~1 min | included above; stride-8 evals took 3-4 min each on CPU, GPU `--device auto` should be faster |
| manual stride-8 eval (93 120 positions) | ~2-4 min | queue.log stride-8 evals |
| GPU memory | well under 8 GB | exp5 ran the same shapes/batch on the RTX 4070; ResNet-18 x2 = 22.5 M params, fp32 |
| system RAM | **tight (~4 GB free of 16 GB)** | same workload ran before, but free RAM is lower now; close other apps first; fallback override `data.num_workers=0` if worker processes push RAM over |

No GPU job has been launched for this preparation; all tests ran CPU-only
(`CUDA_VISIBLE_DEVICES` cleared).

## 8. Risks and mitigations

- **RAM pressure during training** (see above) — check free RAM immediately
  before launch; `data.num_workers=0` fallback.
- **Lower LR underfits within 30 epochs** — watch the MLFlow
  `val/median_error_m` curve vs exp5's; the cosine schedule still decays to 0,
  and the EMA variant (section 4.4) is the ready fallback.
- **Matcher-limited ceiling** — even a perfect read-out cannot fix a weak
  matcher (PR #10 finding); this run tests whether better training moves the
  matcher, and section 6 re-measures the read-out ceiling on the new
  embeddings either way.
- **Windows + num_workers=2** — data loading is CPU-only (PIL/NumPy) in worker
  processes, model stays on the GPU in the main process; exp5 already ran
  with this setting.
