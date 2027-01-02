# Newmodel EMA ablation + seed-123 confirmation — settlement report

Task: seed-123 confirmation evaluation of the executed non-EMA baseline (Part A),
the controlled EMA ablation (Part B), and the EMA confirmation evaluation (Part C),
on branch `Nicola17/newmodel-backbone` (draft PR #11).

**Status at settlement (2027-01-02 ~03:10 local):**

| Part | Status |
|---|---|
| A — non-EMA seed-123 confirmation | **COMPLETE** (results below) |
| EMA tooling bug fix | **COMPLETE** — commit `831e901`, 50/50 tests |
| B — EMA 30-epoch ablation | **DEFERRED by coordinator** at epoch 6 (memory gate); checkpoints intact, resumable |
| C — EMA seed-123 confirmation | **NOT RUN** (deferred with Part B) |

No training or memory-heavy work was run after the coordinator's deferral
instruction. Live checkout `C:\Users\nicol\lunar-x-view\solution` and the data
root `C:\Users\nicol\lunar-x-view` were used strictly read-only throughout;
all outputs stayed in this workspace's gitignored `cache/`, `checkpoints/`,
`logs/`, `mlruns/`.

---

## Part A — seed-123 confirmation of the non-EMA baseline (COMPLETE)

### Checkpoint / config identity

- Checkpoint: `checkpoints/newmodel-resnet18-infonce-800x81-lr5e4/best-epoch=11.ckpt`
  (absolute: `C:\Users\nicol\orca\workspaces\solution\alternative-approaches\checkpoints\newmodel-resnet18-infonce-800x81-lr5e4\best-epoch=11.ckpt`)
  sha256 `1d298e1414b94a9bc42dbaa99a9f1f96286dfc649e0af34949dc5f426e496c56`,
  epoch 11, global_step 3456 (training MLFlow run `d066103badfd44ef9d4b729b7d25c4fb`).
- Config: `configs/newmodel_resnet18_infonce_800x81_lr5e4.yaml` (copy in
  `cache/pr10/`), layered on `configs/default.yaml`; resolved values identical
  to the exp5 re-baseline: patch 64, `panoramas_800x81`, val_fraction 0.15,
  grid 8, edge_margin 250 m, seed 42, eval stride 32 / top_k 10 / temperature 0.05.
- No branch operation was performed: the PR #10 tooling
  (`prototypes/extract_frozen.py`, `prototypes/readout_optimizer.py` from
  `origin/Nicola17/alternative-approaches`) was materialized via `git show`
  into gitignored `cache/pr10/`.

### Split definitions (identical to the exp1/exp5 re-baselines)

- Val split: `spatial_block_split` seed 42 → 1589 query panoramas.
- Confirmation split: same function, **seed 123** → 1187 query panoramas,
  **0 overlap** with the val split.
- Gallery: stride 32 px (160 m) → 5856 positions. Shapes match the exp5
  re-baseline extraction exactly (1589 / 1187 / 5856), proving split identity.

### Exact commands (run from the workspace root)

```sh
PY=C:/Users/nicol/lunar-x-view/solution/.venv/Scripts/python.exe

# 1) CPU-only frozen-embedding extraction (batch 32, num_workers=0, float32,
#    chunked; determinism check re-encodes the first 2 batches bitwise)
CUDA_VISIBLE_DEVICES="" "$PY" cache/pr10/extract_frozen.py \
  --live-repo C:/Users/nicol/lunar-x-view/solution \
  --checkpoint "C:\Users\nicol\orca\workspaces\solution\alternative-approaches\checkpoints\newmodel-resnet18-infonce-800x81-lr5e4\best-epoch=11.ckpt" \
  --config "C:\Users\nicol\orca\workspaces\solution\alternative-approaches\cache\pr10\newmodel_resnet18_infonce_800x81_lr5e4.yaml" \
  --override model.pretrained=false \
  --output-dir cache --prefix newmodel --determinism-check \
  --batch-size 32 --gallery-stride-px 32 --confirmation-seed 123

# 2) Baseline read-outs only (top-1 + soft-centroid k=5/10/20 + uniform top-k;
#    NO search sweep), val and confirmation splits
"$PY" cache/pr10/readout_baselines.py --npz cache/newmodel_frozen_val.npz \
  --split newmodel_val --out cache/pr10/readout_baselines_newmodel.json
"$PY" cache/pr10/readout_baselines.py --npz cache/newmodel_frozen_confirmation.npz \
  --split newmodel_conf --out cache/pr10/readout_baselines_newmodel.json
```

`model.pretrained=false` is embedding-identical: strict `load_state_dict`
verifiably overwrites every parameter and buffer (preflight
`cache/pr10/preflight.py`); it only skips the (cached) ImageNet init download.

### Pipeline validation

`cache/pr10/readout_baselines.py` reuses the PR #10 `readout_optimizer.py`
functions (chunked top-K, read-out families, official penalty per
`src/scoring.py`) and adds exact full-gallery rank/recall in the exp5
re-baseline format (1-based rank of the first gallery position within 160 m of
the true xy; recall@k = fraction with rank ≤ k). **Validated by exact
reproduction (<1e-9) of every published exp5 confirmation number** from the
existing exp5 frozen embeddings
(`cache/pr10/validation_exp5_reproduction.json` vs
`openevolve-integration/cache/exp5_focused_results.json`), so the comparison
below is like-for-like. Extraction determinism check passed bitwise
(`logs/partA_extract_newmodel.log`).

### Results — confirmation split (seed 123, 1187 queries, stride-32 gallery)

newmodel = non-EMA `best-epoch=11` (lr 5e-4, 30 epochs); exp5 = exp5
`best-epoch=11` re-baseline (same split/gallery/read-outs).

| Read-out | Metric | newmodel | exp5 | Verdict |
|---|---|---|---|---|
| top-1 | official penalty | 0.987046 | 0.986616 | ~tied (＋0.0004) |
| top-1 | median error | 2444.3 m | 2249.7 m | worse |
| top-1 | mean error | 3385.2 m | 3267.0 m | worse |
| top-1 | frac ≤ 5 m | 0.000842 | 0.0 | better |
| top-1 | frac ≤ 100 m | 0.042123 | 0.037068 | better |
| soft centroid k=10 τ=0.05 (default) | official penalty | 0.999106 | 0.999934 | better |
| soft centroid k=10 | median / mean | 2109.2 / 2681.7 m | 1844.8 / 2649.6 m | mixed |
| soft centroid k=10 | frac ≤ 100 m | 0.003370 | 0.000842 | better |
| soft centroid k=5 | official penalty | 0.998792 | 0.999657 | better |
| soft centroid k=20 | official penalty | 0.998300 | 0.998966 | better |
| ranking | median rank of true (≤160 m) | 23 | 25 | better |
| ranking | mean rank | 84.9 | 106.0 | better |
| ranking | recall@1 / @5 / @10 / @100 | 0.0640 / 0.2241 / 0.3521 / 0.8029 | 0.0657 / 0.2064 / 0.3117 / 0.7717 | @1 ~tied, @5/@10/@100 better |

Grid floor (perfect argmax on this grid): official 0.80592; nearest-gallery
distance median 64.6 m. Val split (seed 42) for reference: top-1 official
0.993709, median 2350.4 m, frac≤100 m 0.0214; default k=10 official 0.999506.
The val top-1 official penalty matches the earlier GPU gallery eval
(0.99371, `docs/newmodel-backbone-results.md`) to 5 decimals — cross-check OK
(median differs by 0.3% from CPU-vs-GPU float noise).

**Reading:** on the held-out confirmation split the new non-EMA baseline is
comparable to exp5's best checkpoint — better on ranking/recall and on the
default read-out's official penalty, roughly tied on top-1 official penalty,
mixed on top-1 median error. The official penalty remains saturated
(≈0.987–0.999) on both: the matcher, not the read-out, is still the bottleneck.

### Artifact paths (all gitignored)

- `cache/newmodel_frozen_val.npz`, `cache/newmodel_frozen_confirmation.npz`,
  `cache/newmodel_extraction_metadata.json` (checkpoint sha, resolved config,
  shapes, split seeds)
- `cache/pr10/readout_baselines_newmodel.json` (keys `newmodel_val`,
  `newmodel_conf`), `cache/pr10/validation_exp5_reproduction.json`
- `cache/pr10/` tooling: `extract_frozen.py`, `readout_optimizer.py`,
  `readout_baselines.py`, `preflight.py`, `verify_resume_ckpt.py`,
  `checkpoint_identity.md`, config copy
- Logs: `logs/partA_extract_newmodel.log`

---

## EMA tooling bug fix — commit `831e901` (COMPLETE)

The first Part B launch crashed at the epoch-0 validation swap:
`ModelEMA` tracks **all** named buffers, including the encoders'
`input_mean`/`input_std` normalization constants registered with
`persistent=False`, so the shadow contains keys absent from
`model.state_dict()` and `load_state_dict(strict=True)` raised
"Unexpected key(s)". The same bug would have broken `scripts/evaluate.py
--ema`. Fix: new `load_shadow_into_model()` in `src/ema.py` — strict-loads
the persistent keys (a shadow missing any model key still raises) and
direct-copies non-persistent buffers by name — used in `ModelEMA.copy_to`
and `load_model_from_checkpoint(use_ema=True)` in `src/evaluate.py`.
Five regression tests added to `tests/test_ema.py`, including a real
`CrossViewTripletModule` swap guard; **50/50 tests pass**. The non-EMA code
path is untouched (EMA disabled there), so the controlled comparison is
unaffected. Commit `831e901` is on `Nicola17/newmodel-backbone` (pushed with
this document).

---

## Part B — EMA ablation (DEFERRED at epoch 6 by the memory gate)

Config: identical to the non-EMA baseline plus `trainer.ema_decay=0.999`,
`run.name=newmodel-resnet18-infonce-800x81-lr5e4-ema`, `data.num_workers=0`
(batch 32, lr 5e-4, cosine, seed 42, negatives, inputs unchanged).

### Commands executed

```sh
# segment 1 (2027-01-02 02:59:15 local; epochs 0-5, then paused at the 3.0 GB line)
"$PY" scripts/train.py --config configs/newmodel_resnet18_infonce_800x81_lr5e4.yaml \
  trainer.ema_decay=0.999 run.name=newmodel-resnet18-infonce-800x81-lr5e4-ema \
  data.num_workers=0

# pre-resume verification (coordinator requirement) — PASSED
CUDA_VISIBLE_DEVICES="" "$PY" cache/pr10/verify_resume_ckpt.py
# epoch=5, global_step=1728, optimizer+cosine state present, online strict load OK,
# EMA shadow (decay 0.999) loads via the fixed helper, shadow diverged from online
# on all 126 params (max |diff| 5.3e-2); last.ckpt ≡ epoch-epoch=05.ckpt at the time

# segment 2 (03:06:38 local; single authorized resume; completed epoch 6, then stopped)
"$PY" scripts/train.py --config configs/newmodel_resnet18_infonce_800x81_lr5e4.yaml \
  trainer.ema_decay=0.999 run.name=newmodel-resnet18-infonce-800x81-lr5e4-ema \
  data.num_workers=0 --resume auto
```

### MLFlow runs (workspace-local `mlruns/mlflow.db`)

- Segment 1: run `3df4ea13778e4719977ca8349a973cee` (epochs 0-6 metrics; killed)
- Segment 2 (resume): run `ce00d3f4cb894b7099bc4f16a9cbacf2` (epoch 6 re-run; killed)
- Both show status RUNNING (processes were killed; no clean finish).
- Non-EMA reference run: `d066103badfd44ef9d4b729b7d25c4fb`.

### Training curve so far (validation on EMA weights, `val/median_error_m`)

| Epoch | val/median_error_m | val/recall_top1 | Note |
|---|---|---|---|
| 0 | 6724.4 m | 0.0006 | |
| 1 | 6075.4 m | 0.0006 | |
| 2 | 4246.8 m | 0.0013 | |
| 3 | 3312.7 m | 0.0006 | |
| 4 | **2633.5 m** | 0.0013 | **best checkpoint so far** |
| 5 | 2710.1 m | 0.0044 | |
| 6 | 2093.6 m (seg 1, metric logged, checkpoint save interrupted) / 2669.8 m (seg 2 re-run, checkpointed) | 0.0094 / 0.0050 | resume re-orders batches, so the re-run differs |

No best-vs-final oscillation conclusion yet — the run is only 7/30 epochs in.
Non-EMA reference (same config, no EMA): best epoch 11 at 781.3 m, final epoch
1663.7 m (`docs/newmodel-backbone-results.md`).

### Checkpoint inventory (all contain the EMA shadow, decay 0.999)

| File | Epoch | global_step | sha256 |
|---|---|---|---|
| `checkpoints/newmodel-resnet18-infonce-800x81-lr5e4-ema/best-epoch=04.ckpt` | 4 | 1440 | `5b152175b2d7b1278e6ed1b0fd9fcf92450446dacfc77d8d4bdfd937005aed02` |
| `checkpoints/newmodel-resnet18-infonce-800x81-lr5e4-ema/epoch-epoch=06.ckpt` | 6 | 2016 | `eebf93f7d14ac3bda2e43e4236b6651f2cd6e14c2939970e30ff655883e130cb` |
| `checkpoints/newmodel-resnet18-infonce-800x81-lr5e4-ema/last.ckpt` | 6 | 2016 | `eebf93f7d14ac3bda2e43e4236b6651f2cd6e14c2939970e30ff655883e130cb` (≡ epoch-epoch=06) |

(The keep-latest callback rotates `epoch-epoch=NN.ckpt`; `epoch-epoch=05.ckpt`
was replaced by `epoch-epoch=06.ckpt`.)

### Exact guarded resume command (for when the memory gate is lifted)

```sh
# from C:\Users\nicol\orca\workspaces\solution\alternative-approaches,
# after a fresh check shows adequate free RAM (coordinator's line: pause/report
# below 3.0 GB; do not lower it) and an idle GPU, with no other jobs running:
C:/Users/nicol/lunar-x-view/solution/.venv/Scripts/python.exe scripts/train.py \
  --config configs/newmodel_resnet18_infonce_800x81_lr5e4.yaml \
  trainer.ema_decay=0.999 \
  run.name=newmodel-resnet18-infonce-800x81-lr5e4-ema \
  data.num_workers=0 \
  --resume auto
```

`--resume auto` resolves to `checkpoints/newmodel-resnet18-infonce-800x81-lr5e4-ema/last.ckpt`
(epoch 6, global_step 2016) and continues at epoch 7; the resumed segment
appears as a new MLFlow run with the same name (merge curves from all segments
when reporting). After training completes, train.py automatically runs the
BEST-checkpoint stride-32 gallery eval on EMA weights; then:

```sh
# manual stride-8 eval of the actual best checkpoint (EMA weights):
"$PY" scripts/evaluate.py --config configs/newmodel_resnet18_infonce_800x81_lr5e4.yaml \
  --checkpoint checkpoints/newmodel-resnet18-infonce-800x81-lr5e4-ema/best-epoch=NN.ckpt \
  --device auto --ema eval.gallery_stride_px=8
```

### Resources and pause events

- GPU (RTX 4070): ~20% util, ~2955 MiB during training — no OOM.
- Free RAM: idle baseline only ~4.9–5.4 GB (Memory Compression ~2.1 GB,
  ProtonVPN ~0.55 GB, Firefox ~0.9 GB, Orca ~0.7 GB); training needs ~1.5–2 GB
  on top. **Dip 1:** 2.86 GB during segment 1 → paused at epoch 5 per the
  coordinator's 3.0 GB line. **Dip 2:** 2.97 GB within a minute of the
  authorized resume → stopped at epoch 6 per "stop and report, no auto-resume
  loops". After each stop RAM recovered to ~4.9–5.0 GB.
- **Current blocker:** the 3.0 GB pause line is reached almost immediately on
  this machine; the owner must free RAM or amend the memory gate before
  Part B/C can continue. Coordinator instruction at settlement: defer Part B/C,
  do not resume EMA, do not lower the 3.0 GB threshold.

---

## Part C — EMA seed-123 confirmation (NOT RUN, deferred with Part B)

Planned procedure once Part B completes and memory allows (CPU extraction,
batch 32, num_workers=0, stop/report below 3.0 GB free):

1. Materialize `cache/pr10/extract_frozen_ema.py` — a copy of the PR #10
   `extract_frozen.py` that imports the **workspace** `src/` (for
   `load_shadow_into_model`) and loads `checkpoint["ema"]["shadow"]` instead
   of `state_dict` — then run it on the EMA best checkpoint with
   `--prefix newmodel-ema --confirmation-seed 123 --gallery-stride-px 32`.
2. Run `cache/pr10/readout_baselines.py` on the EMA val/confirmation npz
   (same validated pipeline as Part A).
3. Compare EMA vs non-EMA on the confirmation split before claiming any
   stabilization or improvement; if it cannot run, state that explicitly.

---

## Limitations

- Part B is 7/30 epochs in (with one resume re-ordering epoch 6); no EMA
  conclusion (stabilization, best-vs-final oscillation, official penalty) can
  be drawn yet. Part C has not run; no held-out EMA claim is made.
- Part A compares frozen-embedding read-outs on the stride-32 grid only; the
  stride-8 gallery ablation for the non-EMA baseline lives in
  `docs/newmodel-backbone-results.md`.
- Confirmation-split differences at near-saturated official penalty are small
  in absolute terms; ranking/recall metrics carry the dynamic range.
- The resume re-orders batches (dataloader shuffle state is not checkpointed),
  so segment boundaries introduce small trajectory discontinuities; metric
  curves should be merged across MLFlow run segments when reporting.

## Next controlled decision (owner/coordinator)

1. Decide the memory gate (free RAM on the machine or amend the 3.0 GB line),
   then resume Part B with the exact guarded command above.
2. On completion: automatic BEST stride-32 eval + manual stride-8 `--ema`
   eval, comparison vs non-EMA run `d066103badfd44ef9d4b729b7d25c4fb`, then
   Part C confirmation per the procedure above.
3. The DINO owner question (item 10) remains separate and unchanged; no
   ring-negative or DINOv3 work was started.
