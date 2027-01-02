# Ring Negative Mining Experiment

**Date:** 2027-01-02
**Branch:** `ring-negative-mining` (from `origin/main`)
**Status:** Prepared, awaiting coordinator execution signal
**Priority:** Secondary one-variable ablation (DINOv3 exp6 is primary)

---

## 1. Hypothesis

Existing hard negatives at 400-1000 m never practice the 5-100 m discrimination
the official ESA penalty rewards. The scoring function gives zero penalty within
5 m, maximum penalty beyond 100 m, with exponential decay between. Training
with negatives only at 400-1000 m teaches the model to distinguish positions at
km scale, not at the 5-100 m scale that determines the score.

**Ring negative mining** (Sample4Geo-style, ICCV 2023) samples hard negatives
from geographic distance rings around each positive, teaching the model to
discriminate at multiple spatial scales simultaneously.

**Falsifiable prediction:** If ring mining works, `loc/soft_frac_within_100m`
on the gallery evaluation should improve by >2x vs the 400-1000 m baseline.
If it does not improve substantially, the embedding backbone (not the negative
mining) is the binding constraint.

---

## 2. Baseline vs Ablation (One-Variable)

| Parameter | Baseline (planned new-model) | Ring Ablation |
|---|---|---|
| Backbone | ResNet-18 pretrained | Same |
| Loss | Symmetric InfoNCE, τ=0.07 | Same |
| Panorama input | 800×81 (`panoramas_800x81`) | Same |
| Patch size | 64 px (320 m at 5 m/px) | Same |
| Batch size | 32 | Same |
| num_workers | 2 | Same |
| embed_dim | 128 | Same |
| BN neck | Yes | Same |
| Optimizer | AdamW, lr 5e-4, wd 1e-4 | Same |
| Scheduler | Cosine, 30 epochs | Same |
| Seed | 42 | Same |
| Precision | 32-true | Same |
| Checkpoint monitor | `val/median_error_m` (min) | Same |
| **Negative mining** | **uniform [400, 1000] m** | **ring [[160,320],[320,640],[640,1000]] m** |
| **min_negative_distance_m** | **0 (range min = 400)** | **160 (half patch width)** |

The ONLY difference is the negative mining strategy and ranges. Everything else
is identical, making this a clean one-variable ablation.

---

## 3. False-Negative / Patch-Overlap Analysis

### 3.1 The problem

At 5 m/px map resolution, a 64×64 px patch covers **320 m × 320 m**. When a
negative center is sampled at distance `d` from the positive center, the two
patches overlap by approximately `max(0, (320 - d) / 320) × 100%` (for
axis-aligned offset; diagonal offset reduces overlap by up to √2).

| Negative distance | Patch overlap (64px) | False-negative risk |
|---|---|---|
| 10 m | 96.9% | Severe — nearly identical views labeled as different |
| 50 m | 84.4% | Severe |
| 100 m | 68.8% | High |
| 160 m | 50.0% | Moderate — center at positive patch edge |
| 200 m | 37.5% | Low-moderate |
| 320 m | 0.0% | None — patches just touch |
| 400+ m | 0.0% | None (current default) |

### 3.2 Originally requested rings [10-50, 50-200, 200-1000] m

| Ring | Overlap range (64px) | Verdict |
|---|---|---|
| [10, 50] m | 84-97% | **Unsafe** — severe false negatives |
| [50, 200] m | 37-84% | **Unsafe** — significant false negatives |
| [200, 1000] m | 0-37% | Mostly safe above 320 m |

The 10-50 m and 50-200 m rings place negative centers **inside** the positive
patch for most samples. The InfoNCE loss then pushes nearly-identical patch
embeddings apart, which is contradictory training signal.

### 3.3 Chosen safe default

**Rings: [[160, 320], [320, 640], [640, 1000]] m** with
**min_negative_distance_m = 160.0** (half patch width for 64 px patches).

| Ring | Distance range | Overlap | Role |
|---|---|---|---|
| Ring 1 | 160-320 m | 0-50% | Hardest safe negative: center at patch edge to full patch width |
| Ring 2 | 320-640 m | 0% | Medium: 1-2× patch width away |
| Ring 3 | 640-1000 m | 0% | Far: preserves original 400-1000 m signal |

**Rationale:**
- **160 m floor** ensures no negative center falls inside the positive patch
  (avoids exact/near-duplicate positives)
- **Ring 1 [160, 320] m** is the hardest safe negative — it teaches
  "same neighborhood, different exact position" without false negatives
- **Progressive difficulty** from ring 1 → ring 3 gives curriculum-like learning
- **Round-robin distribution** ensures each scale gets equal gradient share
- Still covers the 100-320 m range where the scoring transition happens

### 3.4 Compatibility with 224×224 patches (DINOv3)

The ring mining implementation is **backbone- and input-size-agnostic** — it
operates entirely in meters at the dataset level, independent of the encoder.

For DINOv3 with 224×224 model input:
- If **native 64px patches are resized** to 224×224: geographic coverage is
  still 320 m, safe floor remains **160 m** — config works unchanged
- If **native 224px patches** at 5 m/px (1120 m wide): safe floor rises to
  **560 m** — override `data.min_negative_distance_m=560` and adjust rings

The implementation in `src/pair_dataset.py` takes `patch_size` as a parameter
and computes the source patch size from it, so the bounds checking automatically
adapts. The `min_negative_distance_m` floor is explicit and configurable.

---

## 4. Implementation

### 4.1 Files changed

| File | Change |
|---|---|
| `src/pair_dataset.py` | Added `negative_mining_strategy` ("uniform"\|"ring"), `ring_ranges_m`, `min_negative_distance_m` params; ring sampling with round-robin distribution |
| `src/lit_data.py` | Pass-through of new config keys to dataset |
| `configs/default.yaml` | Documented new config keys with safe defaults |
| `configs/ringneg_resnet18_infonce_800x81.yaml` | One-variable ablation config |
| `tests/test_ring_negative_mining.py` | 21 deterministic tests |
| `docs/ring-negative-experiment.md` | This document |

### 4.2 Config keys

```yaml
data:
  negative_mining_strategy: "uniform"  # "uniform" | "ring"
  ring_ranges_m: []                     # e.g. [[160,320],[320,640],[640,1000]]
  min_negative_distance_m: 0.0          # safety floor in meters
```

- `"uniform"`: original behavior, distance ~ U(`hard_negative_range_m`)
- `"ring"`: distance ~ U(ring_lo, ring_hi), rings selected round-robin
- `min_negative_distance_m`: hard floor applied in both strategies

### 4.3 Design properties

- **All distances in METERS** — no pixel/meter confusion
- **Map bounds respected** — negative centers clamped to valid region (src patch fully inside map)
- **Deterministic** — seeded RNG, same seed → identical positions
- **Backward compatible** — default `"uniform"` strategy unchanged
- **Backbone-agnostic** — works with any encoder (ResNet, DINOv3, etc.)
- **Input-size-agnostic** — operates in meters, independent of patch pixel size

---

## 5. Test Evidence

**21/21 tests pass** (`tests/test_ring_negative_mining.py`):

| Category | Tests | What they verify |
|---|---|---|
| Ring range sampling | 3 | Distances fall within configured [min, max] meter ranges; round-robin distributes evenly |
| Units in meters | 1 | Distances are meters, not pixels (5× scale check) |
| Map bounds | 2 | Negative centers stay inside valid map region; edge clamping works |
| Min distance floor | 3 | Floor enforced in both strategies; zero floor is no-op |
| Reproducibility | 2 | Same seed → identical positions; different seed → different positions |
| Batch behavior | 2 | `__getitem__` returns correct `neg_patches` shape; zero negatives → no key |
| Backward compatibility | 2 | Default "uniform" strategy unchanged from original |
| Invalid config | 6 | Clear errors on bad rings, unknown strategy, missing ranges |

**Existing tests still pass** (`tests.test_coordinate_units`: 5/5).

**py_compile**: all modified files compile cleanly.

---

## 6. Resource Estimate

| Resource | Estimate | Notes |
|---|---|---|
| GPU time | ~2-4 hours | 30 epochs on same hardware as exp5 (which took ~2h for 20 epochs); 50% more epochs |
| GPU memory | Same as exp5 | Identical architecture, batch size, input sizes |
| CPU/RAM (data loading) | Same as exp5 | Ring sampling adds negligible overhead (one extra RNG call per negative) |
| Storage | Same as exp5 | Same checkpoint size, same MLFlow artifacts |
| LLM/API cost | **Zero** | No LLM calls, no paid APIs |

Total: one GPU training run + two gallery evaluations (stride-32 and stride-8).

---

## 7. Decision Criteria

### 7.1 Model selection

**Model selection MUST use gallery localization, not pair recall alone.**

The exp5 re-baseline showed pair recall improved (0.109 vs 0.064 recall@1) while
gallery localization remained near chance (penalty 0.9996 vs 0.9998). Pair
recall is necessary but not sufficient — the official metric is gallery
localization penalty.

Checkpoint selection: `trainer.checkpoint_monitor = "val/median_error_m"`
(already configured). Final model comparison uses BEST-checkpoint gallery
evaluation at both stride-32 and stride-8.

### 7.2 Success criteria

| Metric | Baseline (400-1000m) | Ring mining target | Verdict |
|---|---|---|---|
| `loc/soft_frac_within_100m` (stride-32) | ~0.004 (exp5) | **>2× improvement** (>0.008) | Success |
| `loc/soft_median_error_m` (stride-32) | ~2000 m (exp5) | **>30% reduction** (<1400 m) | Success |
| Official mean penalty (stride-32) | ~0.9996 (exp5) | **<0.995** (substantial, not marginal) | Success |
| Official mean penalty (stride-8) | ~0.9955 (exp4) | **<0.98** | Strong success |

**Stop criterion:** If ring mining produces only marginal pair-recall gains
without substantial gallery improvement (same pattern as exp5), the negative
mining hypothesis is falsified and the backbone/representation is confirmed as
the binding constraint. In that case, pivot fully to DINOv3 + geometry-aware
representations.

### 7.3 Comparison protocol

1. Train ring-negative model (30 epochs, same protocol as planned baseline)
2. Train baseline model with identical config except `negative_mining_strategy="uniform"` and `hard_negative_range_m=[400,1000]`
3. Evaluate BOTH at stride-32 and stride-8 gallery strides on BEST checkpoint
4. Compare on val split (seed 42) and confirmation split (seed 123)
5. Decision metric: official mean penalty on gallery localization

---

## 8. Training and Evaluation Commands

### 8.1 Training (DO NOT launch yet — pending coordinator signal)

```bash
# Ring-negative ablation
.venv/bin/python scripts/train.py \
  --config configs/ringneg_resnet18_infonce_800x81.yaml \
  data.root=/path/to/cache/lunar-x-view \
  trainer.accelerator=cuda

# Baseline (for comparison) — same config, uniform 400-1000m negatives
.venv/bin/python scripts/train.py \
  --config configs/ringneg_resnet18_infonce_800x81.yaml \
  data.root=/path/to/cache/lunar-x-view \
  trainer.accelerator=cuda \
  run.name="baseline-resnet18-infonce-800x81" \
  data.negative_mining_strategy="uniform" \
  data.hard_negative_range_m='[400.0,1000.0]' \
  data.min_negative_distance_m=0.0
```

### 8.2 Gallery evaluation (BEST checkpoint)

```bash
# Stride-32 (160 m grid, matches exp5 for comparability)
.venv/bin/python scripts/evaluate.py \
  --config configs/ringneg_resnet18_infonce_800x81.yaml \
  --checkpoint checkpoints/ringneg-resnet18-infonce-800x81/best-epoch=XX.ckpt \
  data.root=/path/to/cache/lunar-x-view \
  eval.gallery_stride_px=32

# Stride-8 (40 m grid, finer localization)
.venv/bin/python scripts/evaluate.py \
  --config configs/ringneg_resnet18_infonce_800x81.yaml \
  --checkpoint checkpoints/ringneg-resnet18-infonce-800x81/best-epoch=XX.ckpt \
  data.root=/path/to/cache/lunar-x-view \
  eval.gallery_stride_px=8
```

### 8.3 Aggressive rings ablation (optional, higher risk)

```bash
# Try the original [10-50, 50-200, 200-1000]m rings without safety floor
.venv/bin/python scripts/train.py \
  --config configs/ringneg_resnet18_infonce_800x81.yaml \
  data.root=/path/to/cache/lunar-x-view \
  trainer.accelerator=cuda \
  run.name="ringneg-aggressive-resnet18-800x81" \
  data.ring_ranges_m='[[10.0,50.0],[50.0,200.0],[200.0,1000.0]]' \
  data.min_negative_distance_m=0.0
```

---

## 9. Fit with Standing Goal (ESA Leaderboard Top)

The ESA Kelvins Lunar X-view leaderboard has top-5 teams at **0.0** (perfect:
every public pano within 5 m). Our current best is near-chance (~0.995+
penalty, ~9995/10000). The gap is enormous.

Ring negative mining is a **Rank 2** experiment (per the alternative-approaches
survey), behind geometry-aware representations (Rank 1) and now DINOv3
(priorities updated 2027-01-02). It is a **cheap, low-risk, one-variable
ablation** that tests whether the negative sampling distribution is a binding
constraint.

**If ring mining succeeds:** it becomes a standard component of all future
experiments (DINOv3, polar transform, etc.), stacked multiplicatively with
other improvements.

**If ring mining fails:** it falsifies the negative-mining hypothesis cleanly
and confirms the backbone/representation is the bottleneck, justifying full
focus on DINOv3 + geometry-aware approaches.

Either result is informative and low-cost. The experiment is worth running as
the secondary ablation while DINOv3 preparation proceeds in parallel.

---

## 10. Relationship to DINOv3 exp6

Per coordinator priority update (2027-01-02):
- **DINOv3 exp6** (primary): will keep 400-1000 m negatives fixed to isolate
  the backbone effect
- **Ring negative mining** (secondary, this experiment): comes next, applied
  on top of whichever backbone wins

The ring mining implementation is deliberately **backbone-agnostic** so it
applies unchanged to DINOv3. The config file uses ResNet-18 for comparability
with exp5, but the same `data.negative_mining_*` keys work with any future
DINOv3 config.
