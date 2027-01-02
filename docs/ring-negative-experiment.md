# Ring Negative Mining Experiment

**Date:** 2027-01-02
**Branch:** `ring-negative-eval-aligned` (stacked on `ring-negative-mining`, draft PR #12)
**Status:** Prepared, awaiting coordinator execution signal
**Priority:** Secondary one-variable ablation (DINOv3 exp6 is primary)
**Revision 4 (2027-01-02):** documentation-only corrections after the
read-only execution preflight (full report in
`docs/ring-negative-execution-preflight.md`): §7.3 and the config header now
reference the COMPLETED baseline seed-123 confirmation (Part A,
`docs/newmodel-ema-confirmation-results.md`) instead of the stale "NOT yet
run" claim — ring confirmation is still required and is gated on
known-reference re-extraction/reproduction under this workspace;
baseline training-commit references corrected from `f78f9f5` (the later
results-document commit) to `6ef3449f0efd9e537347682c3e2727f0ec2525cb` (the
actual training commit per the run's MLFlow source tag); §7.2 soft-median
target aligned to the exact 30% arithmetic (1488.24 m from 2126.056 m). No
success criterion, metric definition, model/data parameter, or config value
was changed.
**Revision 3 (2027-01-02):** aligned evaluation scaffolding with the EXECUTED
ResNet baseline (draft PR #11, run `d066103badfd44ef9d4b729b7d25c4fb`,
best-epoch=11) — cherry-picked the EMA and configurable-device/BEST-checkpoint
evaluation commits so the ring ablation is a true one-variable comparison
(§2, §8); set `data.num_workers=0` in the config to match the baseline's
RAM-safety runtime override (§2, §8); documented the baseline anchor and the
pending seed-123 confirmation (§7.3).
**Revision 2 (2027-01-02):** corrected the patch-overlap geometry for diagonal
offsets (§3 — the previous axis-aligned table overstated safety and claimed a
160 m floor guaranteed center-outside, which is false), corrected the resource
estimate from `queue.log` measurements (§6 — training vs evaluation now
distinguished), and replaced placeholder commands with the exact project venv
and workspace conventions verified in draft PR #11 (§8).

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

The baseline is the **executed** newmodel-backbone run (draft PR #11, branch
`Nicola17/newmodel-backbone`, trained @ `6ef3449f0efd9e537347682c3e2727f0ec2525cb`
— the run's MLFlow `mlflow.source.git.commit` tag; `f78f9f5` is the later
results-document commit):

| item | value |
|---|---|
| MLFlow training run | `d066103badfd44ef9d4b729b7d25c4fb` (`newmodel-resnet18-infonce-800x81-lr5e4`), FINISHED |
| Best checkpoint | `best-epoch=11.ckpt` (min `val/median_error_m` = 781.28 m, global_step 3456) |
| Config | `configs/newmodel_resnet18_infonce_800x81_lr5e4.yaml` + override `data.num_workers=0` |
| Evaluation | BEST-checkpoint gallery eval (stride-32 auto + stride-8 manual `--device auto`) |

| Parameter | Baseline (executed newmodel-backbone) | Ring Ablation |
|---|---|---|
| Backbone | ResNet-18 pretrained | Same |
| Loss | Symmetric InfoNCE, τ=0.07 | Same |
| Panorama input | 800×81 (`panoramas_800x81`) | Same |
| Patch size | 64 px (320 m at 5 m/px) | Same |
| Batch size | 32 | Same |
| num_workers | **0** (RAM-safety runtime override, NOT a model hyperparameter) | **0** (MUST match baseline) |
| embed_dim | 128 | Same |
| BN neck | Yes | Same |
| Optimizer | AdamW, lr 5e-4, wd 1e-4 | Same |
| Scheduler | Cosine, 30 epochs | Same |
| Seed | 42 | Same |
| Precision | 32-true | Same |
| Checkpoint monitor | `val/median_error_m` (min) | Same |
| EMA | disabled (`ema_decay=0.0`) | disabled (`ema_decay=0.0`) — optional variant below |
| Post-training eval | BEST checkpoint on trainer device | Same (cherry-picked from PR #11) |
| Eval device flag | `--device auto\|cpu\|cuda\|mps` | Same (cherry-picked from PR #11) |
| **Negative mining** | **uniform [400, 1000] m** | **ring [[227,320],[320,640],[640,1000]] m** |
| **min_negative_distance_m** | **0 (range min = 400)** | **227 (⌈160·√2⌉; center-outside guarantee, residual overlap disclosed in §3)** |

The ONLY model-level difference is the negative mining strategy and ranges.
`data.num_workers=0` is a **runtime/RAM-safety override** (not a model
hyperparameter) that MUST match the executed baseline for a controlled
comparison — the baseline was run with `data.num_workers=0` because free RAM
was tight (~3-5 GB of 16 GB). Everything else is identical, making this a
clean one-variable ablation.

---

## 3. False-Negative / Patch-Overlap Analysis (exact 2D geometry)

### 3.1 Setup and exact formulas

At 5 m/px map resolution, a 64×64 px patch covers **320 m × 320 m**
(half-width 160 m). Model both the positive and negative patches as
axis-aligned 320 m squares — exact for this config (`augmentation.joint_yaw`
is false, so yaw = 0). For a negative center offset `(dx, dy)` from the
positive center:

- **center inside positive patch** ⟺ `|dx| < 160` AND `|dy| < 160`
- **exact overlap area** = `max(0, 320−|dx|) · max(0, 320−|dy|)`;
  fraction = area / 320²

At radial distance `r` and bearing `θ`: `dx = r·cos θ`, `dy = r·sin θ`.
Two exact radial thresholds follow, valid for **every** bearing (they equal
the patch half-diagonal and full diagonal, so they are also robust to yaw
augmentation, which can only rotate each footprint within its circumradius
160·√2):

- **Center-outside guarantee: r ≥ 160·√2 ≈ 226.27 m.** Below this, some
  bearing places the center strictly inside the patch — e.g. at r = 160 m,
  bearing 45° gives (113.1, 113.1) m, inside. (The previous revision of this
  document claimed a 160 m floor "ensures no negative center falls inside the
  positive patch"; that claim is false for diagonal offsets.)
- **Zero-overlap guarantee: r ≥ 320·√2 ≈ 452.55 m.** Below this, some bearing
  overlaps — e.g. at r = 320 m the axis bearing just touches (0%) but the
  diagonal bearing still overlaps ≈ 8.6%; even the baseline's 400 m minimum
  keeps ≈ 1.4% diagonal overlap. (The previous revision claimed 320 m gives
  "0% overlap — patches just touch"; that holds only axis-aligned.)

### 3.2 Worst-case overlap vs radial distance

Computed with the exact formulas of §3.1 over a 20 000-bearing sweep
(locked by `tests/test_ring_geometry.py`; the closed form
`max(axis, diagonal)` matches the sweep to machine precision):

| r (m) | axis (0°) | diagonal (45°) | **worst over bearings** | worst bearing | center inside possible? |
|---|---|---|---|---|---|
| 10 | 96.9% | 95.6% | 96.9% | 0° | yes |
| 50 | 84.4% | 79.1% | 84.4% | 0° | yes |
| 100 | 68.8% | 60.7% | 68.8% | 0° | yes |
| 160 | 50.0% | 41.8% | 50.0% | 0° | **yes — (113.1, 113.1) is inside** |
| 200 | 37.5% | 31.1% | 37.5% | 0° | yes |
| 226.27 (160·√2) | 29.3% | 25.0% | 29.3% | 0° | boundary only (corner) |
| **227 (chosen floor)** | 29.1% | 24.8% | **29.1%** | 0° | **no** |
| 265.1 (crossover) | 17.2% | 17.2% | 17.2% | 0° / 45° | no |
| 320 | 0.0% | 8.6% | **8.6%** | 45° | no |
| 400 (baseline min) | 0.0% | 1.4% | 1.4% | 45° | no |
| 452.55 (320·√2) | 0.0% | 0.0% | **0.0%** | — | no |

Below r ≈ 265.1 m (= 2·320·(√2−1)) the **axis** bearing is worst; above it the
**diagonal** bearing is worst. Any safety table that lists only axis-aligned
offsets overstates safety for diagonal samples.

### 3.3 Originally requested rings [10-50, 50-200, 200-1000] m

Mean overlap = average of the exact overlap fraction over uniform bearing and
uniform distance within the ring:

| Ring | mean overlap | worst-case in ring | Verdict |
|---|---|---|---|
| [10, 50] m | 88.4% | 96.9% | **Unsafe** — centers inside the patch |
| [50, 200] m | 55.7% | 84.4% | **Unsafe** — centers inside the patch |
| [200, 1000] m | 2.8% | 37.5% | Centers inside below 226.27 m |

The 10-50 m and 50-200 m rings place negative centers **inside** the positive
patch for most samples. The InfoNCE loss then pushes nearly-identical patch
embeddings apart, which is contradictory training signal.

### 3.4 Chosen default (corrected) — guarantee plus disclosed residual risk

**Rings: [[227, 320], [320, 640], [640, 1000]] m** with
**min_negative_distance_m = 227.0** (⌈160·√2⌉ = ⌈226.27⌉).

**What is guaranteed:** no negative center falls strictly inside the positive
320 m patch, for any bearing (227 > 226.27). This eliminates the severe
near-duplicate false-negative mode.

**What is NOT guaranteed — explicit risk acceptance:** zero patch-area
overlap. Residual overlap, exact per §3.1:

| Ring | range | mean overlap | worst-case in ring | Role |
|---|---|---|---|---|
| Ring 1 | 227-320 m | 14.7% | 29.1% (axis @ 227 m) | Hardest negatives with center-outside guarantee |
| Ring 2 | 320-640 m | 0.4% | 8.6% (diagonal @ 320 m) | Medium: 1-2× patch width away |
| Ring 3 | 640-1000 m | 0.0% | 0.0% | Far: preserves original 400-1000 m signal |

**Justification.** A zero-overlap floor would need r ≥ 452.55 m, which pushes
every ring into the 400-1000 m baseline range and voids the one-variable
ablation (the baseline itself keeps up to 1.4% diagonal overlap at its 400 m
minimum). Ring 1's residual overlap (worst 29.1%, mean 14.7%) is therefore an
explicit, quantified risk acceptance in exchange for testing negatives
meaningfully closer than the baseline; it is locked by
`tests/test_ring_geometry.py` so it cannot be silently re-described as a
guarantee later. If zero overlap is ever required, override
`data.min_negative_distance_m=452.6` and raise all ring minimums accordingly.

**Caveats (honest limits of the guarantee):**
- Assumes `augmentation.jitter_m = 0` (this config). Negatives are sampled
  around the true label while the positive patch can be jittered by up to
  `jitter_m`; with jitter j > 0, add j to the floor.
- Near map edges, the dataset's final bounds clamp (after 8 consecutive
  out-of-bounds resamples) can pull a negative center inside the patch when
  the positive is close to the valid-center boundary. With the inherited
  `edge_margin_m = 250` (kept identical to exp5 for the controlled ablation)
  this can only affect labels within ~400 m of a map edge, and only after 8
  consecutive out-of-bounds draws. A strict edge-proof guarantee would require
  `edge_margin_m ≥ 400` (src margin 240 m + half-width 160 m), at the cost of
  comparability with exp5.

### 3.5 Compatibility with 224×224 model input (DINOv3)

The ring mining implementation is **backbone- and input-size-agnostic** — it
operates entirely in meters at the dataset level, independent of the encoder.
Distinguish two different DINOv3 setups:

- **Native 64 px patches resized to 224×224 for the model:** geographic
  coverage is still **320 m** (resize changes pixels, not meters). The
  center-outside floor stays 160·√2 ≈ 226.3 m (use 227 m) and the zero-overlap
  floor 452.5 m — **this config works unchanged**.
- **Native 224 px patches at 5 m/px:** geographic coverage **1120 m**
  (half-width 560 m). The center-outside floor rises to 560·√2 ≈ **791.9 m**
  and the zero-overlap floor to 1120·√2 ≈ **1583.9 m** — override
  `data.min_negative_distance_m` and the rings accordingly.

The implementation in `src/pair_dataset.py` takes `patch_size` as a parameter
and computes the source patch size from it, so the bounds checking automatically
adapts. The `min_negative_distance_m` floor is explicit and configurable.

---

## 4. Implementation

### 4.1 Files changed

| File | Change |
|---|---|
| `src/pair_dataset.py` | Added `negative_mining_strategy` ("uniform"\|"ring"), `ring_ranges_m`, `min_negative_distance_m` params; ring sampling with round-robin distribution; docstring now states the exact radial-floor guarantees |
| `src/lit_data.py` | Pass-through of new config keys to dataset |
| `configs/default.yaml` | Documented new config keys with corrected geometry comments; also has `trainer.ema_decay` from the PR #11 cherry-pick |
| `configs/ringneg_resnet18_infonce_800x81.yaml` | One-variable ablation config (floor 227 m, rings [[227,320],[320,640],[640,1000]], `num_workers=0`, `ema_decay=0.0`) |
| `src/ema.py` | **Cherry-picked from PR #11:** `ModelEMA` + `EMACallback` (optional weight EMA, disabled by default) |
| `src/evaluate.py` | **Cherry-picked from PR #11:** `resolve_device()` + `load_model_from_checkpoint()` helpers |
| `scripts/train.py` | **Cherry-picked from PR #11:** EMA callback wiring + BEST-checkpoint post-training eval on trainer device |
| `scripts/evaluate.py` | **Cherry-picked from PR #11:** `--device auto\|cpu\|cuda\|mps` and `--ema` flags |
| `tests/test_ring_negative_mining.py` | 21 deterministic sampling tests |
| `tests/test_ring_geometry.py` | 11 exact diagonal/worst-case geometry tests (§3) |
| `tests/test_ringneg_config.py` | **New:** config spec regression test (pins num_workers=0, ema_decay=0.0, ring keys, default.yaml coexistence) |
| `tests/test_ema.py` | **Cherry-picked from PR #11:** EMA unit + Lightning integration tests |
| `tests/test_evaluate_device.py` | **Cherry-picked from PR #11:** resolve_device + load_model_from_checkpoint + parser tests |
| `docs/ring-negative-experiment.md` | This document |

### 4.2 Config keys

```yaml
data:
  negative_mining_strategy: "uniform"  # "uniform" | "ring"
  ring_ranges_m: []                     # e.g. [[227,320],[320,640],[640,1000]]
  min_negative_distance_m: 0.0          # RADIAL safety floor in meters (see §3 for what it does/does not guarantee)
```

- `"uniform"`: original behavior, distance ~ U(`hard_negative_range_m`)
- `"ring"`: distance ~ U(ring_lo, ring_hi), rings selected round-robin
- `min_negative_distance_m`: hard radial floor applied in both strategies;
  center-outside guarantee needs floor ≥ (patch side / 2)·√2, zero-overlap
  guarantee needs floor ≥ (patch side)·√2 (§3.1)

### 4.3 Design properties

- **All distances in METERS** — no pixel/meter confusion
- **Map bounds respected** — negative centers clamped to valid region (src patch fully inside map)
- **Deterministic** — seeded RNG, same seed → identical positions
- **Backward compatible** — default `"uniform"` strategy unchanged
- **Backbone-agnostic** — works with any encoder (ResNet, DINOv3, etc.)
- **Input-size-agnostic** — operates in meters, independent of patch pixel size

---

## 5. Test Evidence

**32/32 ring-negative tests pass** (`tests/test_ring_negative_mining.py`: 21,
`tests/test_ring_geometry.py`: 11):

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
| **Exact thresholds** | 4 | 160 m floor allows center inside at 45° (old claim falsified); center-outside threshold = 160·√2 exactly; 320 m does not guarantee zero overlap (8.6% diagonal); zero-overlap threshold = 320·√2 exactly |
| **Worst-case table** | 3 | Bearing-sweep worst case matches the closed form max(axis, diagonal); reference values (50% @ 160 m, 29.1% @ 227 m, 8.6% @ 320 m, 1.4% @ 400 m); worst bearing switches axis→diagonal at the 265.1 m crossover |
| **Config geometry lock** | 2 | Shipped config floor ≥ 160·√2 (and < 320·√2 — zero overlap explicitly not claimed); all ring minimums ≥ floor |
| **Sampler guarantee** | 2 | 500 sampled negatives with the shipped config: no center strictly inside the 320 m patch; near-diagonal bearings are exercised |

**Full CPU suite: 80/80 tests pass** (32 ring-negative [21 mining + 11 geometry]
+ 11 ringneg config spec + 12 EMA + 13 evaluate-device + 5 coordinate units +
7 ResNet encoder). **py_compile**: all modified files compile cleanly.
Free RAM during test run: ~4.8 GB (above the 2.5 GB stop threshold).

---

## 6. Resource Estimate (corrected from `logs/queue.log` measurements)

Measured on this machine (RTX 4070) from
`C:\Users\nicol\lunar-x-view\logs\queue.log` (UTF-16). Training and evaluation
are listed separately:

| Stage | Measured / estimate | Basis |
|---|---|---|
| exp4 training, 20 epochs | 9 min 55 s (00:55:22-01:05:17) | queue.log |
| exp5 training, 20 epochs (800×81, batch 32, workers 2) | 16 min 12 s (01:05:17-01:21:29) | queue.log; **includes** exp5's automatic post-training eval (`run_after_training: true`), so pure training is ≤ 48.6 s/epoch |
| **Executed baseline training, 30 epochs** (newmodel-backbone, num_workers=0) | **27.3 min** (01:51:53-02:19:09) | PR #11 results doc; **includes** automatic BEST-checkpoint stride-32 eval |
| stride-8 gallery eval (93 120 positions), CPU | 2 min 57 s (exp4), 4 min 03 s (exp5) | queue.log 01:21:29-01:24:26, 01:24:26-01:28:29 |
| stride-8 gallery eval (93 120 positions), GPU `--device auto` | ~15-30 s | PR #11 results doc (RTX 4070) |
| **This experiment: training, 30 epochs** | **≈ 23-27 min** | matches the executed baseline's 27.3 min (same architecture, same num_workers=0, same 30-epoch schedule); ring sampling adds one RNG call per negative with the same patch-extraction count (hard_negatives=4 in both) |
| Automatic post-training stride-32 eval (5 856 positions) | ≈ 1 min (est.) | runs at end of `train.py` (`eval.run_after_training: true`); now evaluates the **BEST checkpoint** on the trainer device (cherry-picked from PR #11), matching the executed baseline |
| Manual stride-8 eval of best checkpoint | ≈ 15-30 s (GPU `--device auto`) or ≈ 3-4 min (CPU) | `scripts/evaluate.py --device auto` (cherry-picked from PR #11); CPU fallback if no GPU |
| **Total per run (train + auto eval + one stride-8 eval)** | **≈ 25-30 min; plan 25-35 min** | consistent with the executed baseline's 27.3 min total |
| GPU memory | same as executed baseline | identical architecture, batch size, input sizes (ResNet-18 ×2 = 22.5 M params, fp32); baseline peaked at 2 832 MiB of 12 282 MiB |
| System RAM | tight (~3-5 GB free of 16 GB) | `data.num_workers=0` is set in the config (matching the executed baseline's RAM-safety override); check free RAM before launch, stop if below 2.5 GB |
| Storage | same as executed baseline | same checkpoint size; outputs land in this workspace's gitignored `checkpoints/` and `mlruns/` |
| LLM/API cost | **Zero** | No LLM calls, no paid APIs |

The previous revision's "~2-4 hours" estimate was wrong: it misread exp5 as
~2 h for 20 epochs; queue.log shows 16 min 12 s.

---

## 7. Decision Criteria

### 7.1 Model selection

**Model selection MUST use gallery localization, not pair recall alone.**

The exp5 re-baseline showed pair recall improved (0.109 vs 0.064 recall@1) while
gallery localization remained near chance (penalty 0.9996 vs 0.9998). Pair
recall is necessary but not sufficient — the official metric is gallery
localization penalty.

Checkpoint selection: `trainer.checkpoint_monitor = "val/median_error_m"`
(already configured). The post-training gallery eval in `scripts/train.py`
now automatically loads the BEST checkpoint on the trainer device
(cherry-picked from PR #11), matching the executed baseline. Final model
comparison uses BEST-checkpoint gallery evaluation at both stride-32 and
stride-8 with `--device auto`.

### 7.2 Success criteria

Baseline values below are from the **executed** newmodel-backbone run
(`d066103badfd44ef9d4b729b7d25c4fb`, best-epoch=11):

| Metric | Baseline (executed, 400-1000m) | Ring mining target | Verdict |
|---|---|---|---|
| `loc/soft_frac_within_100m` (stride-32) | 0.0031 | **>2× improvement** (>0.0062) | Success |
| `loc/top1_frac_within_100m` (stride-32) | 0.0214 | **>2× improvement** (>0.0428) | Success |
| `loc/soft_median_error_m` (stride-32) | 2126.056 m | **>30% reduction** (<1488.24 m = 0.7 × 2126.056) | Success |
| `loc/top1_median_error_m` (stride-32) | 2342.7 m | **>30% reduction** (<1640 m) | Success |
| Official mean penalty (stride-32, soft) | 0.99950 | **<0.995** (substantial, not marginal) | Success |
| Official mean penalty (stride-8, soft) | 0.99974 | **<0.995** | Strong success |
| Official mean penalty (stride-8, top-1) | 0.98882 | **<0.98** | Strong success |

**Stop criterion:** If ring mining produces only marginal pair-recall gains
without substantial gallery improvement (same pattern as the executed
baseline's late-training instability), the negative mining hypothesis is
falsified and the backbone/representation is confirmed as the binding
constraint. In that case, pivot fully to DINOv3 + geometry-aware
representations.

### 7.3 Comparison protocol

**Baseline anchor (already executed):** the newmodel-backbone baseline
(MLFlow run `d066103badfd44ef9d4b729b7d25c4fb`, best checkpoint
`best-epoch=11.ckpt`, val/median_error_m = 781.28 m) was trained on branch
`Nicola17/newmodel-backbone` @ `6ef3449f0efd9e537347682c3e2727f0ec2525cb`
(the run's MLFlow `mlflow.source.git.commit` tag) with `data.num_workers=0`.
Its results are in `docs/newmodel-backbone-results.md` on that branch
(results-document commit `f78f9f5`). The ring
ablation compares directly against this executed run — no need to re-train
the baseline unless a same-worktree reproduction is desired (command in §8).

1. Train ring-negative model (30 epochs, same protocol as the executed baseline, `num_workers=0`)
2. (Optional) Reproduce baseline from this branch with identical config except `negative_mining_strategy="uniform"` and `hard_negative_range_m=[400,1000]` — should match run `d066103badfd44ef9d4b729b7d25c4fb`
3. Evaluate BOTH at stride-32 and stride-8 gallery strides on BEST checkpoint with `--device auto`
4. Compare on val split (seed 42) and confirmation split (seed 123)
5. Decision metric: official mean penalty on gallery localization

**Baseline seed-123 confirmation EXISTS (completed Part A) — ring confirmation
still required:** the executed baseline's seed-123 confirmation split has
been run and documented in `docs/newmodel-ema-confirmation-results.md`
(Part A), with frozen-embedding artifacts
`alternative-approaches/cache/newmodel_frozen_{val,confirmation}.npz`
(seed-123 confirmation: 1187 queries, 0 overlap with the val split) and fixed
read-out references in
`alternative-approaches/cache/pr10/readout_baselines_newmodel.json`
(key `newmodel_conf`; val-split reference in key `newmodel_val`). These serve
as the comparison reference for the ring ablation. **The ring model's own
seed-123 confirmation has NOT been run** and is required before any strong
claims are made. Before the existing baseline confirmation is reused as the
reference, the known-reference safeguard must pass: re-extract the baseline
`best-epoch=11.ckpt` under THIS ring workspace's code and require the
resulting npz files to match `newmodel_frozen_{val,confirmation}.npz` and the
read-outs to reproduce `readout_baselines_newmodel.json` (guarded command
sequence in `docs/ring-negative-execution-preflight.md`). The
confirmation-split tooling is the PR #10 frozen-embedding read-out analysis
materialized in this workspace's gitignored `cache/pr10/` (sourced from
branch `Nicola17/alternative-approaches`); never retrain with seed=123 —
confirmation evaluates the existing BEST checkpoint via frozen-embedding
extraction.

---

## 8. Training and Evaluation Commands (exact)

Run from **this workspace root** with the project venv python (conventions
verified in draft PR #11). Checkpoints and MLFlow then land in the workspace's
own gitignored `checkpoints/` and `mlruns/` — the live checkout
`C:\Users\nicol\lunar-x-view\solution` and its active MLFlow DB stay strictly
read-only. **Do not run from the live checkout.**

The data root needs **no override**: `resolve_data_root()` auto-resolves
read-only to `C:\Users\nicol\lunar-x-view` from this workspace (verified:
`train_extracted/train`, 10 808 `panoramas_800x81` panoramas).

**`data.num_workers=0` is set in the config** (matching the executed
baseline's RAM-safety runtime override). Do NOT override it to 2 — that would
introduce a second variable into the ablation.

```sh
cd /c/Users/nicol/orca/workspaces/solution/openevolve-integration
git checkout ring-negative-eval-aligned
PY=C:/Users/nicol/lunar-x-view/solution/.venv/Scripts/python.exe

# 1) TRAIN ring ablation (DO NOT launch yet — pending coordinator signal)
#    num_workers=0 is in the config (matches executed baseline).
#    trainer.accelerator defaults to "auto" -> CUDA on this RTX 4070 machine.
#    Post-training eval now loads the BEST checkpoint on the trainer device
#    (cherry-picked from PR #11), matching the executed baseline's behavior.
"$PY" scripts/train.py --config configs/ringneg_resnet18_infonce_800x81.yaml
#    -> checkpoints/ringneg-resnet18-infonce-800x81/{best-epoch=NN,last}.ckpt
#    -> automatic post-training gallery eval of BEST checkpoint at stride 32
#       on the trainer device (same as executed baseline run d066103badfd44ef9d4b729b7d25c4fb)

# 2) (Optional) Reproduce baseline from this branch — same code path, same
#    num_workers=0, uniform 400-1000 m negatives. Should match the executed
#    baseline run d066103badfd44ef9d4b729b7d25c4fb (best-epoch=11).
"$PY" scripts/train.py --config configs/ringneg_resnet18_infonce_800x81.yaml \
  run.name="baseline-resnet18-infonce-800x81-lr5e4" \
  data.negative_mining_strategy="uniform" \
  data.hard_negative_range_m='[400.0,1000.0]' \
  data.min_negative_distance_m=0.0

# 3) Gallery eval of BEST checkpoint, stride-32 (160 m grid, matches baseline)
#    --device auto picks CUDA when available (≈ 15-30 s vs ≈ 1 min on CPU)
"$PY" scripts/evaluate.py \
  --config configs/ringneg_resnet18_infonce_800x81.yaml \
  --checkpoint checkpoints/ringneg-resnet18-infonce-800x81/best-epoch=NN.ckpt \
  --device auto

# 4) Gallery eval of BEST checkpoint, stride-8 (40 m grid, finer localization)
"$PY" scripts/evaluate.py \
  --config configs/ringneg_resnet18_infonce_800x81.yaml \
  --checkpoint checkpoints/ringneg-resnet18-infonce-800x81/best-epoch=NN.ckpt \
  --device auto eval.gallery_stride_px=8

# 5) (Optional) EMA variant — disabled by default to keep the ring vs non-EMA
#    baseline comparison controlled. Enable per-run with trainer.ema_decay=0.999:
"$PY" scripts/train.py --config configs/ringneg_resnet18_infonce_800x81.yaml \
  run.name="ringneg-resnet18-infonce-800x81-ema" trainer.ema_decay=0.999
#    Then evaluate the EMA shadow weights with --ema:
"$PY" scripts/evaluate.py \
  --config configs/ringneg_resnet18_infonce_800x81.yaml \
  --checkpoint checkpoints/ringneg-resnet18-infonce-800x81-ema/best-epoch=NN.ckpt \
  --device auto --ema
```

### 8.3 Aggressive rings ablation (optional negative control — expected to fail)

```sh
# Original [10-50, 50-200, 200-1000] m rings without safety floor.
# EXPECTED severe false negatives per §3.3: centers inside the patch below
# 226.27 m; mean overlap ≈ 88% ([10,50]) and ≈ 56% ([50,200]).
"$PY" scripts/train.py --config configs/ringneg_resnet18_infonce_800x81.yaml \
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
- **DINOv3 exp6** (primary): keeps **400-1000 m negatives fixed** to isolate
  the backbone effect
- **Ring negative mining** (secondary, this experiment): comes next, applied
  on top of whichever backbone wins

The ring mining implementation is deliberately **backbone-agnostic** so it
applies unchanged to DINOv3 (see §3.5 for the two distinct 224×224 setups and
their floors). The config file uses ResNet-18 for comparability with exp5, but
the same `data.negative_mining_*` keys work with any future DINOv3 config.
