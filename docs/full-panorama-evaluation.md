# Full-Panorama Final-Challenge Evaluation

**Status:** Harness ready, DRAFT — awaiting coordinator GPU approval to execute.
**Branch:** `full-panorama-challenge` (from `origin/main`)
**Date:** 2027-01-02

---

## 1. Purpose

The owner needs to understand model performance on **real full panoramic views**
and a setup **close to the final ESA challenge**, not only the subsampled
fast-iteration data. This document describes the evaluation harness that
isolates **input resolution** and **read-out** effects, the evaluation matrix,
resource estimates, assumptions, and the exact GPU execution command.

## 2. Evaluation matrix

The matrix crosses three axes, producing **6 cells**:

### Axis 1 — Checkpoint (model)

| Name | File | Architecture | Pano cache | Role |
|---|---|---|---|---|
| `exp1-infonce` | `best-epoch=12.ckpt` | ConvEncoder (from scratch) | 200×81 | **Stable baseline** |
| `exp4-resnet18-infonce` | `best-epoch=06.ckpt` | ResNet-18 (ImageNet) | 200×81 | **Unstable-but-strong challenger** |
| `exp5-resnet18-infonce-800x81` | `best-epoch=11.ckpt` | ResNet-18 (ImageNet) | 800×81 | **Resolution variant** |

All checkpoints are read from the read-only source checkout at
`C:\Users\nicol\lunar-x-view\solution\checkpoints\`.

### Axis 2 — Gallery stride (map-patch grid spacing)

| Stride | Spacing | Gallery positions | Role |
|---|---|---|---|
| 32 px | 160 m | 5,856 | Current default (fast iteration) |
| 8 px | 40 m | ~93,120 | **Final-challenge target** (16× compute) |

Per `docs/project-notes.md` §16, the 160 m stride **exceeds** the 100 m penalty
cap (worst-case argmax error 113 m) and reaches the 5 m free radius for only
0.3% of positions. The 40 m stride brings the grid ceiling to max 28 m / mean
15 m / 100% within 100 m / ~4.9% within 5 m — necessary but not sufficient for
"absolute zero."

### Axis 3 — Input resolution (panorama cache)

| Cache | Size | Angular sampling | Status |
|---|---|---|---|
| `panoramas_200x81` | 200×81 | 1.8°/px H, 0.45°/px V (4:1 aniso) | **Available** (10,808 files) |
| `panoramas_800x81` | 800×81 | 0.45°/px both axes (isotropic) | **Available** (10,808 files) |
| `panoramas` (full) | 6965×706 | 0.0517°/px | **BLOCKED** — not extracted |

> **Blocker:** The full-resolution 6965×706 originals are **not available** in
> this environment. `train_extracted/train/panoramas/` is empty (0 files) and
> `train.zip` has not been extracted. The 200×81 and 800×81 caches were
> pre-converted before the originals were moved/removed. Extracting
> `train.zip` (~27 GB) is required to add the `full` resolution cell.

### Read-out (reported for every cell, not a matrix axis)

- **Soft top-k centroid**: softmax-weighted average of top-k gallery positions
  (sub-grid precision). This is the primary read-out.
- **Top-1 argmax**: plain nearest gallery center. Reported for comparison.

Stride-8 grid error and gallery behavior are treated as **separate concerns**:
the analytical grid ceiling (perfect-matcher argmax error) is computed for
each stride and reported alongside actual metrics, so grid-limited vs
matcher-limited performance can be distinguished.

## 3. Metrics reported per cell

| Metric | Source | Meaning |
|---|---|---|
| `soft_official_score_mean` | localization | Mean official penalty (0=perfect, 1=worst) |
| `soft_official_score_sum` | localization | Sum of penalties (leaderboard-style) |
| `soft_median_error_m` | localization | Median error in meters |
| `soft_mean_error_m` / `soft_p90_error_m` | localization | Mean / p90 error |
| `soft_frac_within_5m` | localization | Fraction within 5 m (free radius) |
| `soft_frac_within_100m` | localization | Fraction within 100 m (max penalty) |
| `top1_*` | localization | Same metrics for top-1 argmax read-out |
| `top1_sim_mean` | localization | Mean top-1 gallery cosine similarity |
| `recall_top1/5/10` | pair retrieval | Recall@k on val split pairs |
| `pair_median_error_m` | pair retrieval | Geographic error of top-1 pair match |
| `pano_participation_ratio` | embedding health | Effective embedding dimensionality |
| `grid_ceiling.*` | analytical | Perfect-matcher argmax ceiling for the stride |
| `n_queries` / `n_gallery` | bookkeeping | Query and gallery position counts |

**Queries:** the full spatially-blocked validation split (1,589 panoramas,
`val_fraction=0.15`, `grid=8`, `seed=42`) — the same split used during
training, ensuring comparability with existing results. Test-set queries are
not available (test data not downloaded).

## 4. Files

| File | Purpose |
|---|---|
| `src/full_panorama_eval.py` | Core matrix logic: `EvalCell`, `EvalMatrix`, `grid_ceiling_metrics`, `evaluate_cell`, `run_matrix`, `format_matrix_report`, `CHECKPOINT_REGISTRY` |
| `scripts/evaluate_full_panorama.py` | CLI entry point (`--dry-run`, `--list`, `--cell`, `--device`, etc.) |
| `configs/full_panorama_eval.yaml` | Matrix configuration (strides, checkpoints, kNN params) |
| `tests/test_full_panorama_eval.py` | 16 CPU-only smoke tests (grid ceiling, matrix construction, serialization, report formatting, checkpoint registry validation, full-res blocker documentation) |
| `docs/full-panorama-evaluation.md` | This document |
| `cache/full-panorama-eval/` | Gitignored artifact output (results JSON) |

## 5. Usage

```bash
# List all matrix cells and validate checkpoint paths
python scripts/evaluate_full_panorama.py --list

# Dry run: validate all paths/configs without model inference (seconds, CPU)
python scripts/evaluate_full_panorama.py --dry-run

# Tiny CPU smoke test: one cell, 16 queries
python scripts/evaluate_full_panorama.py --cell exp1-infonce/stride32 \
    --subset-val 16 --device cpu --batch-size 16

# Full matrix on GPU (COORDINATOR-APPROVED ONLY)
python scripts/evaluate_full_panorama.py --device cuda \
    --source-repo C:/Users/nicol/lunar-x-view/solution
```

## 6. Resource estimates

### Per-cell compute (GPU)

| Cell | Gallery encoding | Query encoding | kNN | Est. time (GPU) |
|---|---|---|---|---|
| stride32 (any ckpt) | 5,856 patches | 1,589 panos | 1,589×5,856 | ~2–5 min |
| stride8 (any ckpt) | ~93,120 patches | 1,589 panos | 1,589×93,120 | ~30–60 min |

ResNet-18 cells (exp4, exp5) are ~3–5× slower than ConvEncoder (exp1) per
patch due to the deeper backbone. The 800×81 pano cells (exp5) have 4× the
pano pixels vs 200×81.

### Memory

| Resource | stride32 | stride8 |
|---|---|---|
| Gallery embeddings (fp32) | 5,856×128×4 = 3 MB | 93,120×128×4 = 48 MB |
| Similarity matrix (chunked) | 256×5,856×4 = 6 MB | 256×93,120×4 = 95 MB |
| Model (ResNet-18 ×2 towers) | ~90 MB | ~90 MB |
| Peak GPU (batch 64) | ~2–4 GB | ~2–4 GB |

All cells fit comfortably in 8 GB GPU RAM. The stride-8 cells are
**compute-bound**, not memory-bound.

### Total matrix runtime (GPU)

| Component | Estimate |
|---|---|
| 3× stride32 cells | ~10–20 min |
| 3× stride8 cells | ~1.5–3 hours |
| **Total** | **~2–3.5 hours** |

## 7. Assumptions

1. **Train region as proxy for test region.** The final challenge evaluates on
   the *test* region's map, which is a distinct lunar region. Test data is not
   downloaded in this environment, so the train region's map and validation
   split are used as the closest available proxy. The spatially-blocked val
   split (held-out grid cells) mimics the train→test region shift.

2. **Full-resolution panoramas unavailable.** The `full` (6965×706) resolution
   cell is blocked until `train.zip` is extracted. The 200×81 vs 800×81
   comparison still isolates the horizontal-subsampling effect (4× horizontal
   detail difference).

3. **Best-epoch checkpoints.** The matrix uses each experiment's
   best-median-error checkpoint (exp1: epoch 12, exp4: epoch 06, exp5: epoch
   11), not `last.ckpt`, per the project-notes §18 recommendation that
   "subsequent realistic evals must include it rather than judging only the
   final epoch."

4. **Read-only source checkout.** The harness reads checkpoints, configs, and
   source code from `C:\Users\nicol\lunar-x-view\solution` without writing to
   it or its MLFlow database. All generated artifacts go to this workspace's
   gitignored `cache/`.

5. **Coordinate conventions.** All coordinates are in meters (PANGU Cartesian).
   Map resolution 5 m/px. Gallery positions use `pixel_to_meters` round-trip.
   Scoring uses the official gated exponential penalty (0≤5m, 1≥100m,
   β=log(100)/160).

6. **No MLFlow logging.** Unlike `scripts/evaluate.py`, this harness does not
   log to MLFlow (to avoid writing to the read-only checkout's database).
   Results are saved as JSON in `cache/full-panorama-eval/`.

## 8. Safeguards

- **Dry-run mode** (`--dry-run`): validates all checkpoint/config/data paths
  without loading models or running inference. Run this first.
- **Per-cell error isolation**: a failure in one cell does not abort the
  matrix; the cell is marked `blocked` or `error` with a message.
- **Subset cap** (`--subset-val N`): limits query panoramas for quick smoke
  tests without modifying the full-run configuration.
- **CPU fallback**: all cells can run on CPU (slow for stride-8) if GPU is
  unavailable.
- **No writes to source checkout**: the harness only reads from
  `C:\Users\nicol\lunar-x-view\solution`.
- **Gitignored artifacts**: all outputs go to `cache/` which is in `.gitignore`.

## 9. Validation evidence

### Automated tests (16/16 pass)

```
Run with: .venv/Scripts/python.exe -m unittest tests.test_full_panorama_eval -v
```

- Grid ceiling matches project-notes §16 (stride 160m: max 113m, mean 61m,
  97.1% ≤100m; stride 40m: max 28m, 100% ≤100m, ~4.9% ≤5m)
- Matrix construction: 6 cells (3 checkpoints × 2 strides), correct filtering
- All checkpoint and config paths exist in the source checkout
- JSON serialization round-trip
- Report formatting for all cell statuses (ok/blocked/error/pending)
- Full-resolution blocker documented and detected

### Existing test suite (28/28 pass, no regressions)

```
Run with: .venv/Scripts/python.exe -m unittest discover -s tests -v
```

### CPU smoke tests (real inference)

| Cell | Queries | Gallery | soft median | top1 median | top1_sim | Notes |
|---|---|---|---|---|---|---|
| exp1/stride32 | 16 | 5,856 | 2,286 m | 3,206 m | 0.707 | Consistent with notes (2,590m / 3,091m / 0.706 on full 1,589) |
| exp4/stride32 | 8 | 5,856 | 2,381 m | 3,345 m | 0.721 | ResNet18 loads and runs correctly |

### Dry-run validation

All 6 cells pass path validation: checkpoints exist, configs exist, pano
caches exist (200×81 and 800×81 both have 10,808 files).

## 10. GPU execution command (for coordinator approval)

```bash
cd C:/Users/nicol/orca/workspaces/solution/full-panorama-challenge
C:/Users/nicol/lunar-x-view/solution/.venv/Scripts/python.exe \
    scripts/evaluate_full_panorama.py \
    --device cuda \
    --source-repo C:/Users/nicol/lunar-x-view/solution \
    --batch-size 64 \
    --output cache/full-panorama-eval/matrix_results.json
```

Expected runtime: **~2–3.5 hours** on GPU. Results will be written to
`cache/full-panorama-eval/matrix_results.json` and printed as a formatted
report.

### Phased execution option

If the coordinator prefers to phase the run:

```bash
# Phase 1: stride-32 cells only (fast, ~10-20 min)
python scripts/evaluate_full_panorama.py --device cuda --strides 32

# Phase 2: stride-8 cells only (slow, ~1.5-3 hours)
python scripts/evaluate_full_panorama.py --device cuda --strides 8
```

## 11. Blockers and open items

| Item | Status | Action needed |
|---|---|---|
| Full-resolution (6965×706) panoramas | **BLOCKED** | Extract `train.zip` (~27 GB) to add the `full` resolution cell |
| Test-region data | **BLOCKED** | Download/extract `test.zip` for true final-challenge evaluation |
| GPU availability | **PENDING** | Coordinator to confirm GPU is free before executing §10 |
| exp5 training completion | **PENDING** | exp5 best-epoch=11 exists; confirm it is the final intended checkpoint |
| MLFlow logging of results | Deferred | Results saved as JSON; MLFlow integration can be added if needed (requires write access to a separate MLFlow store) |
