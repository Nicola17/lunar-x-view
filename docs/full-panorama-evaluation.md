# Full-Panorama Final-Challenge Evaluation

**Status:** Data ready, harness ready, DRAFT — awaiting coordinator GPU approval to execute.
**Branch:** `full-panorama-challenge` (from `origin/main`)
**Date:** 2027-01-02
**Data root:** `C:\Users\nicol\Synology\SynologyDrive\development\lunar-x-view`

---

## 1. Purpose

The owner needs to understand model performance on **real full panoramic views**
and a setup **close to the final ESA challenge**, not only the subsampled
fast-iteration data. This document describes the evaluation harness that
isolates **input resolution** and **read-out** effects, the evaluation matrix,
resource estimates, assumptions, and the exact GPU execution command.

## 2. Data availability (verified 2027-01-02)

### Data root

```
C:\Users\nicol\Synology\SynologyDrive\development\lunar-x-view\
├── train.zip                          (29.4 GB compressed, official ESA Kelvins archive)
├── train_extracted\train\
│   ├── labels.csv                     (10,808 rows: panorama_id,x,y in meters)
│   ├── map\                            (map.png 1594×3942 @ 5m/px, ROI3, + metadata.json)
│   ├── panoramas\                      (10,808 PNGs @ 6965×706 — FULL RESOLUTION)
│   ├── panoramas_200x81\               (10,808 PNGs @ 200×81 — aniso 4:1 cache)
│   └── panoramas_800x81\               (10,808 PNGs @ 800×81 — isotropic cache,
│                                        junction → C:\Users\nicol\lunar-x-view\...)
├── test.zip                           (27.2 GB compressed, official ESA Kelvins archive)
└── test_extracted\test\
    ├── map\                            (map.png 2136×10794 @ 5m/px, ROI4, + metadata.json)
    └── panoramas\                      (10,000 PNGs @ 6965×706 — FULL RESOLUTION, no labels)
```

### Verification evidence

| Check | Result |
|---|---|
| Train full-res count | 10,808 files @ 6965×706 ✓ |
| Train 200×81 count | 10,808 files @ 200×81 ✓ |
| Train 800×81 count | 10,808 files @ 800×81 ✓ (via directory junction) |
| Labels ↔ panoramas | Exact 1:1 match (10,808 unique IDs) ✓ |
| Train map (ROI3) | 1594×3942 px @ 5 m/px, bounds x∈[−3990,3980], y∈[−9855,9855] ✓ |
| Test full-res count | 10,000 files @ 6965×706 ✓ |
| Test map (ROI4) | 2136×10794 px @ 5 m/px, bounds x∈[−5310,5370], y∈[−26990,26980] ✓ |
| Test labels | **None** (held out by ESA for leaderboard scoring) |
| Disk space | 145 GB free on C: (sufficient) ✓ |

### Official source

- **Challenge:** ESA Kelvins "Lunar X-view" (https://kelvins.esa.int/lunar-x-view/), Nov 1 2026 – Mar 31 2027
- **Dataset DOI:** Zenodo record 23657140 (https://zenodo.org/records/23657140)
- **Auth/terms:** Free registration on kelvins.esa.int required to download; data released under challenge terms
- **Test labels:** Held out by ESA — submitted predictions are scored on the leaderboard

## 3. Evaluation matrix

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
| `panoramas` (full) | 6965×706 | 0.0517°/px | **Available** (10,808 files) — see note below |

> **Note on full-resolution usage:** The existing checkpoints were trained on
> fixed input sizes (200×81 or 800×81) and cannot consume 6965×706 inputs
> directly. The full-resolution originals are now verified available and serve
> three purposes: (1) ground truth for validating the pre-computed caches,
> (2) source material for creating new resolution caches if future experiments
> require them, and (3) the only resolution available for the test region
> (ROI4), which ships only full-resolution panoramas. Evaluating the current
> checkpoints on the test region would require first generating 200×81/800×81
> caches from the test full-res originals using the same BOX area-average
> resampling pipeline.

### Read-out (reported for every cell, not a matrix axis)

- **Soft top-k centroid**: softmax-weighted average of top-k gallery positions
  (sub-grid precision). This is the primary read-out.
- **Top-1 argmax**: plain nearest gallery center. Reported for comparison.

Stride-8 grid error and gallery behavior are treated as **separate concerns**:
the analytical grid ceiling (perfect-matcher argmax error) is computed for
each stride and reported alongside actual metrics, so grid-limited vs
matcher-limited performance can be distinguished.

## 4. Metrics reported per cell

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
training, ensuring comparability with existing results.

> **⚠️ PROXY WARNING:** Test-region ground-truth labels are held out by ESA.
> All metrics reported by this harness are on the **train region (ROI3)
> validation split** and serve as a **proxy** for test-region (ROI4)
> performance, not final test performance. The train and test regions are
> distinct lunar areas with different maps; true test performance can only be
> obtained by submitting predictions to the ESA Kelvins leaderboard.

## 5. Files

| File | Purpose |
|---|---|
| `src/full_panorama_eval.py` | Core matrix logic: `EvalCell`, `EvalMatrix`, `grid_ceiling_metrics`, `evaluate_cell`, `run_matrix`, `format_matrix_report`, `CHECKPOINT_REGISTRY` |
| `scripts/evaluate_full_panorama.py` | CLI entry point (`--dry-run`, `--list`, `--cell`, `--device`, etc.) |
| `configs/full_panorama_eval.yaml` | Matrix configuration (strides, checkpoints, kNN params, data root) |
| `tests/test_full_panorama_eval.py` | 16 CPU-only smoke tests (grid ceiling, matrix construction, serialization, report formatting, checkpoint registry validation) |
| `docs/full-panorama-evaluation.md` | This document |
| `cache/full-panorama-eval/` | Gitignored artifact output (results JSON) |

## 6. Usage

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
    --source-repo C:/Users/nicol/lunar-x-view/solution \
    --data-root C:/Users/nicol/Synology/SynologyDrive/development/lunar-x-view
```

## 7. Resource estimates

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

## 8. Assumptions

1. **Train region (ROI3) as proxy for test region (ROI4).** The final challenge
   evaluates on the *test* region's map, which is a distinct lunar region
   (~10.7 × 54.0 km vs train's ~8.0 × 19.7 km). Test panoramas and map are
   available at full resolution, but test labels are held out by ESA. The
   spatially-blocked val split (held-out grid cells) mimics the train→test
   region shift, but **all reported metrics are proxy metrics**, not final
   test performance.

2. **Full-resolution panoramas available but not directly consumable.** The
   6965×706 originals are verified present for both train (10,808) and test
   (10,000). Existing checkpoints require fixed input sizes (200×81 or 800×81);
   the full-res data serves as ground truth for cache validation and as the
   source for generating test-region caches when needed.

3. **Best-epoch checkpoints.** The matrix uses each experiment's
   best-median-error checkpoint (exp1: epoch 12, exp4: epoch 06, exp5: epoch
   11), not `last.ckpt`, per the project-notes §18 recommendation.

4. **Read-only source checkout.** The harness reads checkpoints, configs, and
   source code from `C:\Users\nicol\lunar-x-view\solution` without writing to
   it or its MLFlow database. All generated artifacts go to this workspace's
   gitignored `cache/`.

5. **Data root at Synology Drive.** The data root is
   `C:\Users\nicol\Synology\SynologyDrive\development\lunar-x-view` — the
   official shared data location with both train and test data extracted. The
   800×81 cache is accessible via a directory junction pointing to
   `C:\Users\nicol\lunar-x-view\train_extracted\train\panoramas_800x81`.
   No data was copied or modified in the active training area.

6. **Coordinate conventions.** All coordinates are in meters (PANGU Cartesian).
   Map resolution 5 m/px. Gallery positions use `pixel_to_meters` round-trip.
   Scoring uses the official gated exponential penalty (0≤5m, 1≥100m,
   β=log(100)/160).

7. **No MLFlow logging.** Unlike `scripts/evaluate.py`, this harness does not
   log to MLFlow (to avoid writing to the read-only checkout's database).
   Results are saved as JSON in `cache/full-panorama-eval/`.

## 9. Safeguards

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
- **No writes to training data**: the harness only reads from the Synology
  data root; the active training queue and its caches are not modified.
- **Gitignored artifacts**: all outputs go to `cache/` which is in `.gitignore`.

## 10. Validation evidence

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

### Existing test suite (28/28 pass, no regressions)

```
Run with: .venv/Scripts/python.exe -m unittest discover -s tests -v
```

### CPU smoke tests (real inference)

| Cell | Queries | Gallery | soft median | top1 median | top1_sim | Notes |
|---|---|---|---|---|---|---|
| exp1/stride32 | 16 | 5,856 | 2,286 m | 3,206 m | 0.707 | Consistent with notes (2,590m / 3,091m / 0.706 on full 1,589) |
| exp4/stride32 | 8 | 5,856 | 2,381 m | 3,345 m | 0.721 | ResNet18 loads and runs correctly |

### Data verification (2027-01-02)

| Check | Result |
|---|---|
| Train full-res panoramas | 10,808 files @ 6965×706 ✓ |
| Train 200×81 cache | 10,808 files @ 200×81 ✓ |
| Train 800×81 cache | 10,808 files @ 800×81 ✓ (via junction) |
| Labels ↔ panoramas match | Exact 1:1 (10,808 IDs) ✓ |
| Test full-res panoramas | 10,000 files @ 6965×706 ✓ |
| Train map (ROI3) | 1594×3942 @ 5m/px ✓ |
| Test map (ROI4) | 2136×10794 @ 5m/px ✓ |
| Disk space | 145 GB free ✓ |

## 11. GPU execution command (for coordinator approval)

```bash
cd C:/Users/nicol/orca/workspaces/solution/full-panorama-challenge
C:/Users/nicol/lunar-x-view/solution/.venv/Scripts/python.exe \
    scripts/evaluate_full_panorama.py \
    --device cuda \
    --source-repo C:/Users/nicol/lunar-x-view/solution \
    --data-root C:/Users/nicol/Synology/SynologyDrive/development/lunar-x-view \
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
python scripts/evaluate_full_panorama.py --device cuda --strides 32 \
    --data-root C:/Users/nicol/Synology/SynologyDrive/development/lunar-x-view

# Phase 2: stride-8 cells only (slow, ~1.5-3 hours)
python scripts/evaluate_full_panorama.py --device cuda --strides 8 \
    --data-root C:/Users/nicol/Synology/SynologyDrive/development/lunar-x-view
```

## 12. Blockers and open items

| Item | Status | Action needed |
|---|---|---|
| Full-resolution (6965×706) train panoramas | **RESOLVED** | Verified: 10,808 files at Synology data root |
| Full-resolution (6965×706) test panoramas | **RESOLVED** | Verified: 10,000 files at Synology data root |
| 800×81 cache accessibility | **RESOLVED** | Directory junction created at Synology data root |
| Test-region labels | **BLOCKED (by design)** | Held out by ESA; submit predictions to kelvins.esa.int leaderboard for true test scoring |
| Test-region 200×81/800×81 caches | **NOT CREATED** | Would need to generate from test full-res originals using BOX area-average resampling, only needed if evaluating current checkpoints on test region |
| GPU availability | **PENDING** | Coordinator to confirm GPU is free before executing §11 |
| exp5 training completion | **PENDING** | exp5 best-epoch=11 exists; confirm it is the final intended checkpoint |
| MLFlow logging of results | Deferred | Results saved as JSON; MLFlow integration can be added if needed |

## 13. Remaining steps to final test evaluation

To go from proxy (train/val) metrics to true test-region metrics:

1. **Generate test-region caches** (CPU, ~30-60 min): downscale the 10,000
   test full-res panoramas to 200×81 and/or 800×81 using the same BOX
   area-average resampling pipeline that created the train caches.
2. **Run inference on test region** (GPU, coordinator-approved): build the
   gallery from the test map (ROI4, 2136×10794 px) and encode the test
   panoramas.
3. **Generate submission file**: write predicted (x, y) coordinates for all
   10,000 test panoramas in the ESA Kelvins submission format.
4. **Submit to leaderboard**: upload at https://kelvins.esa.int/lunar-x-view/
   to receive the official test score.
