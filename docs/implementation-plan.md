# Implementation Plan: Cross-View Geo-Localization for Lunar X-view

> **Status:** Ready for execution
> **Based on:** `docs/literature-review-paradigms.md` (paradigm analysis) and `docs/algorithm-assessment.md` (data/code findings)
> **Target:** Another agent picks this up and executes end-to-end
> **Timeline:** Jan 4 – Feb 26, 2027 (phases below) + March buffer. Challenge ends **Mar 31, 2027**.

---

## 0. How to Use This Plan

This document is self-contained. Read it top-to-bottom, then execute phases in order.
Each phase has: **Goal**, **Tasks** (numbered, actionable), **Key papers** (with links),
**Expected outcome**, and **Definition of done**.

### Timeline Overview (Gantt)

| Phase | Start | End | Key milestone |
|---|---|---|---|
| **1. Strong Embedding Baseline** | Jan 4 | Jan 15 | DINOv2 + ring mining + InfoNCE baseline trained |
| **2. Geometric Alignment** | Jan 18 | Jan 29 | Polar transform A/B tested, approach decided |
| **3. Coarse-to-Fine Refinement** | Feb 1 | Feb 12 | Two-stage pipeline, sub-5m refinement working |
| **4. Optimization & Submission** | Feb 15 | Feb 26 | Sweeps done, test submission generated |
| **Buffer** | Mar 1 | Mar 31 | Final submissions (challenge ends Mar 31) |

```
January 2027          February 2027         March 2027
wk1  wk2  wk3  wk4   wk5  wk6  wk7  wk8   wk9  wk10 wk11 wk12
│    │    │    │     │    │    │    │     │    │    │    │
├──P1──┤              │    │    │    │     │    │    │    │
     ├───P2───┤       │    │    │    │     │    │    │    │
              ├──P3───┤    │    │    │     │    │    │    │
                   ├───P4───┤    │    │     │    │    │    │
                        ├──buff──────────────────────────┤
```

**Prerequisites:**
- Repo: `Nicola17/lunar-x-view`, branch `Nicola17/kaluga` (or create a new branch from it)
- Data: `<data-root>/train_extracted/train/` with `labels.csv`, `map/`, `panoramas_200x81/`
- Test data: `<data-root>/test_extracted/test/` with `map/`, `panoramas/`
- Python 3.12 + PyTorch 2.x + Lightning + MLFlow (see `requirements.txt`)
- GPU strongly recommended (CPU works for smoke tests only)

**Existing infrastructure (from PR#5, on branch `pr5` or merge first):**
- `src/encoders.py` — ConvEncoder, ResNetEncoder
- `src/triplet_module.py` — LightningModule with triplet/InfoNCE losses
- `src/lit_data.py` — PairDataModule with spatially-blocked split
- `src/pair_dataset.py` — PanoMapPairDataset with hard negatives
- `src/localization.py` — MapGallery + knn_localize + soft centroid
- `src/evaluate.py` — Two-part evaluation (retrieval + localization)
- `scripts/train.py` — Training entry point with MLFlow
- `scripts/sweep.py` — Hyperparameter sweep infrastructure
- `configs/default.yaml` — Base configuration

**Known bugs to fix first (from `docs/algorithm-assessment.md`):**
- BUG-1: `src/data_loading.py:194` — `get_patch` rounds fractional pixel centers, introducing up to 3.25m error. Fix with bilinear interpolation.
- ISSUE-1: Hard negatives at 400-1000m are too far. Change to ring-based mining.

---

## 1. Phase 1: Strong Embedding Baseline  `Jan 4 – Jan 15`

### Goal
Establish a competitive retrieval baseline using modern best practices from the literature.
This replaces the PR#5 baseline with a stronger foundation.

### 1.1 Fix Critical Bugs

**Task 1.1.1:** Fix sub-pixel patch extraction in `src/data_loading.py`
- **Problem:** `get_patch()` does `int(round(col))` which introduces up to 3.25m error
- **Fix:** Implement bilinear interpolation for fractional pixel positions
- **File:** `src/data_loading.py`, method `LunarMap.get_patch`
- **Test:** Extract patch at known fractional position, verify center pixel matches bilinear-interpolated value

**Task 1.1.2:** Implement ring-based hard negative mining
- **Problem:** Current negatives at 400-1000m don't teach 5-100m discrimination
- **Fix:** Add `hard_negative_rings` config: list of (min_m, max_m, count) tuples
- **Recommended rings:** `[(10, 50, 2), (50, 200, 2), (200, 1000, 2)]` — 6 negatives per sample
- **File:** `src/pair_dataset.py`, method `_negative_xy`
- **Reference:** LuSNAR ring mining (arXiv:2407.06512) — geographic ring mining > feature similarity in cratered terrain

**Task 1.1.3:** Switch default loss from triplet to InfoNCE
- **Change:** `configs/default.yaml`: `loss.type: "infonce"`
- **Temperature:** Start with τ=0.07, sweep [0.05, 0.07, 0.1, 0.2]
- **Reference:** Wang & Isola (ICML 2020) — InfoNCE decomposes into alignment + uniformity

### 1.2 Integrate DINOv2 Backbone

**Task 1.2.1:** Add DINOv2 encoder to `src/encoders.py`
- **Model:** `dinov2_vits14` (small, 21M params) or `dinov2_vitb14` (base, 86M params)
- **Input handling:** Grayscale → repeat to 3 channels → DINOv2 normalization
- **Output:** Use `cls_token` or mean-pooled patch tokens → linear projection to `embed_dim`
- **Pretrained:** Use `torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')`
- **Reference:** GenGeo (2025) — DINOv2 backbone for cross-view geo-localization

**Task 1.2.2:** Add LoRA fine-tuning option
- **Library:** `pip install peft`
- **Config:** `model.lora: true`, `model.lora_rank: 16`, `model.lora_alpha: 32`
- **Target modules:** Attention q/v projections in last 4 blocks
- **Reference:** SPIE 2025 few-shot geo-localization via LoRA

**Task 1.2.3:** Create config `configs/dinov2_baseline.yaml`
```yaml
model:
  backbone: "dinov2_vits14"
  pretrained: true
  lora: true
  lora_rank: 16
  embed_dim: 256
  bn_neck: true
loss:
  type: "infonce"
  temperature: 0.07
  symmetric: true
data:
  patch_size: 64
  hard_negative_rings: [[10, 50, 2], [50, 200, 2], [200, 1000, 2]]
  batch_size: 64
optimizer:
  lr: 1.0e-4
  weight_decay: 1.0e-4
trainer:
  max_epochs: 100
  precision: "bf16-mixed"
```

### 1.3 Train and Evaluate Baseline

**Task 1.3.1:** Run baseline training
```bash
python scripts/train.py --config configs/dinov2_baseline.yaml
```

**Task 1.3.2:** Evaluate on spatially-blocked val split
```bash
python scripts/evaluate.py --config configs/dinov2_baseline.yaml --checkpoint <best.ckpt>
```

**Task 1.3.3:** Record metrics in MLFlow
- Primary: `loc/soft_median_error_m`, `loc/soft_frac_within_5m`, `loc/soft_official_score_mean`
- Secondary: `val/recall_top1`, `val/recall_top5`

### 1.4 Definition of Done (Phase 1)
- [ ] Sub-pixel patch extraction fixed and tested
- [ ] Ring-based hard negative mining implemented
- [ ] DINOv2 encoder integrated with LoRA option
- [ ] Baseline training runs end-to-end on GPU
- [ ] Evaluation produces `loc/*` metrics on spatially-blocked val
- [ ] Results logged in MLFlow with config artifact
- [ ] **Target:** median error < 100m on val (starting point for Phase 2)

### 1.5 Key Papers for Phase 1
1. **Sample4Geo** (ICCV 2023) — InfoNCE + hard negative mining. [arXiv:2303.11851](https://arxiv.org/abs/2303.11851)
2. **GenGeo** (2025) — DINOv2 backbone. [MDPI](https://www.mdpi.com/2072-4292/18/8/1116)
3. **LuSNAR** (2024) — Ring mining for lunar terrain. [arXiv:2407.06512](https://arxiv.org/abs/2407.06512)
4. **Wang & Isola** (ICML 2020) — InfoNCE theory. [arXiv:2005.10242](https://arxiv.org/abs/2005.10242)

---

## 2. Phase 2: Geometric Alignment  `Jan 18 – Jan 29`

### Goal
Add explicit geometric priors to reduce the learning burden and improve cross-area generalization.

### 2.1 Implement Polar Transform Module

**Task 2.1.1:** Create `src/geometric.py` with polar transform
```python
def map_to_polar(patch: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    """Convert orthographic map patch to polar coordinates (bearing × log-distance).

    Args:
        patch: (H, W) orthographic map patch, center = camera position
        out_hw: (n_bearing, n_dist) output dimensions

    Returns:
        (n_bearing, n_dist) polar-transformed patch
        - Axis 0: bearing 0-360° (maps to pano columns)
        - Axis 1: log-distance from center (near → far)
    """
    # For each output pixel (bearing_idx, dist_idx):
    #   bearing = bearing_idx / n_bearing * 360
    #   dist = exp(dist_idx / n_dist * log(max_dist))
    #   source_x = center_x + dist * (-sin(bearing))  # convention from notes §3.1
    #   source_y = center_y + dist * cos(bearing)
    #   bilinear sample from patch at (source_x, source_y)
```

**Task 2.1.2:** Create polar-transformed dataset variant
- **File:** `src/pair_dataset.py` — add `polar_transform: bool` flag
- **When enabled:** Map patch is polar-transformed before being fed to encoder
- **Pano side:** Unchanged (pano columns already correspond to bearings)

**Task 2.1.3:** Add polar-aware encoder head
- **Concept:** After DINOv2 features, add a module that preserves bearing-axis correspondence
- **Simplest version:** 1D convolution along the bearing axis (axis 0 of polar-transformed patch)
- **Reference:** SAFA (NeurIPS 2019) — polar transform + spatial attention

### 2.2 A/B Test: Polar vs Raw

**Task 2.2.1:** Train two models with identical config except polar transform
- Model A: `configs/dinov2_baseline.yaml` (raw map patches)
- Model B: `configs/dinov2_polar.yaml` (polar-transformed map patches)

**Task 2.2.2:** Compare on spatially-blocked val split
- Primary metric: `loc/soft_median_error_m` (lower is better)
- Secondary: `loc/soft_frac_within_5m` (higher is better)
- **Hypothesis:** Polar transform improves cross-area generalization (val is spatially blocked = simulates cross-area)

**Task 2.2.3:** Analyze failure cases
- Plot localization errors on map (already implemented in `src/evaluate.py`)
- Check if errors correlate with terrain roughness (near crater rims = flat-earth errors)

### 2.3 Optional: BEV Projection Branch

**Task 2.3.1:** Implement flat-earth BEV projection (if polar results are promising)
- **File:** `src/geometric.py` — add `pano_to_bev()` function
- **Principle:** For each BEV grid cell (x, y), compute bearing and depression angle, sample pano
- **Reference:** EP-BEV (ECCV 2024) — geometric back-projection
- **Caveat:** Flat-earth assumption breaks near elevated terrain. Use as auxiliary signal, not primary.

### 2.4 Definition of Done (Phase 2)
- [ ] Polar transform module implemented and tested
- [ ] A/B comparison complete (polar vs raw)
- [ ] Results documented: which approach generalizes better on spatially-blocked val
- [ ] **Target:** 20%+ improvement in median error over Phase 1 baseline
- [ ] Decision made: polar, BEV, or raw for Phase 3

### 2.5 Key Papers for Phase 2
1. **SAFA** (NeurIPS 2019) — Polar transform + spatial attention. [NeurIPS](http://papers.neurips.cc/paper/9199-spatial-aware-feature-aggregation-for-image-based-cross-view-geo-localization.pdf)
2. **EP-BEV** (ECCV 2024) — Geometric back-projection to BEV. [arXiv:2408.05475](https://arxiv.org/abs/2408.05475)
3. **HC-Net** (NeurIPS 2023) — Correlation-aware homography, 32.4% cross-area improvement. [arXiv:2308.16906](https://arxiv.org/abs/2308.16906)

---

## 3. Phase 3: Coarse-to-Fine Refinement  `Feb 1 – Feb 12`

### Goal
Achieve sub-5m precision via a dedicated refinement stage after coarse retrieval.

### 3.1 Implement Fine Gallery

**Task 3.1.1:** Create fine-grained gallery within candidate regions
- **Input:** Top-K candidate regions from Phase 1/2 model (e.g., K=10, each ~500m radius)
- **Fine grid:** 1-2 px stride (5-10m) within each candidate region
- **File:** Extend `src/localization.py` — add `FineGallery` class
- **Reference:** UnifyGeo (2025) — hierarchical retrieval + re-ranking + metric localization

**Task 3.1.2:** Implement two-stage inference pipeline
```python
def localize_two_stage(pano_emb_coarse, pano_img, model, coarse_gallery, lmap, top_k=10):
    # Stage 1: Coarse retrieval
    coarse_sims = pano_emb_coarse @ coarse_gallery.embeddings.T
    topk_idx = coarse_sims.topk(top_k).indices
    candidate_regions = coarse_gallery.positions_m[topk_idx]

    # Stage 2: Fine refinement within each candidate region
    best_pos, best_score = None, -inf
    for region_center in candidate_regions:
        fine_positions = generate_fine_grid(region_center, radius_m=250, stride_m=5)
        fine_embs = encode_patches(lmap, fine_positions, model)
        sims = pano_emb_coarse @ fine_embs.T
        # ... correlation-aware refinement (Task 3.2) ...
    return best_pos
```

### 3.2 Implement Correlation-Aware Refinement

**Task 3.2.1:** Add homography estimation module
- **Concept:** After coarse retrieval narrows to a region, estimate the precise offset via correlation
- **Approach:** Extract features from pano and fine map patches, compute correlation volume, find peak
- **File:** New module `src/refinement.py`
- **Reference:** HC-Net (NeurIPS 2023) — correlation-aware homography estimator

**Task 3.2.2:** Add learned residual correction
- **Problem:** Flat-earth projection has errors near elevated terrain
- **Fix:** Small MLP that takes (coarse_position, correlation_peak_offset, terrain_features) → corrected_position
- **Training:** Supervised with ground-truth positions from training set

**Task 3.2.3:** Integrate refinement into evaluation
- **File:** `src/evaluate.py` — add `run_two_stage_evaluation()`
- **Metrics:** Same as before but now with refinement stage

### 3.3 Train Refinement Module

**Task 3.3.1:** Create refinement training dataset
- **Samples:** (pano, coarse_position, true_position) triples
- **Coarse positions:** From Phase 1/2 model's top-1 predictions (including errors)
- **Purpose:** Train refinement to correct coarse errors

**Task 3.3.2:** Train refinement module
- **Loss:** L1 or Huber loss on position error (meters)
- **Input features:** Correlation volume statistics, coarse position, local terrain patch features

### 3.4 Definition of Done (Phase 3)
- [ ] Two-stage inference pipeline implemented
- [ ] Fine gallery generation working
- [ ] Correlation-aware refinement module trained
- [ ] End-to-end evaluation runs (coarse → fine → position)
- [ ] **Target:** median error < 20m, frac_within_5m > 20% on spatially-blocked val
- [ ] **Stretch target:** median error < 10m, frac_within_5m > 30%

### 3.5 Key Papers for Phase 3
1. **HC-Net** (NeurIPS 2023) — Correlation-aware homography. [arXiv:2308.16906](https://arxiv.org/abs/2308.16906). Code: [xlwangDev/HC-Net](https://github.com/xlwangDev/HC-Net)
2. **UnifyGeo** (2025) — Unified coarse-to-fine framework. [arXiv:2505.07622](https://arxiv.org/abs/2505.07622)
3. **BEVLoc** (IROS 2024) — Coarse-to-fine in BEV space. [arXiv:2410.06410](https://arxiv.org/abs/2410.06410)

---

## 4. Phase 4: Optimization & Submission  `Feb 15 – Feb 26`

### Goal
Maximize performance and produce a test set submission.

### 4.1 Hyperparameter Optimization

**Task 4.1.1:** Run sweeps on key hyperparameters
```bash
# Learning rate + temperature
python scripts/sweep.py --sweep configs/sweeps/lr_temp_grid.yaml

# Ring mining radii
python scripts/sweep.py --sweep configs/sweeps/ring_mining_grid.yaml

# Embedding dimension
python scripts/sweep.py --sweep configs/sweeps/embed_dim_grid.yaml
```

**Task 4.1.2:** Key hyperparameters to sweep
| Parameter | Range | Notes |
|---|---|---|
| `loss.temperature` | [0.03, 0.05, 0.07, 0.1, 0.2] | InfoNCE temperature |
| `optimizer.lr` | [1e-5, 5e-5, 1e-4, 5e-4] | Lower for LoRA fine-tuning |
| `model.embed_dim` | [128, 256, 512] | Larger = more capacity |
| `data.patch_size` | [32, 64, 128] | 32=160m, 64=320m, 128=640m |
| `model.lora_rank` | [8, 16, 32, 64] | LoRA capacity |
| Ring radii | Various | Fine-tune negative mining |

### 4.2 Test-Time Augmentation

**Task 4.2.1:** Implement photometric TTA
- **Concept:** Apply multiple photometric jitters to test pano, average embeddings
- **File:** `src/inference.py` — add `encode_with_tta()`
- **Jitters:** gamma [0.8, 1.0, 1.2], brightness [0.9, 1.0, 1.1] → 9 forward passes

**Task 4.2.2:** Implement multi-crop TTA (if using ViT)
- **Concept:** Different spatial crops of the pano → average embeddings

### 4.3 Test Set Inference

**Task 4.3.1:** Build test gallery
- **Map:** `<data-root>/test_extracted/test/map/` (ROI4, 2136×10794 px)
- **Gallery size:** ~22,000 positions at 32px stride (2.7× larger than train)
- **Memory:** Ensure gallery fits in GPU memory (22k × 256 dims × 4 bytes = ~22 MB, fine)

**Task 4.3.2:** Run inference on 10,000 test panos
```bash
python scripts/inference.py \
    --config configs/best_model.yaml \
    --checkpoint checkpoints/best/best.ckpt \
    --test-dir <data-root>/test_extracted/test \
    --output submissions/submission_v1.csv
```

**Task 4.3.3:** Generate submission file
- **Format:** Check challenge rules for exact format (likely `panorama_id,x,y`)
- **Validation:** Verify all 10,000 panos have predictions, coordinates within map bounds

### 4.4 Definition of Done (Phase 4)
- [ ] Hyperparameter sweeps complete, best config identified
- [ ] TTA implemented and evaluated
- [ ] Test set inference runs end-to-end
- [ ] Submission file generated and validated
- [ ] **Target:** Best possible score on spatially-blocked val as proxy for test

---

## 5. Contingency Plans

### 5.1 If DINOv2 domain gap is too large (Earth→Moon)
- **Option A:** Fine-tune full model (not just LoRA) with lower LR
- **Option B:** Try CLIP ViT-L/14 (different pretraining distribution)
- **Option C:** Train from scratch with strong augmentation (fallback to PR#5 approach but with ring mining + InfoNCE)
- **Reference:** Vision Foundation Models for Planetary (arXiv:2601.09107) — addresses exactly this

### 5.2 If polar transform doesn't help
- **Option A:** Try BEV projection instead (EP-BEV style)
- **Option B:** Try learned geometric alignment (GeoDTR-style transformer decoder)
- **Option C:** Skip geometric alignment, focus entirely on Phase 3 refinement

### 5.3 If sub-5m precision is not achieved
- **Option A:** Finer gallery stride (1px = 5m instead of 2px = 10m)
- **Option B:** Add crater detection as auxiliary signal (detect craters in pano, match to map)
- **Option C:** Shape-from-shading DEM estimation for height-aware warping
- **Option D:** Ensemble multiple models (different backbones, different patch sizes)

### 5.4 If compute is limited
- **Priority order:** Phase 1 > Phase 3 > Phase 2 > Phase 4
- **Minimum viable:** Phase 1 with DINOv2 + ring mining + InfoNCE, then Phase 3 refinement
- **Skip:** Phase 2 geometric alignment (nice-to-have, not must-have)

---

## 6. File Structure After Implementation

```
src/
├── encoders.py          # EXISTING + DINOv2 encoder (Phase 1)
├── geometric.py         # NEW: polar transform, BEV projection (Phase 2)
├── refinement.py        # NEW: correlation-aware refinement (Phase 3)
├── triplet_module.py    # EXISTING: update for InfoNCE + ring mining (Phase 1)
├── pair_dataset.py      # EXISTING: add ring mining + polar flag (Phase 1-2)
├── data_loading.py      # EXISTING: fix sub-pixel bug (Phase 1)
├── lit_data.py          # EXISTING: update for new dataset options
├── localization.py      # EXISTING + FineGallery class (Phase 3)
├── evaluate.py          # EXISTING + two-stage evaluation (Phase 3)
├── inference.py         # EXISTING + TTA + test inference (Phase 4)
├── config.py            # EXISTING
├── augmentations.py     # EXISTING
├── scoring.py           # EXISTING
├── embedding_viz.py     # EXISTING
├── models.py            # EXISTING (legacy)
├── training.py          # EXISTING (legacy)
├── datamodule.py        # EXISTING (legacy)
└── __init__.py          # EXISTING

configs/
├── default.yaml         # EXISTING: update defaults
├── dinov2_baseline.yaml # NEW (Phase 1)
├── dinov2_polar.yaml    # NEW (Phase 2)
├── best_model.yaml      # NEW (Phase 4): final best config
└── sweeps/
    ├── lr_temp_grid.yaml     # NEW (Phase 4)
    ├── ring_mining_grid.yaml # NEW (Phase 4)
    └── embed_dim_grid.yaml   # NEW (Phase 4)

scripts/
├── train.py             # EXISTING
├── evaluate.py          # EXISTING
├── sweep.py             # EXISTING
├── inference.py         # NEW (Phase 4): test set inference
└── convert_panoramas.py # EXISTING

docs/
├── project-notes.md              # EXISTING
├── algorithm-assessment.md       # EXISTING (this session)
├── literature-review-paradigms.md # EXISTING (this session)
├── implementation-plan.md        # THIS FILE
└── experiment-log.md             # NEW: track all experiments
```

---

## 7. Experiment Tracking

Create `docs/experiment-log.md` and update after each experiment:

```markdown
# Experiment Log

## Phase 1: Baseline
| Date | Config | Backbone | Loss | Median Err | Frac<5m | Notes |
|---|---|---|---|---|---|---|
| 2026-XX-XX | dinov2_baseline | DINOv2-S + LoRA | InfoNCE τ=0.07 | XXm | XX% | First run |

## Phase 2: Geometric Alignment
| Date | Config | Alignment | Median Err | Frac<5m | Notes |
|---|---|---|---|---|---|
| 2026-XX-XX | dinov2_polar | Polar | XXm | XX% | A/B vs raw |

## Phase 3: Refinement
| Date | Config | Refinement | Median Err | Frac<5m | Notes |
|---|---|---|---|---|---|
| 2026-XX-XX | best + refinement | HC-Net style | XXm | XX% | Two-stage |
```

---

## 8. Success Criteria

| Metric | Phase 1 Target | Phase 3 Target | Stretch Goal |
|---|---|---|---|
| Median error (val) | < 100m | < 20m | < 10m |
| Frac within 5m (val) | > 5% | > 20% | > 30% |
| Frac within 100m (val) | > 50% | > 80% | > 90% |
| Official score mean (val) | < 0.5 | < 0.2 | < 0.1 |

**Note:** Val is spatially-blocked (simulates cross-area). Test performance will likely be lower.
~~The leaderboard top score is ~55-177 (subset scoring). Aim to be competitive.~~
**STALE (corrected 2027-01-02):** the current top-5 all score **0.0** (every public pano
within 5 m; The-Dawgs 0.047) — see docs/project-notes.md §14 and docs/dinov3-exp6.md §1.
The ~55-177 figures date from Dec 2026, before the leaderboard saturated.

---

## 9. Quick Reference: Key Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Backbone | DINOv2-S/14 + LoRA | Data efficiency, domain generalization (GenGeo, VFM paper) |
| Loss | Symmetric InfoNCE | Better than triplet (Wang & Isola, Sample4Geo) |
| Hard negatives | Ring mining [10-50, 50-200, 200-1000]m | LuSNAR: ring > feature similarity in craters |
| Geometric alignment | Polar transform (bearing-exact) | SAFA; bearing is height-invariant |
| Refinement | Correlation-aware (HC-Net style) | 32.4% cross-area improvement (NeurIPS 2023) |
| Pipeline | Coarse-to-fine | UnifyGeo: 25× improvement at 1m level |
| Patch size | 64px (320m) to start | Covers near-field; sweep in Phase 4 |
| Pano resolution | 200×81 cache to start | Upgrade to 400×162 if compute allows |

---

## 10. Getting Started (First Actions for New Agent)

1. **Read this document fully** — understand the plan
2. **Read `docs/literature-review-paradigms.md`** — understand the why
3. **Read `docs/algorithm-assessment.md`** — understand the data/code findings
4. **Check out PR#5 branch** (or merge it): `git checkout pr5` or `git merge origin/pr5`
5. **Fix BUG-1** (sub-pixel patch extraction) — smallest, highest-impact fix
6. **Set up environment:** `uv venv .venv --python 3.12 && uv pip install -r requirements.txt`
7. **Run smoke test:** `python scripts/train.py --config configs/smoke.yaml`
8. **Start Phase 1, Task 1.1.2** (ring-based hard negative mining)

---

*This plan was generated based on extensive literature research. All paper references are in `docs/literature-review-paradigms.md` §12 (Annotated Bibliography).*
