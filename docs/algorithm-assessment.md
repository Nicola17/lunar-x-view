# Algorithm Assessment — PR#5 Cross-View Baseline

> **Date:** 2026-12-19 (approx.)
> **Scope:** Assessment of the PR#5 two-tower contrastive baseline for the ESA Kelvins
> Lunar X-view challenge. Includes measured data geometry, code review findings,
> literature survey, and ranked recommendations.
> **Verdict up front:** The two-tower embedding + retrieval paradigm is reasonable, but
> the current instantiation has fundamental issues that likely cap performance well below
> what is achievable. The most promising directions are **geometry-aware** (BEV projection,
> skyline matching) rather than scaling up the current approach.

---

## 1. Problem Restatement

Match 360° ground-level lunar panoramas to an orbital map to estimate (x, y) position.

| Fact | Value | Source |
|---|---|---|
| Camera height | 2.5 m, zero pitch/roll | [official] |
| Pano orientation | Center column = North (0°) | [official] |
| Map sun | Fixed: azimuth 90°, elevation 20° | [official] |
| Pano sun | Varies per panorama (local time) | [official] |
| Map resolution | 5 m/px, orthographic | [official] |
| Pano size | 6965×706 px, 8-bit grayscale | [measured] |
| Scoring | 0 penalty ≤5 m, 1 penalty ≥100 m, exp between | [official] |
| Train / Test | 10,808 / 10,000 panos, **separate maps** | [official] |
| Train map (ROI3) | 1594×3942 px ≈ 8.0×19.7 km | [measured] |
| Test map (ROI4) | 2136×10794 px ≈ 10.7×54.0 km (**2.7× larger area**) | [measured] |
| DEM / GPS | Not available | [official] |

**What makes this problem unusual vs. standard cross-view geo-localization (CVUSA/CVACT):**

1. **Orientation is KNOWN** (center = North). Most CVGL papers must estimate or align
   orientation; here it is given. This is a huge advantage that the current approach
   does not exploit.
2. **Camera height is KNOWN** (2.5 m). Enables geometric warping between views.
3. **No color** — grayscale only. Removes a rich feature channel.
4. **Moon terrain** — craters, boulders, regolith. No roads, buildings, vegetation.
5. **Sub-5m precision required** — 1 map pixel. Extremely fine-grained.
6. **Train/test are different regions** — the model must generalize across terrain types.

---

## 2. Measured Data Geometry (critical for approach selection)

All numbers below were computed from the actual training data.

### 2.1 Panorama vertical structure

The pano is 706 px tall. Assuming a cylindrical projection with vertical FOV derived
from the aspect ratio (706/6965 × 360° ≈ **36.5°**), and center row 353 = 0° elevation:

| Pano row | Elevation | Ground distance (flat-earth, h=2.5m) |
|---|---|---|
| 0–300 | +18° to +2.7° | Sky (black) + elevated terrain above horizon |
| 300–353 | +2.7° to 0° | Distant elevated terrain (crater rims, hills) |
| 353 | 0° | True horizon (~2.95 km on Moon at 2.5 m height) |
| 360 | −0.36° | ~396 m |
| 370 | −0.88° | ~163 m |
| 400 | −2.4° | ~59 m |
| 500 | −7.6° | ~19 m |
| 705 | −18.2° | ~7.6 m (nearest visible ground) |

**Key insight:** The depression angle decreases hyperbolically with distance
(atan(2.5/d) ≈ 2.5/d for large d). The near field (7.6–160 m) occupies the bottom
~48% of the pano; everything beyond 160 m is compressed into a thin band near the
horizon.

### 2.2 Patch coverage vs. pano content

For a map patch of side S px (S×5 meters, centered on the camera):

| Patch size | Edge distance | Pano rows covered | In 200×81 cache |
|---|---|---|---|
| 64 px (320 m) — **current default** | 160 m | rows 370–706 (48%) | rows 42–81 (39 rows) |
| 128 px (640 m) | 320 m | rows 362–706 (49%) | rows 41–81 (40 rows) |
| 256 px (1280 m) | 640 m | rows 357–706 (49%) | rows 41–81 (40 rows) |
| 512 px (2560 m) | 1280 m | rows 355–706 (50%) | rows 41–81 (40 rows) |

**Critical finding:** Increasing patch size from 320 m to 2560 m (8×) adds only ~2%
more pano coverage. **Patch size barely matters for coverage** — the geometry at 2.5 m
camera height compresses all distant terrain into a few rows near the horizon.

**Corollary:** The top ~50% of the pano (sky + above-horizon terrain) is **not
represented in any reasonable map patch**. The current model must learn to ignore half
its input.

### 2.3 Label spatial density

| Metric | Value |
|---|---|
| Nearest-neighbor distance | min 44 m, **median 82 m**, max 133 m |
| Labels with NN within 100 m | **85.7%** |
| Labels with NN within 160 m (half patch width) | **100%** |

**Critical finding:** Every 320 m patch overlaps significantly with at least one other
label's patch. The median overlap between neighboring patches is ~75%.

### 2.4 Skyline signal (unexploited)

The horizon row (first non-sky row per column) varies from **row 190 to row 348**
across different panos — always above the geometric center (353). This "skyline
profile" encodes the elevation profile of distant terrain as a function of bearing.
It is a rich 1D signal that is:
- **Invariant to pano sun angle** (sky is always black, terrain is always brighter)
- **Directly comparable to the map** (the map's shading encodes terrain height via
  shape-from-shading with the known fixed sun)
- **Completely unused** by the current approach

### 2.4b Above-horizon terrain IS in the map (nuance)

Measured on pano 00001: above-horizon bright columns cluster at bearings 229–248°
(a single elevated feature — likely a crater rim or hill). The map brightness in
that direction (200–1000 m out) is moderate (102–141), confirming the terrain IS
present in the map at its (X,Y) position.

**Why this matters:** The bearing (pano column) of an elevated feature is the same
as if it were at ground level — only its pano *row* shifts upward by an amount
proportional to its height. So:
- **Bearing-based matching** (polar transform, column-wise comparison) is robust
  to terrain height.
- **Full BEV projection** (which assumes flat terrain) would misplace elevated
  terrain radially outward. For a 10 m hill at 100 m distance, the flat-earth
  projection error is ~67 m — larger than the entire free radius.

### 2.4c Terrain roughness (measured from map shading)

| Metric | Value |
|---|---|
| Map brightness std (global) | 19.0 |
| Local roughness (std in 320 m patches at labels) | median 12.5, max 40.0 |
| Deep shadow fraction (<50 brightness) | **0.3%** |
| Brightness percentiles | p5=89, p50=121, p95=150 |

The low shadow fraction and moderate local roughness suggest **relatively gentle
terrain at the 5–320 m scale** in the train region (ROI3). However, brightness
variation of ±12 around mean 120 at 20° sun elevation implies slope variations of
roughly ±5–10°, corresponding to height variations of ~9–18 m over 100 m horizontal
distance. This is **significant relative to the 2.5 m camera height** — flat-earth
BEV projection would have multi-meter errors in the near field. The test region
(ROI4) roughness is unverified.

### 2.5 Resolution analysis of the 200×81 cache

| Axis | Full res | Cache | Downscale | Consequence |
|---|---|---|---|---|
| Horizontal | 6965 px | 200 px | **34.8×** | 1 cache col = 1.8° bearing = 5.0 m arc at 160 m, 0.31 m at 10 m |
| Vertical | 706 px | 81 px | **8.7×** | Near field (336 rows) → 39 rows; fine vertical detail lost |

The near field — where the patch correspondence actually lives — is the most
geometrically distorted region (nonlinear distance mapping) and suffers the most
from downscaling.

---

## 3. Code Review Findings (PR#5 branch)

### 3.1 Bugs

#### BUG-1: `get_patch` sub-pixel rounding error — `src/data_loading.py:194`
```python
cx, cy = int(round(col)), int(round(row))  # rounds to nearest pixel
```
The fractional pixel center is rounded to an integer, introducing up to **0.5 px =
2.5 m** error in the patch center (measured max: **3.25 m** over 100 samples). Since
the free radius is 5 m, rounding alone can consume 65% of the error budget before the
model even sees the data. **Fix:** use bilinear interpolation to extract patches at
fractional pixel positions.

#### BUG-2: Stale angle helpers — `src/data_loading.py:378-386`
`pano_angle_to_column` / `column_to_pano_angle` assume column 0 = 0°, contradicting
the official convention (center column = 0°). Project notes §3.1 already flag this.
These functions are not used by the PR#5 pipeline but remain a trap.

#### BUG-3: Even-size patch center ambiguity — `src/data_loading.py:194-210`
For `size_px=64`, `half=32`, the slice `[cx-32:cx+32]` produces 64 px with the center
at index 32 (not 31.5). Combined with BUG-1, the effective patch center can be off by
up to ~0.5 px in both axes.

### 3.2 Design issues

#### ISSUE-1: Hard negatives are too far to teach fine discrimination
`configs/default.yaml`: `hard_negative_range_m: [400.0, 1000.0]`

The scoring rewards distinguishing positions 5–100 m apart. But hard negatives are at
400–1000 m — terrain that is easily distinguishable at a glance. The constraint
"min offset > patch width" (to avoid overlapping patches) prevents sampling closer
negatives. **The model never practices the discrimination the scoring actually rewards.**

#### ISSUE-2: In-batch negatives can be geometric neighbors
With median NN distance 82 m and 320 m patches, two in-batch samples can have
heavily overlapping patches (~75% shared content). Batch-hard triplet loss treats
these as negatives, creating contradictory gradients. Measured frequency in random
batches of 32: ~0.1% of pairs — low but non-zero, and concentrated exactly on the
hardest (most confusing) cases.

#### ISSUE-3: Validation recall@k is optimistic and misleading
`retrieval_metrics` in `triplet_module.py` computes recall@k over only the ~1,600
val-set patches. The real task retrieves over a dense gallery of ~50,000+ positions
(32 px stride over the full map). Val recall@k can look healthy while real
localization performance is poor. The `loc/*` metrics from `scripts/evaluate.py`
(dense gallery) are the ones that matter.

#### ISSUE-4: 200×81 pano resolution is too aggressive
See §2.5. The near-field detail that distinguishes positions 5–50 m apart is
destroyed by the 8.7× vertical downscale. The cache was designed for
compute-constrained CPU smoke tests, not for final model training.

#### ISSUE-5: Known orientation is not exploited
The model treats the pano as an unordered image. It does not use the fact that
column c corresponds to a known bearing. Geometry-aware approaches (polar transform,
BEV projection) could bake this in structurally.

#### ISSUE-6: VAE loss variants are a distraction
`loss.type: vae|vae_pure` adds a generative objective (KL + reconstruction) to a
fundamentally discriminative task. VAEs are known to produce blurry reconstructions
and entangled latents; there is no evidence they help cross-view matching. This code
path adds complexity and sweep dimensions without likely benefit.

#### ISSUE-7: `downscale_pil` uses BILINEAR
`src/augmentations.py:104` — project notes §7 established that bilinear aliases
badly at high downscale factors (use BOX/LANCZOS). The on-disk cache used BOX, but
any additional `pano_downscale > 1` at load time uses BILINEAR.

#### ISSUE-8: Symmetric loss is asymmetric in practice
In `triplet_module.py`, `symmetric=True` adds a patch-anchor direction, but
explicit hard negatives are only patches — so they only apply in the pano-anchor
direction. The patch encoder never sees explicit hard negatives, only in-batch
panos. This asymmetry may limit patch encoder training.

#### ISSUE-9: Gallery stride may be too coarse for 5 m precision
Default `gallery_stride_px: 32` = 160 m between gallery positions. The soft top-k
centroid can achieve sub-stride precision **only if** the model assigns informative
similarity scores to neighboring gallery positions. If the model can't distinguish
positions within 160 m, the centroid degenerates to the nearest gallery point.
A finer stride (8 px = 40 m) quadruples gallery size but may be necessary.

### 3.3 Performance bottlenecks

#### PERF-1: Python-loop patch extraction
`PanoMapPairDataset._patch_at` calls `LunarMap.get_patch` per sample — a Python
function with numpy slicing. With `num_workers: 0` (default), all data loading is
single-threaded. On GPU this will starve the model.

#### PERF-2: Gallery build is a Python loop
`MapGallery.build` iterates over all gallery positions in Python, calling
`get_patch` per position. For a full-map gallery at 32 px stride (~50k positions)
this is slow and single-threaded.

#### PERF-3: No mixed precision
`trainer.precision: "32-true"` — bf16/fp16 would give 2–3× throughput on modern
GPUs with no accuracy loss for this task.

#### PERF-4: `num_workers: 0` default
Data loading and augmentation (PIL rotations, photometric jitter) happen in the
main process. Set `num_workers: 4–8` for GPU training.

---

## 4. Literature Survey

### 4.1 Cross-view geo-localization (general)

| Method | Venue | Key idea | Relevance |
|---|---|---|---|
| **SAFA** | NeurIPS 2019 | Polar transform of aerial image + spatial attention; assumes known orientation | High — orientation is known here |
| **Sample4Geo** | ICCV 2023 | Hard negative mining (geographic + visual similarity); InfoNCE; single shared encoder | High — directly applicable negative mining strategy |
| **EP-BEV** | ECCV 2024 | Geometric back-projection of pano to BEV using ground-plane assumption | **Very high** — known camera height enables this |
| **Panorama-BEV Co-Retrieval** | ECCV 2024 | Convert pano to BEV, co-retrieve with satellite | **Very high** — same idea |
| **BEVLoc** | IROS 2024 | Cross-view localization via BEV synthesis, coarse-to-fine | **Very high** |
| **ViewBridge** | arXiv 2025 | Revisits CVGL as image matching (LoFTR, SuperGlue, RoMA) | Medium — feature matching approach |
| **Hi²-GSLoc** | arXiv 2025 | Coarse-to-fine with render-and-compare refinement | Medium — refinement stage idea |

### 4.2 Planetary-specific localization

| Method | Source | Key idea | Relevance |
|---|---|---|---|
| **Censible** | JPL, ICRA 2024 | Stereo pano → orthographic projection → register to orbital map; **0.36 m mean error on Mars** | **Very high** — proves sub-meter is achievable on planetary surfaces |
| **Crater landmark localization** | Matthies et al., arXiv:2203.10073 | Detect craters in rover images, match to orbital crater catalogs | **High** — Moon is crater-dominated |
| **Shape-from-shading DEM** | Various (LROC, LOLA refinement) | Recover terrain height from orbital image shading with known sun angle | **High** — map sun is fixed and known |
| **Nguyen et al.** | SPAICE 2026, arXiv:2606.29821 | Cross-view correspondences on planetary surfaces | High — same problem setting |

### 4.3 This challenge (Kelvins Lunar X-view)

| Resource | Description |
|---|---|
| **lobarrel/lunar-x-view** (GitHub) | Complete pipeline: dual DeiT-S encoders, InfoNCE, dense grid + soft top-k, geographic validation |
| **Kelvins discussion #121** | ResNet-34 pano + ResNet-18 tiles, dense grid + soft top-k centroid readout |
| **Leaderboard (Dec 2026)** | ~~Top scores ~55–177 (subset scoring); ~4,930–4,988 / 10,000 under 100 m~~ **STALE — corrected 2027-01-02:** current top-5 all score **0.0** (star, Argus, devtofu, ATLAS, iLunatici; The-Dawgs 0.047), i.e. every public pano within 5 m. See docs/project-notes.md §14 and docs/dinov3-exp6.md §1 |

### 4.4 Key takeaways from literature

1. **BEV projection is the emerging SOTA paradigm** for cross-view localization when
   camera geometry is known (EP-BEV, BEVLoc, Panorama-BEV). Our problem has known
   camera height AND known orientation — ideal conditions for BEV.
2. **Censible proves sub-meter localization is achievable** on planetary surfaces
   (0.36 m on Mars), but uses stereo depth — which we don't have. However, the
   orthographic projection + registration idea transfers.
3. **Hard negative mining matters** (Sample4Geo) — but the current 400–1000 m range
   is too coarse for the 5–100 m discrimination the scoring rewards.
4. **Crater-based matching** is a proven planetary localization paradigm that is
   completely unexplored in the current approach.
5. **Coarse-to-fine with geometric refinement** is the standard pattern in modern
   visual localization — global retrieval followed by dense matching/refinement.

---

## 5. ranked recommendations

### Tier 1 — Fix the fundamentals (low effort, do these first)

| # | Action | Effort | Expected impact |
|---|---|---|---|
| 1.1 | **Fix `get_patch` sub-pixel rounding** (bilinear interpolation at fractional pixel centers) | 1 h | Removes up to 3.25 m systematic error — huge given 5 m free radius |
| 1.2 | **Train at higher pano resolution** (try 400×162, 800×324; keep 200×81 only for smoke tests) | 1 day | Near-field detail is currently destroyed |
| 1.3 | **Switch default loss to InfoNCE** with tuned temperature (0.05–0.1) | 1 h | More stable than batch-hard triplet; uses all negatives |
| 1.4 | **Geography-aware negative mining** (Sample4Geo-style): sample negatives at 10–200 m, weight by geographic distance | 2 days | Teaches the 5–100 m discrimination the scoring rewards |
| 1.5 | **Use pretrained backbone** (ResNet-50 or ViT-S/16) instead of scratch CNN | 1 h | Better features, faster convergence |
| 1.6 | **Fix validation**: report dense-gallery localization metrics (`loc/*`) as the primary metric, not val recall@k | 2 h | Align model selection with the actual task |
| 1.7 | **Enable mixed precision + num_workers>0** | 10 min | 2–3× training throughput |
| 1.8 | **Remove or deprioritize VAE loss variants** | 10 min | Reduce sweep space noise |

### Tier 2 — Geometry-aware approaches (medium effort, potentially transformative)

| # | Idea | Basis | Why it could win |
|---|---|---|---|
| 2.1 | **BEV projection**: warp pano onto ground plane using known h=2.5m and cylindrical projection (flat-earth approx), creating a pseudo-BEV image; match BEV against map patch in the same space | EP-BEV (ECCV 2024), BEVLoc (IROS 2024) | Eliminates the perspective gap structurally. **Caveat:** flat-earth assumption breaks for elevated terrain (§2.4b–2.4c) — expect multi-meter errors near hills/crater rims. Best combined with a learned correction or used only for coarse localization |
| 2.2 | **Polar transform of map patch**: convert map patch to polar coordinates (bearing × log-distance) aligned with pano columns; compare in polar space | SAFA (NeurIPS 2019) | **Most robust geometric alignment**: bearing is preserved regardless of terrain height (§2.4b), so polar alignment is exact for the horizontal axis. The vertical (distance) axis has height-induced errors but these are smaller than BEV's radial errors. Orientation is known so no alignment ambiguity |
| 2.3 | **Skyline profile matching**: extract 1D horizon profile from pano (first non-sky row per column); predict skyline from map at each candidate position (via shape-from-shading or learned model); match profiles | Measured signal (§2.4); classical planetary localization | Invariant to pano sun angle; encodes distant terrain not in any patch; extremely robust |
| 2.4 | **Analysis-by-synthesis refinement**: after coarse retrieval, render the predicted pano from the candidate map position (flat-earth warp) and compare with the actual pano; optimize position to minimize difference | Hi²-GSLoc, LoRetta; classical render-and-compare | Directly optimizes the scoring metric (position error) rather than a proxy (embedding distance) |

### Tier 3 — Moon-specific approaches (higher effort, high ceiling)

| # | Idea | Basis | Why it could win |
|---|---|---|---|
| 3.1 | **Crater detection and matching**: detect craters in pano (elliptical features) and map (circular depressions with shadow patterns); match crater spatial configurations to estimate position | Matthies et al. 2022; Censible (JPL) | Craters are abundant, stable landmarks on the Moon; geometric configuration is illumination-invariant |
| 3.2 | **Shape-from-shading DEM recovery**: estimate terrain height from the map using the known fixed sun (az 90°, el 20°); use the DEM for proper 3D-aware pano rendering | LROC/LOLA SfS literature | Enables exact geometric warping instead of flat-earth approximation; resolves the above-horizon terrain mystery |
| 3.3 | **Multi-scale coarse-to-fine pipeline**: (a) global retrieval with large-context embedding → top-K candidate regions; (b) dense local matching within each region using geometry-aware features; (c) sub-pixel refinement via render-and-compare | Standard modern visual localization pipeline | Each stage optimizes the right thing; avoids asking one model to do everything |

### Tier 4 — Incremental scaling (if Tiers 1–2 plateau)

| # | Idea | Notes |
|---|---|---|
| 4.1 | Larger embedding dimension (256–512) | Current D=128 may be too small for 10k+ distinct locations |
| 4.2 | Longer training with cosine schedule + warmup | Current 20 epochs is likely insufficient |
| 4.3 | Larger batch size (128–256) for more in-batch negatives | Needs GPU; more negatives → better InfoNCE |
| 4.4 | Test-time augmentation (photometric jitter ensemble) | Average embeddings over multiple jittered versions |
| 4.5 | Joint yaw augmentation A/B | Flag exists; notes §6 say it teaches unneeded invariance, but worth verifying empirically |

---

## 6. Suggested experimentation plan

### Phase 0 — Baseline (1–2 days)
1. Fix BUG-1 (sub-pixel patch extraction)
2. Train current architecture at 400×162 pano resolution, InfoNCE loss, ResNet-50
   backbone, on GPU with full data, 50+ epochs
3. Establish the real baseline number using dense-gallery `loc/*` metrics

### Phase 1 — Quick wins (2–3 days)
4. Resolution ablation: 200×81 vs 400×162 vs 800×324
5. Negative mining ablation: current (400–1000 m) vs geographic (10–200 m)
6. Patch size ablation: 32 px (160 m) vs 64 px (320 m) vs 128 px (640 m)

### Phase 2 — Geometry-aware PoC (1 week)
7. Implement flat-earth BEV projection of pano; train BEV-to-map matching
8. Implement skyline extraction + map-based skyline prediction; evaluate as
   standalone signal and as auxiliary feature
9. Compare BEV approach vs. raw-pano approach on the same val split

### Phase 3 — Decide and commit (1 week)
10. Pick the winning paradigm based on Phase 1–2 results
11. Build coarse-to-fine pipeline around it
12. Full training run + test submission

---

## 7. Conclusion

The PR#5 two-tower contrastive baseline is a reasonable **starting point** but is
unlikely to be competitive as-is. The core problems are:

1. **Geometry is ignored.** Known camera height and orientation — the two most
   valuable pieces of prior information — are not exploited. The model must learn
   the pano↔map geometric relationship from scratch, which is sample-inefficient
   and may not be learnable at the required 5 m precision from 10,808 examples.

2. **Resolution is too low.** The 200×81 cache destroys the near-field detail that
   distinguishes nearby positions.

3. **Negatives are mis-calibrated.** Hard negatives at 400–1000 m don't teach the
   5–100 m discrimination the scoring rewards.

4. **A sub-pixel bug** in patch extraction introduces up to 3.25 m systematic error.

The literature strongly suggests that **geometry-aware approaches** are the SOTA
paradigm for exactly this kind of problem — known camera geometry, known
orientation, cross-view matching. However, the measured terrain roughness
(§2.4c) means **pure flat-earth BEV projection will have multi-meter errors** near
elevated terrain. The most promising path is likely **bearing-preserving geometric
alignment** (polar transform, column-wise matching) combined with **learned
features** for the residual appearance gap, followed by **coarse-to-fine
refinement**. Censible's 0.36 m result on Mars proves that sub-meter planetary
localization is achievable, but it uses stereo depth — which we lack — so our
approach must compensate with stronger geometric priors and more sophisticated
learning.

The recommendation is to **fix the Tier 1 issues first** (especially the sub-pixel
bug and resolution), establish a real baseline, then **invest in bearing-aware
geometric alignment** (Tier 2.2, polar transform) as the most promising
transformative direction, with BEV projection (Tier 2.1) as a complementary
coarse-localization signal rather than a end-to-end solution.

**Test-time consideration:** The test map (ROI4) is 2.7× larger than train
(10.7×54 km vs 8.0×19.7 km). Gallery build time and memory scale accordingly.
At 32 px stride, expect ~22,000 gallery positions for test vs ~6,000 for train.
Ensure the evaluation pipeline handles this scale.

---

## Appendix A: Verification commands

All measurements in §2 were produced with these commands (run from
`<data-root>/train_extracted/train/`):

```bash
# Pano row brightness profile (horizon detection)
python3 -c "
from PIL import Image; import numpy as np
a = np.array(Image.open('panoramas/00001.png'))
rm = a.mean(axis=1)
for r in range(0, 706, 40): print(r, rm[r])
"

# Patch coverage vs pano rows (flat-earth geometry)
# See §2.2 table — computed from atan(2.5/d) and vFOV=36.5°

# Label nearest-neighbor distances
python3 -c "
import pandas as pd, numpy as np
labels = pd.read_csv('labels.csv')
coords = labels[['x','y']].values
# ... (NN computation, see §2.3)
"

# Sub-pixel rounding error in get_patch
# See §3.1 BUG-1 — max 3.25 m over 100 samples
```

## Appendix B: Key file references

| Finding | File | Line |
|---|---|---|
| BUG-1: sub-pixel rounding | `src/data_loading.py` | 194 |
| BUG-2: stale angle helpers | `src/data_loading.py` | 378–386 |
| ISSUE-1: hard negative range | `configs/default.yaml` | `hard_negative_range_m` |
| ISSUE-3: val recall@k | `src/triplet_module.py` | `retrieval_metrics` |
| ISSUE-4: 200×81 cache | `configs/default.yaml` | `pano_dirname` |
| PERF-1: Python patch loop | `src/pair_dataset.py` | `_patch_at` |
| PERF-2: gallery build loop | `src/localization.py` | `MapGallery.build` |
| Skyline signal | (measured from data) | §2.4 |
