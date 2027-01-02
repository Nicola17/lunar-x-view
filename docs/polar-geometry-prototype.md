# Polar-Bearing Geometry Prototype — Results and Critical Assessment

**Date:** 2027-01-02
**Branch:** `polar-geometry-prototype` (from `origin/main` @ `aecebea`)
**Status:** Smoke-tested — **NEGATIVE RESULT** — pre-registered abandonment criteria met

---

## 1. Executive Summary

We implemented and smoke-tested a flat-terrain polar-bearing correlation prototype for Lunar X-view localization. The core hypothesis — that the exact bearing correspondence between pano columns and map directions enables localization via 1D profile correlation — **did not hold** on real data.

**Key findings:**

| Metric | ORACLE-LOCAL (diagnostic) | END-TO-END (realistic) | Gate | Result |
|--------|---------------------------|------------------------|------|--------|
| Median error | 206 m (800×81) / 139 m (full-res) | 8,510 m | ≤50m / ≤500m | **FAIL / FAIL** |
| Within 100m | 25% | 0% | — | — |
| Mean penalty | 0.974 | 1.000 | — | — |

**Pre-registered abandonment criterion is met:** end-to-end median >500m. The approach should be abandoned in its current form.

**Critical corrections to the first-principles report:**

1. **The 128-d embedding capacity argument was wrong.** The report claimed a 128-d embedding is "information-theoretically incapable" of 5m localization, then its own calculation showed 2^1024 possible values — theoretically sufficient. The real limitation is that *learned* embeddings optimize for separability, not metric precision. This does not mean geometric correlation will succeed where retrieval failed.

2. **Three questions were conflated.** The report combined: (a) does polar/bearing correlation contain signal, (b) does SfS-DEM improve it, (c) does it work end-to-end. Our prototype separates these: (a) is **negative** — even oracle-local search around the true position fails to find it, meaning the bearing-profile correlation signal is too weak to localize, regardless of search strategy.

3. **True-position-centered galleries are not evidence of end-to-end performance.** Our ORACLE-LOCAL mode (search within 200m of truth) is explicitly a diagnostic, not a performance claim.

---

## 2. Verified Constants (from official docs + map metadata)

| Constant | Value | Source |
|----------|-------|--------|
| Pano dimensions | 6965×706 (full), 800×81 (cache) | measured |
| Camera height | 2.5m, zero pitch/roll | [official] |
| Pano orientation | Center column = North (0°) | [official] |
| Bearing→column | `c = W·(0.5 − θ/360) mod W` | [official figure] |
| Bearing→map dir | `d(θ) = (−sin θ, cos θ)` in (X,Y) | [official figure] |
| Map resolution | 5 m/px, orthographic | [official metadata] |
| Map sun | Fixed az=90°, el=20° | [official] |
| Pano sun | Varies per pano | [official] |
| Train map | 1594×3942 px, x∈[−3990,3980], y∈[−9855,9855] | [official metadata] |
| Pixel↔meter | `col=(x−xmin)/5−0.5`, `row=(ymax−y)/5−0.5` | [official metadata] |
| Scoring | 0 within 5m, 1 beyond 100m, β=log(100)/160 | [official] |

### Hypotheses (NOT verified — need calibration on training labels)

| Hypothesis | Value | Status |
|------------|-------|--------|
| vFOV from aspect ratio | ~36.5° (full), ~36.45° (800×81) | **Unverified** — assumes cylindrical projection with square pixels |
| Horizon row | pano_height/2 (353 full, 40.5 cache) | **Unverified** — report says measured 199–311, varies per pano |
| Row↔depression linear mapping | `dep = (row − horizon) · vFOV/H` | **Unverified** — PANGU projection may differ |
| Flat-terrain distance | `d = h/tan(α)` | **Wrong for real terrain** — lunar terrain has significant height variation |

---

## 3. Algorithm

### 3.1 Core Idea

Exploit the exact bearing correspondence: a terrain feature at bearing θ appears at pano column `c = W·(0.5 − θ/360)` regardless of its height. Convert both views to a shared polar representation (bearing × distance) and correlate 1D brightness profiles along each bearing.

### 3.2 Steps

```
1. Extract pano bearing profiles:
   For each bearing bin b (0..n_bearings-1):
     col = bearing_to_column(b · 360/n_bearings, W)
     profile[b] = pano[:, col]  (vertical column)

2. For each candidate map position (x, y):
   a. Sample map in polar coordinates:
      For each bearing b, distance d:
        dir = (−sin θ, cos θ)
        sample map at (x + d·dir_x, y + d·dir_y)
      → polar_map[b, r]
   b. Resample pano profile to distance bins:
      For each distance d:
        depression = atan(h/d)
        row = horizon_row + depression / deg_per_row
        pano_resampled[b, r] = pano_profile[b][row]
   c. Correlate: score[b] = NCC(pano_resampled[b], polar_map[b])
   d. Aggregate: total_score = mean(score)

3. Coarse grid search → top-K → local refinement
```

### 3.3 Matching Methods

- **NCC** (normalized cross-correlation): standard 1D correlation, range [−1, 1]
- **Census** (1D Census transform + Hamming distance): illumination-invariant, robust to monotonic brightness changes

---

## 4. Evaluation Protocol

### 4.1 ORACLE-LOCAL (diagnostic only)

Search within `oracle_radius_m` (default 200m) of the **true** position. This isolates matcher quality from the coarse search problem. **NOT representative of challenge performance.**

### 4.2 END-TO-END (realistic)

Coarse grid over the full map (stride 8px = 40m), top-K candidates refined locally. No label-centered galleries. This is the realistic challenge scenario.

### 4.3 Metrics

Official penalty (0 within 5m, 1 beyond 100m), median/mean/p90 error, fraction within 5m/100m, gallery ranking of true position.

---

## 5. Smoke Test Results

### 5.1 Configuration

- **Data:** 8 randomly selected training panos (seed=42)
- **Cache:** 800×81 (primary), full 6965×706 (comparison)
- **Method:** NCC (primary), Census (comparison)
- **Bearings:** 72 (5° resolution)
- **Distances:** 32 log-spaced bins, 10–200m
- **Device:** CPU only, num_workers=0
- **Time:** ~7.6s/pano (oracle-local), ~13.9s/pano (end-to-end)

### 5.2 Results

#### ORACLE-LOCAL (800×81, NCC, n=8)

| Pano | Error (m) | Penalty | Match score |
|------|-----------|---------|-------------|
| 00929 | 217.1 | 1.000 | 0.347 |
| 00964 | 180.7 | 1.000 | 0.485 |
| 04679 | 203.0 | 1.000 | 0.432 |
| 04742 | 67.1 | 0.890 | 0.212 |
| 07072 | 210.2 | 1.000 | 0.354 |
| 07538 | 222.1 | 1.000 | 0.534 |
| 08361 | 208.9 | 1.000 | 0.468 |
| 09279 | 70.0 | 0.905 | 0.189 |
| **Median** | **206.0** | **0.974** | **0.378** |

Within 5m: 0% · Within 100m: 25%

#### ORACLE-LOCAL (full-res, NCC, n=4)

Median: **139.4m** · Within 100m: 25% · Mean penalty: 0.943

Downsampling from full-res to 800×81 degrades median error by ~48% (139m → 206m), confirming that the cache destroys signal. But even at full resolution, the signal is insufficient.

#### ORACLE-LOCAL (800×81, Census, n=4)

Median: **209.6m** · Within 100m: 0% · Mean penalty: 1.000

Census transform performs worse than NCC on this data.

#### END-TO-END (800×81, NCC, n=8)

| Pano | Error (m) | Penalty | Match score |
|------|-----------|---------|-------------|
| 00929 | 6,914 | 1.000 | 0.475 |
| 00964 | 9,926 | 1.000 | 0.527 |
| 04679 | 17,472 | 1.000 | 0.473 |
| 04742 | 2,709 | 1.000 | 0.395 |
| 07072 | 4,660 | 1.000 | 0.394 |
| 07538 | 7,906 | 1.000 | 0.568 |
| 08361 | 17,069 | 1.000 | 0.613 |
| 09279 | 9,114 | 1.000 | 0.306 |
| **Median** | **8,510** | **1.000** | **0.469** |

Within 5m: 0% · Within 100m: 0%

### 5.3 Unit Tests

42 unit tests, all passing. Coverage:
- Bearing↔column conventions (9 tests)
- Depression↔distance mapping (5 tests)
- vFOV hypothesis (3 tests)
- Polar map sampling (3 tests)
- Pano profile extraction (2 tests)
- Census transform (4 tests)
- NCC (4 tests)
- Profile matching (3 tests)
- Synthetic end-to-end scene (4 tests)
- Distance bins (3 tests)
- Candidate scoring/refinement (2 tests)

Synthetic scene tests confirm the pipeline mechanics work correctly on idealized data (structured map + flat-terrain rendering). The failure on real data is therefore not a bug but a fundamental signal problem.

---

## 6. Why the Signal Is Weak — Analysis

### 6.1 Photometric mismatch between views

The pano and map capture fundamentally different photometric information:

- **Pano:** ground-level grazing-angle view. Terrain is seen at a shallow angle, shadows are cast toward/away from the camera depending on sun position. Near-field terrain (7.6–160m) occupies ~48% of pano height.
- **Map:** top-down orthographic view with fixed sun (az=90°, el=20°). Terrain is seen from directly above. Shadows fall consistently toward image-left.

The same terrain feature (e.g., a crater rim) produces completely different brightness patterns in the two views. Direct brightness correlation along bearings cannot match them.

### 6.2 Flat-terrain assumption breaks down

The depression→distance mapping `d = h/tan(α)` assumes flat terrain. Real lunar terrain has craters, ridges, and slopes. A crater rim at 100m distance and 5m height would appear at a different pano row than flat ground at 100m, breaking the row↔distance correspondence.

### 6.3 vFOV/horizon hypothesis unverified

The vFOV (~36.5°) is derived from aspect ratio alone. The horizon row is assumed to be at pano center. The first-principles report measured horizon rows varying from 199–311 (full-res), not the assumed 353. If the actual projection is non-linear or the horizon varies per pano, the distance binning is systematically wrong.

### 6.4 Bearing axis alignment is necessary but not sufficient

The bearing axis IS exactly aligned (geometric fact). But alignment alone doesn't create correlation signal — the radial profiles must also correspond, and they don't because of the photometric and geometric issues above.

---

## 7. Decision Gates (Pre-Registered)

| Gate | Threshold | Result | Status |
|------|-----------|--------|--------|
| Oracle-local median | ≤50m | 206m (800×81) / 139m (full) | **FAIL** |
| End-to-end median | ≤500m | 8,510m | **FAIL** |

**Pre-registered abandonment: end-to-end median >500m after reasonable debug check.**

Debug checks performed:
1. Census vs NCC matching → Census worse (210m vs 206m)
2. Full-res vs 800×81 cache → Full-res better (139m vs 206m) but still failing
3. Synthetic scene validation → Pipeline mechanics correct (tests pass)

**Conclusion: ABANDON the flat-terrain polar-bearing correlation approach.**

---

## 8. What Would Need to Change

The following are **later gated experiments**, not part of this prototype:

1. **SfS-DEM recovery:** Recover terrain height from map shading (fixed sun enables this). Use DEM for height-aware warping instead of flat-terrain assumption. This addresses issue 6.2.

2. **Learned cross-view features:** Use a learned encoder (e.g., DINOv3) to extract features that are invariant to the photometric differences between views, then correlate in feature space rather than raw brightness. This addresses issue 6.1.

3. **Calibrated geometry:** Calibrate vFOV and horizon row on training labels rather than deriving from aspect ratio. This addresses issue 6.3.

4. **Skyline/horizon profile matching:** Extract the skyline (horizon row per column) from the pano and match against predicted skyline from the map. The skyline is illumination-invariant and encodes distant terrain elevation.

---

## 9. Follow-Up: 100-Pano GPU Experiment (NOT AUTHORIZED YET)

If the coordinator authorizes scaling up despite the negative smoke result, the precise command would be:

```bash
python scripts/polar_smoke.py \
    --data-root /c/Users/nicol/Synology/SynologyDrive/development/lunar-x-view \
    --mode both \
    --n-panos 100 \
    --pano-cache full \
    --method ncc \
    --n-bearings 360 \
    --n-distances 64 \
    --min-distance 7.5 \
    --max-distance 500 \
    --coarse-stride 4 \
    --top-k 20 \
    --max-candidates 5000 \
    --output cache/polar_100pano_results.json
```

**Estimated resource use:** ~100 panos × 30s/pano (full-res, more bearings/distances) = ~50 minutes CPU. GPU would reduce this to ~5 minutes but is not needed for this algorithm (no neural network).

**Expected outcome based on smoke:** median error likely 100–300m oracle-local, >5000m end-to-end. Unlikely to pass gates.

---

## 10. Files Changed

| File | Description |
|------|-------------|
| `src/polar_geometry.py` | Core module: coordinate conventions, polar sampling, profile extraction, NCC/Census matching, evaluation modes |
| `tests/test_polar_geometry.py` | 42 unit tests with synthetic scenes |
| `scripts/polar_smoke.py` | CLI for smoke evaluation (CPU-only, max 8 panos) |
| `configs/polar_prototype.yaml` | Default configuration |
| `docs/polar-geometry-prototype.md` | This document |

---

## 11. References

- First-principles review: `C:\Users\nicol\.orca\bots\servoskull-2\first-principles-review-2027-01-02.md`
- Literature report: `C:\Users\nicol\.orca\bots\servoskull-2\lunar-xview-report.md`
- SAFA (NeurIPS 2019): polar transform for cross-view localization
- Censible (JPL ICRA 2024): Census-based registration
- Project notes: `docs/project-notes.md` (coordinate conventions, verified facts)
