# Test Prediction Spatial Diagnostics — ResNet newmodel (epoch 11)

**Date:** 2027-01-02
**Branch:** `dinov3-test-adapter` @ `dece0fb` (draft PR #16)
**Checkpoint:** `newmodel-resnet18-infonce-800x81-lr5e4/best-epoch=11.ckpt` (val/median_error_m = 781.28 m)
**Scope:** Aggregate CPU-only diagnostics on the 10,000 full test predictions. **No test labels used, no accuracy claimed.** TRAIN labels used only for distribution shape comparison.
**Recommendation:** **SUBMIT-REVIEW** — see Section 7.

---

## 1. Data Consistency Verification

| Check | Result |
|-------|--------|
| Raw prediction entries | 10,000 |
| Official JSON entries | 10,000 |
| IDs identical (no missing/extra) | **PASS** |
| Coordinates identical (abs tol 1e-9) | **PASS** (0 mismatches) |
| 10,000-entry format valid | **PASS** |

Raw predictions and the official submission JSON are fully consistent. The validated submission format is preserved.

---

## 2. Spatial Distribution Diagnostics (soft centroid x, y)

### 2.1 Unique positions and grid occupancy

| Metric | Value | Assessment |
|--------|-------|------------|
| Unique positions (1 cm tol) | 10,000 / 10,000 (100%) | **Healthy** — zero exact duplicates |
| Grid @ 5 m | 9,988 cells (99.88% occupancy), max 2/cell | **Healthy** — near-perfect spread at map resolution |
| Grid @ 40 m | 9,283 cells (92.83%), max 4/cell | **Healthy** — mild clustering expected at this scale |
| Grid @ 160 m | 4,280 cells (42.8%), max 11/cell, p99=8 | **Expected** — matches gallery stride-32 (160 m) spacing |

The soft centroid readout (temperature-weighted top-10 average) produces continuous, well-spread positions. The 160 m grid occupancy of 42.8% directly reflects the discrete gallery geometry (21,840 positions at 160 m stride), not a model defect.

### 2.2 Nearest-neighbor distance distribution

| Percentile | Distance (m) |
|-----------|-------------|
| min | 0.41 |
| p1 | 6.03 |
| p5 | 13.16 |
| p25 | 31.42 |
| **p50 (median)** | **49.83** |
| p75 | 77.00 |
| p95 | 161.03 |
| p99 | 323.96 |
| max | 1,391.80 |
| mean | 65.34 |

- Exact duplicates (NN=0): **0**
- Fraction with NN < 5 m: 0.78%
- Fraction with NN < 40 m: 36.55%
- Fraction with NN < 160 m: 94.97%

The median NN distance of ~50 m indicates predictions are spread at a scale finer than the 160 m gallery stride — consistent with the soft centroid interpolating between gallery positions. No spatial collapse.

### 2.3 Top-1 (argmax) position diagnostics

| Metric | Value | Interpretation |
|--------|-------|----------------|
| Unique top-1 positions | 2,694 / 10,000 (26.94%) | Expected: discrete gallery, many panos argmax to same cell |
| Exact top-1 duplicates | 8,817 (88.17%) | Expected: 21,840 gallery positions for 10,000 queries |
| Max per 160 m cell | 91 | Highest-traffic gallery cell |
| Top-1 NN p50 | 0.0 m | Consequence of discrete argmax, not a bug |

The top-1 argmax collapses to 2,694 unique gallery cells because the gallery is discrete (stride-32 = 160 m spacing). This is **expected behavior**, not spatial collapse — the soft centroid readout exists precisely to break these ties and produce continuous positions. The submission uses the soft centroid (x, y), not top-1.

### 2.4 Region grid coverage (ROI4 map)

**8×8 grid** (each cell ~1,335 m × ~6,746 m):

| Metric | Value |
|--------|-------|
| Cells occupied | 42 / 64 (65.6%) |
| Cells empty | 22 |
| Max predictions in one cell | 1,414 |
| Median per occupied cell | 54.5 |

```
Cell counts [y_row][x_col], row 0 = bottom of map (y≈-26990), row 7 = top (y≈26980):

Row 0 (bottom):  [   8,   31,    4,    0,    0,    0,    0,    0]
Row 1:           [   9,   81,   59,   12,   18,    1,    2,    0]
Row 2:           [  30,  486,  674,  277,  105,   13,    3,    0]
Row 3:           [  62,  969, 1414,  627,  167,   11,    1,    0]
Row 4:           [  50, 1076, 1004,  537,  166,    6,    1,    0]
Row 5:           [  76,  988,  303,  244,   88,    1,    0,    0]
Row 6:           [  42,  269,   21,   47,   17,    0,    0,    0]
Row 7 (top):     [   0,    0,    0,    0,    0,    0,    0,    0]
```

**4×4 grid:** 15/16 occupied (93.75%), only the top-right corner cell (x3_y3) is empty.

**Key spatial pattern:** Predictions concentrate in the center-left and middle-lower portion of the map. The entire top row (y > ~20,200 m) has **zero** predictions. The rightmost column (x > ~3,750 m) is nearly empty. This is a pronounced skew, not uniform coverage.

### 2.5 Boundary / map-edge analysis

| Margin | Fraction of predictions |
|--------|------------------------|
| Within 40 m of any edge | 0.00% |
| Within 160 m of any edge | 0.00% |
| Within 500 m of any edge | 0.11% |
| Within 1,000 m of any edge | 0.27% |
| Min distance to edge | 232.3 m |
| Median distance to edge | 4,277.3 m |

No predictions fall within 160 m of any map edge. The minimum edge distance of 232 m means the model never predicts at the very boundary. This could reflect (a) genuine pano distribution (no panos captured near edges), or (b) mild boundary avoidance by the model. The similarity-vs-boundary-distance correlation (Section 3.2) helps distinguish these.

### 2.6 TRAIN label spatial distribution comparison

TRAIN labels (ROI3, n=10,808) are **nearly uniform** across the normalized map:
- Normalized x histogram: roughly flat (~0.14 per bin, range 0.072–0.143)
- Normalized y histogram: roughly flat (~0.13 per bin, range 0.104–0.133)

TEST predictions (ROI4, n=10,000) are **strongly non-uniform**:
- Normalized x histogram: peaks at bins 3–4 (0.325, 0.284), near-zero at edges (0.004, 0.0)
- Normalized y histogram: heavily skewed toward lower-middle — bins 1–2 hold 73.8% (0.390, 0.348), bins 5–7 hold <0.5%

| Metric | TRAIN | TEST predictions |
|--------|-------|-----------------|
| x range as fraction of map width | 0.874 | 0.851 |
| y range as fraction of map height | 0.949 | 0.810 |
| x std (m) | 2,019 | 1,475 |
| y std (m) | 5,397 | 6,227 |
| Normalized 8×8 JS divergence | — | **0.294** |

The JS divergence of 0.294 indicates moderately different spatial distributions. However, TRAIN (ROI3) and TEST (ROI4) are **different geographic regions** — some distributional difference is expected. The TRAIN uniformity likely reflects uniform pano sampling during data collection; the TEST skew could reflect either genuinely non-uniform test pano placement or model bias.

---

## 3. Bias / Sanity Diagnostics

### 3.1 Filename index association

| Variable | Spearman r | p-value | Pearson r | p-value |
|----------|-----------|---------|-----------|---------|
| x | 0.020 | 0.041 | 0.020 | 0.044 |
| y | -0.006 | 0.536 | -0.002 | 0.820 |
| top-1 similarity | -0.013 | 0.204 | -0.015 | 0.140 |

**No meaningful association** between filename index and any predicted quantity. The x correlation is marginally significant (p=0.041) but the effect size (r=0.02) is negligible — with n=10,000, even trivial effects reach significance. No filename-ordering leakage.

### 3.2 Similarity vs map region and boundary distance

| Metric | Value |
|--------|-------|
| Similarity vs boundary distance (Spearman r) | 0.029 (p=0.004) |
| Region similarity mean range (4×4 grid) | 0.646 – 0.763 |
| Region similarity std range | 0.000 – 0.091 |

- The boundary-distance correlation (r=0.029) is **negligible** — similarity is essentially independent of how close a prediction is to the map edge. This argues against strong boundary bias in confidence.
- Region mean similarities are consistent (0.73–0.76 for all well-populated regions). Low-population edge regions (n<20) show slightly lower means (0.65–0.69) but with tiny samples.
- The empty region (x3_y3, top-right corner) has no predictions at all — consistent with the spatial skew in Section 2.4.

---

## 4. Similarity Distribution Health

| Metric | Value |
|--------|-------|
| Mean | 0.7521 |
| Std | 0.0574 |
| Min / Max | 0.4963 / 0.9001 |
| p5 / p25 / p50 / p75 / p95 | 0.653 / 0.715 / 0.756 / 0.792 / 0.842 |
| Fraction > 0.99 (collapse risk) | 0.00% |
| Fraction < 0.10 (near-zero) | 0.00% |

The similarity distribution is healthy: no embedding collapse (0% near 1.0), no dead predictions (0% near 0), good spread (0.50–0.90). This matches the validation behavior of the same checkpoint (val/median_error_m = 781.28 m on ROI3 val split, stride-8 eval).

---

## 5. Collapse / Clustering / Starvation / Boundary Bias Assessment

| Concern | Evidence | Verdict |
|---------|----------|---------|
| **Spatial collapse** (all predictions converging to one point) | 10,000/10,000 unique positions, NN p50=49.8 m, max 2 per 5 m cell | **NOT PRESENT** |
| **Severe clustering** (abnormal concentration at fine scales) | 5 m grid: 99.88% occupancy; 40 m grid: 92.83%; 160 m: 42.8% (matches gallery stride) | **NOT PRESENT** at fine scales; expected concentration at gallery scale |
| **Region starvation** (large map areas with zero predictions) | 8×8: 22/64 empty cells, entire top row empty; 4×4: 1/16 empty; y-distribution skewed (74% in lower-middle bins) | **PARTIAL** — significant skew toward center-left/lower-middle; top ~20% of map (y > ~20,000 m) has zero predictions |
| **Boundary bias** (systematic avoidance of or attraction to edges) | 0% within 160 m of edges; min edge distance 232 m; similarity-vs-boundary r=0.029 (negligible) | **WEAK EVIDENCE** — predictions avoid the immediate boundary but confidence is unaffected; could reflect genuine pano distribution |
| **Filename/metadata leakage** | All correlations \|r\| < 0.021 | **NOT PRESENT** |
| **Embedding collapse** (similarity → 1.0) | 0% > 0.99, mean 0.752, std 0.057 | **NOT PRESENT** |

### Does the healthy similarity distribution conceal spatial problems?

**Partially.** The similarity distribution is genuinely healthy (no collapse, good spread, consistent across regions). However, the **spatial distribution of predictions is notably skewed**:

1. The top ~20% of the map (y > ~20,000 m) receives **zero** predictions.
2. 74% of predictions fall in the lower-middle y bands (normalized y bins 1–2).
3. The right ~15% of the map (x > ~3,750 m) is nearly empty.

This skew could mean:
- **(a) Geographic reality:** Test panos were genuinely captured in the center-left/lower-middle portion of ROI4, and the model correctly localizes them there. The TRAIN labels are uniform because ROI3 panos were uniformly sampled, but ROI4 panos may have been collected differently.
- **(b) Model bias:** The model systematically pulls predictions toward the center-left/lower-middle regardless of true position, possibly because those map areas have more distinctive features or because the model was trained on ROI3 and generalizes unevenly to ROI4.

**Without test labels, (a) and (b) cannot be distinguished.** The val split (ROI3) showed median error 781 m, but ROI4 is a different geographic area and val performance does not guarantee test behavior.

---

## 6. Comparison with Validation Behavior (Same Checkpoint)

| Metric | Val (ROI3, stride-8) | Test (ROI4, stride-32) |
|--------|---------------------|------------------------|
| Median error | 781.28 m | **Unknown** (no labels) |
| Mean error | 2,053.6 m | **Unknown** |
| Top-1 similarity mean | ~0.75 (inferred) | 0.7521 |
| Spatial distribution | ~Uniform (matches TRAIN labels) | **Skewed** (center-left/lower-middle) |
| Unique prediction positions | N/A | 10,000/10,000 (soft centroid) |

The similarity distribution on test matches val health. The spatial skew on test has no val counterpart because ROI3 val labels are nearly uniform — if the model were unbiased, test predictions should also be roughly uniform **if** test panos were uniformly placed. The observed skew is the primary open question.

---

## 7. Recommendation: SUBMIT-REVIEW

### Recommendation: **SUBMIT-REVIEW** (proceed to human submission review)

**Reasons FOR submitting:**

1. **Format is valid:** 10,000/10,000 entries, IDs and coordinates consistent between raw and official JSON, all in bounds, deterministic output.
2. **No spatial collapse:** All 10,000 soft-centroid positions are unique; nearest-neighbor distances are healthy (p50=49.8 m); no abnormal clustering at fine scales.
3. **No embedding collapse:** Similarity distribution is healthy (mean 0.752, 0% near 1.0 or 0.0).
4. **No leakage:** Filename index shows no meaningful correlation with predictions (|r| < 0.021).
5. **No boundary confidence bias:** Similarity is independent of boundary distance (r=0.029).
6. **Checkpoint is validated:** Same checkpoint achieved val/median_error_m = 781.28 m on ROI3.

**Reasons for CAUTION (to be reviewed by the human):**

1. **Spatial skew:** The top ~20% of the map receives zero predictions, and 74% concentrate in lower-middle y bands. If test panos were uniformly distributed across ROI4, this suggests model bias. If test panos were non-uniformly collected, the skew may be correct. **The human reviewer should compare against any available information about test pano collection patterns.**
2. **Stride-32 gallery:** The 160 m gallery spacing limits localization precision. The soft centroid mitigates this but a stride-16 or stride-8 gallery could improve accuracy at 4×/16× compute cost.
3. **ROI3→ROI4 domain shift:** The model was trained on ROI3; ROI4 is geographically different. Val metrics do not guarantee test performance.

**Next model/experiment implication:**
- If human review reveals the spatial skew is **model bias** (not geographic reality), the highest-value next step is **learned coarse-to-fine refinement**: use the stride-32 soft centroid as a coarse prior, then refine with a finer gallery (stride-8) restricted to a local window around the coarse prediction. This directly addresses both the precision limit and any regional bias.
- The **EMA ablation** (already authorized by the coordinator) targets late-training oscillation and may improve generalization stability to ROI4.
- A **stride-16 gallery ablation** on the val split would quantify the precision/cost tradeoff before committing to full test re-inference.

---

## 8. Limitations

1. **No test labels.** All diagnostics are label-free. No accuracy, error, or penalty metric can be computed. The spatial skew cannot be definitively attributed to model bias vs. geographic reality.
2. **TRAIN comparison is cross-region.** ROI3 (train) and ROI4 (test) are different geographic areas. Distributional differences are expected and do not directly imply model problems.
3. **Aggregate only.** No per-ID data is exposed in committed files. Raw predictions and the official submission JSON remain in gitignored `cache/`.
4. **CPU-only, single run.** Diagnostics are deterministic given the same input files. No GPU was used.
5. **Bias diagnostics are sanity checks only.** Filename-index and boundary-distance correlations are used to detect leakage/bias, not to derive or exploit labels.

---

## 9. Resource Usage

| Resource | Value |
|----------|-------|
| RAM free (start) | 4.99 GB |
| RAM free (end) | 5.09 GB |
| RAM threshold | Never below 3 GB |
| Device | CPU only, num_workers=0 |
| Disk | All outputs in gitignored `cache/test_prediction_diagnostics/` |
| Runtime | <5 s for full diagnostics on 10,000 predictions |

---

## 10. Artifact Paths

| Artifact | Path | Committed? |
|----------|------|------------|
| Diagnostic script | `scripts/diagnose_test_predictions.py` | **Yes** |
| Unit tests | `tests/test_prediction_diagnostics.py` | **Yes** |
| This document | `docs/test-prediction-diagnostics.md` | **Yes** |
| Aggregate results JSON | `cache/test_prediction_diagnostics/diagnostics_aggregate.json` | No (gitignored) |
| Markdown summary | `cache/test_prediction_diagnostics/diagnostics_summary.md` | No (gitignored) |
| Raw predictions | `cache/resnet_newmodel_test_inference/test_predictions_raw.json` | No (gitignored) |
| Official submission | `cache/resnet_newmodel_submission_official.json` | No (gitignored) |

---

## 11. Reproduction

```bash
python scripts/diagnose_test_predictions.py \
    --predictions cache/resnet_newmodel_test_inference/test_predictions_raw.json \
    --official cache/resnet_newmodel_submission_official.json \
    --test-map-dir "C:/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/test_extracted/test/map" \
    --train-labels "C:/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/train_extracted/train/labels.csv" \
    --train-map-dir "C:/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/train_extracted/train/map" \
    --output-dir cache/test_prediction_diagnostics

python -m unittest tests.test_prediction_diagnostics -v
```
