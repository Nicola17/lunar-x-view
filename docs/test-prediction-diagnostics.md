# Test Prediction Spatial Diagnostics — ResNet newmodel (epoch 11)

**Date:** 2027-01-02 (Sections 4, 6, 7 corrected 2027-01-02 with measured val/confirmation evidence)
**Branch:** `dinov3-test-adapter` @ `76d7020` (draft PR #16)
**Checkpoint:** `newmodel-resnet18-infonce-800x81-lr5e4/best-epoch=11.ckpt` (val/median_error_m = 781.28 m is a **stride-8 checkpoint eval** — distinct from the stride-32 frozen read-out metrics in Section 6)
**Scope:** Aggregate CPU-only diagnostics on the 10,000 full test predictions, plus measured spatial-bias analysis on the ALLOWED val (seed 42, 1,589 queries) and confirmation (seed 123, 1,187 queries) labels from the existing frozen stride-32 embeddings. **No test labels used or derived, no test accuracy claimed.**
**Recommendation:** **HOLD** — see Section 7 (changed from SUBMIT-REVIEW after the measured evidence in Section 6).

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

The similarity distribution is healthy on its own terms: no embedding collapse (0% near 1.0), no dead predictions (0% near 0), good spread (0.50–0.90).

**Correction (measured, not inferred):** the earlier draft of this section claimed the test similarity "matches the validation behavior of the same checkpoint" and cited val/median_error_m = 781.28 m. That claim was unsupported and is removed: (a) 781.28 m comes from a **stride-8 checkpoint eval** (`docs/newmodel-backbone-results.md`), a different gallery geometry from the stride-32 frozen read-out that produced these predictions — the two must not be conflated; (b) no val similarity had actually been measured. Measured now on the frozen stride-32 embeddings (same checkpoint, ROI3 gallery of 5,856 positions): val (seed 42, n=1,589) top-1 similarity **mean 0.6735** (std 0.0793, range 0.411–0.899); confirmation (seed 123, n=1,187) **mean 0.6759** (std 0.0835, range 0.454–0.886). The test mean (0.7521) is therefore **higher** than the known-label splits, not matching them — but the galleries differ in size (ROI4 test gallery 21,840 positions vs ROI3 5,856), and the maximum similarity over a larger candidate set is stochastically larger, so the distributions are not like-for-like and no "match" claim can be made in either direction. What can be said: healthy test similarity does not clear the spatial concerns — see Sections 6 and 7.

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

**Without test labels, (a) and (b) could not be distinguished.** Section 6 now measures (b) directly on the allowed val/confirmation labels: the submission read-out exhibits a systematic center pull and edge-region starvation on known-label data, so model/read-out bias is confirmed to exist and to produce exactly this signature. What remains unproven is only its magnitude on ROI4 test.

---

## 6. Measured Validation/Confirmation Behavior (Same Checkpoint, Frozen Stride-32 Embeddings)

**Correction:** the earlier draft of this section asserted "Top-1 similarity mean ~0.75 (inferred)" and "Spatial distribution ~Uniform (matches TRAIN labels)" without any measurement. Both claims are removed and replaced below with measured evidence from the existing frozen stride-32 embeddings (`newmodel_frozen_val.npz`, `newmodel_frozen_confirmation.npz`; ROI3 gallery of 5,856 positions) and the ALLOWED val/confirmation labels, analyzed with the validated PR #10 read-out tooling (`scripts/diagnose_val_confirmation_spatial_bias.py`; aggregates in gitignored `cache/val_confirmation_spatial_bias/`).

### 6.1 Baseline reproduction (stride-32 frozen read-out — distinct from the stride-8 checkpoint eval)

All published newmodel baseline metrics were reproduced **exactly** (53/53 metrics per split, max abs diff 0.0; no mismatches): val top-1 official 0.993709 / median 2,350.4 m; val soft-centroid k=10 official 0.999506 / median 2,129.7 m; confirmation top-1 official 0.987046 / median 2,444.3 m; confirmation soft-centroid official 0.999106 / median 2,109.2 m; ranking recall@100 0.596 (val) / 0.803 (conf); grid floor 0.808 / 0.806. These stride-32 frozen-read-out numbers are **not** the stride-8 checkpoint eval (val/median_error_m = 781.28 m, mean 2,053.6 m) and must be kept distinct. The official penalty is saturated (≈0.987–0.999) on both known-label splits: the matcher, not the read-out, remains the primary accuracy bottleneck.

### 6.2 The known-label query distributions are spatial-block holdouts — not uniform

`spatial_block_split` assigns whole 8×8 map cells to val with probability 0.15 (seeded), so val/confirmation queries come from held-out **regions**. Measured true-query histograms confirm entire map areas contain zero queries: the val split (seed 42) has **no queries with x > ~991 m** (right-15%-x region: n=0) and an empty y bin; the confirmation split (seed 123) has several empty 8×8 bins (20.9% of its queries in the top-20%-y region, 12.3% in the right-15%-x region). The earlier "val spatial distribution ~Uniform" claim was therefore false; predicted-vs-true comparisons below are paired per query and are not confounded by this block structure.

### 6.3 Measured center pull of the submission read-out (soft top-10 centroid, τ=0.05)

Paired per-query radial bias vs the ROI3 map center (−5, 0), i.e. ‖pred−center‖ − ‖true−center‖:

| Read-out | Split | Mean radial diff | Median | Fraction pulled inward |
|---|---|---|---|---|
| top-1 argmax | val | −18.4 m | +91.4 m | 0.456 |
| top-1 argmax | confirmation | +319.9 m | +20.3 m | 0.489 |
| **soft centroid k=10** | **val** | **−1,334.3 m** | **−680.3 m** | **0.672** |
| **soft centroid k=10** | **confirmation** | **−1,262.0 m** | **−1,004.7 m** | **0.751** |

Mechanism, measured: the softmax weights over the top-10 gallery positions are near-uniform (effective sample size 7.4–7.7 of 10; mean top1−top10 similarity spread only 0.074–0.078), so the centroid averages ~8 gallery positions and regresses toward the **gallery centroid (−67.5, 12.5) ≈ map center (−5, 0)**. The top-1 argmax shows no such pull (inward fraction ≈ 0.46–0.49, i.e. chance). Mean signed bias is consistent: soft centroid val mean dx +567.9 m / dy −387.5 m; confirmation +269.5 / −188.5 m (true query means sit left/above center, so a center-ward pull is +dx/−dy).

### 6.4 Measured regional starvation (conditional coverage of map-edge regions)

P(prediction in region | true query in region), ROI3 regions: top-20%-y (y > 5,913 m), right-15%-x (x > 2,784.5 m):

| Region | Split | n true in region | top-1 coverage | soft-centroid coverage | pred mass (soft) vs true mass |
|---|---|---|---|---|---|
| top-20%-y | val | 562 (35.4%) | 0.701 | 0.571 | 0.227 vs 0.354 |
| top-20%-y | confirmation | 248 (20.9%) | 0.762 | 0.677 | 0.219 vs 0.209 |
| right-15%-x | val | 0 | n/a | n/a | 0.001 vs 0.000 |
| right-15%-x | confirmation | 146 (12.3%) | 0.473 | **0.116** | **0.014 vs 0.123** |

On the confirmation split, only **11.6%** of queries truly in the right-15%-x region receive a soft-centroid prediction in that region (top-1: 47.3%), and the predicted mass there collapses to 1.4% vs the true 12.3% — measured regional starvation under the submission read-out. Predicted-vs-true JS divergence (normalized 8×8 histograms) is 0.396 (val) / 0.454 (conf) for the soft centroid vs 0.372 / 0.358 for top-1 — the soft centroid is *further* from the true block structure than top-1. Regional median errors (4×4 cells by true position) range 640–6,050 m with large systematic per-region dx/dy (full tables in `cache/val_confirmation_spatial_bias/summary.md`); e.g. confirmation soft-centroid cell x3_y2 (right edge): n=309, median 3,064 m, mean dx −1,944 m (pulled left, away from the right edge).

### 6.5 What this does and does not establish (ROI3→ROI4 limitations, stated precisely)

- **Established on known labels:** the submission read-out (soft top-10 centroid, τ=0.05) has a systematic center pull (≈1.3 km mean paired radial on both splits) and edge-region starvation (right-15%-x coverage 11.6%), caused by near-uniform softmax averaging toward the gallery centroid. This mechanism is gallery-geometry-driven and applies to any gallery, including ROI4's 21,840-position gallery.
- **Consistent with, but not proof of, test behavior:** the test skew signature (empty top row, near-empty right column, center/lower-middle concentration) matches this measured bias mechanism, so geographic reality can no longer be assumed as the explanation. Consistency is not proof: val/confirmation are ROI3 region holdouts and measure the read-out bias mechanism on known labels, **not** ROI4 accuracy or the ROI4 label distribution. Test labels remain held out, underived, and unused; no test accuracy is claimed anywhere in this document.

---

## 7. Recommendation: HOLD

### Recommendation: **HOLD** — do not submit the current soft-centroid predictions

**Why the recommendation changed from SUBMIT-REVIEW:** the previous caution ("if test panos were uniformly distributed, the skew suggests model bias; if not, it may be correct") is now resolved on known-label data. Section 6 measured that the **submission read-out itself** (soft top-10 centroid, τ=0.05) produces a systematic center pull (mean paired radial −1,334 m val / −1,262 m confirmation; 67%/75% of queries pulled inward) and edge-region starvation (confirmation right-15%-x conditional coverage 11.6%, predicted mass 1.4% vs true 12.3%), via near-uniform softmax averaging (ESS ≈ 7.5/10) toward the gallery centroid ≈ map center. The test skew signature (empty top row, near-empty right column, center/lower-middle concentration) matches this measured mechanism. Submitting predictions from a read-out with measured systematic spatial bias would bake that bias into the submission.

**What still holds from the earlier review:** format validity (10,000/10,000 consistent entries), no spatial collapse at fine scales, no embedding collapse, no filename/metadata leakage (|r| < 0.021), no boundary confidence bias (r=0.029). These are necessary but not sufficient — they do not clear the measured read-out bias.

**Decision on learned coarse-to-fine refinement: NOT evidence-backed in its proposed form.** The previously proposed scheme (stride-32 soft centroid as coarse prior + stride-8 local refinement in a window around the coarse prediction) inherits the measured bias: the refinement window would be centered on a center-pulled prior and would refine around the wrong location. The top-1 argmax alternative is also unusable as a coarse prior (median error 2.4 km on both known-label splits — far larger than any local window). Evidence-backed next steps instead:

1. **Replace/debias the read-out first** (cheap, CPU-only, on the existing frozen embeddings): top-1 shows no center pull, and ranking recall@100 (0.596 val / 0.803 conf) shows the embedding surfaces the true neighborhood within the top-100 similarities, so read-out-side gains are plausible. Evaluate the PR #10 read-out family (trimmed, consensus, geom_median, dist_decay) on val and re-score on the confirmation split before any test re-inference.
2. **Embedding improvement remains the primary bottleneck**: official penalty is saturated (0.987–0.999) on both known-label splits against a grid floor of 0.806; no read-out can fix a matcher that ranks the true neighborhood at median rank 65 (val) / 23 (conf).
3. **Re-evaluate learned coarse-to-fine only after** an unbiased coarse read-out exists and is validated on the confirmation split; the EMA ablation (already authorized) remains relevant to generalization stability but does not address the read-out bias measured here.

No submission has been made. Any future submission requires human review, AI-usage disclosure, and a human operator per the challenge rules.

---

## 8. Limitations

1. **No test labels.** The test-prediction diagnostics (Sections 1–5) are label-free: no test accuracy, error, or penalty metric can be computed, and the test skew cannot be *definitively* attributed on test data alone. Known-label evidence (Section 6) confirms the read-out bias mechanism exists and produces this signature; its magnitude on ROI4 remains unmeasured.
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
| Val/confirmation run RAM | 4.67 GiB start → 4.56 GiB end (gate 3.0 GiB, never approached) |
| Val/confirmation run device | CPU only, num_workers=0, no GPU, no training |
| Val/confirmation outputs | gitignored `cache/val_confirmation_spatial_bias/` (aggregates only) |

---

## 10. Artifact Paths

| Artifact | Path | Committed? |
|----------|------|------------|
| Diagnostic script (test predictions) | `scripts/diagnose_test_predictions.py` | **Yes** |
| Unit tests (test predictions) | `tests/test_prediction_diagnostics.py` | **Yes** |
| Val/confirmation spatial-bias script | `scripts/diagnose_val_confirmation_spatial_bias.py` | **Yes** |
| Unit tests (val/confirmation bias) | `tests/test_val_confirmation_spatial_bias.py` | **Yes** |
| This document | `docs/test-prediction-diagnostics.md` | **Yes** |
| Aggregate results JSON (test) | `cache/test_prediction_diagnostics/diagnostics_aggregate.json` | No (gitignored) |
| Markdown summary (test) | `cache/test_prediction_diagnostics/diagnostics_summary.md` | No (gitignored) |
| Aggregate results JSON (val/confirmation) | `cache/val_confirmation_spatial_bias/aggregate_results.json` | No (gitignored) |
| Markdown summary (val/confirmation) | `cache/val_confirmation_spatial_bias/summary.md` | No (gitignored) |
| Raw predictions | `cache/resnet_newmodel_test_inference/test_predictions_raw.json` | No (gitignored) |
| Official submission | `cache/resnet_newmodel_submission_official.json` | No (gitignored) |
| Frozen val/confirmation NPZs | `alternative-approaches/cache/newmodel_frozen_{val,confirmation}.npz` | No (read-only source, never copied) |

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

# Val/confirmation spatial-bias analysis (read-only frozen NPZs + PR #10 tooling):
python scripts/diagnose_val_confirmation_spatial_bias.py \
    --val-npz "C:/Users/nicol/orca/workspaces/solution/alternative-approaches/cache/newmodel_frozen_val.npz" \
    --conf-npz "C:/Users/nicol/orca/workspaces/solution/alternative-approaches/cache/newmodel_frozen_confirmation.npz" \
    --pr10-dir "C:/Users/nicol/orca/workspaces/solution/alternative-approaches/cache/pr10" \
    --published-json "C:/Users/nicol/orca/workspaces/solution/alternative-approaches/cache/pr10/readout_baselines_newmodel.json" \
    --output-dir cache/val_confirmation_spatial_bias

python -m unittest tests.test_val_confirmation_spatial_bias -v
```
