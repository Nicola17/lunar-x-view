# exp5 Read-out Re-baseline — Summary Report

**Date:** 2027-01-02
**Task:** Re-baseline read-out methods on fresh exp5 (ResNet-18, panoramas_800x81) frozen embeddings
**Workspace:** `openevolve-integration` branch, draft PR #7
**Constraint:** CPU-only, ~3.4 GB free RAM, no LLM/API calls

---

## 1. Executive Summary

> **exp5 embeddings are comparable to exp1 for localization at stride 32. No read-out variant produces a meaningful improvement. Per the task stop criterion, no broad sweep was launched.**

The exp5 checkpoint (`exp5-resnet18-infonce-800x81/best-epoch=11.ckpt`) was extracted with the same protocol as the exp1 baseline (same val/confirmation splits, same seeds, same stride-32 gallery of 5,856 positions). All 31 validation checks passed (shape/dtype, checkpoint identity, determinism, penalty equivalence vs `src/scoring.py`, read-out equivalence vs `src/localization.py`).

A focused set of 7 NumPy read-out variants was evaluated on both exp5 splits and compared against exp1. The best variant improves the official penalty by only **0.27% (val) / 1.33% (conf)** — the same order as exp1's 0.45% / 1.95%. The embedding quality remains the primary bottleneck.

---

## 2. Extraction & Validation

### Artifacts (all in gitignored `cache/`)

| File | Description |
|---|---|
| `cache/frozen_val_exp5.npz` | exp5 val embeddings: 1,589 queries × 128, 5,856 gallery × 128 |
| `cache/frozen_confirmation_exp5.npz` | exp5 confirmation: 1,187 queries × 128, same gallery |
| `cache/extraction_metadata_exp5.json` | checkpoint SHA-256, config, shapes, timestamp |
| `cache/exp5_focused_results.json` | all variant metrics + ranking quality for 4 splits |

### Checkpoint identity

| Property | Value |
|---|---|
| Checkpoint | `checkpoints/exp5-resnet18-infonce-800x81/best-epoch=11.ckpt` |
| SHA-256 | `7b917a755f249f78...` |
| Epoch / global step | 11 / 3,456 |
| Config | `default.yaml` + `exp5_resnet18_infonce_800x81.yaml` |
| Backbone | ResNet-18 (ImageNet pretrained), embed_dim=128, BN neck |
| Panorama cache | `panoramas_800x81` (isotropic 0.45°/px) |
| Val split | seed 42, 1,589 panoramas (identical to exp1) |
| Confirmation split | seed 123, 1,187 panoramas, 0 overlap with val (identical to exp1) |
| Gallery | stride 32 px = 160 m, 5,856 positions (identical to exp1) |

### Validation checks (31/31 passed)

- Embedding shapes, dtypes, L2-normalization, no NaN/inf
- Checkpoint/config identity (backbone=resnet18, embed_dim=128, patch_size=64, stride=32)
- Penalty function equivalence vs `src/scoring.py` (max diff 0.0 over 10 test points)
- Read-out equivalence vs `src/localization.py:knn_localize` (max pos diff 0.02 m)
- Metrics equivalence (median/mean/penalty/frac_within_5m/frac_within_100m all match)
- Determinism (bitwise identical on re-encoding and re-evaluation)
- Regression guard trigger/clear/boundary logic

---

## 3. Results

### 3.1 Baseline (soft top-k centroid, k=10, t=0.05)

| Split | Median (m) | Mean (m) | ≤100m | Penalty |
|---|---|---|---|---|
| exp1_val | 2,496.3 | 2,991.2 | 0.0025 | 0.999768 |
| exp1_conf | 2,331.5 | 2,947.2 | 0.0051 | 0.999306 |
| **exp5_val** | **2,005.1** | **2,476.7** | **0.0038** | **0.999620** |
| **exp5_conf** | **1,844.8** | **2,649.6** | **0.0008** | **0.999934** |

exp5 is marginally better on val (penalty 0.99962 vs 0.99977) but marginally worse on conf (0.99993 vs 0.99931). Both are near the maximum penalty of 1.0 — near-chance localization.

### 3.2 Ranking quality (similarity rank of nearest-to-true gallery position)

| Split | Median rank | Mean rank | Recall@1 | Recall@10 | Recall@100 |
|---|---|---|---|---|---|
| exp1_val | 84 | 307 | 0.026 | 0.164 | 0.531 |
| exp1_conf | 17 | 85 | 0.100 | 0.405 | 0.815 |
| **exp5_val** | **66** | **181** | **0.026** | **0.159** | **0.609** |
| **exp5_conf** | **25** | **106** | **0.066** | **0.312** | **0.772** |

exp5_val has a better mean rank (181 vs 307) and recall@100 (0.61 vs 0.53) than exp1_val, but recall@1 is identical (0.026). On the confirmation split, exp1 actually ranks better (median 17 vs 25, recall@1 0.100 vs 0.066). The ranking signal is comparable between the two checkpoints — neither has enough signal for reliable localization.

Note: this ranking metric (nearest gallery position within 160 m of true xy) differs from the pair-recall metric in the queue evidence (exp5 pair recall@1/@5/@10 = 0.109/0.301/0.424). Pair recall measures retrieval of the exact paired patch among val patches; gallery ranking measures localization precision over a dense spatial grid. The pair recall improvement does not translate to gallery localization improvement.

### 3.3 Focused variant evaluation (7 variants × 4 splits)

| Variant | exp5_val penalty | exp5_conf penalty | exp1_val penalty | exp1_conf penalty |
|---|---|---|---|---|
| baseline_k10 | 0.999620 | 0.999934 | 0.999768 | 0.999306 |
| baseline_k5 | 0.999254 | 0.999657 | 0.999027 | 0.997213 |
| baseline_k20 | 0.999561 | 0.998966 | 0.999923 | 0.999658 |
| **top1** | **0.996944** | **0.986616** | 0.995329 | 0.980432 |
| full_softmax | 0.999400 | 0.999616 | 0.998928 | 0.999489 |
| grid_interpolate | 0.997925 | 0.987032 | 0.995538 | 0.979855 |
| density_peak | 0.997766 | 0.987561 | **0.995275** | **0.979789** |

### 3.4 Best variant improvement over baseline

| Split | Best variant | Penalty | Baseline | Improvement |
|---|---|---|---|---|
| exp5_val | top1 | 0.996944 | 0.999620 | **0.27%** |
| exp5_conf | top1 | 0.986616 | 0.999934 | **1.33%** |
| exp1_val | density_peak | 0.995275 | 0.999768 | 0.45% |
| exp1_conf | density_peak | 0.979789 | 0.999306 | 1.95% |

The best improvements are small and consistent with the exp1 overnight sweep findings (best was 0.63%). No variant extracts meaningful signal from either embedding space.

---

## 4. Stop Criterion

The task specified: *"If exp5 is still near chance and variants do not produce a meaningful confirmation improvement, stop rather than launching another broad sweep."*

- exp5 baseline penalty: 0.9996 (val) / 0.9999 (conf) — near the maximum of 1.0 → **near chance**
- Best confirmation improvement: 1.33% (top1) — comparable to exp1's 1.95%, not meaningful → **no meaningful improvement**

**Decision: STOP.** No broad sweep launched. The 180+ variant exp1 sweep does not need to be repeated on exp5.

---

## 5. Comparison with Queue Evidence

| Metric | Queue (stride-8 top-1) | This work (stride-32) |
|---|---|---|
| exp5 median error | 2,145.1 m | 2,420.6 m (top1 val) |
| exp5 mean error | 2,938.5 m | 3,221.2 m (top1 val) |
| exp5 ≤100m | 0.016 | 0.014 (top1 val) |
| exp5 official penalty | 0.9959 | 0.9969 (top1 val) |

Consistent — both stride-8 and stride-32 confirm near-chance localization for exp5. The finer stride-8 gallery marginally improves metrics but does not change the conclusion.

---

## 6. Recommendations

### For new-backbone experiments:
1. **Continue backbone training** — the embedding quality remains the sole bottleneck. The ResNet-18 + 800x81 panorama combination (exp5) does not significantly improve gallery localization over Conv + 200x81 (exp1), despite better pair recall. The pair-recall → gallery-localization gap suggests the model learns to distinguish paired patches from other val patches but cannot generalize to a dense spatial grid.
2. **Full-panorama experiments** (6965×706 native resolution) are worth trying — the 800×81 cache is still a ~8.7× downscale. More horizontal detail may help the ResNet backbone learn discriminative features that transfer to gallery localization.
3. **Consider harder training signal** — the current InfoNCE with in-batch negatives may not provide enough spatial discrimination. Hard negative mining focused on spatially-close-but-wrong patches could help.

### For read-out evolution:
4. **Read-out evolution remains not viable** — confirmed on both exp1 and exp5. Revisit only when a checkpoint achieves gallery recall@1 significantly above chance (e.g., >0.15 at stride 32).
5. **The harness is ready** — `openevolve/eval_exp5_focused.py` can be pointed at any new checkpoint's frozen embeddings for immediate re-baselining.

---

## 7. Resource Usage

| Resource | Usage |
|---|---|
| LLM/API cost | $0 (no LLM calls) |
| Compute | CPU-only, ~15 min total (extraction ~10 min, evaluation ~2 min, validation ~1 min) |
| Peak RAM | ~1.2 GB (extraction), ~0.5 GB (evaluation) — well within the ~3.4 GB free |
| GPU | Not used |
| Live checkout | Read-only, no writes |
| MLFlow | Not touched |

---

## 8. Files Added/Modified This Session

| File | Change |
|---|---|
| `openevolve/extract_embeddings.py` | Generalized: `--config` (layered YAMLs), `--output-suffix`, `--override` |
| `openevolve/validate_baseline.py` | Generalized: `--expected-backbone` instead of hardcoded `conv` |
| `openevolve/eval_exp5_focused.py` | New: focused variant evaluation + ranking quality on 4 splits |
| `docs/exp5-rebaseline-summary.md` | This report |

## 9. Commits

| Commit | Description |
|---|---|
| `a037dc6` | Generalize extraction/validation scripts for multi-checkpoint use |
| (this) | Add exp5 focused evaluation script and re-baseline summary |
