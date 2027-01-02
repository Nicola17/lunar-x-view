# One-time seed-123 confirmation of the trimmed read-out (HOLD remains)

Status: **COMPLETE — CONFIRMATION FAILED (Guard 1)** — 2027-01-02. Branch `dinov3-test-adapter` (draft PR #16).
One-time confirmation scoring of the single frozen candidate selected on seed-42 validation
(`docs/val-readout-family-evaluation.md`, commit b0a1289): **trimmed k=10, τ=0.05, radius=100 m**,
against the top-1 and current soft-centroid (k=10, τ=0.05) reference baselines on the seed-123
confirmation split (1,187 queries, frozen stride-32 embeddings).

**HOLD remains in effect.** The candidate was selected using seed-42 validation only. Confirmation
was previously used to diagnose the soft-centroid bias; this run is **not** used for further
candidate selection or tuning. **No test inference, no test-prediction modification, no GPU, no
training, no pseudo-labeling, no test-label derivation, no submission.**

---

## 1. Scope and candidate freeze (fixed before any confirmation scoring)

- **Split:** seed-123 confirmation only — 1,187 queries, gallery 5,856 positions @ stride 32 px
  (160 m), frozen embeddings `newmodel_frozen_confirmation.npz` (read-only,
  `alternative-approaches/cache/`).
- **Tooling:** read-only PR #10 implementations (`alternative-approaches/cache/pr10/
  readout_optimizer.py`, `readout_baselines.py`), imported without modification.
- **Candidates (frozen):** exactly three read-outs — no geom_median, consensus, dist_decay, or
  any new variant; no parameter changes after seeing results:

| label | family | params | role |
|---|---|---|---|
| `top1` | top1 | `{}` | reference baseline (argmax) |
| `soft_centroid_k10_tau0.05` | soft_centroid | `k=10, tau=0.05` | reference baseline (current default) |
| `trimmed_k10_tau0.05_r100` | trimmed | `k=10, tau=0.05, radius=100.0` | **the single new candidate** |

## 2. Pre-fixed PASS guards (written before scoring; not moved after)

All three guards must pass for the read-out replacement to pass confirmation.

| # | guard | condition |
|---|---|---|
| 1 | Center pull | `abs(trimmed mean paired radial diff) <= 0.25 * abs(soft mean paired radial diff)` **AND** `abs(trimmed inward fraction − top-1 inward fraction) <= 0.10` |
| 2 | Right-15%-x restoration | `trimmed conditional coverage >= 0.40` **AND** `trimmed predicted mass within [0.09, 0.16]` inclusive (true mass 0.123; top-1 ref 0.117; soft 0.014) |
| 3 | Localization | `trimmed official mean penalty <= top-1 official + 0.0005` **AND** `trimmed median error <= 1.10 * top-1 median error` |

Secondary evidence (reported, not gated): frac≤5 m, frac≤100 m, mean error, top-20%-y coverage,
full 4×4 regional error tables.

## 3. Baseline reproduction (required first step)

- **Published `newmodel_conf` baselines reproduced exactly: 53/53 metrics, 0 mismatches**
  (all 6 published variants: top1, baseline_k5/k10/k20, uniform_topk5/10, plus the full ranking
  block; tolerances 1e-9, 1e-6 for `_m` fields). Local error metrics cross-checked against
  `ro.error_metrics`: max abs diff **0.0**.
- **Published spatial-bias reference cross-check: 13/13 references match** — top-1 official
  0.987046 / median 2444.3 m / radial +319.9 m / inward 0.489 / right-15%-x coverage 0.4726 /
  predicted mass 0.117; soft official 0.999106 / median 2109.2 m / radial −1262.0 m / inward
  0.751 / right coverage 0.1164 / predicted mass 0.014; true right-region mass 0.123.

## 4. Aggregate confirmation table (seed-123, n=1,187)

Map center (−5.0, 0.0) m; gallery centroid (−67.5, 12.5) m. Radial diff =
‖pred − center‖ − ‖true − center‖ (negative = pulled inward, positive = pushed outward).

| read-out | official ↓ | median err (m) | mean err (m) | frac ≤5 m | frac ≤100 m | radial mean (m) | radial median (m) | frac inward | cov top-20%-y (n=248) | cov right-15%-x (n=146) | right mass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| top1 (baseline) | 0.987046 | 2444.3 | 3385.2 | 0.000842 | 0.042123 | **+319.9** | +20.3 | 0.489 | 0.7621 | 0.4726 | 0.1171 |
| soft_centroid k=10 τ=0.05 (baseline) | 0.999106 | 2109.2 | 2681.7 | 0.000000 | 0.003370 | **−1262.0** | −1004.7 | 0.751 | 0.6774 | 0.1164 | 0.0143 |
| **trimmed k=10 τ=0.05 r=100 (candidate)** | **0.986980** | 2444.3 | 3382.0 | 0.000842 | 0.041281 | **+317.7** | +20.3 | 0.489 | 0.7661 | 0.4726 | 0.1171 |

## 5. Per-guard PASS/FAIL

### Guard 1 — Center pull: **FAIL**

| check | measured | threshold | result |
|---|---|---|---|
| abs(trimmed radial) / abs(soft radial) | 317.7 / 1262.0 = **0.2518** | ≤ 0.25 | **FAIL** (exceeded by 0.0018, ≈2.2 m) |
| abs(trimmed inward − top-1 inward) | 0.489 − 0.489 = **0.000** | ≤ 0.10 | PASS |

The inward-fraction sub-check passes perfectly (trimmed is identical to top-1: 0.489 vs 0.489).
The radial-ratio sub-check fails by a narrow margin: |+317.7| > 0.25 × |−1262.0| = 315.5.

**Why:** on the confirmation split, **top-1 itself carries a +319.9 m outward radial bias**
(unlike val, where top-1 was ≈ −18 m). The trimmed read-out degenerates to near-top-1 on this
split (radial +317.7 m, median +20.3 m, inward 0.489 — all essentially identical to top-1), so
its absolute radial diff inherits top-1's outward bias. The pre-fixed 0.25 ratio threshold was
calibrated against the soft baseline's −1262 m inward pull, implicitly assuming a debiased
candidate would sit near zero radial diff; on confirmation even the debiased reference (top-1)
sits at +320 m outward, so any top-1-like candidate lands at ratio ≈ 0.25. The center-pull
**mechanism** is unambiguously removed (trimmed +317.7 m vs soft −1262.0 m is a ~1580 m
reduction; inward fraction 0.489 vs 0.751), but the guard as pre-fixed measures absolute radial
magnitude against the soft baseline, not against top-1, and fails on that technicality.

### Guard 2 — Right-15%-x restoration: **PASS**

| check | measured | threshold | result |
|---|---|---|---|
| trimmed conditional coverage | **0.4726** | ≥ 0.40 | PASS |
| trimmed predicted mass | **0.1171** | within [0.09, 0.16] | PASS |

The trimmed read-out fully restores right-region coverage to the top-1 level (0.4726 vs top-1
0.4726, vs soft 0.1164) and predicted mass to 0.1171 (true mass 0.123; top-1 ref 0.117; soft
0.014). The soft centroid's regional starvation is completely eliminated.

### Guard 3 — Localization: **PASS**

| check | measured | threshold | result |
|---|---|---|---|
| trimmed official − top-1 official | 0.986980 − 0.987046 = **−0.000066** | ≤ +0.0005 | PASS |
| trimmed median / top-1 median | 2444.3 / 2444.3 = **1.000** | ≤ 1.10 | PASS |

The trimmed read-out slightly **improves** the official penalty vs top-1 (−0.000066) with
identical median error.

### Overall verdict

**CONFIRMATION FAILED — HOLD remains; read-out tuning on this confirmation split is exhausted.**
Guard 1 fails (radial ratio 0.2518 > 0.25); Guards 2 and 3 pass. Per the pre-fixed rules, no
guard was moved after seeing results and no alternative variant was tried.

## 6. Secondary evidence

- **frac≤5 m:** top-1 0.000842, soft 0.000000, trimmed 0.000842 (matches top-1).
- **frac≤100 m:** top-1 0.042123, soft 0.003370, trimmed 0.041281 (≈ top-1, slightly lower).
- **mean error:** top-1 3385.2 m, soft 2681.7 m, trimmed 3382.0 m (≈ top-1).
- **top-20%-y coverage:** top-1 0.7621, soft 0.6774, trimmed 0.7661 (slightly better than top-1).
- **Full 4×4 regional error tables** are in the aggregate JSON
  (`cache/confirmation_trimmed_readout/aggregate_results.json`, gitignored). The trimmed
  read-out's regional profile closely tracks top-1 in every populated cell; the soft centroid
  shows near-1.0 mean penalty in most cells.

## 7. Interpretation

1. **The trimmed read-out on confirmation is effectively top-1.** Every spatial-bias metric
   (radial mean/median, inward fraction, both regional coverages, predicted masses) is identical
   to top-1 to 3+ decimals. On the 160 m grid with radius=100 m < stride, trimming removes all
   non-top-1 neighbors whose softmax weights would drag the estimate toward the gallery centroid,
   collapsing the read-out to argmax — the same degeneracy observed for consensus and dist_decay
   on val (`docs/val-readout-family-evaluation.md` §4.2). The val-split behavior (trimmed ≈ top-1
   with slight local averaging, radial −20.5 m) did not transfer: on confirmation the local
   averaging vanishes entirely.
2. **The center-pull mechanism is removed but the pre-fixed guard fails on a technicality.**
   The ~1.26 km inward pull of the soft centroid is gone (trimmed +317.7 m vs soft −1262.0 m;
   inward fraction 0.489 vs 0.751). Guard 1 fails only because top-1 itself carries +319.9 m
   outward bias on this split, pushing any top-1-like candidate's absolute radial ratio to
   ≈0.252 against the 0.25 threshold. The guard measured absolute radial magnitude vs the soft
   baseline rather than vs top-1; it was pre-fixed and was not moved.
3. **Right-region restoration is complete** (Guard 2 PASS): coverage 0.4726 and mass 0.1171 match
   top-1 exactly, eliminating the soft centroid's starvation (0.1164 / 0.014).
4. **Localization is not degraded** (Guard 3 PASS): official penalty slightly better than top-1,
   median error identical.
5. **The official penalty remains saturated** (0.9870–0.9991 vs grid floor 0.8059); the
   embedding/matcher remains the primary bottleneck (recall@100 0.803, median rank of true 23) —
   consistent with the prior HOLD finding. Read-out choice moves the official metric by ≤0.012.

## 8. Limitations

1. **One-time confirmation only.** The candidate was selected on seed-42 val; this single
   seed-123 run confirms or refutes it. Confirmation was previously used to diagnose the
   soft-centroid bias, so it is not a pristine holdout; no further candidate selection or tuning
   was performed on it.
2. **Guard 1 sensitivity to top-1's own radial bias.** The pre-fixed 0.25 ratio threshold is
   relative to the soft baseline's radial magnitude. On a split where top-1 itself has
   substantial outward radial bias (+319.9 m here vs −18.4 m on val), any top-1-degenerate
   candidate fails the ratio check regardless of whether the inward-pull mechanism is removed.
   This is a property of the pre-fixed guard definition, reported as measured; the guard was not
   adjusted post-hoc.
3. **Trimmed degenerates to top-1 on the 160 m grid** (radius 100 m < stride 160 m), so this run
   provides no independent evidence about trimmed behavior at other radii; re-parameterization
   would be new tuning, outside the freeze.
4. **Stride-32 frozen-readout metrics only**; not comparable to stride-8 checkpoint evals.
5. **Aggregate outputs only.** No per-query predictions committed; raw arrays remain in
   read-only sources and gitignored `cache/`.
6. **CPU-only, single deterministic run.** No GPU, no training, no pseudo-labeling, no
   test-label derivation, no submission.

## 9. Verification and resources

- **Tests:** 51 new focused synthetic tests in `tests/test_confirmation_trimmed_readout.py`
  (candidate-freeze integrity, all guard pass/fail boundaries including exact-threshold
  inclusivity, overall verdict aggregation, published-reference cross-check, metric
  functions); numpy-only suite (this file + `test_val_readout_family_evaluation.py` +
  `test_val_confirmation_spatial_bias.py`) **121/121 OK**. Pre-existing torch-dependent test
  modules fail to import in this environment (torch not installed) — unchanged by this work.
- **Script:** `scripts/evaluate_confirmation_trimmed_readout.py` (reuses the validated metric
  functions from `scripts/diagnose_val_confirmation_spatial_bias.py`; local error metrics
  cross-checked against PR #10 with max abs diff 0.0; aborts on baseline-reproduction mismatch
  before candidate scoring).
- **Baseline reproduction:** 53/53 published metrics + 13/13 spatial-bias references match (§3).
- **RAM:** 4.71 GiB free at start → 4.68 GiB after scoring → 4.69 GiB at end (gate 3.0 GiB,
  never approached).
- **Device:** CPU only (`CUDA_VISIBLE_DEVICES` cleared), num_workers=0, no GPU use.
- **Outputs:** aggregate-only JSON/Markdown in gitignored `cache/confirmation_trimmed_readout/`
  (not committed). Read-only sources: `alternative-approaches/cache/newmodel_frozen_confirmation.npz`,
  `alternative-approaches/cache/pr10/` — unmodified.
- **Commits:** script + tests, then this document; pushed to draft PR #16
  (`dinov3-test-adapter`). No raw predictions, official JSON, NPZs, images, caches,
  checkpoints, logs, secrets, or MLFlow artifacts committed. Not merged, not marked ready.
  **No change to the official submission JSON; no submission recommendation made.**

## 10. Outcome and next step

**HOLD remains.** The biased-readout replacement did not pass confirmation (Guard 1 FAIL).
Read-out tuning on this confirmation split is exhausted; no further variant was or should be
tried on this split. Any future step — including any test re-inference with a different
read-out — requires coordinator review. The official submission JSON is unchanged.
