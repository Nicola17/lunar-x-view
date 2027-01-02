# Validation-only read-out family evaluation (frozen stride-32 embeddings)

Status: **COMPLETE (validation phase only)** — 2027-01-02. Branch `dinov3-test-adapter` (draft PR #16).
Follow-up to the measured soft-centroid center pull in `docs/test-prediction-diagnostics.md`
Sections 4/6/7 (commit 1be1419): val mean paired radial diff **-1334 m**, 67% of queries
pulled inward. This report determines whether an **existing** PR #10 read-out removes that
measured bias, on the **seed-42 validation split only**, before any confirmation or test work.

**No confirmation-split scoring, no test inference, no test-prediction modification, no
submission was performed in this phase.** Confirmation candidate scoring requires a separate
coordinator review of the table below.

---

## 1. Scope and candidate freeze (fixed before any candidate was scored)

- **Split:** seed-42 validation only — 1,589 queries, gallery 5,856 positions @ stride 32 px
  (160 m), frozen embeddings `newmodel_frozen_val.npz` (read-only,
  `alternative-approaches/cache/`). Query/gallery embeddings (1589×128 / 5856×128, float32,
  L2-normalized), `gallery_pos`/`true_xy` float64.
- **Tooling:** read-only PR #10 implementations (`alternative-approaches/cache/pr10/
  readout_optimizer.py`, `readout_baselines.py`), imported without modification.
- **Candidates (frozen):** the PR #10 read-out families at their **documented default
  configurations**, plus the top-1 and current soft-centroid baselines:

| label | family | params | source of params |
|---|---|---|---|
| `top1` | top1 | `{}` | baseline (argmax) |
| `soft_centroid_k10_tau0.05` | soft_centroid | `k=10, tau=0.05` | current default (`configs/default.yaml` eval.*); published baseline `baseline_k10` |
| `trimmed_k10_tau0.05_r100` | trimmed | `k=10, tau=0.05, radius=100.0` | PR #10 committed test suite |
| `geom_median_k10_tau0.05` | geom_median | `k=10, tau=0.05` | PR #10 committed test suite |
| `consensus_k10_r100` | consensus | `k=10, radius=100.0` | PR #10 committed test suite |
| `dist_decay_k10_tau0.05_s50` | dist_decay | `k=10, tau=0.05, sigma=50.0` | PR #10 committed test suite |

**Documented-default determination (reported per the scope rules):** the only per-family
parameter set documented anywhere in PR #10 is the canonical case table in its committed test
suite (`prototypes/test_readout_optimizer.py`,
`TestReadoutFamilies.test_all_families_finite_and_shaped`, materialized read-only at
`cache/pr10/test_readout_optimizer.py`). The optimizer's `_sample_params` ranges are search
*sampling distributions*, not defaults, and `docs/alternative-approaches.md` documents no
per-family defaults. The determination is therefore **not ambiguous**: one documented
configuration per family exists, it was fixed in `scripts/evaluate_val_readout_families.py`
(`CANDIDATES`) **before any candidate was scored**, and **no variant was omitted**. No
temperature/k/decay/threshold tuning or grid search was performed; no new read-out families
were invented.

- **Metrics distinctness:** all numbers below are **stride-32 frozen-readout** metrics. They
  are not comparable to the earlier stride-8 checkpoint eval
  (`docs/newmodel-backbone-results.md`).

## 2. Baseline reproduction (required first step)

Published `newmodel_val` baselines (`cache/pr10/readout_baselines_newmodel.json`) reproduced
with the validated PR #10 tooling before any candidate evaluation:

- **all_match = True — 53/53 metrics compared, 0 mismatches** (all 6 published variants:
  top1, baseline_k5/k10/k20, uniform_topk5/10, plus the full ranking block; tolerances 1e-9,
  1e-6 for `_m` fields).
- Local error-metrics implementation cross-checked against `ro.error_metrics` on real
  soft-centroid errors: **max abs diff 0.0**.
- Reproduced anchors: top-1 official **0.993709**, median 2350.4 m, frac≤100 m 0.021397;
  soft-centroid k=10 τ=0.05 official **0.999506**, median 2129.7 m, frac≤100 m 0.003147;
  ranking recall@100 0.59597, grid floor 0.80755.

## 3. Aggregate validation table (seed-42 val, n=1,589)

Map center (-5.0, 0.0) m; gallery centroid (-67.5, 12.5) m. Radial diff =
‖pred − center‖ − ‖true − center‖ (negative = pulled inward). Coverage =
P(pred in region | true in region). **right-15%-x has no validation support** (see §5).

| candidate | official ↓ | median err (m) | mean err (m) | frac ≤5 m | frac ≤100 m | radial mean (m) | radial median (m) | frac inward | cov top-20%-y (n=562) | cov right-15%-x |
|---|---|---|---|---|---|---|---|---|---|---|
| top1 (baseline) | 0.993709 | 2350.4 | 3177.4 | 0.000629 | 0.021397 | **-18.4** | +91.4 | 0.456 | 0.7011 | n/a (n_true=0) |
| soft_centroid k=10 τ=0.05 (baseline) | 0.999506 | 2129.7 | 2736.2 | 0.000000 | 0.003147 | **-1334.3** | -680.3 | 0.672 | 0.5712 | n/a (n_true=0) |
| trimmed k=10 τ=0.05 r=100 | **0.993475** | 2342.4 | 3174.6 | 0.000629 | 0.021397 | **-20.5** | +94.4 | 0.456 | **0.7028** | n/a (n_true=0) |
| geom_median k=10 τ=0.05 | 0.997908 | **1817.3** | **2535.0** | 0.000000 | 0.010699 | -630.9 | -198.7 | 0.574 | 0.6940 | n/a (n_true=0) |
| consensus k=10 r=100 | 0.993709 | 2350.4 | 3177.4 | 0.000629 | 0.021397 | -18.4 | +91.4 | 0.456 | 0.7011 | n/a (n_true=0) |
| dist_decay k=10 τ=0.05 σ=50 | 0.993705 | 2350.4 | 3177.4 | 0.000629 | 0.021397 | -18.4 | +91.3 | 0.456 | 0.7011 | n/a (n_true=0) |

Unconditional predicted mass in the right-15%-x region (threshold x > 2784.5 m; coverage
undefined on val but predicted mass is still informative): top1 5.35%, soft-centroid **0.063%**,
trimmed 5.29%, geom_median 1.26%, consensus 5.35%, dist_decay 5.35% — the soft centroid's
regional starvation signature is visible even without true-label support.

## 4. Comparison vs BOTH baselines — is the ~1.3 km center pull reduced?

Center-pull reduction = candidate mean radial diff − baseline mean radial diff
(positive = less inward pull). Official penalty alone is saturated and is **not** the decisive
signal; the radial/coverage signals are.

| candidate | vs soft-centroid: pull reduction | vs soft: Δofficial | vs top-1: pull reduction | vs top-1: Δofficial | vs top-1: Δmedian err |
|---|---|---|---|---|---|
| top1 | **+1315.9 m** | -0.005797 | — | — | — |
| trimmed r=100 | **+1313.8 m** | **-0.006031** | -2.1 m | **-0.000234** | -8.0 m |
| geom_median | +703.4 m | -0.001598 | -612.4 m | +0.004199 | **-533.1 m** |
| consensus r=100 | +1315.9 m | -0.005797 | 0.0 m | +0.000000 | +0.0 m |
| dist_decay σ=50 | +1315.9 m | -0.005801 | +0.0 m | -0.000004 | +0.0 m |

**Findings:**

1. **trimmed (k=10, τ=0.05, radius=100 m) removes the measured center-pull mechanism.**
   Mean paired radial diff -20.5 m vs -1334.3 m for the current soft centroid (reduction
   +1313.8 m, i.e. ~98% of the pull removed); inward fraction 0.456 vs 0.672 — identical to
   top-1. It simultaneously achieves the **best official penalty in the table (0.993475)**,
   equal frac≤100 m (0.021397) and slightly better top-20%-y coverage (0.7028 vs 0.7011) than
   top-1. Mechanism: trimming drops top-k positions farther than 100 m from the initial soft
   centroid; on the 160 m grid this removes the far-flung neighbors whose near-uniform
   softmax weights drag the average toward the gallery centroid, leaving a near-top-1 estimate
   with slight local averaging.
2. **consensus (r=100 m) and dist_decay (σ=50 m) degenerate to top-1 at their documented
   defaults on this grid** — their metrics are identical to top-1 to 4+ decimals. With a 160 m
   grid stride, no other top-k position lies within the 100 m consensus radius of the anchor
   (the densest cluster is the top-1 position alone), and the Gaussian decay
   exp(-½·(160/50)²) ≈ 0.006 reduces every non-top-1 weight to negligible. They "remove" the
   center pull only by collapsing to argmax; they provide no independent debiasing evidence,
   and their documented defaults are mis-scaled for a 160 m grid (radius < stride, σ ≪ stride).
3. **geom_median only partially debiases**: pull reduction +703.4 m (mean radial -630.9 m,
   inward fraction 0.574 — still substantially pulled inward), and while it achieves the best
   median (1817.3 m) and mean (2535.0 m) error, its official penalty (0.997908) and
   frac≤100 m (0.0107) are **worse** than top-1/trimmed — the Weiszfeld median shrinks extreme
   errors but also halves the within-100 m fraction. It trades the saturated official metric
   for robust-error improvements and retains roughly half the center pull.
4. **The official penalty remains saturated for every candidate** (0.9935–0.9995 vs grid floor
   0.8076); read-out choice moves it by ≤0.006. The embedding/matcher remains the primary
   bottleneck (recall@100 0.596; median rank of true 65) — consistent with the prior HOLD
   finding. Read-out replacement fixes the *bias mechanism*, not the *localization quality*.

## 5. Regional coverage support on the validation split

- **top-20%-y** (y > 5913.0 m): 562/1589 true queries (35.4%) — support exists; reported above.
- **right-15%-x** (x > 2784.5 m): **0/1589 true queries** — the val spatial-block holdout
  contains no true labels in this region (val true x range [-3481.8, +947.9] m; the gallery
  does cover it, 732 positions). Conditional coverage is therefore **not computable on val**
  for any candidate and is reported as n/a rather than 0. This region's coverage (where the
  confirmation split measured 11.6% soft-centroid vs 47.3% top-1) **must be evaluated on the
  confirmation split** in the later one-time confirmation phase.

## 6. Recommendations for the one-time confirmation evaluation

1. **Primary candidate: trimmed (k=10, τ=0.05, radius=100 m).** It is the only evaluated
   family that removes the measured ~1.3 km center-pull mechanism (+1313.8 m reduction vs the
   current read-out) while matching top-1 on every other signal and slightly improving the
   official penalty. Recommended for one-time confirmation scoring against both baselines.
2. **Reference baseline: top-1 argmax** (already measured: no center pull, -18.4 m mean radial
   on val) — include it in the confirmation table as the debiased reference.
3. **Secondary (optional): geom_median** — only if the coordinator wants the
   median-error-vs-official-penalty trade-off characterized out-of-sample; it retains ~half
   the center pull on val.
4. **consensus / dist_decay at documented defaults need not be re-scored** on confirmation:
   they are degenerate to top-1 on the 160 m grid (§4.2), so a confirmation run would add no
   information beyond top-1 unless the coordinator specifically wants the degeneracy confirmed
   out-of-sample. Any re-parameterization (e.g. radius > 160 m) would be **new tuning**, outside
   this phase's freeze, and requires separate coordinator authorization.
5. The confirmation table **must** include right-15%-x conditional coverage (no val support,
   §5) and the paired radial bias, per the same metric set used here.

## 7. Limitations

1. **Validation-only.** No confirmation-split scoring was performed; all candidate numbers are
   seed-42 val. Val is a spatial-block holdout with an unrepresented map region (right-15%-x),
   so regional conclusions are incomplete by construction.
2. **One documented default per family; no tuning.** Results characterize the documented
   defaults only. The consensus/dist_decay degeneracy (§4.2) is a property of those defaults on
   the 160 m grid, not of the families in general.
3. **Official penalty saturated.** Differences ≤0.006 in official penalty may not be
   meaningful; the decisive evidence here is the spatial-bias signal set (paired radial diff,
   inward fraction, regional coverage), per the task requirements.
4. **Stride-32 frozen-readout metrics only**; not comparable to stride-8 checkpoint evals.
5. **Aggregate outputs only.** No per-query predictions committed; raw arrays remain in
   read-only sources and gitignored `cache/`.
6. **CPU-only, single deterministic run.** No GPU, no training, no pseudo-labeling, no
   test-label derivation.

## 8. Verification and resources

- **Tests:** 33 new focused synthetic tests in `tests/test_val_readout_family_evaluation.py`
  (candidate freeze integrity, center-pull and regional-coverage calculations, reduction sign
  conventions, comparison deltas, driver error handling); full suite **280/280 OK**
  (`python -m unittest discover -s tests`).
- **Script:** `scripts/evaluate_val_readout_families.py` (reuses the validated metric
  functions from `scripts/diagnose_val_confirmation_spatial_bias.py`; local error metrics
  cross-checked against PR #10 with max abs diff 0.0; aborts on disagreement).
- **Baseline reproduction:** 53/53 metrics match, 0 mismatches (§2).
- **RAM:** 4.85 GiB free at start → 4.83 GiB at end (gate 3.0 GiB, never approached).
- **Device:** CPU only (`CUDA_VISIBLE_DEVICES` cleared), num_workers=0, no GPU use.
- **Outputs:** aggregate-only JSON/Markdown in gitignored `cache/val_readout_family_evaluation/`
  (not committed). Read-only sources: `alternative-approaches/cache/newmodel_frozen_val.npz`,
  `alternative-approaches/cache/pr10/` — unmodified.
- **Commits:** script + tests, then this document; pushed to draft PR #16
  (`dinov3-test-adapter`). No raw predictions, official JSON, NPZs, images, caches,
  checkpoints, logs, secrets, or MLFlow artifacts committed. Not merged, not marked ready.
