# openevolve/ — OpenEvolve integration for lunar-x-view read-out evolution

Companion files for [docs/openevolve-integration.md](../docs/openevolve-integration.md).

## Status: Phase 1 baseline complete; overnight read-out sweep done — embeddings near-chance

**Phase 1 (done):** Frozen embeddings extracted from `exp1-infonce/best-epoch=12.ckpt`
(MLFlow run `676048b23a35439f98e052bbf95c36fd`) on CPU. All 31 validation checks
pass. Baseline penalty measured and regression guard verified.

**Overnight sweep (done 2027-01-02):** 180+ read-out variants systematically
evaluated against frozen embeddings. **Key finding: exp1 embeddings are
near-chance for localization** — best variant improves penalty by only 0.63%.
Oracle upper bound is 0.31 but similarity ranking is near-random (median rank
of true match = 247). See `docs/overnight-summary-2027-01-02.md` for full report.

**Smoke evolution (blocked and moot):** OpenEvolve is not installed and no LLM
credentials are configured. More fundamentally, LLM-based read-out evolution
cannot extract signal that isn't in the embeddings. Recommend prioritizing new
backbone training before revisiting read-out evolution.

## Files

| File | Role |
|---|---|
| `initial_program.py` | Marked-code demonstration: the kNN soft top-k centroid read-out (mirrors `src/localization.py: knn_localize`, pure NumPy) inside `EVOLVE-BLOCK-START/END`. Runs a synthetic smoke demo standalone: `python openevolve/initial_program.py`. |
| `evaluator.py` | Evaluator: stage 1 static screen (parse, signature, synthetic smoke) + stage 2 frozen-embedding scoring with the official challenge penalty and a baseline regression guard. Validated against `src/localization.py` and `src/scoring.py`. |
| `config.yaml` | OpenEvolve config template (verified against the official `default_config.yaml`): env-var API key, small population/islands, `enforce_evolve_blocks: true`, process isolation, token budget. |
| `extract_embeddings.py` | Phase-1 frozen-embedding extraction script. Reads the live lunar-x-view checkout read-only; writes `.npz` files to `cache/` (gitignored). CPU-only, batch <= 64, num_workers=0, float32. |
| `validate_baseline.py` | Phase-1 validation + baseline computation. 31 checks: shapes, dtypes, L2-normalization, checkpoint/config identity, penalty equivalence, read-out equivalence, metrics equivalence, determinism, regression guard trigger/clear/boundary. |
| `experiment_harness.py` | Overnight: 11 read-out variants + metric computation for systematic evaluation. |
| `advanced_variants_fast.py` | Overnight: vectorized advanced variants (spatial smoothing, density peak, Bayesian, consensus, graph propagation, reciprocal rank). |
| `run_sweep.py` / `run_fast_sweep.py` | Overnight: sweep runners (171 total evaluations). |
| `oracle_ensemble_analysis.py` | Overnight: oracle upper bounds + ensemble experiments. |
| `validate_confirmation.py` | Overnight: confirmation split validation + learned calibration experiment. |
| `grid_voting.py` | Overnight: grid-based spatial voting variant. |

## Phase-1 results (2027-01-02)

### Frozen artifacts (in `cache/`, gitignored — never commit)

| Artifact | Path | Shapes |
|---|---|---|
| Val split | `cache/frozen_val.npz` | query_emb (1589, 128) float32, gallery_emb (5856, 128) float32, gallery_pos (5856, 2) float64, true_xy (1589, 2) float64 |
| Confirmation split (seed 123) | `cache/frozen_confirmation.npz` | query_emb (1187, 128) float32, same gallery, true_xy (1187, 2) float64 |
| Metadata | `cache/extraction_metadata.json` | checkpoint sha256, config, shapes, timestamp |

Checkpoint: `C:\Users\nicol\lunar-x-view\solution\checkpoints\exp1-infonce\best-epoch=12.ckpt`
(sha256 `f8ef7bcdd70ed10e...`, epoch 12, global_step 3744).
Config: `default.yaml` + `loss.type=infonce` (ConvEncoder, embed_dim=128, bn_neck=True).

### Measured baseline (frozen val split, top_k=10, temperature=0.05)

| Metric | Value |
|---|---|
| official_score_mean (penalty) | **0.99976792** |
| combined_score (1 - penalty) | 0.00023208 |
| median_error_m | 2496.34 m |
| mean_error_m | 2991.22 m |
| p90_error_m | 6253.43 m |
| frac_within_5m | 0.000000 |
| frac_within_100m | 0.002517 |

Confirmation split (seed 123, 1187 queries, 0 overlap with val):
official_score_mean = 0.99930643, median_error_m = 2331.47 m.

**The exp1 checkpoint localizes near chance level** (penalty ~0.9998 out of max
1.0). This is consistent with its MLFlow metrics (recall@1 ~0.10). The frozen
baseline gives evolution substantial room to improve — any candidate that
reduces the mean penalty below 0.9998 is a win.

### Regression guard

Baseline penalty for evolution runs:
```
LUNAR_XVIEW_EVOLVE_BASELINE_PENALTY=0.99976792
LUNAR_XVIEW_EVOLVE_EMBEDDINGS=<workspace>/cache/frozen_val.npz
```

Guard verified: clears at 0% regression, triggers at >5% regression (tested
against a synthetic baseline of 0.5 since the real baseline is near the 1.0
ceiling), provides an error artifact, and clears at exactly the +5% boundary
(strict `>` comparison).

### Validation checks (31/31 passed)

Shapes/dtypes, L2-normalization, NaN/inf checks, checkpoint sha256 + config
identity, penalty function equivalence (max diff 0.0 vs `src/scoring.py`),
read-out equivalence (max diff 1.76e-2 m vs `src/localization.py: knn_localize`,
within float32/float64 tolerance), metrics equivalence, evaluator determinism,
regression guard trigger/clear/boundary.

## Running the extraction and validation

```sh
# From the openevolve-integration workspace:
PY=/c/Users/nicol/lunar-x-view/solution/.venv/Scripts/python.exe

# Extract frozen embeddings (CPU-only, ~2 min)
$PY openevolve/extract_embeddings.py \
    --live-repo /c/Users/nicol/lunar-x-view/solution \
    --checkpoint checkpoints/exp1-infonce/best-epoch=12.ckpt \
    --output-dir cache --batch-size 64 --determinism-check

# Validate + compute baseline
$PY openevolve/validate_baseline.py \
    --live-repo /c/Users/nicol/lunar-x-view/solution \
    --embeddings cache/frozen_val.npz \
    --metadata cache/extraction_metadata.json
```

## Overnight read-out sweep results (2027-01-02)

180+ variants evaluated. Full report: `docs/overnight-summary-2027-01-02.md`.

### Best variants (val split, sorted by penalty)

| Rank | Variant | Penalty | Median | vs Baseline |
|---|---|---|---|---|
| 1 | density_peak (k=100, bw=320) | 0.993501 | 2759m | **-0.63%** |
| 2 | kernel_density (bw=320, t=0.1) | 0.994388 | 2837m | -0.54% |
| 3 | bayesian (k=100, σ=320) | 0.994800 | 2852m | -0.50% |
| 4 | spatial_consensus (k=50, r=160) | 0.994926 | 2847m | -0.48% |
| 5 | grid_interpolate (k=4, t=0.2) | 0.994993 | 2849m | -0.48% |
| — | **baseline (k=10, t=0.05)** | **0.999768** | **2496m** | — |

### Oracle upper bounds

| Strategy | Penalty | Median |
|---|---|---|
| Mean of 50 nearest gallery (oracle) | 0.3051 | 16.7m |
| Mean of 10 nearest gallery (oracle) | 0.3707 | 20.1m |
| Nearest gallery (oracle) | 0.8076 | 64.8m |

### Why read-out evolution can't help exp1

- Similarity ranking is near-random: median rank of true match = **247** (of 5856)
- Top-1 accuracy: **1.6%**, top-10: 9.5%, top-100: 35.3%
- Learned calibration (ridge regression on 19 features) fails: penalty ~0.999
- Ensembles don't help: best ensemble = 0.9947
- Grid voting, spatial smoothing, graph propagation all near-chance

**Conclusion:** The exp1-infonce backbone does not produce embeddings with
sufficient geographic signal. Read-out evolution becomes viable only after a
new backbone is trained with significantly better recall@1.
