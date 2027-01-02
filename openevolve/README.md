# openevolve/ — OpenEvolve integration for lunar-x-view read-out evolution

Companion files for [docs/openevolve-integration.md](../docs/openevolve-integration.md).

## Status: Phase 1 baseline complete, smoke evolution blocked

**Phase 1 (done):** Frozen embeddings extracted from `exp1-infonce/best-epoch=12.ckpt`
(MLFlow run `676048b23a35439f98e052bbf95c36fd`) on CPU. All 31 validation checks
pass. Baseline penalty measured and regression guard verified.

**Smoke evolution (blocked):** OpenEvolve is not installed in the project venv
and no LLM provider credentials are configured in the environment. See
`docs/openevolve-integration.md` §12 for the blocker report.

## Files

| File | Role |
|---|---|
| `initial_program.py` | Marked-code demonstration: the kNN soft top-k centroid read-out (mirrors `src/localization.py: knn_localize`, pure NumPy) inside `EVOLVE-BLOCK-START/END`. Runs a synthetic smoke demo standalone: `python openevolve/initial_program.py`. |
| `evaluator.py` | Evaluator: stage 1 static screen (parse, signature, synthetic smoke) + stage 2 frozen-embedding scoring with the official challenge penalty and a baseline regression guard. Validated against `src/localization.py` and `src/scoring.py`. |
| `config.yaml` | OpenEvolve config template (verified against the official `default_config.yaml`): env-var API key, small population/islands, `enforce_evolve_blocks: true`, process isolation, token budget. |
| `extract_embeddings.py` | Phase-1 frozen-embedding extraction script. Reads the live lunar-x-view checkout read-only; writes `.npz` files to `cache/` (gitignored). CPU-only, batch <= 64, num_workers=0, float32. |
| `validate_baseline.py` | Phase-1 validation + baseline computation. 31 checks: shapes, dtypes, L2-normalization, checkpoint/config identity, penalty equivalence, read-out equivalence, metrics equivalence, determinism, regression guard trigger/clear/boundary. |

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

## Smoke evolution — BLOCKED

To unblock, the owner needs to provide one of:
1. Install OpenEvolve: `<venv>/Scripts/python.exe -m pip install openevolve`
2. An LLM API key in the environment (e.g. `OPENAI_API_KEY` or `GEMINI_API_KEY`)
3. A local LLM server (Ollama/vLLM) endpoint

Then a minimal smoke run would be:
```sh
$PY -m openevolve.cli openevolve/initial_program.py openevolve/evaluator.py \
    --config openevolve/config.yaml --iterations 1
```
(with `max_iterations: 1` and a tiny population override for the smoke test.)
