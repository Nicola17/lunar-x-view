# OpenEvolve integration proposal — iterative localization improvement

Date: 2027-01-01 · Updated: 2027-01-02 · Status: phase-1 baseline complete;
smoke evolution blocked (no OpenEvolve install / no LLM credentials) · No
training runs or paid API calls have been made.

## 1. Summary and recommendation

[OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve) is an
open-source evolutionary coding agent (AlphaEvolve-style): an LLM mutates a
marked block of a program, an automatic evaluator scores each candidate, and
MAP-Elites + island populations keep a diverse archive of candidates. It fits
any problem "you can score" automatically and cheaply.

**Recommendation: start small — evolve only the kNN localization read-out**
(`src/localization.py: knn_localize`, the soft top-k centroid), scored against
**frozen embeddings** precomputed once from a reference checkpoint on the
existing spatially-blocked validation split. Each candidate evaluation is then
a pure NumPy computation taking seconds on CPU, directly optimizing the
official challenge metric, with zero impact on model weights or checkpoints.
Do **not** evolve the training system (losses, augmentations, architecture):
every candidate would cost a full training run, which is the opposite of what
OpenEvolve is built for. Hyperparameter search stays with the existing
`scripts/sweep.py`; OpenEvolve evolves *code logic*, not YAML values.

A minimal, statically validated example ships in [`openevolve/`](../openevolve/README.md):
`initial_program.py` (marked-code demonstration), `evaluator.py` (evaluator
stub), `config.yaml` (config template). It is inert until the phase-1 setup
below exists.

## 2. Verified OpenEvolve requirements (official docs, checked 2027-01-01)

Sources: [README](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/README.md),
[docs/configuration.md](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/docs/configuration.md),
[docs/how-it-works.md](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/docs/how-it-works.md),
[docs/llm-providers.md](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/docs/llm-providers.md),
[configs/default_config.yaml](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/configs/default_config.yaml),
[examples/function_minimization](https://github.com/algorithmicsuperintelligence/openevolve/tree/main/examples/function_minimization/).

| Requirement | Verified fact |
|---|---|
| **Initial program** | A Python file passed to `openevolve-run <initial_program.py> <evaluator.py> --config <config.yaml>`. The code to evolve is wrapped in `# EVOLVE-BLOCK-START` / `# EVOLVE-BLOCK-END` comment markers; everything outside stays fixed. With `enforce_evolve_blocks: true`, LLM edits outside the markers are reverted. Library use (`run_evolution` / `evolve_function`) requires an `if __name__ == "__main__":` guard (workers use the `spawn` start method on all OSes). |
| **Evaluator** | A Python file defining `evaluate(program_path)` returning a metrics dict or `EvaluationResult(metrics=..., artifacts=...)` (`openevolve.evaluation_result`). Fitness uses `combined_score` when present, otherwise the average of numeric metrics excluding `database.feature_dimensions`. Optional `evaluate_stage1`/`evaluate_stage2` + `evaluator.cascade_thresholds` screen cheaply before expensive stages. Extra kwargs are forwarded from `evaluator.evaluator_args` (or `--evaluator-args` JSON) only for parameters the signature accepts — unknown keys fail fast at startup. `evaluator.timeout`, `isolation: "process"`, `memory_limit_mb`, `parallel_evaluations` bound runaway candidates. |
| **Configuration** | YAML; every option with defaults in `configs/default_config.yaml`. Key knobs: `max_iterations`, `max_total_tokens` (soft run-level budget), `checkpoint_interval`, `random_seed` (default 42, all components seeded), `diff_based_evolution`, `max_code_length`, `llm.models` (weighted ensemble), `llm.api_base`, `llm.api_key`, `prompt.system_message` / `template_dir`, `database.*` (below), `evaluator.*`. Custom top-level keys are dropped silently — per-run evaluator settings belong in `evaluator.evaluator_args`. |
| **EVOLVE-BLOCK** | Markers are plain comments; the text between them is the mutable region. The official examples wrap a whole function; the block may also sit inside a function. Keep the block small and the interface (signature) enforced by the evaluator. |
| **Population** | MAP-Elites quality-diversity archive over `database.feature_dimensions` (built-ins: `complexity`, `diversity`; custom metrics returned by the evaluator can be added) with `feature_bins`; island model (`num_islands`, `migration_interval`, `migration_rate`, ring topology) with elite/exploration/exploitation selection ratios; optional `PopulationStrategy` hooks. |
| **Feedback** | Artifact side-channel: evaluator `artifacts` (strings, e.g. errors/tracebacks) are rendered into the next generation's prompt (`prompt.include_artifacts`, 20 KB cap, security filter on). Optional LLM judge (`evaluator.use_llm_feedback`) blends judge scores 70/30 with the evaluator score. `evolution_trace` (jsonl) logs iterations for audit. |
| **Secrets** | `llm.api_key` defaults to the `OPENAI_API_KEY` env var; the `${VAR}` syntax names another variable (e.g. `api_key: ${GEMINI_API_KEY}`). Any OpenAI-compatible endpoint works; local Ollama/vLLM and CLI providers (Claude Code, Copilot, Codex) need no key. |

Official evaluator-security practice worth copying (from the official
function-minimization example, referencing openevolve issue #514): **never
trust candidate-reported scores** — the evaluator recomputes the objective
from the candidate's returned outputs.

## 3. This repository: what exists to build on

- **Task**: cross-view geolocalization — match ground panoramas to an orbital
  map (5 m/px) and predict (x, y) in meters. Official score: gated exponential
  penalty per panorama, 0 within 5 m, 1 beyond 100 m (`src/scoring.py`).
- **Model**: two towers (panorama + map patch) into a shared L2-normalized
  embedding space; triplet / InfoNCE / VAE losses; PyTorch Lightning + MLFlow;
  YAML configs (`configs/default.yaml` base + layers + dotlist overrides).
- **Data splits**: spatially-blocked train/val split — held-out grid cells
  (`val_fraction: 0.15`, `grid: 8`, `seed: 42`, `src/pair_dataset.py:
  spatial_block_split`) — mimics the train→test region shift. Data lives
  outside git (`LUNAR_XVIEW_DATA_ROOT`).
- **Validation metrics** (shared by training and `scripts/evaluate.py`):
  - part 1, pair retrieval + embedding health (`src/triplet_module.py`):
    recall@1/5/10, median rank, geographic top-1 error (median/mean/p90,
    frac within 5 m / 100 m), pos/hardest-negative similarity, participation
    ratios, off-diagonal cosine;
  - part 2, the real localization workflow (`src/evaluate.py` +
    `src/localization.py`): precomputed map-patch **gallery** over a position
    grid (default stride 32 px = 160 m, patch 64 px = 320 m), **kNN with soft
    top-k centroid** read-out (`top_k: 10`, `temperature: 0.05`), scored in
    meters with the official penalty → `loc/soft_*` and `loc/top1_*` metrics
    (median/mean/p90/max error, frac within 5/100 m, `official_score_mean`).
- **Entry points**: `scripts/train.py`, `scripts/evaluate.py` (standalone
  two-part validation of any checkpoint), `scripts/sweep.py` (grid/random
  hyperparameter sweeps), `scripts/convert_panoramas.py`.
- **Experiment conventions**: layered YAML configs per experiment
  (`configs/exp4_*.yaml`, `configs/exp5_*.yaml`), MLFlow local sqlite store,
  seeds fixed (`seed: 42`), checkpoints gitignored, measured hardware
  constraints (8 GB RAM laptop; CPU/MPS; GPU machine for real runs).

## 4. Candidate evolution targets

| Target | Code | Eval cost per candidate | Verdict |
|---|---|---|---|
| **kNN read-out** (soft top-k centroid: weighting, adaptive k, outlier trimming, sub-grid refinement) | `src/localization.py: knn_localize` | **Seconds on CPU** against frozen embeddings | **First target (recommended)** |
| Gallery construction / patch sampling (stride, multi-scale patches, region choice) | `src/localization.py: MapGallery` | Minutes on CPU (gallery rebuild), frozen encoders | Phase 2 |
| Loss computation, augmentation policy, hard-negative mining, encoder tweaks | `src/triplet_module.py`, `src/augmentations.py`, `src/pair_dataset.py`, `src/encoders.py` | **One training run each** (GPU hours) | Not initially; phase 3 only with strict budgets |
| Hyperparameters (lr, margin, temperature, …) | `configs/*.yaml` | via `scripts/sweep.py` | Keep in sweeps — OpenEvolve evolves code, not YAML |

Why the read-out first: it is a pure function over embeddings, the repo
already has the exact scoring code (`src/scoring.py`,
`src/localization.py: localization_metrics`), the official metric is directly
optimizable, and no checkpoint or architecture is touched.

## 5. Concrete evaluator contract (phase 1)

**Frozen evaluation set (prepared once, outside git):** from a reference
checkpoint (e.g. the best exp4/exp5 run), precompute on the spatially-blocked
val split: `query_emb` (Q,D normalized pano embeddings), `gallery_emb`
(N,D normalized patch embeddings over the standard grid), `gallery_pos`
(N,2 meters), `true_xy` (Q,2 meters). Store as one `.npz` under `cache/`
(gitignored; note `*.npz` is not currently in `.gitignore` — `cache/` is).
Record the checkpoint path/hash and config in MLFlow tags.

**Candidate contract:** a program file exposing
`localize(query_emb, gallery_emb, gallery_pos, top_k, temperature) -> (Q, 2)`
positions in meters (see `openevolve/initial_program.py`).

**Stage 1 — static screen (no data):** file parses (AST); `localize` exists
with the required signature; seeded synthetic smoke run returns a finite
`(Q, 2)` array. Failure → `combined_score = 0.0` + error artifact (feeds the
next LLM prompt).

**Stage 2 — frozen-embedding score:** run the candidate read-out; recompute
every metric from the returned positions only (never trust candidate-reported
values): median/mean/p90 error, frac within 5 m / 100 m, `official_score_mean`
(mean official penalty, via the same gated exponential as `src/scoring.py`).
`combined_score = 1 − official_score_mean` (higher is better, in [0,1]).

**Held-out data:** queries come from the spatially-blocked val split (held-out
grid cells, seed 42) — the same protocol as training validation. Additionally
reserve a **confirmation split** (same blocking, different seed) that evolution
never sees; only adopted winners are checked against it (guards against
adaptive overfitting to the val split, §7).

The stub in `openevolve/evaluator.py` implements exactly this contract; stage 2
is inert until the `.npz` exists (path via `evaluator_args.embeddings_path`,
`--evaluator-args`, or `LUNAR_XVIEW_EVOLVE_EMBEDDINGS`).

## 6. Baseline and regression guards

- **Baseline:** the current `knn_localize` soft centroid (`top_k=10`,
  `temperature=0.05`) scored on the same frozen set → `official_score_mean`
  baseline, passed to the evaluator via `LUNAR_XVIEW_EVOLVE_BASELINE_PENALTY`.
- **Regression guard:** a candidate whose mean penalty exceeds baseline ×
  (1 + `regression_tolerance`, default 5%) scores `combined_score = 0.0` with
  an explanatory artifact (implemented in the stub).
- **Scope guard:** `enforce_evolve_blocks: true` — only the marked read-out
  block can change; signature enforced in stage 1; `max_code_length` caps
  bloat; `diff_based_evolution: true` keeps edits reviewable.
- **Runtime guards:** `evaluator.timeout`, `isolation: "process"`,
  `memory_limit_mb` (crash/timeout containment — the docs stress this is
  **not a sandbox**: candidate code sees your files, network, and env keys).
- **Adoption guard:** no evolved code enters `src/` without a normal PR,
  human review, tests, and a confirmation-split win (§8).

## 7. Compute, data, and LLM requirements

- **One-time (phase 1 setup):** a reference checkpoint + data access to
  precompute the frozen `.npz` (gallery build dominates; minutes on GPU,
  longer on CPU; can be subset with `eval.gallery_max_positions` /
  `gallery_region_px`). A few MB of embeddings; stored under `cache/`, never
  committed. No datasets, checkpoints, logs, or MLFlow artifacts are committed.
- **Per candidate:** CPU-only, seconds (one Q×N similarity matrix + top-k +
  weighted sum, chunked). `parallel_evaluations: 2` is plenty on a laptop.
- **LLM:** any OpenAI-compatible API (the examples default to Gemini via
  `OPENAI_API_KEY`), a local Ollama/vLLM server, or keyless CLI providers.
  Cost control: `max_iterations: 100`, `max_total_tokens: 200000` (soft),
  small `population_size: 50`, `num_islands: 3` — all in the template config.
- **Tracking:** run evolution in a separate MLFlow experiment
  (e.g. `lunar-xview-openevolve`) so evolution runs never pollute training
  runs; log the OpenEvolve version, config hash, frozen-set hash, and
  baseline score per run.

## 8. Secret handling

- API keys **only** via environment variables: `OPENAI_API_KEY` (OpenEvolve
  default) or an explicit `${VAR}` reference in `config.yaml`
  (e.g. `api_key: ${GEMINI_API_KEY}`). Never hardcode keys in config,
  evaluator, or docs. `.env` is already gitignored.
- Do **not** pass secrets through `evaluator_args` — they are logged.
  `database.log_prompts: true` (default) stores prompts/responses, and
  evaluator artifacts are rendered into prompts: keep artifacts free of
  secrets and credentials (the default `artifact_security_filter` helps but
  is not a guarantee).
- Candidate code runs with your environment (process isolation is not a
  sandbox): evolve only small, trusted-scope blocks, and consider a container
  if the evolved scope ever widens.
- This PR contains no credentials; the config template reads keys from the
  environment only.

## 9. Risks

- **Checkpoint compatibility:** read-out evolution touches no weights — all
  existing checkpoints stay valid, and `scripts/evaluate.py` behavior is
  unchanged until an adopted winner is merged via PR. If evolution ever
  reaches the encoders, checkpoint architecture must match the config used at
  evaluation (the repo already requires passing the training config to
  `scripts/evaluate.py`); keep EVOLVE-BLOCKs scoped per file and review
  adopted code before it lands in `src/`.
- **Reproducibility:** OpenEvolve seeds every component (`random_seed: 42`)
  and checkpoints runs, but LLM sampling is provider-dependent (e.g. the
  Responses API accepts no `seed`), so exact candidate streams are not
  guaranteed across providers. The **evaluator** is fully deterministic given
  the frozen `.npz` + seeds. Mitigations: record version/config/hashes in
  MLFlow, enable `evolution_trace` (jsonl) for audit, keep the repo's own
  seeding conventions untouched.
- **Adaptive overfitting:** evolution sees val-split metrics every iteration
  and can overfit the split. Mitigations: confirmation split never shown to
  evolution, regression guard vs baseline, human review of winners, and
  re-validation through the standard `scripts/evaluate.py` workflow before
  adoption.
- **Evaluator gaming:** candidates could hardcode positions or inflate
  self-reported scores. Mitigations: metrics recomputed from returned
  positions only (official example practice, openevolve#514), signature and
  finiteness checks, code review of top candidates, `max_code_length`.
- **Cost creep:** scope expansion to training-in-the-loop targets multiplies
  cost per candidate by orders of magnitude; phase gates (§10) and token
  budgets exist precisely to prevent this.
- **Experiment hygiene:** evolution runs write checkpoints/logs/traces — keep
  them in gitignored locations (`checkpoints/`, `cache/`, `logs/` are already
  ignored) and out of the training MLFlow experiment.

## 10. Phased adoption plan

- **Phase 0 — this PR (done here):** investigation + minimal example
  (`openevolve/initial_program.py`, `evaluator.py`, `config.yaml`), validated
  statically only (compile, signature/smoke tests, numeric equivalence of the
  example read-out with `src/localization.py: knn_localize`, config key
  check against the official `default_config.yaml`). No training, no
  evolution, no API calls, no data committed.
- **Phase 1 — read-out evolution (recommended first target):** freeze
  embeddings from a reference checkpoint on the val split (+ confirmation
  split); run OpenEvolve on the marked read-out block (CPU, ~100 iterations,
  token budget); confirm the winner on the confirmation split and through
  `scripts/evaluate.py`; adopt via normal PR with tests if it beats the
  baseline.
- **Phase 2 — gallery/patch-sampling evolution:** same frozen encoders,
  evolve `MapGallery` construction choices (stride, multi-scale); moderate
  per-candidate cost; same guards.
- **Phase 3 — training-in-the-loop (conditional):** only with a dedicated
  GPU and strict budgets, evolve loss/augmentation code with cascade
  screening (cheap proxy stage first); benchmark against `scripts/sweep.py`
  results. Expected to be expensive per candidate — approve explicitly
  before starting.
- Each phase starts only after the previous phase produced a confirmed win.

## 11. Files in this PR

| File | Content |
|---|---|
| `docs/openevolve-integration.md` | This proposal. |
| `openevolve/initial_program.py` | Marked-code demonstration: NumPy soft top-k centroid read-out inside EVOLVE-BLOCK markers + synthetic smoke demo. |
| `openevolve/evaluator.py` | Evaluator: stage-1 static screen, stage-2 frozen-embedding scoring with official penalty + regression guard. Validated against `src/localization.py` and `src/scoring.py`. |
| `openevolve/config.yaml` | OpenEvolve config template (env-var key, small population, enforced blocks, process isolation, token budget). |
| `openevolve/extract_embeddings.py` | Phase-1 frozen-embedding extraction (CPU-only, batch <= 64, num_workers=0, float32). Reads live checkout read-only; writes to `cache/` (gitignored). |
| `openevolve/validate_baseline.py` | Phase-1 validation + baseline computation (31 checks). |
| `openevolve/README.md` | Status, phase-1 results, usage instructions, smoke-evolution blocker. |

No existing source, config, or notebook files are modified.

## 12. Phase-1 results (2027-01-02)

### Frozen embeddings extracted (CPU-only)

Source checkpoint: `exp1-infonce/best-epoch=12.ckpt` (MLFlow run
`676048b23a35439f98e052bbf95c36fd`, sha256 `f8ef7bcdd70ed10e...`, epoch 12,
global_step 3744). Config: `default.yaml` + `loss.type=infonce` (ConvEncoder,
channels [32,64,128,256], embed_dim=128, bn_neck=True, patch_size=64).

| Artifact | Path (gitignored) | Shapes |
|---|---|---|
| Val split (seed 42) | `cache/frozen_val.npz` | query_emb (1589, 128) f32, gallery_emb (5856, 128) f32, gallery_pos (5856, 2) f64, true_xy (1589, 2) f64 |
| Confirmation split (seed 123) | `cache/frozen_confirmation.npz` | query_emb (1187, 128) f32, same gallery, true_xy (1187, 2) f64 |
| Metadata | `cache/extraction_metadata.json` | checkpoint sha256, resolved config, shapes, timestamp |

Confirmation split has **0 overlap** with the val split. Extraction constraints
honored: CPU-only, batch_size=64, num_workers=0, float32. Determinism verified
(bitwise-identical re-encoding). No writes to the live checkout; no MLFlow
logging.

### Measured baseline (frozen val split, top_k=10, temperature=0.05)

| Metric | Val split | Confirmation split |
|---|---|---|
| official_score_mean (penalty, lower better) | **0.99976792** | 0.99930643 |
| combined_score (1 - penalty) | 0.00023208 | 0.00069357 |
| median_error_m | 2496.34 m | 2331.47 m |
| mean_error_m | 2991.22 m | 2947.21 m |
| p90_error_m | 6253.43 m | 6109.33 m |
| frac_within_5m | 0.000000 | 0.000000 |
| frac_within_100m | 0.002517 | 0.005055 |

**The exp1 checkpoint localizes near chance level** (penalty ~0.9998 of max
1.0), consistent with its recall@1 ~0.10. This gives evolution substantial
room: any candidate reducing mean penalty below 0.9998 is an improvement.

### Validation: 31/31 checks passed

- Embedding shapes, dtypes (float32), L2-normalization (max deviation 1.8e-7),
  no NaN/inf
- Checkpoint/config identity (sha256, backbone=conv, embed_dim=128,
  patch_size=64, stride=32)
- Penalty function equivalence vs `src/scoring.py`: max diff **0.0** over 10
  test points
- Read-out equivalence vs `src/localization.py: knn_localize`: max position
  diff 1.76e-2 m (float32 vs float64 tolerance, well below the 5 m free
  radius); top-1 argmax diff 0.0 m
- Metrics equivalence (median/mean/penalty/frac_within) between evaluator
  stage 2 and `src/localization.py: localization_metrics`
- Evaluator determinism (identical results on re-run)
- Regression guard: clears at 0% regression, triggers at >5% (verified against
  a synthetic baseline of 0.5 since the real baseline ~0.9998 is near the 1.0
  ceiling), provides error artifact, clears at exactly the +5% boundary
  (strict `>`)

### Smoke evolution — BLOCKED

OpenEvolve is **not installed** in the project venv
(`C:\Users\nicol\lunar-x-view\solution\.venv`) and **no LLM provider
credentials** are configured (no `OPENAI_API_KEY`, `GEMINI_API_KEY`,
`ANTHROPIC_API_KEY` in the environment; no `claude`/`codex`/`copilot`/`ollama`
CLI available). Per the task instructions, work stopped after the validated
baseline.

To unblock, the owner needs to provide one of:
1. `pip install openevolve` in the project venv
2. An LLM API key in the environment
3. A local LLM server (Ollama/vLLM) endpoint

No paid API usage was incurred. No secrets were committed.
