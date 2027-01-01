# openevolve/ — minimal OpenEvolve integration example (investigation only)

Companion files for [docs/openevolve-integration.md](../docs/openevolve-integration.md),
which proposes how OpenEvolve could iterate on the lunar-x-view localization
problem. **This is a statically validated example, not a runnable experiment**:
no training, evolution runs, or API calls have been made, and no data or
credentials are included.

| File | Role |
|---|---|
| `initial_program.py` | Marked-code demonstration: the kNN soft top-k centroid read-out (mirrors `src/localization.py: knn_localize`, pure NumPy) inside `EVOLVE-BLOCK-START/END`. Runs a synthetic smoke demo standalone: `python openevolve/initial_program.py`. |
| `evaluator.py` | Evaluator stub: stage 1 static screen (parse, signature, synthetic smoke) + stage 2 frozen-embedding scoring with the official challenge penalty and a baseline regression guard. Stage 2 needs a phase-1 `.npz` setup that does not exist yet. |
| `config.yaml` | OpenEvolve config template (verified against the official `default_config.yaml`): env-var API key, small population/islands, `enforce_evolve_blocks: true`, process isolation, token budget. |

Do not run `openevolve-run` against these files until the phase-1 setup in
the docs exists (frozen embeddings under `cache/`, baseline penalty env var,
LLM API key in the environment). See the docs for the phased adoption plan.
