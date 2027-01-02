# prototypes/ — CPU-only alternative-approaches prototypes

Lightweight, credential-free prototypes produced for the alternative-approaches
investigation (see `docs/alternative-approaches.md`). Everything runs on CPU
with the project venv; all generated artifacts go to the gitignored `cache/`.
The live checkout `C:/Users/nicol/lunar-x-view/solution` is used strictly
read-only (its `src/` is imported in place; nothing is written there and its
MLFlow database is never touched).

| File | Role |
|---|---|
| `extract_frozen.py` | CPU-only frozen-embedding extraction (generalized from PR #7's `openevolve/extract_embeddings.py`): any checkpoint + config → `cache/<prefix>_frozen_{val,confirmation}.npz` + metadata. Validated by bitwise reproduction of PR #7's exp1 artifacts. |
| `readout_optimizer.py` | Credential-free NumPy optimizer for the kNN read-out: 8 read-out families, oracle-rank diagnostics, grid/oracle ceilings, seeded random + local search, scored with the official penalty (`src/scoring.py`). Pure NumPy + stdlib. |
| `test_readout_optimizer.py` | 11 unit tests: equivalence vs `src/scoring.py` and `src/localization.py`, PR #7 baseline reproduction, determinism, ceiling sanity. |

## Usage

```sh
PY=C:/Users/nicol/lunar-x-view/solution/.venv/Scripts/python.exe

# Tests (from the workspace root)
CUDA_VISIBLE_DEVICES="" $PY -m unittest discover -s prototypes -p "test_*.py" -v

# Freeze a checkpoint's embeddings (CPU-only; CUDA_VISIBLE_DEVICES cleared)
CUDA_VISIBLE_DEVICES="" $PY prototypes/extract_frozen.py \
    --live-repo C:/Users/nicol/lunar-x-view/solution \
    --checkpoint checkpoints/exp1-infonce/best-epoch=12.ckpt \
    --override loss.type=infonce \
    --output-dir cache --prefix exp1 --determinism-check

# Search read-outs against frozen embeddings (seconds on CPU)
$PY prototypes/readout_optimizer.py \
    --val cache/exp1_frozen_val.npz \
    --conf cache/exp1_frozen_confirmation.npz \
    --out cache/readout_search_exp1.json --seed 0 --n-random 400 --n-refine 200
```

Constraints honored: CPU only (device hardcoded, `CUDA_VISIBLE_DEVICES`
cleared), batch ≤ 64, num_workers=0, float32, no network, no credentials, no
writes outside this workspace's `cache/`.
