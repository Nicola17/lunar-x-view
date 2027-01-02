# 1600x162 Controlled Ablation — Execution Preparation

**Status: NOT READY** — pending independent re-review and owner slot/RAM authorization.

**Branch:** `newmodel-1600x162-fixes` (derived from `Nicola17/newmodel-backbone` @ `72f284d`)
**Date:** 2027-01-02
**Scope:** CPU-only preparation. No training, no full cache build, no GPU work.

---

## 1. Branch Decision

**Execution target: `newmodel-1600x162-fixes`** (this branch), derived from
`Nicola17/newmodel-backbone` @ `72f284d`.

**Rationale (coordinator decision):** `Nicola17/newmodel-backbone` preserves the
executed 800x81 baseline's critical evaluation infrastructure that
`dinov3-test-adapter` has removed:

| Capability | newmodel-backbone | dinov3-test-adapter |
|---|---|---|
| BEST-checkpoint post-training eval | YES (`load_model_from_checkpoint` before `run_evaluation`) | NO (evaluates final weights) |
| EMA support (`src/ema.py`, `ema_decay`) | YES | NO (removed) |
| `--device auto\|cpu\|cuda\|mps` eval flag | YES | NO (CPU-only) |
| `--ema` eval flag | YES | NO (removed) |

**Do NOT use `dinov3-test-adapter` for this training run.**

---

## 2. Review Findings — Resolution Status

Reference: independent review at
`C:/Users/nicol/.vibe/logs/session/unified/01a2d4c8-4226-713f-bbc2-7e3739c198b1/scratchpad/review-findings-1600x162.md`

| # | Finding | Severity | Resolution |
|---|---|---|---|
| 1 | Best-checkpoint eval removed on dinov3-test-adapter | CRITICAL | **RESOLVED** — using newmodel-backbone derivative which has it; regression-tested in `tests/test_eval_protocol_1600x162.py` |
| 2 | Gradient accumulation not implementable on either branch | CRITICAL | **RESOLVED** — `trainer.accumulate_grad_batches` added to `default.yaml` + `train.py`; tested in `tests/test_grad_accumulation.py` |
| 3 | Cache would build in live read-only data root | CRITICAL | **RESOLVED** — workspace-local overlay at `cache/data-root/` with junctions; preflight in `scripts/preflight_1600x162.py` |
| 4 | Branch divergence requires explicit decision | HIGH | **RESOLVED** — coordinator decision: newmodel-backbone derivative (see §1) |
| 5 | Misleading config comment ("EMA off, inherited") | HIGH | **RESOLVED** — new config has explicit `ema_decay: 0.0` with corrected comment |
| 6 | `--device` support removed on dinov3-test-adapter | MEDIUM | **RESOLVED** — not using that branch; `--device` verified present via `tests/test_eval_protocol_1600x162.py` |
| 7 | `src/pano_cache.py` missing on newmodel-backbone | MEDIUM | **RESOLVED** — ported from full-panorama-challenge @ 3785c17 with provenance; verified byte-identical to `convert_panoramas.py` |

---

## 3. Changes Made on This Branch

### 3.1 Gradient Accumulation (`trainer.accumulate_grad_batches`)

- **`configs/default.yaml`**: added `trainer.accumulate_grad_batches: 1` with
  documentation of effective-batch semantics
- **`scripts/train.py`**: passes `accumulate_grad_batches` to `pl.Trainer`;
  prints effective batch when > 1
- **`tests/test_grad_accumulation.py`**: 9 tests covering default=1, CLI/config
  override reaching Trainer, and effective-batch documentation
  (batch 16 + accum 2 = effective 32)

**Gate-1 fallback now implementable:** `data.batch_size=16 trainer.accumulate_grad_batches=2`
preserves effective batch 32.

### 3.2 Controlled Config (`configs/newmodel_resnet18_infonce_1600x162.yaml`)

- Explicit `trainer.ema_decay: 0.0` (not inherited/commented)
- Explicit `trainer.accumulate_grad_batches: 1`
- Corrected header comments (no misleading "inherited EMA" claim)
- **`tests/test_1600x162_config.py`**: 13 tests proving the resolved-config diff
  vs `newmodel_resnet18_infonce_800x81_lr5e4.yaml` shows ONLY
  `data.pano_dirname: panoramas_800x81 -> panoramas_1600x162` as a model/data
  change (plus allowed run-metadata and documentation-shape diffs)

### 3.3 Cache Conversion (`src/pano_cache.py` + `tests/test_pano_cache.py`)

- Ported from `full-panorama-challenge` @ `3785c17` (PR #16 line) with
  provenance header
- **Verified byte-identical** to this branch's `scripts/convert_panoramas.py`
  at 200x81, 800x81, and 1600x162 on synthetic 6965x706 input (SHA-256 match)
- 21 tests in `tests/test_pano_cache.py`

### 3.4 Data-Root Overlay (`scripts/preflight_1600x162.py` + `tests/test_preflight_1600x162.py`)

- Creates `cache/data-root/train_extracted/train/` with:
  - `labels.csv` — copied (symlink privilege unavailable; small file)
  - `map/` — junction to live read-only root
  - `panoramas_200x81/` — junction to live read-only root
  - `panoramas_800x81/` — junction to live read-only root
  - `panoramas_1600x162/` — **real workspace-local directory** (output target)
- Preflight verifies: all inputs resolve, output dir is workspace-local and
  NOT under `C:/Users/nicol/lunar-x-view` or Synology
- Usage: `set LUNAR_XVIEW_DATA_ROOT=C:/Users/nicol/orca/workspaces/solution/alternative-approaches/cache/data-root`
- 12 tests in `tests/test_preflight_1600x162.py`

### 3.5 Evaluation Protocol Verification (`tests/test_eval_protocol_1600x162.py`)

- 22 tests confirming: BEST-checkpoint load before post-training eval,
  `--device auto|cpu|cuda|mps` support, `--ema` flag, `resolve_device`
  behavior, `load_model_from_checkpoint` online-vs-EMA, and the controlled
  config's eval protocol (EMA off, stride 32, monitor `val/median_error_m`)

---

## 4. Resolved-Config Diff Evidence

After resolving both configs through this branch's config system
(`default.yaml` base + layer), the diff between
`newmodel_resnet18_infonce_800x81_lr5e4.yaml` and
`newmodel_resnet18_infonce_1600x162.yaml` is:

| Key | 800x81 baseline | 1600x162 controlled | Category |
|---|---|---|---|
| `data.pano_dirname` | `panoramas_800x81` | `panoramas_1600x162` | **THE controlled change** |
| `model.pano.input_hw` | `[81, 800]` | `[162, 1600]` | documentation-only (ResNet fully conv + GAP) |
| `run.name` | `...-800x81-lr5e4` | `...-1600x162` | run metadata |
| `run.tags.*` | (various) | (various) | run metadata |
| `trainer.ema_decay` | (inherited 0.0) | explicit `0.0` | behavior-preserving (same value) |
| `trainer.accumulate_grad_batches` | (inherited 1) | explicit `1` | behavior-preserving (same value) |

**Everything else is identical:** patch 64, hard negatives 4 @ [400,1000] m,
ResNet-18 + ImageNet + imagenet_norm, embed_dim 128, BN neck, InfoNCE
symmetric tau=0.07, batch 32, num_workers 2, lr 5e-4 cosine, weight_decay
1e-4, 30 epochs, seed 42, checkpoint monitor `val/median_error_m` (min),
stride-32 gallery, `run_after_training: true`.

Enforced by `tests/test_1600x162_config.py::test_data_pano_dirname_is_the_only_model_data_change`.

---

## 5. Cache-Isolation Preflight Evidence

Preflight run on 2027-01-02:

```
OK: overlay root workspace-local: C:\...\alternative-approaches\cache\data-root
OK: labels.csv accessible (hard link or copy, size matches live)
OK: map -> C:\Users\nicol\lunar-x-view\train_extracted\train\map (junction/symlink to live root)
OK: panoramas_200x81 -> C:\Users\nicol\lunar-x-view\train_extracted\train\panoramas_200x81 (junction/symlink to live root)
OK: panoramas_800x81 -> C:\Users\nicol\lunar-x-view\train_extracted\train\panoramas_800x81 (junction/symlink to live root)
OK: panoramas_1600x162 is workspace-local real dir: C:\...\alternative-approaches\cache\data-root\train_extracted\train\panoramas_1600x162
OK: resolve_data_root -> C:\...\alternative-approaches\cache\data-root (workspace-local)
```

End-to-end verification with `LUNAR_XVIEW_DATA_ROOT` set:
- `data_root` resolves to the overlay (workspace-local)
- `panoramas_1600x162` resolves inside `alternative-approaches`, **NOT** under
  `C:/Users/nicol/lunar-x-view`
- `labels.csv`, `map/`, `panoramas_800x81/` all accessible through the overlay

---

## 6. Exact Later Gate Commands (NOT yet authorized)

All commands assume:
- `LUNAR_XVIEW_DATA_ROOT=C:/Users/nicol/orca/workspaces/solution/alternative-approaches/cache/data-root`
- Project venv: `C:/Users/nicol/lunar-x-view/solution/.venv/Scripts/python.exe`
- Run from `C:/Users/nicol/orca/workspaces/solution/alternative-approaches`

### Gate 0 — Preflight (already done, re-runnable)
```
python scripts/preflight_1600x162.py --check
```

### Gate 1 — GPU memory smoke (batch-32 fp32 forward+backward at 1600x162)
```
# Manual: build model from config, run forward+backward on random (32,1,162,1600) input
# Abort if peak VRAM > 10 GB
# Fallback: data.batch_size=16 trainer.accumulate_grad_batches=2 (effective batch 32)
```

### Gate 2 — RAM gate
```
# Verify free RAM >= 6 GiB before launch; 3 GiB stop guard during run
powershell -NoProfile -Command "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB"
```

### Gate 3 — 1-epoch subset loop smoke
```
set LUNAR_XVIEW_DATA_ROOT=C:/Users/nicol/orca/workspaces/solution/alternative-approaches/cache/data-root
python scripts/train.py --config configs/newmodel_resnet18_infonce_1600x162.yaml \
    trainer.max_epochs=1 data.subset_train=64 data.subset_val=32 data.num_workers=0
```

### Gate 4 — Full 30-epoch run + evaluation protocol
```
set LUNAR_XVIEW_DATA_ROOT=C:/Users/nicol/orca/workspaces/solution/alternative-approaches/cache/data-root
python scripts/train.py --config configs/newmodel_resnet18_infonce_1600x162.yaml
# Post-training eval runs automatically on the BEST checkpoint (run_after_training: true)
# Seed-123 confirmation run required before any conclusion:
python scripts/train.py --config configs/newmodel_resnet18_infonce_1600x162.yaml seed=123
```

### Cache build (before Gate 3, after owner authorization)
```
set LUNAR_XVIEW_DATA_ROOT=C:/Users/nicol/orca/workspaces/solution/alternative-approaches/cache/data-root
python scripts/convert_panoramas.py \
    --input "C:/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/train_extracted/train/panoramas" \
    --output "C:/Users/nicol/orca/workspaces/solution/alternative-approaches/cache/data-root/train_extracted/train/panoramas_1600x162" \
    --max-dim 1600 --aniso 1 --resample box --workers 8
```

---

## 7. Resource Guards

| Guard | Threshold | Action |
|---|---|---|
| Free RAM before launch | >= 6 GiB | Do not launch below |
| Free RAM during run | >= 3 GiB | Stop immediately below |
| GPU VRAM (Gate 1) | <= 10 GB peak | Abort; use batch-16 + accum-2 fallback |
| GPU | RTX 4070 12 GB | 1600x162 batch-32 estimated 3-4 GB (fits with headroom) |

**Current free RAM at preparation time:** ~4.4 GiB (above 3 GiB stop guard,
below 6 GiB launch gate — owner must verify before authorizing a run).

---

## 8. Test Evidence

Full suite on this branch (CPU, `CUDA_VISIBLE_DEVICES` cleared,
`num_workers=0`):

```
Ran 122 tests in 4.009s
OK
```

Breakdown:
- 59 pre-existing tests (regression check — all pass)
- 9 new: `tests/test_grad_accumulation.py`
- 13 new: `tests/test_1600x162_config.py`
- 21 new: `tests/test_pano_cache.py` (ported)
- 12 new: `tests/test_preflight_1600x162.py`
- 22 new: `tests/test_eval_protocol_1600x162.py`
- (some overlap in counting; total new = 63)

---

## 9. Remaining Blockers (NOT READY)

1. **Owner training slot + RAM rule not selected** — the owner has NOT
   authorized a training slot or RAM rule. This task is preparation only.
2. **Free RAM ~4.4 GiB < 6 GiB launch gate** — must be re-checked before any
   run; other processes drive fluctuation.
3. **Full 1600x162 cache not built** — bounded by task scope; ~1.24 GB disk
   needed, ~5-6 min single-threaded build time.
4. **Gate 1 GPU memory smoke not run** — requires GPU access and owner
   authorization.
5. **Independent re-review pending** — this preparation must be independently
   re-reviewed before the owner gate opens.

---

## 10. Suggested Addendum for PR #16 Feasibility Report

> **Addendum (2027-01-02):** The independent pre-training review
> (`review-findings-1600x162.md`) found that the PR #16 feasibility report's
> target branch (`dinov3-test-adapter` @ `3785c17`) has removed critical
> evaluation infrastructure: BEST-checkpoint post-training eval, EMA support,
> and the `--device` flag. Additionally, gradient accumulation was not
> implementable on either branch, and the 1600x162 cache would have been built
> in the live read-only data root. The coordinator has decided to use a
> derivative of `Nicola17/newmodel-backbone` as the execution target instead.
> All critical findings have been addressed on branch
> `newmodel-1600x162-fixes`; see `docs/newmodel-1600x162-execution.md` for
> details. The feasibility report's technical measurements (strict load, cache
> equivalence, encoding cost) remain valid; only the execution-target branch
> and the gate implementability conclusions are superseded.

---

## 11. Independent Re-Review Scope

The independent re-reviewer should verify:

1. **Resolved-config diff** — run `tests/test_1600x162_config.py` and
   independently confirm the only model/data change is `data.pano_dirname`
2. **Gradient accumulation** — run `tests/test_grad_accumulation.py` and
   verify `pl.Trainer` receives the correct `accumulate_grad_batches` value
3. **Cache isolation** — run `scripts/preflight_1600x162.py --check` and
   verify the `panoramas_1600x162` output path is workspace-local
4. **Evaluation protocol** — run `tests/test_eval_protocol_1600x162.py` and
   confirm BEST-checkpoint loading, `--device` support, and EMA-off
5. **Cache conversion equivalence** — run `tests/test_pano_cache.py` and
   spot-check byte-identity against `scripts/convert_panoramas.py`
6. **No regression** — run the full test suite (122 tests)
7. **Branch hygiene** — confirm `Nicola17/newmodel-backbone` @ `72f284d` is
   untouched, all baseline/EMA checkpoints preserved, MLFlow history intact
