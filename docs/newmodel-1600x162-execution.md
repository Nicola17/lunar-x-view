# 1600x162 Controlled Ablation — Execution Preparation

**Status: NOT READY** — pending focused independent acceptance review, owner slot/RAM authorization, full cache build, and actual Gate-1 GPU smoke. Protocol corrections from the independent re-review (2027-01-02) and the focused independent acceptance review (2027-01-02) have been applied; a further focused independent acceptance review has NOT yet been performed on these latest corrections.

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

### 2.1 Original 7 findings (from `review-findings-1600x162.md`) — all confirmed PASS by independent re-review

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

### 2.2 Re-review findings (from `re-review-1600x162-findings.md`) — protocol corrections applied in this update

Reference: independent re-review at
`C:/Users/nicol/.vibe/logs/session/unified/01a2d4ce-48eb-74b7-8df6-4f0cefb79fbd/scratchpad/re-review-1600x162-findings.md`

The re-review **confirmed all 7 original code fixes, 122 tests, preflight, and
branch hygiene as PASS**. It found 1 BLOCKER + 3 additional protocol issues in
the execution doc, all addressed below:

| # | Severity | Finding | Resolution in this update |
|---|---|---|---|
| A | **BLOCKER** | Gate-4 `seed=123` command retrains instead of confirming BEST checkpoint on seed-123 holdout | **CORRECTED** — §6 Gate 4 now documents the genuine protocol: evaluate the existing BEST checkpoint on the seed-123 spatial holdout via `cache/pr10/extract_frozen.py --confirmation-seed 123` + `cache/pr10/readout_baselines.py`. The old retrain command is removed. Regression tests in `tests/test_gate4_confirmation_protocol.py` reject the old command. |
| B | HIGH | Gate 1 is comments-only, not an executable memory smoke | **CORRECTED** — new `scripts/gpu_memory_smoke_1600x162.py` is a real, explicitly invokable script. §6 Gate 1 now has the exact command. CPU/mock tests in `tests/test_gpu_memory_smoke.py`. |
| C | MEDIUM | Gate 4 full-run lacks `data.num_workers=0` RAM-safe override | **CORRECTED** — all full-training and cache-build commands in §6 now include `data.num_workers=0` (cache: `--workers 1`). |
| D | MEDIUM | Cache-build `--workers 8` has no enforceable 3 GiB stop guard | **CORRECTED** — new `scripts/ram_guard.py` is an enforceable wrapper (>=6 GiB launch gate, <3 GiB child-termination). All full-run and cache-build commands in §6 now route through it. Cache build uses `--workers 1`. Tests in `tests/test_ram_guard.py`. |
| E | LOW | Doc §8 test arithmetic breakdown incorrect (total 122 correct) | **CORRECTED** — §8 now uses actual unittest verbose counts; breakdown is internally consistent. |

### 2.3 Acceptance-review findings (from `acceptance-review-1600x162-pr18.md`) — safety corrections applied in this update

Reference: focused independent acceptance review at
`C:/Users/nicol/.vibe/logs/session/unified/01a2d4d6-2c20-717d-93ce-4474ddea875f/scratchpad/acceptance-review-1600x162-pr18.md`

The acceptance reviewer **verified all previous A-E corrections, all seven
original findings, 204 tests, preflight, materialization, and hygiene as
PASS**. Two safety issues remained, both addressed below:

| # | Severity | Finding | Resolution in this update |
|---|---|---|---|
| 1 | HIGH | Gate-1 smoke measures pano-tower-only VRAM; patch tower + hard negatives + InfoNCE + AdamW states not measured; doc does not disclose the limitation | **CORRECTED** — `scripts/gpu_memory_smoke_1600x162.py` now executes a representative FULL training step: synthetic batch with actual keys/shapes (pano (B,1,162,1600), patch (B,1,64,64), neg_patches (B,4,1,64,64)), both towers via the real `training_step`, hard-negative encoding, symmetric InfoNCE tau=0.07, real AdamW from `configure_optimizers` including `optimizer.step()`. Fallback batch-16/accum-2 executes TWO micro-batch passes with loss scaled 1/2 and optimizer.step after the second. Peak measured across the complete step; 10 GB threshold applies to that measurement. Script output states exact covered operations and actual micro-batch/optimizer-step counts. 53 CPU/mock tests including CPU equivalence against real operations. |
| 2 | HIGH | RAM-guard POSIX `_terminate_tree` calls `os.killpg(os.getpgid(proc.pid), ...)` without `start_new_session=True` — child inherits parent's process group, so killpg would signal the ENTIRE parent group (including ram_guard, invoking shell, Orca coordinator) | **CORRECTED** — `scripts/ram_guard.py` now launches the child with `start_new_session=True` on POSIX (child leads its own process group, PGID == child PID). `_terminate_tree` signals ONLY that group via `os.killpg(proc.pid, ...)` — `os.getpgid` is never called. Windows `taskkill /F /T /PID` path unchanged (already safe). 6 new regression tests exercise the real Popen/_terminate_tree logic with mocked OS calls: assert start_new_session=True on POSIX, killpg targets child PGID not parent, getpgid never called, no path can target the coordinator/Orca process group. |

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
- 17 tests in `tests/test_pano_cache.py`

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
- 13 tests in `tests/test_preflight_1600x162.py`

### 3.5 Evaluation Protocol Verification (`tests/test_eval_protocol_1600x162.py`)

- 20 tests confirming: BEST-checkpoint load before post-training eval,
  `--device auto|cpu|cuda|mps` support, `--ema` flag, `resolve_device`
  behavior, `load_model_from_checkpoint` online-vs-EMA, and the controlled
  config's eval protocol (EMA off, stride 32, monitor `val/median_error_m`)

### 3.6 Enforceable RAM Guard (`scripts/ram_guard.py` + `tests/test_ram_guard.py`) — UPDATED

- **`scripts/ram_guard.py`**: wrapper that enforces a free-RAM gate around any
  child command:
  - **Launch gate**: refuses to start the child unless free RAM >= 6 GiB
  - **Stop guard**: polls free RAM while the child runs; terminates the child
    (and its process tree) if free RAM drops below 3 GiB
  - Cross-platform free-RAM reading (Windows CIM, Linux /proc/meminfo, macOS vm_stat)
  - **Process isolation (POSIX)**: child launched with `start_new_session=True`
    so it leads its own process group (PGID == child PID). Termination signals
    ONLY that group via `os.killpg(proc.pid, ...)` — never the parent's group.
    This prevents the guard, the invoking shell, and the Orca coordinator from
    being killed. (Acceptance-review Finding 2 fix.)
  - **Process isolation (Windows)**: `taskkill /F /T /PID <child_pid>` kills
    only the tree rooted at the child PID; the parent is untouched.
  - Exit codes: 0=child OK, 2=launch blocked, 3=stop guard tripped, else child's code
- **`tests/test_ram_guard.py`**: 27 tests with simulated memory pressure and
  mock child processes — launch gate blocking, stop guard termination, boundary
  behavior, threshold validation, argument parsing, PLUS POSIX process-group
  isolation regression tests (start_new_session=True verified, killpg targets
  child PGID not parent, getpgid never called, Windows taskkill targets child
  PID only). No real memory pressure, no real kills.

### 3.7 Executable Gate-1 GPU Memory Smoke (`scripts/gpu_memory_smoke_1600x162.py` + `tests/test_gpu_memory_smoke.py`) — UPDATED

- **`scripts/gpu_memory_smoke_1600x162.py`**: real, invokable Gate-1 script
  that executes a **representative full training step** (not pano-only):
  - Builds the controlled model from `configs/newmodel_resnet18_infonce_1600x162.yaml`
  - Builds a synthetic batch with the **actual training keys/shapes**:
    `pano` (B,1,162,1600), `patch` (B,1,64,64), `neg_patches` (B,4,1,64,64), `xy` (B,2)
  - Executes the **real `training_step` path**: both towers (`encode_pano` +
    `encode_patch`), hard-negative encoding (`_encode_negs`, 4 negs/sample),
    symmetric InfoNCE loss (tau=0.07), backward
  - Uses the **real AdamW optimizer** from `configure_optimizers` (lr=5e-4,
    weight_decay=1e-4), including `optimizer.step()` so optimizer state
    allocation (exp_avg, exp_avg_sq) is included in peak VRAM
  - **Batch 32 / accum 1**: ONE full step (one micro-batch, one optimizer.step)
  - **Fallback batch 16 / accum 2**: TWO micro-batch forward/backward passes,
    each loss scaled by 1/2, `optimizer.step()` after the second — matching
    real Lightning gradient accumulation semantics. Peak measured across both.
    Output states exactly how many micro-batches and optimizer steps ran.
  - Measures peak VRAM via `torch.cuda.max_memory_allocated()` across the
    **complete representative step** (both towers + hard negatives + InfoNCE +
    AdamW states), NOT pano-only
  - Aborts (exit 3) if peak VRAM > 10 GB threshold
  - Validates effective batch = 32 (rejects configs that don't preserve it)
  - Includes free-RAM launch pre-check (>= 6 GiB) unless already under `ram_guard.py`
  - `--validate-args` mode for CPU-only CI testing (no GPU required)
- **`tests/test_gpu_memory_smoke.py`**: 53 CPU/mock tests covering argument
  validation, VRAM threshold behavior (pass/abort at boundary), fallback
  semantics, effective-batch preservation, exit code mapping, `--validate-args`
  mode, synthetic batch shapes/keys, CPU equivalence (training_step runs on
  synthetic batch, both towers receive gradients, AdamW from
  configure_optimizers, loss scaling by 1/accum), and accumulation semantics
  (micro-batch counts, optimizer.step timing). The GPU smoke itself is NOT
  executed during CPU-only preparation.

### 3.8 PR #10 Confirmation Tooling Materialization (`scripts/materialize_pr10_tooling.py` + `scripts/readout_baselines.py`) — NEW

- **`scripts/materialize_pr10_tooling.py`**: reproducibly materializes the
  PR #10 confirmation tooling into gitignored `cache/pr10/` via `git show`
  from `origin/Nicola17/alternative-approaches` (the same approach used for
  the executed 800x81 confirmation in `docs/newmodel-ema-confirmation-results.md`
  Part A). No branch operation; live checkout untouched.
  - Materializes: `prototypes/extract_frozen.py`, `prototypes/readout_optimizer.py`
  - Copies: `scripts/readout_baselines.py` (this branch's baseline read-out wrapper)
  - `--check` mode verifies materialized files match their sources
  - `--print-commands` prints the raw git-show commands for documentation
- **`scripts/readout_baselines.py`**: committed to the repo (previously only
  existed in gitignored `cache/pr10/`). Baseline-only read-out evaluation on
  frozen embeddings (top-1, soft-centroid k=5/10/20, uniform top-k, exact
  full-gallery rank/recall). Validated by exact reproduction (<1e-9) of every
  published exp5 confirmation number. Locates `readout_optimizer.py` in
  `cache/pr10/` at runtime.

### 3.9 Gate-4 Confirmation Protocol Regression Tests (`tests/test_gate4_confirmation_protocol.py`) — NEW

- Tests that reject the old misleading `train.py ... seed=123` retrain command
- Tests that the doc references the correct protocol: `extract_frozen.py`
  with `--confirmation-seed 123` on the BEST checkpoint, `readout_baselines.py`
  on the frozen confirmation embeddings, PR #10 tooling materialization via
  `git show`, and explicit "does NOT retrain" language
- Tests that `scripts/materialize_pr10_tooling.py` exists and references the
  correct PR #10 files
- Tests that `scripts/readout_baselines.py` is committed to the repo
- Tests that the doc references `ram_guard.py` and `gpu_memory_smoke_1600x162.py`
- Cross-checks against the executed 800x81 confirmation doc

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
- **Every full-training and cache-build command MUST be launched through
  `scripts/ram_guard.py`** (enforceable >=6 GiB launch gate, <3 GiB stop guard)
  and **MUST include `data.num_workers=0`** (cache build: `--workers 1`).

### Gate 0 — Preflight (already done, re-runnable)
```
python scripts/preflight_1600x162.py --check
```

### Gate 1 — GPU memory smoke (representative FULL training step at 1600x162)

Executable script: `scripts/gpu_memory_smoke_1600x162.py`. Builds the controlled
model and executes a **representative full training step** matching the real
training memory profile:

- **Synthetic batch** with actual training keys/shapes: `pano` (B,1,162,1600),
  `patch` (B,1,64,64), `neg_patches` (B,4,1,64,64)
- **Both towers**: `encode_pano` + `encode_patch` (via the real `training_step`)
- **Hard-negative encoding**: `_encode_negs` (4 hard negatives per sample)
- **Symmetric InfoNCE** loss, tau=0.07 (config `loss.type=infonce`, `symmetric=true`)
- **Real AdamW** from `configure_optimizers` (lr=5e-4, weight_decay=1e-4),
  including `optimizer.step()` so optimizer state allocation is in peak VRAM
- **Backward** through the complete graph

Peak VRAM is measured across the **complete representative step** and the 10 GB
abort threshold applies to that measurement. This **supersedes** the previous
pano-only limitation (acceptance-review Finding 1).

**Batch 32 / accum 1**: ONE full step (one micro-batch forward+backward, one
optimizer.step). **Fallback batch 16 / accum 2**: TWO micro-batch forward/backward
passes, each loss scaled by 1/2, optimizer.step after the second — matching real
gradient accumulation. Output states exactly how many micro-batches and optimizer
steps actually ran. Effective batch 32 is preserved in both configurations.

**NOT yet executed** — requires owner authorization and an idle GPU.

```
rem Launch under the enforceable RAM guard (>=6 GiB launch, <3 GiB stop):
python scripts/ram_guard.py -- \
    python scripts/gpu_memory_smoke_1600x162.py \
        --config configs/newmodel_resnet18_infonce_1600x162.yaml \
        --batch-size 32 --vram-threshold-gb 10
```

**Fallback** (if batch 32 exceeds the 10 GB VRAM threshold) — preserves effective
batch 32 via gradient accumulation (TWO micro-batch passes, loss scaled 1/2 each,
optimizer.step after the second):
```
python scripts/ram_guard.py -- \
    python scripts/gpu_memory_smoke_1600x162.py \
        --config configs/newmodel_resnet18_infonce_1600x162.yaml \
        --batch-size 16 --accumulate-grad-batches 2 --vram-threshold-gb 10
rem batch 16 x accum 2 = effective batch 32 (preserved); MUST be disclosed in run record
```

CPU-only argument validation (no GPU required, safe to run now):
```
python scripts/gpu_memory_smoke_1600x162.py --validate-args --batch-size 32
python scripts/gpu_memory_smoke_1600x162.py --validate-args --batch-size 16 --accumulate-grad-batches 2
```

### Gate 2 — RAM gate (enforced by `scripts/ram_guard.py`, not manual)

The RAM gate is **enforced by the wrapper**, not by manual PowerShell checks.
`scripts/ram_guard.py` reads free RAM from the OS, refuses to launch below
6 GiB, and terminates the child if free RAM drops below 3 GiB during the run.

Manual pre-check (informational only — the wrapper is the enforcement):
```
powershell -NoProfile -Command "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB"
```

### Gate 3 — 1-epoch subset loop smoke

```
set LUNAR_XVIEW_DATA_ROOT=C:/Users/nicol/orca/workspaces/solution/alternative-approaches/cache/data-root
python scripts/ram_guard.py -- \
    python scripts/train.py --config configs/newmodel_resnet18_infonce_1600x162.yaml \
    trainer.max_epochs=1 data.subset_train=64 data.subset_val=32 data.num_workers=0
```

### Cache build (before Gate 3, after owner authorization)

Uses `--workers 1` (RAM-safe; the old `--workers 8` is removed) and runs under
the enforceable RAM guard:

```
set LUNAR_XVIEW_DATA_ROOT=C:/Users/nicol/orca/workspaces/solution/alternative-approaches/cache/data-root
python scripts/ram_guard.py -- \
    python scripts/convert_panoramas.py \
        --input "C:/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/train_extracted/train/panoramas" \
        --output "C:/Users/nicol/orca/workspaces/solution/alternative-approaches/cache/data-root/train_extracted/train/panoramas_1600x162" \
        --max-dim 1600 --aniso 1 --resample box --workers 1
```

### Gate 4 — Full 30-epoch run + evaluation protocol

#### 4a. Full training run (under RAM guard, num_workers=0)

```
set LUNAR_XVIEW_DATA_ROOT=C:/Users/nicol/orca/workspaces/solution/alternative-approaches/cache/data-root
python scripts/ram_guard.py -- \
    python scripts/train.py --config configs/newmodel_resnet18_infonce_1600x162.yaml \
    data.num_workers=0
rem Post-training eval runs automatically on the BEST checkpoint (run_after_training: true)
```

#### 4b. Seed-123 spatial-holdout confirmation (DOES NOT RETRAIN)

**IMPORTANT: The confirmation does NOT retrain.** The old command
`python scripts/train.py ... seed=123` is **removed** — it would retrain from
scratch for 30 epochs with a different seed AND a different train/val split
(`spatial_block_split` uses `cfg.seed`), producing a NEW model. That is not a
confirmation.

The genuine protocol evaluates the **existing seed-42 BEST checkpoint** on the
**seed-123 spatial holdout** (0 overlap with the val split), using the same
PR #10 tooling validated in the executed 800x81 confirmation
(`docs/newmodel-ema-confirmation-results.md` Part A):

**Step 1 — Materialize PR #10 tooling** (reproducible, into gitignored `cache/pr10/`):
```
python scripts/materialize_pr10_tooling.py
rem Equivalent raw commands:
rem   git show origin/Nicola17/alternative-approaches:prototypes/extract_frozen.py > cache/pr10/extract_frozen.py
rem   git show origin/Nicola17/alternative-approaches:prototypes/readout_optimizer.py > cache/pr10/readout_optimizer.py
rem   copy scripts/readout_baselines.py cache/pr10/readout_baselines.py
```

**Step 2 — Extract frozen embeddings** from the seed-42 BEST checkpoint on the
seed-123 confirmation split (CPU-only, batch 32, num_workers=0):
```
set PY=C:/Users/nicol/lunar-x-view/solution/.venv/Scripts/python.exe
CUDA_VISIBLE_DEVICES="" %PY% cache/pr10/extract_frozen.py \
    --live-repo C:/Users/nicol/orca/workspaces/solution/alternative-approaches \
    --checkpoint checkpoints/newmodel-resnet18-infonce-1600x162/best-epoch=NN.ckpt \
    --config configs/newmodel_resnet18_infonce_1600x162.yaml \
    --override model.pretrained=false \
    --output-dir cache --prefix newmodel1600 --determinism-check \
    --batch-size 32 --gallery-stride-px 32 --confirmation-seed 123
rem Replace NN with the actual best epoch from the Gate-4a training run.
rem model.pretrained=false is embedding-identical (strict load_state_dict
rem overwrites every parameter/buffer); it only skips the ImageNet download.
```

**Step 3 — Baseline read-outs** on the frozen confirmation embeddings
(validated pipeline — reproduces exp5 confirmation numbers to <1e-9):
```
%PY% cache/pr10/readout_baselines.py --npz cache/newmodel1600_frozen_val.npz \
    --split newmodel1600_val --out cache/pr10/readout_baselines_newmodel1600.json
%PY% cache/pr10/readout_baselines.py --npz cache/newmodel1600_frozen_confirmation.npz \
    --split newmodel1600_conf --out cache/pr10/readout_baselines_newmodel1600.json
```

**Baseline reproduction/validation requirement:** before drawing any conclusion
from the 1600x162 confirmation, the read-out pipeline MUST be validated by
reproducing a known reference (as was done for the 800x81 confirmation, which
reproduced every exp5 confirmation number to <1e-9). The extraction
determinism check (`--determinism-check`) must pass bitwise.

**What the confirmation evaluates:** the existing BEST checkpoint from the
seed-42 run, on the seed-123 spatial holdout split (same `spatial_block_split`
function, seed 123, 0 overlap with the seed-42 val split). It does **not**
retrain, does **not** change the split, and does **not** produce a new model.

---

## 7. Resource Guards (ENFORCEABLE)

| Guard | Threshold | Enforcement | Action |
|---|---|---|---|
| Free RAM before launch | >= 6 GiB | `scripts/ram_guard.py` launch gate (exit 2 if below) | Do not launch below |
| Free RAM during run | >= 3 GiB | `scripts/ram_guard.py` stop guard (terminates child tree, exit 3) | Stop immediately below |
| GPU VRAM (Gate 1) | <= 10 GB peak | `scripts/gpu_memory_smoke_1600x162.py` (exit 3 if above) | Abort; use batch-16 + accum-2 fallback |
| GPU | RTX 4070 12 GB | — | 1600x162 batch-32 estimated 3-4 GB (fits with headroom) |
| Dataloader workers | `data.num_workers=0` | Required in every full-run command (§6) | Prevents worker-process RAM pressure |
| Cache-build workers | `--workers 1` | Required in cache-build command (§6) | Prevents parallel-process RAM pressure |
| Process isolation (POSIX) | child leads own PGID | `start_new_session=True` at launch; `os.killpg(proc.pid, ...)` signals ONLY child's group | Parent/shell/coordinator never signaled |
| Process isolation (Windows) | child tree only | `taskkill /F /T /PID <child_pid>` targets only child's tree | Parent untouched |

**All full-training and cache-build commands in §6 route through
`scripts/ram_guard.py`.** Manual PowerShell comments alone do not satisfy the
RAM safety requirement — the guard is a tested, enforceable wrapper
(`tests/test_ram_guard.py`, 27 tests with simulated memory pressure and
POSIX process-group isolation regression tests).

**Gate-1 VRAM measurement scope:** the 10 GB threshold applies to peak VRAM
measured across the **complete representative training step** — both towers
(pano + patch), 4 hard-negative encodings per sample, symmetric InfoNCE
(tau=0.07), backward, and AdamW optimizer state allocation. This is NOT a
pano-only measurement; the previous pano-only limitation is superseded.

**Current free RAM at preparation time:** ~4.45 GiB (above 3 GiB stop guard,
below 6 GiB launch gate — owner must verify before authorizing a run).

---

## 8. Test Evidence

Full suite on this branch (CPU, `CUDA_VISIBLE_DEVICES` cleared,
`num_workers=0`), run with
`C:/Users/nicol/lunar-x-view/solution/.venv/Scripts/python.exe`:

```
Ran 230 tests in 9.631s
OK
```

Per-module counts (from unittest loader, recomputed after the
acceptance-review safety corrections):

| Module | Tests | Origin |
|---|---|---|
| `test_coordinate_units` | 5 | pre-existing |
| `test_ema` | 17 | pre-existing |
| `test_evaluate_device` | 13 | pre-existing |
| `test_newmodel_config` | 8 | pre-existing |
| `test_resnet_encoder` | 7 | pre-existing |
| **Pre-existing subtotal** | **50** | |
| `test_grad_accumulation` | 9 | new (original 7 findings) |
| `test_1600x162_config` | 13 | new (original 7 findings) |
| `test_pano_cache` | 17 | new (original 7 findings) |
| `test_preflight_1600x162` | 13 | new (original 7 findings) |
| `test_eval_protocol_1600x162` | 20 | new (original 7 findings) |
| **Original-findings subtotal** | **72** | |
| `test_ram_guard` | 27 | re-review correction D + acceptance Finding 2 (POSIX isolation) |
| `test_gpu_memory_smoke` | 53 | re-review correction B + acceptance Finding 1 (representative step) |
| `test_gate4_confirmation_protocol` | 28 | new (re-review correction A) |
| **Re-review/acceptance-corrections subtotal** | **108** | |
| **Grand total** | **230** | |

---

## 9. Remaining Blockers (NOT READY)

1. **Focused independent acceptance review not yet performed on the latest
   corrections** — the acceptance-review findings (Gate-1 representative step,
   RAM-guard POSIX isolation) have been addressed in code and docs, but a fresh
   independent reviewer must verify these corrections before the owner gate opens.
2. **Owner training slot + RAM rule not selected** — the owner has NOT
   authorized a training slot or RAM rule. This task is preparation only.
3. **Free RAM ~4.45 GiB < 6 GiB launch gate** — must be re-checked before any
   run; other processes drive fluctuation. The enforceable `ram_guard.py`
   wrapper will block launches below 6 GiB.
4. **Full 1600x162 cache not built** — bounded by task scope; ~1.24 GB disk
   needed, ~5-6 min single-threaded build time (`--workers 1`).
5. **Gate 1 GPU memory smoke not run** — the executable script
   (`scripts/gpu_memory_smoke_1600x162.py`) is ready but requires GPU access
   and owner authorization.

---

## 10. Suggested Addendum for PR #16 Feasibility Report

> **Addendum (2027-01-02, updated after independent re-review and focused
> acceptance review):** The independent pre-training review
> (`review-findings-1600x162.md`) found that the PR #16 feasibility report's
> target branch (`dinov3-test-adapter` @ `3785c17`) has removed critical
> evaluation infrastructure: BEST-checkpoint post-training eval, EMA support,
> and the `--device` flag. Additionally, gradient accumulation was not
> implementable on either branch, and the 1600x162 cache would have been built
> in the live read-only data root. The coordinator decided to use a derivative
> of `Nicola17/newmodel-backbone` as the execution target instead.
>
> **All seven original code findings passed independent re-review**
> (`re-review-1600x162-findings.md`): the re-reviewer independently confirmed
> all 7 code fixes, 122 tests, preflight, and branch hygiene as PASS.
>
> **Protocol corrections applied in two rounds.** Round 1 (re-review): 1
> BLOCKER + 3 protocol issues corrected (misleading Gate-4 retrain command,
> comments-only Gate 1, missing num_workers=0 override, no enforceable RAM
> stop guard). Round 2 (focused acceptance review): 2 safety issues corrected
> — Gate-1 smoke now executes a representative FULL training step (both
> towers, 4 hard negatives/sample, symmetric InfoNCE tau=0.07, real AdamW with
> optimizer.step, proper gradient accumulation with loss scaling), superseding
> the previous pano-only measurement; and RAM-guard POSIX termination now uses
> `start_new_session=True` with `os.killpg` targeting only the child's process
> group (never the parent's), with regression tests exercising the real
> Popen/_terminate_tree logic.
>
> **A further focused independent acceptance review has NOT yet been performed
> on the Round-2 corrections.** Overall readiness is **NOT** claimed. See
> `docs/newmodel-1600x162-execution.md` for details. The feasibility report's
> technical measurements (strict load, cache equivalence, encoding cost)
> remain valid; only the execution-target branch and the gate implementability
> conclusions are superseded.

---

## 11. Independent Acceptance Review Scope

The focused independent acceptance reviewer should verify:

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
6. **RAM guard** — run `tests/test_ram_guard.py` (27 tests) and verify:
   launch gate (>=6 GiB), stop guard (<3 GiB), POSIX `start_new_session=True`
   at Popen, `os.killpg` targets child PGID (not parent), `os.getpgid` never
   called, Windows `taskkill` targets child PID only
7. **GPU smoke script** — run `tests/test_gpu_memory_smoke.py` (53 tests) and
   verify: argument validation, VRAM threshold behavior, fallback semantics,
   synthetic batch shapes/keys match training, CPU equivalence (both towers
   receive gradients, AdamW from configure_optimizers, loss scaling by
   1/accum), accumulation semantics (micro-batch counts, optimizer.step
   timing); confirm `scripts/gpu_memory_smoke_1600x162.py --validate-args`
   works on CPU. Verify the script output states the exact covered operations
   (both towers, hard negatives, InfoNCE, AdamW) and the actual micro-batch/
   optimizer-step counts.
8. **Gate-4 confirmation protocol** — run
   `tests/test_gate4_confirmation_protocol.py` and verify the doc rejects the
   old retrain command and references the correct extract_frozen.py +
   readout_baselines.py protocol; verify
   `scripts/materialize_pr10_tooling.py --check` passes
9. **No regression** — run the full test suite (230 tests)
10. **Branch hygiene** — confirm `Nicola17/newmodel-backbone` @ `72f284d` is
    untouched, all baseline/EMA checkpoints preserved, MLFlow history intact
