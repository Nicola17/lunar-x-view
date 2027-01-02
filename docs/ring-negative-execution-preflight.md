# Ring-Negative PR #17 — Execution Preflight Record

**Date:** 2027-01-02
**Branch:** `ring-negative-eval-aligned` (draft PR #17)
**Preflight head:** `9ba99ceabaad4e7c6d4cc6c67b120a69aca795e0`
**Nature:** read-only execution preflight (worker task_bde865f1c2b8); full
report at `C:\Users\nicol\AppData\Local\Temp\ring_pr17_preflight_report.md`.
This document records the preflight verdict and the guarded launch sequence.
It declares nothing about training completion, leaderboard readiness, or
submission readiness.

## Verdict

**GO for a later owner-authorized launch at >= 6 GiB free RAM, conditional on
the items below. NO-GO to launch now.**

All six execution checks PASS; the only launch blocker is the owner's RAM
gate itself.

> **Dated status (2027-01-02):** free RAM measured at 4,370,112–4,813,240 KB
> (~4.17–4.59 GiB) during preflight and 4,471,728 KB (~4.26 GiB) when this
> document was written — below the owner's 6 GiB rule, so launch is NO-GO at
> this time. This is a current resource status, not a permanent property of
> the experiment; re-measure at launch time. The external RAM guard enforces
> the gate mechanically (exit 2, no child started).

### GO conditions (carry forward to any later head — re-review any new head)

- (a) free RAM >= 6 GiB at launch (enforced by `ram_guard.py`, exit 2),
  GPU idle, no concurrent jobs;
- (b) PR #17 head reviewed and workspace clean (preflight was performed at
  `9ba99ce`; any new head — including docs-only heads — must be re-reviewed
  against these conditions);
- (c) live checkout `C:\Users\nicol\lunar-x-view\solution`, live data
  root/MLFlow, `alternative-approaches`, and Synology remain strictly
  read-only;
- (d) the step-3 known-reference validation (below) passes before the
  ring-vs-baseline confirmation comparison;
- (e) the external RAM guard is disclosed in the run record (see below).

## The six preflight checks — all PASS

1. **Config / commands / output isolation — PASS.** The ring config resolves
   through this branch's config system (`src/config.py load_config`,
   `configs/default.yaml` base + layer) to: `num_workers=0`,
   `trainer.ema_decay=0.0`, `negative_mining_strategy="ring"`,
   `ring_ranges_m=[[227,320],[320,640],[640,1000]]`,
   `min_negative_distance_m=227.0`, seed 42, batch_size 32, patch_size 64,
   hard_negatives 4, ResNet-18 pretrained + imagenet_norm + embed_dim 128 +
   bn_neck, pano input_hw [81,800], InfoNCE symmetric tau=0.07, AdamW
   lr 5e-4 / wd 1e-4 / cosine, max_epochs 30, precision 32-true,
   checkpoint_monitor `val/median_error_m` mode min, `eval.run_after_training`
   true with gallery_stride_px 32, jitter_m 0, edge_margin_m 250. Every logged
   param of the EXECUTED baseline (MLFlow run
   `d066103badfd44ef9d4b729b7d25c4fb`, FINISHED, queried read-only) matches
   the resolved ring config except the one variable (baseline:
   hard_negative_range_m=[400,1000], no ring keys) and run name/tags.
   Code-path equivalence: `git diff 6ef3449f0efd9e537347682c3e2727f0ec2525cb
   ..9ba99ce` over `src/ scripts/ configs/default.yaml` touches only
   backward-compatible additions (ring keys, ring mining, `.get()`
   pass-throughs; the "uniform" path with floor 0.0 issues identical RNG
   calls). Training/eval commands, checkpoint pattern
   (`checkpoints/<run.name>/best-epoch=NN.ckpt`), `--device auto` support, and
   workspace-local checkpoint/MLFlow/cache outputs verified; no output path
   points at the live checkout or live MLFlow DB.
2. **External RAM guard — PASS.** See disclosure below.
3. **Baseline + seed-123 confirmation evidence and reuse — PASS** (directly
   reusable, with the execution-time validation safeguard below). Executed
   baseline located read-only: MLFlow run `d066103badfd44ef9d4b729b7d25c4fb`;
   best checkpoint
   `alternative-approaches/checkpoints/newmodel-resnet18-infonce-800x81-lr5e4/best-epoch=11.ckpt`
   (sha256 `1d298e1414b94a9bc42dbaa99a9f1f96286dfc649e0af34949dc5f426e496c56`,
   epoch 11, global_step 3456, min val/median_error_m 781.28 m). The seed-123
   baseline confirmation EXISTS and is COMPLETE
   (`docs/newmodel-ema-confirmation-results.md` Part A;
   `alternative-approaches/cache/newmodel_frozen_{val,confirmation}.npz`;
   `alternative-approaches/cache/pr10/readout_baselines_newmodel.json` keys
   `newmodel_val`, `newmodel_conf`).
4. **Ring confirmation tooling — PASS** (materialized and verified in the
   gitignored `cache/pr10/`; provenance below).
5. **Decision protocol / documentation — PASS** with documentation fixes
   applied in revision 4 of `docs/ring-negative-experiment.md` (stale
   seed-123 statements, baseline training-commit reference, exact 30%
   soft-median arithmetic). Pre-registered criteria verified internally
   consistent against MLFlow; read-out HOLD not bypassed; pair-recall-only
   model selection explicitly forbidden (§7.1).
6. **Tests / resources — PASS.** 80/80 CPU tests pass
   (`CUDA_VISIBLE_DEVICES="" <project venv python> -m unittest discover -s
   tests -v`, "Ran 80 tests", OK, exit 0), RAM-gated (never below the 3 GiB
   stop line), no GPU use. Test log:
   `C:\Users\nicol\AppData\Local\Temp\ring_tests.log`.

## External RAM-guard disclosure (required in the run record)

- Guard: `C:/Users/nicol/orca/workspaces/solution/alternative-approaches/scripts/ram_guard.py`
  (pure stdlib, runs on the project venv python).
- Defaults: `--min-launch-gb 6.0`, `--min-stop-gb 3.0`, `--poll-interval-s 5`.
- Free RAM is read via Windows `Get-CimInstance Win32_OperatingSystem`
  `FreePhysicalMemory` (KiB) — the same counter as the coordinator's
  measurements. **Caveat:** `FreePhysicalMemory` (not `MemAvailable`) is
  conservative under memory compression — it blocks launches earlier,
  consistent with the owner's >= 6 GB rule measured on the same counter.
- Exit codes: 0 = child ok, 2 = launch gate failed (child never started),
  3 = stop guard tripped, else the child's code. Stop-guard polls every 5 s;
  Windows child-tree termination via `taskkill /F /T /PID <child>` only.
- Verified safe behavior at current RAM: the wrapped form
  `ram_guard.py -- <python> -c ...` prints
  `[ram_guard] LAUNCH BLOCKED: free RAM 4.30 GiB < 6.00 GiB required`,
  exits 2, and the child is never started.

## Baseline reuse safeguard (known-reference validation)

The existing seed-123 baseline confirmation is directly reusable as the ring
comparison reference (extraction-relevant code is identical across the code
Part A imported, the baseline training commit `6ef3449`, and this ring
branch; checkpoint identity hash-verified). **Required execution-time
safeguard:** before comparing ring read-outs, re-extract the baseline
`best-epoch=11.ckpt` with `--live-repo` pointing at THIS ring workspace and
require the resulting npz to match
`alternative-approaches/cache/newmodel_frozen_{val,confirmation}.npz`
(bitwise/allclose) and `readout_baselines.py` to reproduce
`readout_baselines_newmodel.json` (step 3 below). If that check ever fails,
re-confirm the baseline under ring-workspace code (CPU extraction only)
before any comparison — never retrain. **Explicitly rejected:** any
`train.py` seed=123 retrain — confirmation evaluates the EXISTING BEST
checkpoint via frozen-embedding extraction; retraining would invalidate the
controlled comparison.

## Materialized tooling provenance (gitignored `cache/pr10/`)

Materialized reproducibly via `git show` (no branch operation); each verified
byte-identical to its git source and to the validated Part A copies in
`alternative-approaches/cache/pr10/`; imports and `--help` verified with the
project venv:

| File | Source | sha256 (prefix) |
|---|---|---|
| `cache/pr10/extract_frozen.py` | `origin/Nicola17/alternative-approaches:prototypes/extract_frozen.py` | `338dd806614d1848…` |
| `cache/pr10/readout_optimizer.py` | `origin/Nicola17/alternative-approaches:prototypes/readout_optimizer.py` | `c38415c50ebd86c1…` |
| `cache/pr10/readout_baselines.py` | `origin/newmodel-1600x162-fixes:scripts/readout_baselines.py` | `f86269e285b66932…` |

`readout_baselines.py` runs FIXED read-outs only (top1, soft k=5/10/20,
uniform top-k) — no readout_optimizer search sweep, so the read-out HOLD is
not bypassed. `cache/` is gitignored; the workspace git status remained
clean.

## Copy-ready guarded command sequence

**ONLY for a later owner-authorized launch at >= 6 GiB; do not run now.**
Run from `C:\Users\nicol\orca\workspaces\solution\openevolve-integration`.
Pre-launch: free RAM >= 6 GiB, GPU idle, no other jobs, head re-reviewed,
live checkout/data/MLFlow/Synology read-only.

```sh
PY=C:/Users/nicol/lunar-x-view/solution/.venv/Scripts/python.exe
GUARD=C:/Users/nicol/orca/workspaces/solution/alternative-approaches/scripts/ram_guard.py

# 1) TRAIN ring ablation (guarded; exits 2 without starting a child if RAM < 6 GiB)
"$PY" "$GUARD" -- "$PY" scripts/train.py --config configs/ringneg_resnet18_infonce_800x81.yaml
#    -> checkpoints/ringneg-resnet18-infonce-800x81/best-epoch=NN.ckpt, last.ckpt
#    -> automatic BEST-checkpoint stride-32 gallery eval; MLFlow run in workspace mlruns/mlflow.db
#    If the guard trips (exit 3): STOP and report; no auto-resume, no repeated attempts.

# 2) Stride-8 gallery eval of the BEST checkpoint (guarded; replace NN with the actual best epoch)
"$PY" "$GUARD" -- "$PY" scripts/evaluate.py --config configs/ringneg_resnet18_infonce_800x81.yaml --checkpoint checkpoints/ringneg-resnet18-infonce-800x81/best-epoch=NN.ckpt --device auto eval.gallery_stride_px=8

# 3) Known-reference pipeline validation (CPU; run under the same guard) — re-extract the executed
#    baseline under THIS workspace's code and require npz equality with the Part A artifacts plus
#    readout reproduction, BEFORE reusing the existing seed-123 baseline confirmation as reference:
CUDA_VISIBLE_DEVICES="" "$PY" "$GUARD" -- "$PY" cache/pr10/extract_frozen.py --live-repo C:/Users/nicol/orca/workspaces/solution/openevolve-integration --checkpoint "C:/Users/nicol/orca/workspaces/solution/alternative-approaches/checkpoints/newmodel-resnet18-infonce-800x81-lr5e4/best-epoch=11.ckpt" --config "C:/Users/nicol/orca/workspaces/solution/alternative-approaches/cache/pr10/newmodel_resnet18_infonce_800x81_lr5e4.yaml" --override model.pretrained=false --output-dir cache/pr10/validate --prefix baseline-ref --determinism-check --batch-size 32 --gallery-stride-px 32 --confirmation-seed 123
#    compare cache/pr10/validate/baseline-ref_frozen_{val,confirmation}.npz vs
#    C:/Users/nicol/orca/workspaces/solution/alternative-approaches/cache/newmodel_frozen_{val,confirmation}.npz
#    and re-run readout_baselines.py on them to reproduce readout_baselines_newmodel.json.

# 4) Ring BEST checkpoint frozen extraction (CPU, confirmation seed 123, determinism check)
CUDA_VISIBLE_DEVICES="" "$PY" "$GUARD" -- "$PY" cache/pr10/extract_frozen.py --live-repo C:/Users/nicol/orca/workspaces/solution/openevolve-integration --checkpoint checkpoints/ringneg-resnet18-infonce-800x81/best-epoch=NN.ckpt --config configs/ringneg_resnet18_infonce_800x81.yaml --override model.pretrained=false --output-dir cache --prefix ringneg --determinism-check --batch-size 32 --gallery-stride-px 32 --confirmation-seed 123

# 5) Fixed baseline read-outs on val + confirmation frozen embeddings (NO search sweep — read-out HOLD)
"$PY" cache/pr10/readout_baselines.py --npz cache/ringneg_frozen_val.npz --split ringneg_val --out cache/pr10/readout_baselines_ringneg.json
"$PY" cache/pr10/readout_baselines.py --npz cache/ringneg_frozen_confirmation.npz --split ringneg_conf --out cache/pr10/readout_baselines_ringneg.json

# 6) Compare official gallery metrics vs the executed baseline (run d066103...) and its existing
#    seed-123 confirmation (newmodel_conf metrics). Decision rule: >2x frac_within_100m or
#    >30% median-error reduction for a meaningful win; report mixed/negative results honestly.
#    REJECTED: any train.py seed=123 retrain — never retrain for confirmation.
```

## NOT done (explicit)

- **Actual training: NOT done.** No training run was started; launch remains
  NO-GO at the dated RAM status above.
- **Full extraction / cache construction: NOT done.** Only gitignored
  tooling materialization and CPU test caches exist; no frozen-embedding
  extraction of any model was run.
- **Test inference / pseudo-labeling / submission: NOT done.**
- **Leaderboard readiness and submission readiness: NOT declared.** This
  preflight makes no claim about either.
- No GPU was used; live checkout, live data root/MLFlow,
  `alternative-approaches`, and Synology were used read-only throughout
  (sqlite queries via `mode=ro&immutable=1`).
