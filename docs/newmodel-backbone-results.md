# Newmodel-backbone results — ResNet-18 InfoNCE lr 5e-4, 30 epochs (executed 2027-01-02)

Controlled baseline run of `configs/newmodel_resnet18_infonce_800x81_lr5e4.yaml`
(experiment plan: `docs/newmodel-backbone-experiment.md`). Executed on branch
`Nicola17/newmodel-backbone` @ `6ef3449` in the `alternative-approaches` workspace
while DINOv3 exp6 weights remain license-blocked.

## 1. Exact commands (run from the workspace root)

```sh
PY=C:/Users/nicol/lunar-x-view/solution/.venv/Scripts/python.exe

# training + automatic BEST-checkpoint stride-32 gallery eval
"$PY" scripts/train.py --config configs/newmodel_resnet18_infonce_800x81_lr5e4.yaml data.num_workers=0

# manual stride-8 gallery-fidelity eval of the BEST checkpoint on GPU
"$PY" scripts/evaluate.py \
  --config configs/newmodel_resnet18_infonce_800x81_lr5e4.yaml \
  --checkpoint checkpoints/newmodel-resnet18-infonce-800x81-lr5e4/best-epoch=11.ckpt \
  --device auto eval.gallery_stride_px=8
```

`data.num_workers=0` was the only override (RAM pressure; batch_size 32 and all
other controlled values unchanged). Everything else is the spec-pinned config:
pretrained ResNet-18 towers, symmetric InfoNCE tau=0.07, 800x81 panoramas, 64 px
patches, 4 hard negatives at 400-1000 m, seed 42, lr 5e-4, cosine, 30 epochs,
EMA off.

## 2. Run identification

| item | value |
|---|---|
| training MLFlow run | `d066103badfd44ef9d4b729b7d25c4fb` (`newmodel-resnet18-infonce-800x81-lr5e4`), FINISHED |
| stride-8 eval MLFlow run | `66e981b9519b41be8d96622d22483c0c` (`eval-newmodel-resnet18-infonce-800x81-lr5e4-best-epoch=11`), FINISHED |
| MLFlow DB | workspace-local `mlruns/mlflow.db` (sqlite); live DB at `C:\Users\nicol\lunar-x-view\solution\mlruns\mlflow.db` untouched (read only, verified via immutable sqlite connection) |
| best checkpoint | `checkpoints/newmodel-resnet18-infonce-800x81-lr5e4/best-epoch=11.ckpt` (min `val/median_error_m` = 781.28 m at epoch 11, global_step 3456) |
| data root (read-only) | `C:\Users\nicol\lunar-x-view` (`train_extracted/train`, 10 808 `panoramas_800x81`) |
| training wall time | 01:51:53 - 02:19:09 local = **27.3 min** (incl. automatic stride-32 best-checkpoint eval) |
| stride-8 eval wall time | ~15-30 s on RTX 4070 (`--device auto` -> cuda; log: "loaded epoch 11 ... on device cuda") |

## 3. Training curve (val/median_error_m per epoch, checkpoint monitor)

```
ep0-9 : 1408.4 884.8 904.6 1049.8 953.4 908.8 1040.5 972.6 1005.6 912.4
ep10-19: 966.2 781.3 875.7 910.0 889.8 1024.1 1059.7 1349.4 845.1 1296.3
ep20-29: 1291.9 1244.5 1258.9 1575.1 1647.8 1878.6 1644.2 1803.9 1244.3 1663.7
```

Best = **epoch 11 (781.3 m)**. Late-training instability persists even at lr 5e-4
(final epoch 1663.7 m, 2.1x worse than best) — best-checkpoint selection was
essential; final weights would have scored far worse. This mirrors exp5's
best-epoch=11 pattern and motivates the EMA ablation (section 7).

## 4. Results — BEST checkpoint (epoch 11), val split (1 589 queries)

### 4a. Automatic post-training gallery eval, stride 32 (5 856 positions)

| metric | value |
|---|---|
| soft official penalty mean | **0.99950** |
| soft median / mean / p90 error | 2126.1 / 2736.0 / 5710.8 m |
| soft frac within 5m / 100m | 0.0000 / 0.0031 |
| top-1 official penalty mean | **0.99371** |
| top-1 median / mean / p90 error | 2342.7 / 3179.1 / 6951.7 m |
| top-1 frac within 5m / 100m | 0.0006 / 0.0214 |
| mean top-1 gallery similarity | 0.673 |

### 4b. Manual gallery eval, stride 8 (93 120 positions, `--device auto`)

| metric | value |
|---|---|
| soft official penalty mean | **0.99974** |
| soft median / mean / p90 error | 1987.1 / 2578.5 / 5358.6 m |
| soft frac within 5m / 100m | 0.0000 / 0.0044 |
| top-1 official penalty mean | **0.98882** |
| top-1 median / mean / p90 error | 2218.2 / 2999.6 / 6394.7 m |
| top-1 frac within 5m / 100m | 0.0013 / 0.0327 |
| mean top-1 gallery similarity | 0.714 |

### 4c. Pair retrieval metrics (val split, best checkpoint, from the stride-8 eval run)

| metric | value |
|---|---|
| val/median_error_m | **781.28 m** |
| val/mean_error_m / p90 | 2053.6 / 5757.5 m |
| val/median_rank | **15** |
| recall@1 / @5 / @10 | 0.126 / 0.314 / 0.428 |
| frac within 5m / 100m | 0.126 / 0.145 |
| pos sim vs hardest neg | 0.526 vs 0.648 |

## 5. Comparison vs pre-registered anchors (verified read-only against the live MLFlow DB)

### Stride 32, like-for-like vs exp5 FINAL weights (pre-registered success check)

| metric | exp5 final | new best-ep11 | verdict |
|---|---|---|---|
| soft official mean | 0.9997 | 0.99950 | better |
| top-1 official mean | 0.9990 | 0.99371 | better |
| top-1 median error | 3163.6 m | 2342.7 m | better (-821 m) |
| top-1 <=100m | 0.0038 | 0.0214 | better (5.6x) |
| soft median error | 2737.4 m | 2126.1 m | better (-611 m) |
| val median rank | 43 | 15 | better |

### Stride 8, like-for-like vs eval-exp5 best-epoch=11 (current best)

| metric | exp5 best-ep11 | new best-ep11 | verdict |
|---|---|---|---|
| soft official mean | 0.9984 | 0.99974 | **worse** |
| top-1 official mean | 0.9959 | 0.98882 | better |
| top-1 median error | 2145.1 m | 2218.2 m | slightly worse (+73 m) |
| top-1 mean / p90 | 2938.5 / 6030.1 m | 2999.6 / 6394.7 m | slightly worse |
| top-1 <=100m | 0.0157 | 0.0327 | better (2.1x) |
| top-1 <=5m | 0.0 | 0.0013 | better |
| soft median error | 1940.9 m | 1987.1 m | slightly worse (+46 m) |
| soft <=100m | 0.0057 | 0.0044 | worse |
| val median rank | 15 | 15 | tie |
| val/median_error_m (pair) | 895.8 m | 781.3 m | better (-115 m) |
| recall@1 / @5 / @10 | 0.109 / 0.301 / 0.424 | 0.126 / 0.314 / 0.428 | better |

**Verdict vs the pre-registered rule:** the run **beats exp5's final weights
decisively at stride 32** (every pre-registered signal improved) and improves
pair-retrieval metrics, top-1 <=100m and top-1 official penalty over exp5's own
best checkpoint. It does **not** beat eval-exp5 best-epoch=11 on the stride-8
soft official penalty (0.99974 vs 0.9984) or median errors — those remain
marginally better for exp5's best checkpoint. Overall: **mixed-to-positive**;
the lr-5e-4 + 30-epoch + best-checkpoint package clearly fixes the
final-weights collapse seen in exp5, but has not yet surpassed exp5's best
checkpoint on the fine-grained stride-8 gallery metric. The official penalty
stays saturated for all variants, so per the pre-registered rule the
decision rests on `loc/top1_median_error_m`, `loc/top1_frac_within_100m` and
`val/median_rank`: 2218 m / 0.033 / 15 vs 2145 m / 0.016 / 15 — a split
decision (median slightly worse, <=100m clearly better, rank tied).

## 6. Resources and failures

- GPU: RTX 4070, peak sampled 2 832 MiB of 12 282 MiB, util 7% sampled — no OOM.
- RAM: 16 GB total; free RAM ranged 3.0-5.1 GB during the run (lowest sample
  3.0 GB, above the 2 GB stop threshold); `data.num_workers=0` kept loader
  memory in-process. No data-loader failures, no crashes, exit code 0.
- Disk: checkpoints 3 x 270 MB in workspace-gitignored `checkpoints/`; MLFlow
  DB + artifacts in workspace-gitignored `mlruns/`; logs in gitignored `logs/`.
- Failures: none. Both commands exited 0.

## 7. What was and was not run

- RUN: full 30-epoch training; automatic BEST-checkpoint stride-32 gallery
  eval; manual BEST-checkpoint stride-8 gallery eval on GPU; 45/45 unit tests
  pre-flight; live-DB anchor verification (read-only).
- NOT RUN: confirmation-split seed-123 evaluation — the only confirmation-split
  tooling is the PR #10 frozen-embedding read-out analysis
  (`prototypes/extract_frozen.py` + `readout_optimizer.py --conf ...`) on branch
  `Nicola17/alternative-approaches`; switching branches was not authorized for
  this task. EMA variant not run (disabled in config to keep the exp5
  comparison controlled). No ring-negative, DINOv3, or other training was
  launched concurrently.

## 8. Next recommended controlled ablation

**EMA variant**: re-run the identical config with `trainer.ema_decay=0.999`
(`run.name=newmodel-resnet18-infonce-800x81-lr5e4-ema`) and evaluate with
`--ema`. Rationale: late-training oscillation persists at lr 5e-4 (best epoch
11 of 30; final epoch 2.1x worse than best) — EMA directly targets weight
oscillation while keeping every other controlled value identical, and the
implementation + tests already exist on this branch. Secondary option per the
experiment plan section 6: frozen-embedding read-out re-baselining on the new
best checkpoint (PR #10 tooling, needs the other branch/worktree).
