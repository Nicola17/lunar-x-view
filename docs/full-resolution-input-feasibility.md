# Full-resolution input feasibility smoke — 800x81 vs 1600x162

Bounded preparation-only smoke for the existing newmodel ResNet-18 InfoNCE
checkpoint. **No training, no accuracy evaluation, no test data.** Objective:
determine whether the existing `best-epoch=11.ckpt` can strict-load and encode
a controlled 2x panorama input (1600x162 vs the current 800x81) and measure
the resource cost before any resolution training ablation is considered.
Follows the project-notes §17 recommendation for an input-resolution sweep
and the owner's full-panorama priority.

- Script: `scripts/full_resolution_input_feasibility.py`
- Tests: `tests/test_full_resolution_input_feasibility.py` (19 tests)
- Pre-registered NEXT config (NOT run): `configs/newmodel_resnet18_infonce_1600x162.yaml`
- Raw report (gitignored): `cache/full_resolution_input_feasibility/report.json`
- Generated micro-caches (gitignored): `cache/full_resolution_input_feasibility/panoramas_{800x81,1600x162}/`

Environment: project venv (`C:/Users/nicol/lunar-x-view/solution/.venv`), CPU
only (`CUDA_VISIBLE_DEVICES` cleared), `num_workers=0`, torch 8 threads, no
downloads (`model.pretrained=false`, justified below), 3 GiB free-RAM stop
guard (never tripped). Read-only inputs: checkpoint, training config,
full-resolution TRAIN panoramas (Synology), resolved project data root
(verified 800x81 cache, map, labels). Live checkouts untouched.

---

## ADDENDUM (2027-01-02) — independent PREPARATION ACCEPTANCE on draft PR #18; the original GO wording below is SUPERSEDED

**Read this first.** The original smoke's technical measurements remain
valid, but its execution-readiness wording is superseded by later independent
reviews. A new reader must not mistake the original smoke for launch
readiness.

- **Original technical measurements remain valid:** strict checkpoint load
  (252 keys, 0 missing/unexpected, bit-identical overwrite verification),
  8/8 cache byte/pixel equivalence vs the verified 800x81 cache,
  deterministic finite (1, 128) encoding at both resolutions, and the
  measured CPU cost (~3.0x for 4x pixels) all stand as reported in §2-§5.
- **Superseded conclusions:** the original execution-target and
  gate-implementability conclusions are superseded by independent reviews.
  **`dinov3-test-adapter` is NOT the execution target.**
- **Execution target now:** `newmodel-1600x162-fixes` on draft PR #18
  (https://github.com/Nicola17/lunar-x-view/pull/18) at `f6e41c3`, derived
  from `Nicola17/newmodel-backbone` @ `72f284d`. Execution doc:
  https://github.com/Nicola17/lunar-x-view/blob/newmodel-1600x162-fixes/docs/newmodel-1600x162-execution.md
- **Independent evidence:** all seven original findings, the protocol
  corrections (A-E), and both final safety corrections (representative
  full-training-step Gate-1 smoke; RAM-guard POSIX process-group isolation)
  have independent PASS/ACCEPT evidence. The latest independent run passed
  230 CPU tests (50+72+108), preflight, and materialization checks
  (round-2 acceptance review, verdict ACCEPT, 2027-01-02).
- **PREPARATION ACCEPTANCE ONLY — not launch authorization.** Owner
  training-slot/RAM approval, actual Gate-1 GPU execution, the full 1600x162
  cache build, BEST-checkpoint val plus genuine seed-123 spatial-holdout
  confirmation, and leaderboard/submission review remain separate gates.
  **No 1600 training run or full cache exists.** The existing submission
  HOLD is unchanged. The pre-registered config referenced in §6 remains
  owner-gated and NOT authorized to run.

The original report body below is preserved unchanged as historical
evidence; no accuracy or leaderboard readiness is claimed anywhere in this
document.

---

## 1. Verdict

> **SUPERSEDED WORDING — historical record only.** The verdict below is the
> original smoke-time assessment. Its technical measurements remain valid,
> but its execution-target and gate-implementability conclusions are
> superseded by the addendum above: `dinov3-test-adapter` is NOT the
> execution target (now `newmodel-1600x162-fixes`, draft PR #18 @ `f6e41c3`),
> and this smoke is NOT launch readiness — PREPARATION ACCEPTANCE ONLY, with
> owner authorization, Gate-1 GPU execution, full cache build, BEST-checkpoint
> val + seed-123 holdout confirmation, and leaderboard/submission review
> still separate gates. The submission HOLD is unchanged.

**GO for coordinator review of the 1600x162 training preparation.** The
existing checkpoint strict-loads with full overwrite verification, encodes
1600x162 inputs deterministically with finite (1, 128) embeddings at ~3x the
800x81 CPU cost, and the deterministic BOX cache path reproduces the verified
800x81 cache byte-for-byte. The training launch itself remains owner-gated
(item 7); the pre-registered ablation and its decision gates are in §6.
**NO-GO for 3200x353 and native 6965x706** under the current hardware gate
(resource blockers in §7). No accuracy or leaderboard claim is made anywhere
in this document.

## 2. Strict checkpoint load (phase B)

Checkpoint: `alternative-approaches/checkpoints/newmodel-resnet18-infonce-800x81-lr5e4/best-epoch=11.ckpt`
(epoch 11, global_step 3456, pytorch-lightning 2.6.6), loaded into
`CrossViewTripletModule` built from `configs/default.yaml` +
`newmodel_resnet18_infonce_800x81_lr5e4.yaml` with `model.pretrained=false`.

| check | result |
|---|---|
| `load_state_dict(strict=True)` | OK — 252 keys, 0 missing, 0 unexpected |
| two different init seeds differed before load | True (overwrite proof is non-vacuous) |
| load changed parameter values vs init | True |
| params + buffers bit-identical across the two inits after load | True |
| forward outputs bit-identical across instances at 800x81 and 1600x162 probes | True |
| non-persistent `input_mean`/`input_std` buffers = ImageNet constants | True |
| **`model.pretrained=false` justified** (strict load overwrites every persistent param/buffer; remaining buffers are init-time constants) | **True** |

Because the strict load covers every persistent parameter/buffer and the only
non-persistent buffers are the fixed ImageNet normalization constants,
`pretrained=true` (which would download ImageNet weights) cannot change the
post-load model — so `pretrained=false` is safe and no download occurred.

## 3. Cache build + equivalence (phase A)

8 TRAIN/val panoramas selected deterministically (seed-42 spatial block split,
edge-margin 250 m, same rules as the training datamodule; 4 train + 4 val;
IDs: train 00983, 04774, 07089, 08377; val 00888, 02045, 05515, 07455). No
test panoramas or test labels touched. Both caches built with the existing
`src/pano_cache.py` BOX area-average path (`target_size(6965, 706, max_dim,
aniso=1)`), single-threaded, ~0.03 s/file.

| property | 800x81 | 1600x162 |
|---|---|---|
| target geometry (W x H) | 800 x 81 (verified) | 1600 x 162 (exact 2x) |
| angular sampling | ~0.45 deg/px | ~0.225 deg/px |
| output mode / size check | L, (800, 81) OK | L, (1600, 162) OK |
| file size per pano | 22.0-24.4 KB | 111.3-120.0 KB (~5.1x) |
| **equivalence vs verified train cache** | **8/8 byte- AND pixel-identical (SHA-256)** | n/a (no reference cache) |
| determinism (same input -> same SHA-256) | verified in tests | verified in tests |

## 4. Encoding smoke (phase C, batch 1, CPU)

Per-image pano-tower encoding of the 8 selected panoramas from the generated
caches, `model.encode_pano`, fp32, batch 1 (per-image timing; most
memory-conservative). All embeddings shape (1, 128), all finite, all
repeat-deterministic (`torch.equal` on repeated forward), first ID also
cross-instance deterministic.

| metric | 800x81 | 1600x162 | ratio |
|---|---|---|---|
| mean encode time / image | 19.8 ms | 60.2 ms | 3.0x |
| max encode time / image | 22.1 ms | 64.3 ms | 2.9x |
| per-image times (ms) | 18.9-22.1 | 54.5-64.3 | — |
| input pixels | 64,800 | 259,200 (4x) | 4x |
| embedding shape / finite | (1, 128) / all | (1, 128) / all | — |
| free RAM during phase | 3.31 -> 3.34 GiB | 3.34 -> 3.30 GiB | — |
| process working set / peak (whole smoke) | 1.17 / 1.20 GiB | 1.21 / 1.21 GiB | — |

A second independent run gave 18.8 ms / 52.0 ms means (same conclusions;
run-to-run CPU timing varies ~15%). Raw pre-normalization embedding norms
differ between resolutions (e.g. first ID: 11.42 at 800x81 vs 14.94 at
1600x162) — expected from different input statistics after BOX resize; **not**
an accuracy signal. Process peak working set for the entire smoke (two model
instances + checkpoint load for the overwrite verification) was 1.22 GiB;
free RAM fluctuated 3.30-3.78 GiB during the run (4.8 GiB at the coordinator
gate 05:03; other processes drive the fluctuation) — the 3 GiB guard never
tripped, but headroom on this machine is currently limited and must be
re-checked before any future run.

## 5. End-to-end gallery + query smoke (phase D, shape/bounds/finite only)

One 500-position gallery (64x64 map patches, stride 32 px, seed 42; patch
tower is resolution-independent, built once in 0.62 s, embeddings (500, 128)
all finite) + the same 8 queries at each pano resolution via the existing
`PanoMapPairDataset` / `encode_queries` / `MapGallery` / `knn_localize`
tooling. **Verification only — no localization metrics computed.**

| check | 800x81 queries | 1600x162 queries |
|---|---|---|
| z_pano / z_patch shape, finite | (8, 128) / (8, 128), all finite | (8, 128) / (8, 128), all finite |
| est_xy shape, finite, in map bounds | (8, 2), True, True | (8, 2), True, True |
| top1_xy finite, in map bounds | True, True | True, True |
| query+patch encode time (8 imgs) | 0.22 s | 0.44 s |

## 6. Pre-registered NEXT controlled training ablation (NOT launched)

Config: `configs/newmodel_resnet18_infonce_1600x162.yaml` — the newmodel
config with **exactly one controlled change**: `data.pano_dirname`
`panoramas_800x81` -> `panoramas_1600x162` (and the documentation shape
`model.pano.input_hw` [81, 800] -> [162, 1600]; ResNet is fully
convolutional + GAP, so no architecture change). Fixed: patch 64, hard
negatives 4 @ [400, 1000] m, ResNet-18 towers + ImageNet pretraining +
imagenet_norm, embed_dim 128, BN neck, symmetric InfoNCE tau=0.07, batch 32,
num_workers 2, lr 5e-4 cosine, 30 epochs, seed 42, EMA off, best-checkpoint
selection on val/median_error_m (min), stride-32 gallery, val split +
seed-123 confirmation protocol. Batch/num_workers changes are runtime-only
and must be disclosed in the run record if used.

Resource estimates (estimates, anchored to the §4 measurements; to be
verified by the gates below):

- Full 1600x162 cache build: 10,808 files x ~0.03 s ~ 5-6 min single-threaded
  (~1-2 min at 8 workers); disk ~1.24 GB (vs ~250 MB for 800x81).
- Training memory at 1600x162 fp32: per-sample forward activations ~85-90 MB
  (ResNet-18 feature maps at 162x1600) -> batch-32 forward+backward ~3-4 GB
  GPU (fits the RTX 4070 12 GB with headroom, must be measured); the same on
  CPU RAM (~4-6 GB with data loading) **exceeds the current ~3.4 GiB free-RAM
  headroom — CPU training at batch 32 is not feasible under the current gate;
  GPU required.**
- Pano encoding throughput scales ~3x per image vs 800x81 (measured CPU);
  the patch tower, gallery, and read-out are unchanged.

Decision gates (pre-registered, in order):

1. **Gate 0 (this smoke): PASS.** Strict load, cache equivalence, encoding,
   gallery shape/bounds/finite all verified.
2. **Gate 1 — GPU memory smoke:** batch-32 fp32 forward+backward at 1600x162
   on the RTX 4070; abort if peak VRAM > 10 GB. Pre-registered fallback:
   batch 16 + gradient accumulation x2 (effective batch 32 preserved;
   runtime-only, disclosed).
3. **Gate 2 — RAM gate:** free RAM >= 6 GiB before launch; 3 GiB stop guard
   during the run.
4. **Gate 3 — loop smoke:** 1-epoch `subset_train` run end-to-end before the
   full 30-epoch run.
5. **Gate 4 — evaluation protocol:** best-checkpoint selection identical to
   the newmodel baseline; seed-123 confirmation run required before any
   conclusion; comparison vs the newmodel 800x81 baseline under the same
   paired protocol. No conclusion from a single seed.

## 7. Not run, with exact blockers

| item | status | blocker |
|---|---|---|
| 3200x353 | NOT run (gate exclusion + resource) | 4x the 1600x162 pixels -> per-sample activations ~340-360 MB -> batch 32 ~11-12 GB VRAM, at/over the 12 GB GPU limit with no headroom; CPU RAM infeasible |
| native 6965x706 | NOT run (gate exclusion + resource) | 19x the 1600x162 pixels -> per-sample activations ~1.6-1.7 GB -> batch-1 training step ~3-5 GB, batch 32 ~50+ GB; exceeds 12 GB GPU and 16 GB RAM; would need gradient checkpointing/tiling = procedure change, violating the controlled ablation |
| full 1600x162 cache build | NOT run (bounded to 8 IDs) | none technical; estimates in §6; bounded by task scope |
| full validation / full test inference | NOT run | task scope; no test data touched |
| training, pseudo-labeling, submission | NOT run | item 7 owner-gated |

## 8. Limitations

- CPU-only, batch-1 timing; no GPU training throughput measured (training
  prohibited in this task). §6 memory figures are estimates pending Gate 1.
- 8 panoramas (4 train / 4 val); phase D verified shapes/bounds/finite only.
  **No accuracy or leaderboard claim is permitted from this smoke.**
- Determinism verified within-process on CPU (8 threads); cross-process or
  cross-thread-count determinism not verified.
- Free-RAM headroom was limited during the run (3.30-3.78 GiB observed vs
  4.8 GiB at the coordinator gate); the guard never tripped, but the gate
  must be re-checked before future runs.
- Raw embedding norms differ across resolutions (input statistics change
  under BOX resize); reported for completeness, not as a quality signal.
- The 1600x162 cache exists only for the 8 selected IDs; the verified-cache
  equivalence check applies to 800x81 only (no 1600x162 reference exists).

## 9. Test evidence

`python -m unittest tests.test_full_resolution_input_feasibility
tests.test_pano_cache tests.test_resnet_encoder` — **43 tests, all pass**
(project venv, CPU, 3 GiB guard respected). The 19 new tests cover: 1600x162
target geometry (+ 800x81/200x81 preservation, exact-2x relation), deterministic
BOX conversion at 1600x162 (byte/pixel identity vs the reference PIL logic),
arbitrary-size ResNet forward at both resolutions, strict checkpoint
compatibility (saved state dict strict-loads into a differently-initialized
module with bit-identical outputs at both sizes; key-mismatch rejection),
patch-tower resolution independence, selection determinism/edge-margin, and
the RAM guard + process memory counters.
