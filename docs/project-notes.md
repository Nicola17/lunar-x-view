# Lunar X-view — Project Notes

Living document capturing what we **verified**, **decided**, and **built** while exploring the
ESA Kelvins Lunar X-view challenge. Written for humans and agents starting work in a new
workspace. Facts are tagged **[official]** (quoted from challenge pages, fetched directly),
**[measured]** (computed from the local data), or **[inferred]**.

---

## TL;DR for a new training workspace

- **Task:** localize the 10,000 test panoramas (x, y in meters) against the *test* region's
  orbital map. Score = gated exponential penalty per panorama: free ≤ 5 m, max ≥ 100 m.
- **Data:** train split at `<data-root>/train_extracted/train/` (`labels.csv`, `map/`,
  `panoramas/`). **Ready-to-train downsized panos already exist at
  `<data-root>/train_extracted/train/panoramas_200x81/`** — 200×81 px, 10,808 files,
  filenames identical to `panoramas/`, so `labels.csv` maps 1:1 (§7).
- **Resolution pick:** `max200 aniso` = 200×81 (longest side 200 px, 20:5 anisotropy
  preserved, BOX area-average resampling) — see §7 for the comparison that led here.
- **Conventions that will bite you if ignored:** pano center column = North; map sun is
  fixed and shines from image-right; pano angles run counterclockwise while the sun azimuth
  behaves clockwise (§3). 5 m free radius = **1 map pixel** (§3.3).
- **Repo conventions:** see `AGENTS.md` — every notebook code cell gets a
  goal/how/interpretation doc cell above it; execute notebooks before committing; data lives
  outside git.
- **Code state:** everything from the exploration sessions is on `main` (PRs #2, #3, #4 all merged) — see §10 for the map. The training infrastructure (Lightning + triplet loss + MLFlow + YAML configs + sweeps) is new in this workspace — see §12.

---

## 1. The challenge

**[official]** ESA Kelvins "Lunar X-view" (https://kelvins.esa.int/lunar-x-view/),
Nov 1 2026 – Mar 31 2027. Cross-view geolocalization on the Moon: match ground-level 360°
panoramas to an orbital map, **pixels only** — no GPS, no elevation model (DEM), no local time.

**Scoring [official]:** per-panorama gated exponential penalty — 0 if error ≤ 5 m,
1 if error ≥ 100 m, exponential curve in between (β = log(100)/160). Lower total wins;
"absolute zero" = every panorama within 5 m.

**Splits [official]:** two **distinct** lunar regions rendered by PANGU — `train`
(10,808 labeled panoramas + map + labels.csv) and `test` (10,000 unlabeled panoramas +
**its own map**). Each region ships its own `map/` (png + metadata json), so the aerial
view is **not** the same image between train and test; only the rendering pipeline
(5 m/px, orthographic, fixed map sun) is shared.

## 2. Data at a glance **[measured]**

| Item | Value |
|---|---|
| Train panoramas | 10,808 PNGs, 6965×706 px, 8-bit grayscale (mode `L`) |
| `labels.csv` | `panorama_id,x,y` — **meters**, PANGU Cartesian; 10,808 rows; 0 NaNs; 0 duplicate ids; filename set identical to `panoramas/` |
| Train map (ROI3) | 1594×3942 px @ 5 m/px ≈ 7970×19710 m (~8.0 × 19.7 km, ~157 km²); bounds x ∈ [−3990, 3980], y ∈ [−9855, 9855]; orthographic; uint8, native min = 36 (no pure-black pixels natively) |
| Label ranges | x ∈ [−3486, 3478] m, y ∈ [−9353, 9352] m — all 10,808 inside map bounds |
| Sampling density | nearest-neighbor distance median ≈ **131 m** (min 47, max 403; 2000-point sample) |
| Edge proximity | 6.2 % of labels within 640 m of a map edge; 17.8 % within 960 m |
| Data locations | data root one level above the repo: `.../lunar-x-view/` containing `train.zip`, `train_extracted/`, `test.zip`. `test.zip` download was **still in progress** during this session — verify before use |

## 3. Conventions — read before writing any geometry code

### 3.1 Panorama orientation **[official + official figure]**

Data page, verbatim: *"The viewpoint of the camera for a panorama is always **exactly 2.5m
above ground** with zero pitch and zero roll. The orientation of each panoroma is such that
the horizontal center line corresponds to the North direction **(0°)**."*

The official orientation figure on the same page pins down the full mapping:

- bearing θ ↔ panorama column: **c = W · (0.5 − θ/360) mod W** — center column = 0° (North),
  left quarter = 90°, left/right edges = 180°, right three-quarter = 270°
- map direction of bearing θ: **d(θ) = (−sin θ, cos θ)** in (X, Y), with +X image-right and
  +Y image-up (so 0° = up, 90° = left, 180° = down, 270° = right)
- ⇒ pano angles increase **counterclockwise / leftward** from center.

Helpers implementing exactly this: `bearing_to_column` / `column_to_bearing` in
`src/augmentations.py` (on `main`, merged via PR #3).

> ⚠️ `src/data_loading.py` **on main** still contains older `pano_angle_to_column` /
> `column_to_pano_angle` helpers that assume column 0 = 0° — inconsistent with the official
> figure. Do not use them for geometry; fix them or use the `augmentations.py` helpers.

### 3.2 Illumination **[official + measured]**

- **Map sun is FIXED [official]:** *"The illumination conditions for those maps are
  **always** a sun azimuth of 90° and a sun elevation of 20°"* — plural "maps" ⇒ both train
  and test maps. The map metadata JSONs contain **no illumination fields**, so this guarantee
  rests on the challenge text alone.
- **Pano sun VARIES [official]:** *"The local time at which the panoramas are rendered
  varies, providing different sun azimuth and sun elevation angles."*
- **Measured on the train map** (two independent methods — crater morphology on zoomed crops
  and angular brightness profiles of ~25 auto-detected craters — agreeing): the sun shines
  from **image-right (+X)**; shadows fall toward **image-left (−X)**; consistent across the
  whole map. Shadow length ≈ height / tan(20°) ≈ 2.75 × height.
- **Convention gotcha [inferred from measurement]:** the sun azimuth "90°" behaves like a
  **clockwise compass bearing** (90° = East = +X, with +Y = North up), while panorama angles
  run **counterclockwise** (90° = −X). *Same number, opposite directions.* Never mix the two
  conventions in one formula.
- Test-map illumination was **not** verified (test.zip incomplete during the session) —
  re-measure with the same crater-shadow method when it finishes downloading.

### 3.3 Coordinates **[official metadata + measured cross-check]**

- Labels are in **meters**. Conversion (from map metadata):
  `col = (x − xmin)/5 − 0.5`, `row = (ymax − y)/5 − 0.5` (fractional pixel-center indices).
- Cross-check reproduced independently in two notebooks: pano `00001.png` at
  (−3237.6, 7156.1) m → (col 150.0, row 539.3).
- **Scale:** 5 m free radius = **1 map pixel**; 100 m max penalty = 20 px; pano angular
  resolution ≈ 0.052°/px. ⇒ the matcher needs **sub-pixel precision** (coarse-to-fine search
  + soft top-k centroid read-out, not argmax over cells).

### 3.4 Unavailable by design **[official]**

No GPS, no DEM, no local time — pixels only. Map metadata JSONs contain geometry only
(no illumination fields).

## 4. Sampling implications **[measured]**

- NN median ≈ 131 m ⇒ **random train/val splits leak** (near-duplicates across the split).
  Use spatially-blocked splits (held-out grid regions) to mimic the train→test region shift.
  Implemented as `spatial_block_split` in `src/pair_dataset.py` (branch
  `vibe/augmentation-pipeline`).
- Edge labels (6.2 % within 640 m, 17.8 % within 960 m of an edge) get **zero-padded**
  patches from `LunarMap.get_patch`; rotation moves the padding into view (measured: 0
  zero-pixels at yaw 0°/90°, 126 at 37° for an edge label). Filter with `edge_margin_m` for
  training positives; keep padding at inference (the slider reaches edges too — realistic).

## 5. Approach direction (discussed, not yet implemented)

- Endorsed shape: **two encoders** (panorama + map patch) → shared embedding via contrastive
  loss (InfoNCE) → **nearest-neighbor retrieval** over a dense map-tile grid. Orientation is
  *known* (center = North), so no orientation estimation is needed — exploit the
  column↔bearing cue instead of augmenting it away.
- Open references found:
  - `lobarrel/lunar-x-view` — complete pipeline for this challenge (dual-encoder InfoNCE,
    DeiT-S, geographic validation, submission writer): https://github.com/lobarrel/lunar-x-view
  - Kelvins discussion #121 — two-tower retrieval (ResNet-34 pano + ResNet-18 tiles, dense
    grid + soft top-k centroid read-out): https://kelvins.esa.int/lunar-x-view/discussion/121/
  - Sample4Geo (hard-negative mining, ICCV 2023): https://github.com/Skyy93/Sample4Geo ·
    https://arxiv.org/abs/2303.11851
  - Nguyen et al., SPAICE 2026 (planetary cross-view; no code released):
    https://arxiv.org/abs/2606.29821
  - Censible, Nash et al. ICRA 2024 (JPL; PDF public, no code):
    https://www-robotics.jpl.nasa.gov/media/documents/2024_Global_Localization_ICRA.pdf
- **Admin [official rules page]:** AI-agent use must be **disclosed on the Discussion board**
  to be eligible for the final ranking (minimum: model + harness names/versions). Agents may
  not post or submit — the human companion does. Submission limit: 1 per 24 h; the leaderboard
  during the competition scores only a subset of the test set.

## 6. Augmentation analysis — conclusions

Full analysis with executed demos, merged via PR #3 (branch `vibe/augmentation-pipeline`
retained for reference): `notebooks/03_augmentations.ipynb`, `src/augmentations.py`, `src/pair_dataset.py`,
`src/datamodule.py`.

- **Rotation = world yaw** (terrain + sun rotate together). It does **not** simulate a new
  sun: rigid rotation preserves sun-terrain shading, while a real sun change relights each
  feature (requires surface normals / DEM — unavailable). Verified numerically: synthetic
  marker sign test + a 20-example arbitrary-angle gallery, **20/20 PASS** (landmark bearing
  shifts by exactly the yaw; max deviation 0.4 columns).
- Orientation is **fixed at test** ⇒ rotation augmentation teaches an invariance that isn't
  needed. Single-view rotation breaks the valid column↔bearing cue; **joint** rotation (both
  views) keeps pairs geometrically consistent. An A/B accuracy experiment was designed
  (spatially-blocked val + `yaw_augment` flag) but not run — it needs a trained model.
- Pano sun diversity **already exists** across the 10,808 training panos (local time varies),
  so the pano-vs-map relative sun angle already varies across samples — exactly the test
  condition.
- **Use instead:** photometric jitter on panos only (gamma/brightness/contrast ≈ sun
  intensity/elevation); position jitter + hard negatives at 100–1000 m; spatially-blocked
  validation. **Deliberately not:** single-view rotation, flips, map photometric jitter, noise.

## 7. Resolution & on-disk cache — DECIDED

Compared in `notebooks/04_resolution_previews.ipynb` (on `main`, merged via PR #4):
10×10 (696×70), 20×10 (348×70), 20×5 (348×141), max200 aniso (200×81), max200 iso (200×20).
Findings: bilinear **aliases badly at 20×** (use BOX/LANCZOS); anisotropic reductions change
the aspect ratio (non-square pixels) and the bearing-per-column (~1.03°/col at 20× on x vs
0.052° full res); 20×5 keeps 2× the vertical rows of 20×10.

**Decision: `max200 aniso` = 200×81** — longest side capped at 200 px, 20:5 (4:1) anisotropy
preserved, BOX resampling.

**Executed:** `scripts/convert_panoramas.py` converted all 10,808 panos into `<data-root>/train_extracted/train/panoramas_200x81/`
(**83 MB vs 27 GB**). Verified: all files 200×81 mode `L`, filename set identical to the
originals (labels.csv maps 1:1), brightness preserved within 0.04, visual spot-check OK.
The script is parallel, resumable, atomic (temp + rename) and self-healing (validate-on-skip)
— it detected and reconverted one partial PNG left by an interrupted run.

**Point training at it** (works with `src/data_loading.py` on main, no other changes):

```python
PanoramaDataset(pano_dir=<data-root>/train_extracted/train/panoramas_200x81,
                labels_csv=<data-root>/train_extracted/train/labels.csv)
```

## 8. Repo conventions

See `AGENTS.md` (on `main`, merged via PR #4):

- every **code cell** in any notebook gets an extensive goal / how / how-to-interpret
  markdown cell directly above it;
- execute notebooks top-to-bottom and commit the outputs;
- data lives outside git (`data/` symlink; `*.png`, `*.csv`, `cache/` are gitignored).

## 9. Notebooks inventory

| Notebook | Location | State |
|---|---|---|
| `01_data_exploration.ipynb` | `main` | code-fixed (meters keys, data root, scoring claims) but old doc style |
| `02_train_data_exploration.ipynb` | `main` | full data exploration, per-cell documented, executed |
| `03_augmentations.ipynb` | `main` (merged PR #3) | augmentation lab incl. 20-example arbitrary-angle yaw gallery (20/20 PASS), per-cell documented, executed |
| `04_resolution_previews.ipynb` | `main` (merged PR #4) | resolution comparisons incl. max200 variants + disk-cache demo, per-cell documented, executed |

## 10. Where things live (final state: all merged to `main`)

| Content | Location |
|---|---|
| `main` | everything: notebooks 01–04; `src/` scaffold + `augmentations.py`, `pair_dataset.py`, `datamodule.py`; `configs/` (incl. augmentation section); `scripts/convert_panoramas.py`; `AGENTS.md`; `docs/project-notes.md`; updated `README.md` |
| merged PRs | #1 (scaffold), #2 (notebooks 01/02), #3 (augmentation pipeline + notebook 03), #4 (resolution notebook 04 + conversion script + this doc) — all merged with merge commits |
| retained branches | `vibe/train-data-exploration-notebook`, `vibe/augmentation-pipeline`, `vibe/resolution-previews` kept for reference; safe to delete |
| data (outside git, shared Synology folder) | `train_extracted/train/{labels.csv, map/, panoramas/ (27 GB), panoramas_200x81/ (83 MB)}`; `train.zip`; `test.zip` (verify download state) |

## 11. Open questions / next steps for the training workspace

1. Verify `test.zip` finished downloading; extract it; re-measure the test-map sun direction
   (crater-shadow method, §3.2) and compare metadata with train.
2. ~~Choose an architecture (§5 references) and implement the two-tower contrastive baseline;
   evaluate on a spatially-blocked validation split (§4).~~ → DONE in §12 (triplet-loss
   baseline; InfoNCE/DeiT-S remains an option for the next iteration).
3. Optional A/B: joint-yaw augmentation on/off (flag `yaw_augment` exists in `src/pair_dataset.py` on `main`).
4. Decide whether to fix the stale angle helpers in `src/data_loading.py` on `main` (§3.1).
5. Before any submission: disclose AI-agent usage on the Kelvins Discussion board (§5) —
   submissions are human-only, 1 per 24 h.

## 12. Training infrastructure — DECIDED & VERIFIED (Lightning + MLFlow + YAML)

First end-to-end training pipeline, implemented and smoke-verified on CPU (no GPU needed).

**Stack:** PyTorch + Lightning 2.x, MLFlow 3.x (local sqlite store at `mlruns/mlflow.db`,
artifacts in `mlruns/artifacts/`; the plain filesystem backend is deprecated in MLFlow 3.x),
OmegaConf YAML configs. Install: `uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -r requirements.txt`.

**Files:**

| Content | Location |
|---|---|
| Config system (YAML merge + dotlist overrides + data-root auto-detect) | `src/config.py` |
| CNN encoders (two independent towers) | `src/encoders.py` |
| LightningModule: triplet loss, metrics, MLFlow artifacts | `src/triplet_module.py` |
| Lightning DataModule (reuses `pair_dataset.py`) | `src/lit_data.py` |
| Embedding-health plots (Agg backend) | `src/embedding_viz.py` |
| Training entry point | `scripts/train.py` |
| Sweep launcher (grid/random) | `scripts/sweep.py` |
| Configs | `configs/default.yaml` (always the base), `configs/smoke.yaml` (CPU smoke), `configs/sweeps/*.yaml` |

**Model:** two independent CNN towers (stride-2 Conv-BN-ReLU blocks + adaptive pool to a
coarse grid + linear head) map a 200×81 panorama and a 64×64 map patch (320 m) to a shared
D-dim embedding (default D=128), L2-normalized. Normalization structurally prevents the
all-zeros collapse; the triplet margin prevents constant-vector collapse.

**Loss (defined for this first implementation):** batch-hard triplet margin loss on cosine
similarity, `L = relu(sim(anchor, hardest_neg) − sim(anchor, pos) + margin)` (margin 0.2).
Anchor = panorama, positive = its map patch; negatives = all other in-batch patches **plus**
explicit hard negatives sampled 400–1000 m away (`data.hard_negatives`; min offset > patch
width 320 m so negatives never overlap the positive patch — at 100–300 m offsets the
"negative" shares most of its terrain with the positive and fights the positive pull).
`loss.symmetric=true` also anchors patches against in-batch panos so both towers train in
both directions.

**Verified finding — embedding collapse at init, fixed with a BN neck [measured]:** the
first smoke runs exposed (via the health metrics, exactly as intended) that training was
stuck at the margin floor: `pos_sim ≈ hardest_neg_sim`, loss flat, recall flat. Diagnosis
on untrained encoders: the pooled post-ReLU features are tiny at init, so the fc **bias**
dominated the embedding — every input mapped to nearly the same vector (train-mode offdiag
cosine +0.75 pano / +0.41 patch; 99 % of the embedding direction was the common mean).
Cosine triplet loss then has no per-sample signal (pushing positives up pushes all
negatives up equally — a degenerate equilibrium). Fix: **BN neck** (`model.bn_neck: true`,
BatchNorm1d on the embedding, fc bias removed) — standard ReID/metric-learning practice.
After the fix, train-mode init offdiag cosine ≈ −0.01 (healthy spread) and an 8-epoch CPU
demo showed real learning: val offdiag cos 0.98 → 0.07, recall@5 0.02 → 0.10 (monotonic),
loss 0.34 → 0.21. Without the fix the same demo was completely flat (loss 0.201 = margin
floor for all 8 epochs, recall@5 0.02 throughout).

**Config system:** `configs/default.yaml` is always the base; `--config` layers YAML files
left-to-right; trailing `key=value` CLI args (OmegaConf dotlist) override everything.
Data root auto-detects (env `LUNAR_XVIEW_DATA_ROOT` → config → repo parent → `data` symlink →
main git checkout, so Orca worktrees work out of the box). Every run logs the full flattened
config as MLFlow params + `config/resolved_config.yaml` artifact.

**Hyperparameter search:** `scripts/sweep.py --sweep <yaml>` runs grid or random search over
YAML-defined parameters; each run is a normal training run tagged `sweep_id=<id>`; afterwards
a summary sorted by `val/median_error_m` is printed and saved to
`sweep_results/<id>/summary.csv` (per-run logs in the same dir). Sequential by default
(`run.max_parallel`), sqlite backend allows parallelism. Example:
`configs/sweeps/lr_margin_grid.yaml`. (Optuna integration is a possible later step; the
YAML+dotlist mechanism already covers grid/random search without new dependencies.)

**MLFlow reporting — what to look at** (all verified present in a real run):

- *Loss components* (`train/*`, per step + epoch): `loss`, `pos_sim`, `hardest_neg_sim`,
  `active_triplets` (fraction of triplets violating the margin — should fall toward 0),
  `grad_norm`, `pano/patch_raw_norm`, `lr-AdamW`.
- *Retrieval quality* (`val/*`, spatially-blocked split): `recall_top1/5/10`, `median_rank`,
  and the challenge-relevant **geographic** metrics: `median_error_m`, `mean_error_m`,
  `p90_error_m`, `frac_within_5m`, `frac_within_100m` (top-1 retrieved patch center vs true
  position — robust to the ~131 m pano spacing where recall@k underestimates quality).
- *Embedding health* (`val/*`): `pano/patch_participation_ratio` (effective dimensionality;
  healthy ≈ min(N, D), collapse → 1), `pano/patch_offdiag_cos` (mean pairwise cosine;
  collapse → 1), `pano/patch_raw_norm_mean/std` (pre-normalization; shrinking = dying head),
  `pano/patch_dim_std_mean` (per-dimension spread; collapse → 0), `pos_sim` vs
  `hardest_neg_sim` (the achieved margin gap).
- *Artifacts* (`embedding_health/`, every `logging.artifact_every_n_epochs` epochs):
  `embedding_pca_eXXX.png` (PCA of both embedding spaces colored by ground-truth x/y —
  healthy embeddings show smooth spatial structure), `similarity_heatmap_eXXX.png`
  (pano×patch cosine matrix; diagonal should light up), `sim_histograms_eXXX.png`
  (positive vs hardest-negative distributions; the gap between them is the achieved margin).

**Verification done (CPU, this laptop):** `configs/smoke.yaml` (256 train / 128 val samples,
2 epochs, tiny model) runs end-to-end in ~1 min; MLFlow run contains 42 params, 31 metrics
with per-epoch history, resolved-config artifact, and 3 plots × 2 epochs (valid PNGs);
`mlflow ui --backend-store-uri sqlite:///$PWD/mlruns/mlflow.db` serves the runs (HTTP 200);
the example 4-run grid sweep completed 4/4 with correct tags/params and a sorted summary CSV.
An 8-epoch demo (1024 train / 256 val, default architecture) initially exposed the
init-collapse described above (flat loss/recall); after the BN-neck fix two such demos
learn (recall@5 0.02 → 0.07–0.10, recall@1 up to 4×, val offdiag cos → 0.07, loss
0.33 → 0.21). Remaining slowness is a training-config question (epochs/data/lr/mining —
what the sweep infra is for), not an infrastructure one.

## 13. Localization evaluation — two-part validation (gallery + kNN)

Added after the first training infra (§12), before the first full training run.

**Two-part validation** (user requirement): (1) the same metrics computed during
training validation — pair retrieval + embedding health, via the shared
`retrieval_metrics` / `health_metrics` functions (refactored to module level in
`triplet_module.py`); (2) the actual position-finding workflow on the aerial map:
precompute a **gallery** of map-patch embeddings over a grid of positions
(`src/localization.py: MapGallery` — stride/region/cap configurable for speed
subsets), then **kNN-localize** each validation panorama with a **soft top-k
centroid** read-out (softmax-weighted average of top-k positions, sub-grid
precision per §3.3; plain top-1 argmax also reported), scored in meters with the
**official challenge penalty** (`src/scoring.py`: 0 ≤ 5 m, 1 ≥ 100 m, gated
exponential between).

**Files:** `src/localization.py` (gallery, kNN, metrics), `src/evaluate.py`
(`run_evaluation` — shared orchestration), `scripts/evaluate.py` (standalone CLI:
`python scripts/evaluate.py --checkpoint checkpoints/<run>/last.ckpt [--config ...]
[eval.* overrides] [--no-mlflow]`), plots in `src/embedding_viz.py`
(`plot_localization_map` — map with gallery grid, true vs estimated positions,
error-colored lines; `plot_error_histogram` — log-scale errors with the 5/100 m
gates), `eval:` section in `configs/default.yaml`, and an optional post-training
hook in `scripts/train.py` (`eval.run_after_training=true` runs part 2 at the end
of fit, logging into the same MLFlow run; part 1 is already logged every epoch).
Standalone evals create their own MLFlow run tagged `stage=localization-eval`.

**Verified findings this round:**

- **Checkpoint staleness bug [measured]:** Lightning 2.6's `ModelCheckpoint`
  only writes `last.ckpt` *when a monitored top-k checkpoint is saved* (i.e. on
  metric improvement) — in two 8-epoch demo runs `last.ckpt` was stuck at
  epoch 1/2 while training completed epoch 7 (file epochs matched the
  metric-improvement epochs exactly). Fixed with two callbacks: a monitored
  `save_top_k=1` for `best-*.ckpt` and an unmonitored every-epoch callback
  keeping `last.ckpt` fresh. Conclusively tested with `trainer.checkpoint_monitor=epoch`
  (a metric that can never improve after epoch 0): best stayed at epoch 0 while
  `last.ckpt` correctly reached the final epoch. Monitor/mode are now config
  keys (`trainer.checkpoint_monitor`, `trainer.checkpoint_mode`).
- **MPS support [measured]:** the full pipeline (train + val + gallery eval) runs
  on Apple MPS after fixing a float64 collate issue — `pair_dataset.py` returned
  `yaw_deg` as a Python float, which default-collates to float64 and MPS rejects
  it when Lightning moves the batch to device; now a float32 tensor. MPS smoke
  run: ~9 s vs ~90 s on CPU for the same 2-epoch smoke + eval. CPU remains the
  default-safe fallback (`trainer.accelerator`).
- **Evaluation verified:** standalone eval on a demo checkpoint produced the full
  report (part 1 + part 2, worst-5 estimates with pano ids), an MLFlow run with
  21 `val/` + 19 `loc/` metrics, `stage=localization-eval` tags, and the
  localization-map + error-histogram artifacts (visually checked: untrained
  models collapse estimates toward the map center — the plot shows it clearly).
  Standalone eval runs are explicitly marked FINISHED (no trainer to finalize).
  Post-training hook tested end-to-end (loc metrics land in the training run).
- **`LunarMap.get_patch` edge bug [measured, fixed]:** the first full-data
  training run crashed in a DataLoader worker: hard negatives sampled near map
  edges produce centers *outside* the map, and the old padding logic sliced with
  negative indices (Python wraparound → a 3939-row "patch" → broadcast crash).
  The old code also misaligned edge patches (padding centered instead of
  anchoring content at its correct offset — up to ~half the pad width of
  positional error). Rewrote `get_patch`/`get_patch_at_pixel` (clamped slices,
  content placed at its true offset, far-outside centers → all-zero patch) and
  made hard-negative sampling resample/clamp into the map (`_negative_xy`).
  Verified: inside-center patches byte-identical to plain slices (backward
  compatible), center-pixel invariant over an edge/interior grid, correct
  top/bottom overflow placement, 150 edge labels × 4 negatives with zero
  mostly-zero negatives. ~18 % of labels sit within 960 m of an edge (§2), so
  this would have corrupted or crashed any full-data run.
- **8 GB RAM constraint [measured]:** this laptop has 8 GiB total, mostly used by
  user apps (Firefox etc.); 8 spawn DataLoader workers (~300 MB each, torch
  re-import) got a worker OOM-killed (signal 9) mid-run. Mitigations now in
  place: `num_workers=2` for real runs, a local data copy at `cache/lunar-x-view`
  (95 MB, gitignored; `data.root=cache/lunar-x-view`) so few workers suffice,
  and `--resume auto` / `trainer.resume` support in `scripts/train.py`
  (continues from `checkpoints/<run.name>/last.ckpt`; verified: a resumed run
  starts at the saved epoch and metric steps continue from the restored
  global_step; the resumed segment appears as a new MLFlow run of the same name).

## 14. Leaderboard context (fetched from kelvins.esa.int, Jan 1 2027)

Live leaderboard (https://kelvins.esa.int/lunar-x-view/leaderboard/leaderboard):
score = SUM of per-panorama penalties over the test set, lower is better,
scale 0 (perfect) to 10,000 (nothing localized); `#loc <100m` counts the
public scored subset (5,000 panos). Top entries: star / Argus / devtofu /
ATLAS / iLunatici at **0.0** with #loc 5000/5000 (everything within 100 m,
essentially all within 5 m); The-Dawgs 0.047; Hirotaka 0.42; Kaan 19.4
(#loc 4998); mid-pack ABBC 367, 航moon 432; bottom cluster 9,998–10,000 with
#loc 0–16 (teams that localized ~nothing; e.g. the AI-built "GPT-6 Astra
Ultra" entry sits at 8,699).

**Our full-01 baseline (train-region val split, NOT a submission — agents may
not submit per rules §5):** mean penalty 0.9999/pano, #loc<100m ≈ 0.06 %
(1 of 1,589). Normalized to the leaderboard scale (mean × 10,000) ≈ **9,999**
→ bottom cluster, same level as teams that localized nothing. Caveats:
different region (train vs test map), val split vs test set, and the
leaderboard aggregation (10,000-pano sum vs 5,000 public subset) is inferred
from the 0–10,000 scale and the #loc column. Gap to leaders is orders of
magnitude: they are at ~0 mean penalty (all panos ≤ 5 m), we are at ~1.0
(all panos ≥ 100 m). Because the penalty saturates at 100 m, score only
starts moving once panoramas get under 100 m, then under 5 m.

**Correction/refinement from the official scoring + rules pages (fetched Jan 1 2027):**
- Official formulas: penalty p(d) = 0 for d≤5 m, (1−e^(−β(d−5)))/(1−e^(−β·95)) for
  5<d<100, 1 for d≥100, β=log(100)/160 — matches src/scoring.py exactly.
- **public score = 2 · Σ over P**, where P is the public subset = 50 % of the test
  set (5,000 of 10,000 panos); **final score = Σ over ALL test panos**, revealed
  after the submission period ends (Mar 31 2027), when all submissions are
  re-evaluated on the entire test set. (My earlier "sum over 10,000" inference
  was wrong in mechanism but equivalent in scale: 2 × 5,000 × max-penalty 1.0
  = 10,000, which is why the bottom entry shows exactly 10000.0.)
- Leaders at 0.0 therefore mean: every one of the 5,000 public panos within 5 m
  (1 map pixel) — the "absolute zero" the scoring page names as the goal.
- Rules: final ranking determined after the deadline on the full test set; **ties
  share the ranking, no tie-breaker**; final ranking subject to rules conformance
  incl. mandatory AI-agent disclosure (failure may disqualify / revoke victory).
- Penalty curve (computed with src/scoring.py): 6 m→0.03, 10 m→0.14, 20 m→0.37,
  30 m→0.55, 50 m→0.78, 100 m→1.0. Mean penalty 0.5 ≈ ~27 m typical error,
  0.25 ≈ ~14 m, 0.1 ≈ ~8 m. The metric saturates below 5 m (no reward for
  sub-5 m precision) and above 100 m.

## 15. Experiments: InfoNCE vs VAE latent — exp1/exp2 analyzed; exp3 canceled

Goal: two comparable experiments on identical data/split/budget, evaluated with the
identical two-part validation (§13), to test (a) whether InfoNCE fixes the triplet
plateau observed in full-01 (loss flat at margin floor, pos_sim < hardest_neg_sim,
participation ratio ~2/128), and (b) whether a generative (VAE) latent improves
retrieval over a purely discriminative one.

**Common protocol (both experiments):** local data cache; seed 42 → identical
spatial-block split; same backbone (ConvEncoder channels [32,64,128,256], pool pano
[4,8] / patch [4,4]); embed_dim 128; batch 32; num_workers 2; MPS; lr 1e-3 cosine;
20 epochs; default augmentations (photometric pano, 4 hard negatives @ 400–1000 m);
post-training full gallery eval (stride 32 px → 5856 positions, 1589 queries).
Comparison metrics: val/recall_top1/5/10, val/median_error_m, loc/soft_median_error_m,
loc/soft_official_score_mean, val/pano_participation_ratio, train/pos_sim vs
train/hardest_neg_sim. Reference baseline (full-01, triplet): val/median_error_m
2809 m, recall@5 0.039, loc soft median 3746 m, official mean penalty 0.9999,
PR 1.93, pos_sim 0.0004 < hardest_neg_sim 0.0024.

**Experiment 1 — InfoNCE (discriminative).** loss.type=infonce, symmetric both
directions; denominator = in-batch candidates + explicit hard negatives
(pano-anchored direction); temperature τ=0.07 fixed (learnable option later).
Implementation: one new loss branch in the LightningModule + config keys
(loss.type, loss.temperature). Hypothesis: pos_sim crosses above hardest_neg_sim,
loss drops below log N ≈ 3.6 (random-chance reference), PR climbs off ~2.

**Experiment 2 — VAE latent (generative).** Recommended design = hybrid, because a
pure reconstruction VAE has no term tying the two towers' latents together (pano and
patch latents of the same location would be unrelated → kNN in latent space
meaningless). Design: each encoder outputs μ and log σ² (two heads on the pooled
features); z = μ + σ·ε (reparameterization) feeds a per-view decoder reconstructing
the input view (pano → 1×81×200, patch → 1×64×64, sigmoid, MSE; mirror-style
upsampling decoder with final interpolate to exact size). Matching loss = InfoNCE
on μ (deterministic; eval retrieval also uses μ; config flag vae_match_on mu|z).
Total loss = InfoNCE(μ) + β_t·KL(q(z|x)‖N(0,I)) + γ·MSE(recon), β annealed linearly
0→β_max over the first 5 epochs (KL warmup against posterior collapse); defaults
β_max=0.1, γ=1.0, all configurable. New metrics: train/val KL, recon MSE, fraction
of latent dims with KL≈0 (posterior-collapse indicator), μ std. Risks: posterior
collapse (mitigated by warmup + matching on μ; watched via per-dim KL), recon-vs-
matching tension (β, γ control it; pixel MSE on grayscale lunar images is
low-frequency dominated, so recon stays a regularizer, not the objective), decoder
compute/memory on 8 GB MPS (keep decoders small). Alternative variant if preferred:
cross-reconstruction (decode z_pano → patch pixels and z_patch → pano pixels, no
explicit matching term) — more purely generative but harder to stabilize and less
directly comparable; can be added as a third experiment.

**Runs (sequential, 8 GB RAM):** exp1-infonce and exp2-vae via scripts/train.py with
loss.type / loss.temperature / loss.kl_weight / loss.kl_warmup_epochs /
loss.recon_weight overrides, run.name=exp1-infonce / exp2-vae, experiment
lunar-xview, eval.run_after_training=true. Compare in the MLFlow compare-runs view
(same experiment) plus a notes table.

**Decision rule:** adopt whichever gives better loc/soft_median_error_m and
val/median_error_m at equal budget; pos_sim-vs-hardneg and PR are leading
indicators. If Exp2 ≈ Exp1, the generative latent adds nothing for retrieval (keep
the simpler Exp1); if Exp2 > Exp1, explore β/γ. Implementation scope: Exp1 = small
(one loss branch + config); Exp2 = moderate (μ/logvar heads, decoders, KL+recon
terms, new metrics, eval-on-μ).

**Update — user decision (go-ahead given):** THREE runs, sequential: exp1-infonce,
exp2-vae (hybrid as recommended), exp3-vae-pure — a pure VAE baseline where the
latent only describes the image (recon + KL, NO matching term; user's words: "the
latent just describes the image and there is no concept of similarity/difference
with other patches"). exp3 is an ablation: its cross-view retrieval metrics are
expected near chance (the two towers' latent spaces are independently learned —
nothing aligns them), which empirically isolates the matching term's contribution;
its meaningful signals are recon MSE / KL curves. Simplification vs the original
plan: matching always on μ (no mu|z flag). Implementation: loss.type ∈ {triplet,
infonce, vae, vae_pure}; VAEEncoder (μ/logvar heads + reparameterize + ConvDecoder),
config keys loss.temperature / kl_weight / kl_warmup_epochs / recon_weight and
model.*.input_hw + model.decoder_channels; eval/gallery unchanged (encode_* return
μ for VAE types). New metrics: train/val kl, recon_mse, kl_collapsed_frac, beta.

## 16. Gallery grid subsampling vs the 100 m target (analysis, Jan 2027)

Full runs use the complete stride-32 px grid (48x122 = 5,856 centers, no random
cap; the 400-position cap was smoke-tests only). Queries are the full 1,589 val
panos (not subsampled). vs a dense 1-px grid over the same center range
(5,938,749 positions): **~1,014x fewer positions** (32x coarser per axis:
centers every 160 m instead of every 5 m). Patches are 320 m wide -> 50%
adjacent overlap; 97.5% of map points are contained in exactly 4 patches.
Centers stay 160 m from edges (~94% of map area covered; val queries are
edge-filtered at 250 m so unaffected).

Perfect-matcher argmax ceiling on a square grid (computed with src/scoring.py):
| stride | max err | mean err | %<=100m | %<=5m | mean-penalty ceiling | positions |
|---|---|---|---|---|---|---|
| 160 m (current) | 113 m | 61 m | 97.1% | 0.3% | 0.805 | 5,856 |
| 80 m | 57 m | 31 m | 100% | 1.2% | 0.530 | 23,328 |
| 40 m | 28 m | 15 m | 100% | 4.9% | 0.267 | 93,120 |
| 20 m | 14 m | 8 m | 100% | 19.6% | 0.086 | 371,510 |

Conclusions: (1) the 160 m stride EXCEEDS the 100 m penalty cap (worst-case
argmax error 113 m) and reaches the 5 m free radius for only 0.3% of positions
— argmax on this grid cannot approach absolute zero; (2) the soft top-k centroid
interpolates between centers and can beat the quantization error (exp1: soft
2,590 m vs argmax 3,092 m), with residual error set by matcher quality;
(3) at our current km-scale errors the grid is NOT the bottleneck (matcher
error is 10-20x the grid scale) — it becomes binding only near the 100 m scale;
(4) recommendation for serious evals: finer stride (16 px = 80 m, 4x compute)
or coarse-to-fine refinement around top-k (notes §3.3), and report the
grid-ceiling numbers alongside results to distinguish grid-limited from
matcher-limited performance.

**Metric semantics clarification (val/ vs loc/ frac_within_100m):** two different
"within 100 m" metrics exist. `val/frac_within_100m` (part 1, pair retrieval):
top-1 among the 1,589 VAL patches, which sit at the val panos' own positions —
spatially CLUSTERED in held-out blocks (~131 m median NN spacing, §2); retrieving
a neighboring pano's patch within 100 m counts (exp1: frac 12.3% > recall@1 11.1%,
so ~1% of panos retrieve a wrong-but-close patch). `loc/*/frac_within_100m`
(part 2, gallery): top-1/soft-centroid among 5,856 centers spread uniformly over
the whole 157 km² map — a much harder candidate set. exp1: val/frac 12.3% vs
loc/soft_frac 0.57% — the pair metric is easier (clustered candidates) and
overstates localization ability; loc/* is the honest challenge-workflow number.
Also: the 160 m gallery stride is center SPACING, not a minimum distance — a
point's distance to its nearest center is 0–113 m (mean 61 m, 97.1% ≤ 100 m);
the grid blocks the 5 m free radius (0.3%), not the 100 m scale (§16).

**Results (exp1 + exp2 complete; exp3-vae-pure running) — analysis with paired
per-epoch Wilcoxon signed-rank tests (20 epoch pairs, same split/seed):**

| metric | full-01 triplet | exp1 InfoNCE | exp2 hybrid VAE |
|---|---|---|---|
| val/median_error_m (final / best) | 2809 / 2809 m | 1370 / 1104 m | 1421 / 1119 m |
| val/recall_top5 (final) | 0.039 | 0.269 | 0.213 |
| val/frac_within_100m (final) | 0.017 | 0.123 | 0.091 |
| val/pano_participation_ratio (final) | 1.93 | 17.79 | 22.64 |
| train pos_sim vs hardest_neg (final) | 0.001 vs 0.002 (never crosses) | 0.810 vs 0.469 (crosses ep. 4) | 0.740 vs 0.425 (crosses ep. 5) |
| train/loss (final) | 0.200 (= margin floor) | 0.025 (log 36 = 3.58 chance) | 0.076 (match 0.041 + KL + recon) |
| loc/soft_median_error_m | 3746 m | 2590 m | 2409 m |
| loc/top1_median_error_m | 4953 m | 3091 m | 2994 m |
| loc/soft_official_score_mean | 0.9999 | 0.9990 | 0.9990 |
| loc/top1_sim_mean | 0.003 | 0.706 | 0.631 |
| exp2 only: train KL / recon_mse / kl_collapsed_frac | — | — | 0.15 / 0.020 / 0.998 |

Wilcoxon (20 paired epochs): full-01 vs exp1 — val/median_error_m mean diff
−2565 m (p<0.0001), recall@5 +0.186 (p<0.0001), frac_within_100m +0.083
(p<0.0001), PR +11.1 (p<0.0001) → **H1 (InfoNCE fixes the triplet plateau)
strongly supported**. exp1 vs exp2 — val/median_error_m +166 m favoring exp1
(p=0.04, marginal), recall@5 −0.047 favoring exp1 (p=0.0003), frac_within_100m
−0.026 favoring exp1 (p=0.0001), but PR +3.19 favoring exp2 (p<0.0001) and
gallery medians favoring exp2 (soft 2409 vs 2590 m, top1 2994 vs 3091 m; single
eval, no significance test). **H2 verdict: mixed** — the hybrid VAE trades
pair-retrieval quality for a more spread embedding (PR 22.6 vs 17.8, KL-prior
hypothesis confirmed) and slightly better gallery medians, but is significantly
worse on pair retrieval at equal budget; per the §15 decision rule the split
verdict means InfoNCE alone is the better default at this budget. exp2
diagnostics: KL annealed 8.0→0.15, recon_mse stable 0.020 (train) / 0.0199
(val, no overfit gap), match_loss 0.041; kl_collapsed_frac 0.998 at the 0.01
per-dim-KL threshold overstates unused dims (PR 22.6 shows μ still spreads) —
threshold-based collapse metrics should be read together with PR.

## 17. Scale vs fundamentals — evidence review (Jan 2027)

Question: is our gap to a working solution just scale (model/patch size) or
something fundamental? Evidence fetched from public sources:

- **lobarrel/lunar-x-view starter repo** (reference scaffold): dual non-shared
  timm backbones, default **DeiT-S patch16/224** + MLP projection (i.e. 224x224
  inputs both views), symmetric InfoNCE, batch 24-32, 20 epochs, AMP, geographic
  val, augment = gamma/contrast/**horizontal lighting ramp**, inference =
  softmax-weighted top-K tile centres, sized for a 16 GB T4. Stage B (dense
  heatmap refine) left as a hook.
- **Kelvins discussion #121 (AI disclosures)**: Watchpoint76 (score 776,
  mid-pack) disclosed the only detailed method: **ResNet-34 pano + ResNet-18
  tile encoders, InfoNCE, dense tile grid + soft top-k centroid, ImageNet-
  pretrained torchvision weights**. Top teams (iLunatici 0.0, The-Dawgs 0.047)
  disclosed only frontier models (Claude Opus 5.5 / GPT-6 class) + Claude
  Code/Codex harnesses — no method details. Submission counts show iteration
  throughput: iLunatici 45, ATLAS 44, Team HRI 52 submissions vs our 4 runs.

Analysis: public evidence points mostly to **scale/representation factors** —
ImageNet-pretrained backbones (Watchpoint76, and timm DeiT-S defaults) vs our
from-scratch ~2-3M-param CNN; ~20M-param backbones vs ours; 224x224 inputs vs
our 64x64 patch / 200x81 pano; and iteration throughput (44-52 submissions by
leaders vs our 4 runs). No public evidence of a fundamental trick; the 0.0
teams disclosed no method. Geometry exploitation (known centre=North
orientation, §3.1) remains **untested by us and undisclosed by others** — an
open fundamental lever. FOV geometry computed: lunar horizon at 2.5 m camera
height ≈ 2.95 km; terrain within 160 m occupies ~95% of the below-horizon
angular band (~47% of pano height), so the 320 m patch covers most of the
pano's ground content angularly — patch size is less mismatched than feared,
but 200px pano width (0.56°/px) makes mid-range features marginal vs full-res
19.4 px/deg. Gap quantification: exp1 gallery soft median 2590 m vs the 100 m
scale where scoring starts moving ≈ **25x median-error reduction needed**;
single-factor scale changes (2-4x) won't close that alone — expect several
levers combined ( InfoNCE already gave 2.0x val / 1.45x gallery vs triplet).

Recommended sequence: (1) ImageNet-pretrained torchvision backbones (ResNet-18/
34, 1-channel adapt) + InfoNCE — biggest evidence-backed lever; (2) input
resolution sweep (patch 64→128 px with hard-negative range scaled > patch width;
higher-res pano cache via scripts/convert_panoramas.py); (3) iteration
throughput via the sweep infra (~11 min per 20-epoch run on MPS); (4) the
fundamental untested lever: orientation-aware representation (polar transform
of the patch into bearing-range coordinates aligned with pano columns);
(5) read the starter repo's code for exact tile sizes/augmentation details.
Caveat: leaders' methods are undisclosed until after the deadline; absolute
zero proves the information is sufficient in principle.

## 18. Exp4 pretrained ResNet-18 + InfoNCE, and the exp5 resolution/fidelity test

**Exp4 implementation (commit e91af67).** `model.backbone` now selects `conv`,
`resnet18`, or `resnet34`; ResNet towers use torchvision ImageNet1K-V1 weights
when `model.pretrained=true`. Grayscale is repeated to three channels with
per-channel ImageNet normalization, leaving the pretrained stem intact. ResNet
uses global average pooling and the same linear embedding head + BN neck as the
ConvEncoder. Seven focused tests, exact pretrained-weight checks, CPU training,
post-training gallery eval, and standalone strict checkpoint eval all passed.
Exp3-vae-pure was canceled by user request and its MLFlow run marked KILLED.

**Exp4 run:** `exp4-resnet18-infonce`, MLFlow run
`10f4bdb9a77547cfbb94c72d1d18d0a5`, 20 epochs, FINISHED. Two independent
11.24M-param ResNet-18 towers (22.48M total), symmetric InfoNCE tau=0.07;
optimizer/data/augmentation/split/gallery protocol matched exp1 (batch 32,
four hard negatives, lr 1e-3 cosine, workers 2, MPS, seed 42, stride-32 gallery).

| metric | exp1 InfoNCE final / best | exp4 ResNet18 final / best |
|---|---|---|
| val/median_error_m | 1370 / 1104 m | **936 / 668 m** |
| val/recall_top1 | 0.111 / 0.116 | **0.124 / 0.183** |
| val/recall_top5 | 0.269 / 0.283 | **0.303 / 0.408** |
| val/frac_within_100m | 0.123 / 0.133 | **0.143 / 0.208** |
| val/pano_participation_ratio (final) | 17.79 | 9.47 |
| train pos_sim / hardest_neg_sim (final) | 0.810 / 0.469 | 0.930 / 0.575 |
| loc/soft_median_error_m (final ckpt) | **2590 m** | 3004 m |
| loc/top1_median_error_m (final ckpt) | **3091 m** | 3096 m |
| loc/soft_official_score_mean | **0.998965** | 0.999977 |
| loc/top1_official_score_mean | 0.997732 | **0.996553** |
| loc/soft_frac_within_100m | **0.005664** | 0.000629 |
| loc/top1_frac_within_100m | 0.007552 | **0.016362** |
| loc/top1_sim_mean | **0.706** | 0.617 |

Paired 20-epoch Wilcoxon (exp4 minus exp1): median error mean diff −544 m,
median diff −443 m (p=1.91e-6); recall@1 +0.0110 mean (p=0.0080); recall@5
+0.0414 (p=1.30e-4); frac_within_100m +0.0165 (p=0.00143). Thus the **pair
retrieval improvement is statistically supported**, not just a final-epoch
fluctuation. Participation ratio is significantly lower (−5.47 mean,
p=1.91e-6), and both positive and hardest-negative similarities shift upward;
PR 9.47 still rules out literal collapse but shows a different embedding
geometry. Gallery metrics are single final-checkpoint evals (no significance
test) and are mixed/worse overall: better top1 official penalty and top1
frac_within_100m, but worse soft median/mean/official/frac and essentially
unchanged top1 median. **Pretraining helps the pair objective but is not yet
evidence of better real localization.** The monitored best-median checkpoint is
`best-epoch=15.ckpt`; subsequent realistic evals must include it rather than
judging only the final epoch.

**Exp5 question (user-requested):** are the dramatically subsampled inputs and
approximate validation hiding a better direction? Use a controlled 2x2:

1. **Input:** exp4 `panoramas_200x81` vs exp5 `panoramas_800x81`; everything
   else fixed, including native 5 m/px 64x64 map patches (320 m context).
2. **Validation:** stride 32 px (160 m, 5,856 positions) vs stride 8 px
   (40 m, about 93,120 positions), no cap and all 1,589 queries. Both soft
   top-k centroid and top1 argmax are reported. Primary realistic model
   comparison uses each run's best-median checkpoint; final-checkpoint evals
   retain continuity with earlier runs.

Exp5 config: `configs/exp5_resnet18_infonce_800x81.yaml`. The new cache is
generated by the existing resumable converter with `--max-dim 800 --aniso 1
--resample box --workers 2` from the verified 10,808 full-resolution 6965x706
originals into the local cache. ResNet is fully convolutional + GAP, so no
architecture change is needed. A batch-32 MPS smoke test must precede the full
run because the pano has 4x as many pixels.

**Erratum to §17:** 200 px over 360° is **1.8°/px** (0.556 px/deg), not
0.56°/px. Full resolution is 0.0517°/px. The old cache reduces x by 34.825x
and y by about 8.7x; its horizontal/vertical angular sampling is about
1.8°/0.4505° per pixel (4:1 anisotropy). The new 800x81 cache is an isotropic
~8.7x reduction with ~0.45° in both axes: same vertical rows as the old cache,
4x horizontal detail, and square angular pixels. This strengthens rather than
weakens the concern about horizontal subsampling.

**Laptop exp5 stopped — user has a GPU machine now.** Two full batch-32
float32 attempts caused severe system swapping and were intentionally stopped;
MLFlow runs `fb9965fae85a4093a6c08b6b49da2a9a` (default allocator) and
`aebe4d58b9e44538adbe512b8ea64b79` (MPS high/low watermarks 1.0/0.9) are both
marked KILLED. Their partial epoch-0 metrics are **not exp5 results**. Short
smoke tests also covered 16-mixed precision and batch 16; batch 16 was the most
promising laptop fallback, but no matched pair was started because the user
stopped laptop work. Checkpoints are preserved under
`checkpoints/exp5-resnet18-infonce-800x81-unbounded-killed/` and
`...-bounded-killed/`; no checkpoint directory is presented as a finished exp5.

The 800x81 cache itself is complete and verified (10,808 grayscale images,
260 MB, gitignored local cache), and `configs/exp5_resnet18_infonce_800x81.yaml`
is ready to use on the GPU machine. Further training and the stride-8 gallery
ablations should run there, not on this 8 GiB laptop. At handoff no training,
evaluation, or conversion process is running; only the MLFlow UI remains on
port 5000 for inspecting completed runs.
