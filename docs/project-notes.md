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
- **Code state:** not everything is on `main` — see §10 "Where things live" before starting.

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
`src/augmentations.py` (branch `vibe/augmentation-pipeline`).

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

Full analysis with executed demos on branch `vibe/augmentation-pipeline` (PR #3, closed
unmerged): `notebooks/03_augmentations.ipynb`, `src/augmentations.py`, `src/pair_dataset.py`,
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

Compared in `notebooks/04_resolution_previews.ipynb` (branch `vibe/resolution-previews`):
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

See `AGENTS.md` (on the PR #4 branch; reaches `main` only if PR #4 is merged):

- every **code cell** in any notebook gets an extensive goal / how / how-to-interpret
  markdown cell directly above it;
- execute notebooks top-to-bottom and commit the outputs;
- data lives outside git (`data/` symlink; `*.png`, `*.csv`, `cache/` are gitignored).

## 9. Notebooks inventory

| Notebook | Location | State |
|---|---|---|
| `01_data_exploration.ipynb` | `main` | code-fixed (meters keys, data root, scoring claims) but old doc style |
| `02_train_data_exploration.ipynb` | `main` | full data exploration, per-cell documented, executed |
| `03_augmentations.ipynb` | branch `vibe/augmentation-pipeline` only | augmentation lab incl. 20-example arbitrary-angle yaw gallery (20/20 PASS), per-cell documented, executed |
| `04_resolution_previews.ipynb` | branch `vibe/resolution-previews` (PR #4) | resolution comparisons incl. max200 variants + disk-cache demo, per-cell documented, executed |

## 10. Where things live (repo state at handoff)

| Content | Location |
|---|---|
| `main` (merged PRs #1, #2) | notebooks 01 (code-fixed) + 02 (documented); `src/` scaffold (`data_loading`, `models`, `training`, `inference`, `scoring`); `configs/`; `README.md` |
| branch `vibe/resolution-previews` (PR #4 — **closed unmerged at handoff**) | + notebook 04, `scripts/convert_panoramas.py`, `AGENTS.md`, `docs/project-notes.md`, README updates |
| branch `vibe/augmentation-pipeline` (PR #3 — closed unmerged) | + `src/augmentations.py`, `src/pair_dataset.py`, `src/datamodule.py`, notebook 03, `configs/` augmentation section, `AGENTS.md` |
| data (outside git, shared Synology folder) | `train_extracted/train/{labels.csv, map/, panoramas/ (27 GB), panoramas_200x81/ (83 MB)}`; `train.zip`; `test.zip` (verify download state) |

To put PR #4 content on `main`: `gh pr reopen 4 && gh pr merge 4 --merge`.
To get PR #3 content: cherry-pick from `vibe/augmentation-pipeline`.

## 11. Open questions / next steps for the training workspace

1. Verify `test.zip` finished downloading; extract it; re-measure the test-map sun direction
   (crater-shadow method, §3.2) and compare metadata with train.
2. Choose an architecture (§5 references) and implement the two-tower contrastive baseline;
   evaluate on a spatially-blocked validation split (§4).
3. Optional A/B: joint-yaw augmentation on/off (flag exists on the PR #3 branch dataset).
4. Decide whether to fix the stale angle helpers in `src/data_loading.py` on `main` (§3.1).
5. Before any submission: disclose AI-agent usage on the Kelvins Discussion board (§5) —
   submissions are human-only, 1 per 24 h.
