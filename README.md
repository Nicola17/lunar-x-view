# Lunar X-view — Solution

Solution for the [ESA Kelvins Lunar X-view challenge](https://kelvins.esa.int/lunar-x-view/).

## Challenge Overview

Cross-view geolocalization: match ground-level 360° lunar panoramas to an orbital map
to pinpoint the rover's (x, y) position. No GPS, no elevation data — pixels only.

| | |
|---|---|
| **Organizer** | ESA Advanced Concepts Team |
| **Timeline** | Nov 1, 2026 – Mar 31, 2027 |
| **Train panoramas** | 10,808 (labeled) |
| **Test panoramas** | 10,000 (unlabeled) |
| **Map resolution** | 5 m/px, ~750 km² |
| **Panorama size** | 6965 × 706 px, 8-bit grayscale |

## Scoring

Gated exponential penalty per panorama:
- **0** if error ≤ 5m
- **1** if error ≥ 100m
- Exponential curve between 5m and 100m (β = log(100)/160)

Lower score wins. "Absolute zero" = all panoramas within 5m.

## Project Structure

```
solution/
├── README.md           # This file
├── .gitignore          # Git ignore rules
├── data/               # Symlink to ../ (data lives outside git)
├── notebooks/          # Jupyter notebooks for exploration
├── src/                # Source code
│   ├── data_loading.py # Map/labels/panorama loading, coordinate conversions
│   ├── augmentations.py, pair_dataset.py, datamodule.py  # (pano, patch) pairs + splits
│   ├── config.py       # YAML config loading, overrides, path resolution
│   ├── encoders.py     # Conv/ResNet encoders (panorama tower + map-patch tower)
│   ├── triplet_module.py  # LightningModule: triplet loss + metrics + MLFlow artifacts
│   ├── lit_data.py     # Lightning DataModule
│   ├── localization.py # map gallery + kNN localization + official scoring
│   ├── evaluate.py     # two-part validation orchestration (shared)
│   ├── embedding_viz.py   # embedding-health + localization plots
│   ├── models.py, training.py, inference.py, scoring.py  # earlier scaffold
├── configs/            # Experiment configs (default.yaml, smoke.yaml, sweeps/)
├── scripts/            # train.py, evaluate.py, sweep.py, convert_panoramas.py
├── docs/               # Project notes: verified facts, conventions, decisions
└── submissions/        # Submission files (gitignored)
```

See [docs/project-notes.md](docs/project-notes.md) for verified data facts, coordinate and
illumination conventions, approach decisions, and the current repo/data state.

## Data

Data is stored in the parent directory (not in git due to size):
- `../train.zip` → `../train/` (map, panoramas, labels.csv)
- `../test.zip` → `../test/` (map, panoramas)

Downloaded from [Zenodo](https://zenodo.org/records/23657140) (DOI: 10.5281/zenodo.23657140).

## Getting Started

```bash
# Create symlink to data
ln -s .. data

# Set up Python environment
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision numpy pillow pandas matplotlib scikit-learn
```

## Approach

(TBD — to be filled in as we develop the solution)

## Development Agent

- **Agent:** Mistral Vibe (Mistral AI)
- **Role:** AI-assisted development and repository maintenance
- **This update:** Added this agent note to the README in the current working tree.

## Training (PyTorch Lightning + MLFlow)

First end-to-end baseline: two CNN encoders (panorama + map patch) into a shared
embedding space, trained with a batch-hard triplet loss. Everything is configured
through YAML files and reported to MLFlow (metrics + embedding-health plots).

```bash
# One-time setup (uv)
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt

# Smoke test: full pipeline on CPU in ~1 minute (tiny model, 256 samples, 2 epochs)
.venv/bin/python scripts/train.py --config configs/smoke.yaml

# Real run (configs/default.yaml is always the base; --config layers on top;
# trailing key=value args override anything)
.venv/bin/python scripts/train.py trainer.max_epochs=20 data.num_workers=4

# Exp4: ImageNet-pretrained ResNet-18 towers + symmetric InfoNCE.
# model.backbone also accepts resnet34; model.pretrained=false trains from scratch.
.venv/bin/python scripts/train.py --config configs/exp4_resnet18_infonce.yaml \
  data.root=/path/to/cache/lunar-x-view data.num_workers=2 trainer.accelerator=mps

# Focused encoder/config tests
.venv/bin/python -m unittest discover -s tests -v

# Hyperparameter sweep (grid or random), defined in YAML
.venv/bin/python scripts/sweep.py --sweep configs/sweeps/lr_margin_grid.yaml

# Two-part validation of any checkpoint: (1) same metrics as training validation,
# (2) the real localization workflow — precomputed map-patch gallery over a grid
# of aerial positions + kNN with soft top-k centroid, scored in meters with the
# official challenge penalty (subset of positions configurable for speed)
.venv/bin/python scripts/evaluate.py --checkpoint checkpoints/<run>/last.ckpt
# For a non-default architecture, pass its experiment config too:
.venv/bin/python scripts/evaluate.py --config configs/exp4_resnet18_infonce.yaml \
  --checkpoint checkpoints/exp4-resnet18-infonce/last.ckpt

# Inspect runs, metrics and embedding-health plots
.venv/bin/mlflow ui --backend-store-uri sqlite:///$PWD/mlruns/mlflow.db
```

See `docs/project-notes.md` §12 for the loss definition, the full metric list,
and how to read the embedding-health plots. Data root is auto-detected
(`LUNAR_XVIEW_DATA_ROOT` env var overrides); panoramas come from the 200×81
on-disk cache by default.

## Status

- [x] Python environment set up (`.venv`, Python 3.12, torch 2.16 + MPS)
- [x] Extract `train.zip` and verify data assumptions (see `docs/project-notes.md` §2–§4)
- [x] Convert panoramas to the 200×81 on-disk cache (`panoramas_200x81/`, see §7 of the notes)
- [x] End-to-end training infrastructure: Lightning + triplet loss + MLFlow reporting + YAML configs + sweeps (§12 of the notes)
- [ ] Download/extract `test.zip` and verify test-map illumination
- [ ] Train the baseline properly (full data, more epochs) and evaluate on the spatially-blocked val split

## References

- [Challenge page](https://kelvins.esa.int/lunar-x-view/challenge/)
- [Data description](https://kelvins.esa.int/lunar-x-view/data/)
- [Scoring details](https://live.kelvins.esa.int/lunar-x-view/scoring/)
- [Rules](https://kelvins.esa.int/lunar-x-view/rules/)
- Nguyen et al., "Learning Cross-view Correspondences for Geo-localization on Planetary Surfaces," SPAICE 2026, arXiv:2606.29821
- Nash et al., "Censible: A robust and practical global localization framework for planetary surface missions," ICRA 2024
