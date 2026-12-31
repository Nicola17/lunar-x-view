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
│   ├── data_loading.py
│   ├── models.py
│   ├── training.py
│   └── inference.py
├── configs/            # Experiment configs
├── scripts/            # Data conversion utilities (e.g. convert_panoramas.py)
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

## Status

- [x] Python environment set up (`.venv`, Python 3.12, torch 2.16 + MPS)
- [x] Extract `train.zip` and verify data assumptions (see `docs/project-notes.md` §2–§4)
- [x] Convert panoramas to the 200×81 on-disk cache (`panoramas_200x81/`, see §7 of the notes)
- [ ] Download/extract `test.zip` and verify test-map illumination
- [ ] Train baseline model (next workspace)

## References

- [Challenge page](https://kelvins.esa.int/lunar-x-view/challenge/)
- [Data description](https://kelvins.esa.int/lunar-x-view/data/)
- [Scoring details](https://live.kelvins.esa.int/lunar-x-view/scoring/)
- [Rules](https://kelvins.esa.int/lunar-x-view/rules/)
- Nguyen et al., "Learning Cross-view Correspondences for Geo-localization on Planetary Surfaces," SPAICE 2026, arXiv:2606.29821
- Nash et al., "Censible: A robust and practical global localization framework for planetary surface missions," ICRA 2024
