"""
Official Kelvins Lunar X-view submission writer and validator.

Official format (https://kelvins.esa.int/lunar-x-view/submission-rules/):
    ONE JSON object, exactly one entry per test panorama, coordinates in METRES:
        {"00001.png": {"x": 23.24, "y": 35.23}, "00002.png": {"x": ..., "y": ...}, ...}

NOT a CSV. The legacy src/inference.py wrote CSV — this module replaces that
for the official submission. Human-only submission/posting and mandatory AI
disclosure remain unchanged (see docs/test-inference-pipeline.md).

Coordinate reference frames (verified against map metadata JSONs, 2027-01-02):
    Test map (ROI4): 2136x10794 px at 5 m/px
        x = -5310 + (column + 0.5) * 5     y = 26980 - (row + 0.5) * 5
        bounds: x in [-5310, 5370], y in [-26990, 26980]
    Train map (ROI3): 1594x3942 px at 5 m/px
        x = -3990 + (column + 0.5) * 5     y = 9855 - (row + 0.5) * 5
        bounds: x in [-3990, 3980], y in [-9855, 9855]

These match the LunarMap.pixel_to_meters / meters_to_pixel implementations
in src/data_loading.py, which read the same metadata files. This module uses
LunarMap directly so there is exactly one source of truth for the transforms.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

# Expected number of test panoramas (verified: 10,000 files 00001.png..10000.png
# under test_extracted/test/panoramas on 2027-01-02).
EXPECTED_TEST_PANORAMAS = 10_000


class SubmissionValidationError(ValueError):
    """Raised when a submission fails validation. Carries a list of issues."""

    def __init__(self, issues: List[str]):
        self.issues = issues
        super().__init__(f"Submission invalid ({len(issues)} issue(s)): " + "; ".join(issues[:5]))


def expected_test_ids(pano_dir: Optional[Union[str, Path]] = None) -> List[str]:
    """Return the sorted list of expected test panorama IDs.

    If ``pano_dir`` is given, IDs are read from the directory listing (the
    ground truth for "exactly one entry per test panorama"). Otherwise the
    canonical synthetic range 00001.png..10000.png is returned.
    """
    if pano_dir is not None:
        pano_dir = Path(pano_dir)
        ids = sorted(p.name for p in pano_dir.glob("*.png"))
        if ids:
            return ids
    return [f"{i:05d}.png" for i in range(1, EXPECTED_TEST_PANORAMAS + 1)]


def build_submission(
    predictions: Dict[str, Tuple[float, float]],
    expected_ids: List[str],
) -> Dict[str, Dict[str, float]]:
    """Build the official submission dict from {pano_id: (x_m, y_m)} predictions.

    Args:
        predictions: mapping pano_id -> (x_metres, y_metres)
        expected_ids: the exact set of test panorama IDs that must appear

    Returns:
        Submission dict in the official format.

    Raises:
        SubmissionValidationError: if IDs are missing/extra/duplicated or
            coordinates are non-finite.
    """
    issues: List[str] = []

    pred_ids = set(predictions.keys())
    exp_ids = set(expected_ids)

    missing = sorted(exp_ids - pred_ids)
    extra = sorted(pred_ids - exp_ids)
    if missing:
        issues.append(f"missing {len(missing)} expected ID(s), e.g. {missing[:3]}")
    if extra:
        issues.append(f"{len(extra)} unexpected ID(s), e.g. {extra[:3]}")

    submission: Dict[str, Dict[str, float]] = {}
    for pid in expected_ids:  # iterate expected order for determinism
        if pid not in predictions:
            continue
        x, y = predictions[pid]
        try:
            x = float(x)
            y = float(y)
        except (TypeError, ValueError):
            issues.append(f"{pid}: non-numeric coordinate(s) x={x!r} y={y!r}")
            continue
        if not (math.isfinite(x) and math.isfinite(y)):
            issues.append(f"{pid}: non-finite coordinate(s) x={x!r} y={y!r}")
            continue
        submission[pid] = {"x": x, "y": y}

    if issues:
        raise SubmissionValidationError(issues)
    return submission


def check_bounds(
    submission: Dict[str, Dict[str, float]],
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> List[str]:
    """Return a list of out-of-bounds issues (empty list = all inside)."""
    issues = []
    for pid, xy in submission.items():
        x, y = xy["x"], xy["y"]
        if not (xmin <= x <= xmax):
            issues.append(f"{pid}: x={x} outside [{xmin}, {xmax}]")
        if not (ymin <= y <= ymax):
            issues.append(f"{pid}: y={y} outside [{ymin}, {ymax}]")
    return issues


def validate_submission(
    submission: Union[str, Path, Dict],
    expected_ids: List[str],
    bounds: Optional[Dict[str, float]] = None,
) -> List[str]:
    """Validate a submission (dict, JSON string, or path to JSON file).

    Args:
        submission: dict, JSON string, or Path to a .json file
        expected_ids: exact set of test panorama IDs required
        bounds: optional {"xmin","xmax","ymin","ymax"} in metres for
            map-bounds checking (from test_map_metadata.json bounds_metres)

    Returns:
        List of human-readable issue strings. Empty list = valid.
    """
    issues: List[str] = []

    # --- load / parse ---
    if isinstance(submission, (str, Path)):
        p = Path(submission)
        if p.exists():
            try:
                text = p.read_text(encoding="utf-8")
            except Exception as e:  # noqa: BLE001
                return [f"cannot read file {p}: {e}"]
        else:
            text = str(submission)  # treat as raw JSON string
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            return [f"malformed JSON: {e}"]
    elif isinstance(submission, dict):
        data = submission
    else:
        return [f"unsupported submission type: {type(submission).__name__}"]

    # --- top-level structure ---
    if not isinstance(data, dict):
        return [f"top-level JSON value must be an object, got {type(data).__name__}"]
    if not data:
        issues.append("submission is empty (0 entries)")

    # --- per-entry structure and values ---
    seen: Dict[str, int] = {}
    parsed: Dict[str, Tuple[float, float]] = {}
    for key, value in data.items():
        if not isinstance(key, str):
            issues.append(f"non-string key: {key!r}")
            continue
        seen[key] = seen.get(key, 0) + 1
        if not isinstance(value, dict):
            issues.append(f"{key}: entry must be an object {{\"x\":..,\"y\":..}}, got {type(value).__name__}")
            continue
        if set(value.keys()) != {"x", "y"}:
            issues.append(f"{key}: entry keys must be exactly {{'x','y'}}, got {sorted(value.keys())}")
            continue
        x, y = value["x"], value["y"]
        if isinstance(x, bool) or isinstance(y, bool):
            issues.append(f"{key}: boolean coordinates are not valid numbers")
            continue
        try:
            xf, yf = float(x), float(y)
        except (TypeError, ValueError):
            issues.append(f"{key}: non-numeric coordinate(s) x={x!r} y={y!r}")
            continue
        if not (math.isfinite(xf) and math.isfinite(yf)):
            issues.append(f"{key}: non-finite coordinate(s) x={x!r} y={y!r}")
            continue
        parsed[key] = (xf, yf)

    dupes = [k for k, n in seen.items() if n > 1]
    if dupes:
        issues.append(f"duplicate key(s) in JSON object: {dupes[:3]}")

    # --- exact ID set ---
    exp = set(expected_ids)
    got = set(parsed.keys())
    missing = sorted(exp - got)
    extra = sorted(got - exp)
    if missing:
        issues.append(f"missing {len(missing)} expected ID(s), e.g. {missing[:3]}")
    if extra:
        issues.append(f"{len(extra)} unexpected ID(s), e.g. {extra[:3]}")

    # --- bounds ---
    if bounds:
        b_issues = check_bounds(
            {k: {"x": v[0], "y": v[1]} for k, v in parsed.items()},
            bounds["xmin"], bounds["xmax"], bounds["ymin"], bounds["ymax"],
        )
        issues.extend(b_issues[:20])
        if len(b_issues) > 20:
            issues.append(f"... and {len(b_issues) - 20} more out-of-bounds entries")

    return issues


def write_submission(
    submission: Dict[str, Dict[str, float]],
    output_path: Union[str, Path],
) -> Path:
    """Write a submission dict to disk with deterministic formatting.

    Keys are sorted; floats are formatted with repr (shortest round-trip
    representation) so the file is byte-identical across runs given the
    same input dict. The output directory is created if needed.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = {k: submission[k] for k in sorted(submission.keys())}
    text = json.dumps(ordered, indent=2, sort_keys=True, allow_nan=False)
    output_path.write_text(text + "\n", encoding="utf-8")
    return output_path


def format_validation_report(
    issues: List[str],
    n_entries: int,
    n_expected: int,
    source: str = "<memory>",
) -> str:
    """Human-readable validation report."""
    lines = [
        "=" * 64,
        "SUBMISSION VALIDATION REPORT",
        "=" * 64,
        f"source              : {source}",
        f"entries found       : {n_entries}",
        f"entries expected    : {n_expected}",
        f"issues              : {len(issues)}",
        "-" * 64,
    ]
    if issues:
        lines.append("RESULT: INVALID")
        lines.append("")
        for i, issue in enumerate(issues, 1):
            lines.append(f"  {i:3d}. {issue}")
    else:
        lines.append("RESULT: VALID — ready for human review before submission.")
        lines.append("")
        lines.append("REMINDER: submission to Kelvins is a HUMAN-ONLY action.")
        lines.append("AI agents may not make submissions or post to discussions.")
        lines.append("Mandatory AI disclosure on Discussion #121 is required for")
        lines.append("final ranking eligibility.")
    lines.append("=" * 64)
    return "\n".join(lines)


def coordinate_roundtrip_check(
    lmap,
    sample_xy: Optional[List[Tuple[float, float]]] = None,
    n_samples: int = 64,
    seed: int = 0,
) -> Dict[str, float]:
    """Verify meters->pixel->meters round-trips exactly on a LunarMap.

    Returns diagnostics: max abs error in x and y over the samples.
    Used by tests and by the inference smoke report as a sanity check that
    the coordinate transforms are consistent.
    """
    import numpy as np

    b = lmap.bounds
    if sample_xy is None:
        rng = np.random.default_rng(seed)
        xs = rng.uniform(b["xmin"], b["xmax"], n_samples)
        ys = rng.uniform(b["ymin"], b["ymax"], n_samples)
        sample_xy = list(zip(xs.tolist(), ys.tolist()))

    max_dx = 0.0
    max_dy = 0.0
    for x, y in sample_xy:
        col, row = lmap.meters_to_pixel(float(x), float(y))
        x2, y2 = lmap.pixel_to_meters(col, row)
        max_dx = max(max_dx, abs(x2 - float(x)))
        max_dy = max(max_dy, abs(y2 - float(y)))
    return {"max_abs_err_x_m": max_dx, "max_abs_err_y_m": max_dy, "n_samples": len(sample_xy)}
