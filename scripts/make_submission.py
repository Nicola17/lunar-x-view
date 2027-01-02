#!/usr/bin/env python3
"""
Build and validate the OFFICIAL Kelvins JSON submission from raw test
predictions. NEVER submits anything — output is a local file for human review.

Official format (https://kelvins.esa.int/lunar-x-view/submission-rules/):
    ONE JSON object, exactly one entry per test panorama, coordinates in
    metres:  {"00001.png": {"x": 23.24, "y": 35.23}, ...}

Usage:
    python scripts/make_submission.py \
        --predictions cache/test_inference_full/test_predictions_raw.json \
        --test-pano-dir /path/to/test_extracted/test/panoramas \
        --test-map-dir  /path/to/test_extracted/test/map \
        --output cache/submission_official.json

The validator checks: exact test ID set (no missing/extra/duplicate), finite
numeric x/y, map bounds from the verified test_map_metadata.json, and
deterministic formatting. A human-readable report is printed and written
next to the output file.

HUMAN-ONLY: a person must review the report, complete the mandatory AI
disclosure on Kelvins Discussion #121, and make the submission manually.
"""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from submission import (  # noqa: E402
    build_submission,
    expected_test_ids,
    format_validation_report,
    validate_submission,
    write_submission,
)
from data_loading import LunarMap  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictions", type=Path, required=True,
                   help="raw predictions JSON from scripts/test_inference.py")
    p.add_argument("--test-pano-dir", type=Path, required=True,
                   help="dir with the full-res test panoramas (for the exact ID set; read-only)")
    p.add_argument("--test-map-dir", type=Path, required=True,
                   help="dir with test_map_metadata.json (for bounds; read-only)")
    p.add_argument("--output", type=Path, required=True,
                   help="output path inside this workspace's gitignored cache/")
    p.add_argument("--coordinate-field", choices=["soft", "top1"], default="soft",
                   help="which read-out to use: 'soft' centroid (x,y) or 'top1' argmax "
                        "(top1_x, top1_y)")
    return p.parse_args()


def main():
    args = parse_args()

    out = args.output.resolve()
    cache_root = (REPO_ROOT / "cache").resolve()
    if cache_root not in out.parents and out != cache_root:
        sys.exit(f"REFUSED: --output must be inside {cache_root} (gitignored). Got: {out}")

    # Load raw predictions
    raw = json.loads(args.predictions.read_text(encoding="utf-8"))
    preds_raw = raw["predictions"]
    if args.coordinate_field == "soft":
        predictions = {pid: (p["x"], p["y"]) for pid, p in preds_raw.items()}
    else:
        predictions = {pid: (p["top1_x"], p["top1_y"]) for pid, p in preds_raw.items()}

    # Exact expected ID set from the actual test panorama directory
    exp_ids = expected_test_ids(args.test_pano_dir)
    print(f"expected test IDs : {len(exp_ids)} (from {args.test_pano_dir})")
    print(f"predictions found : {len(predictions)}")

    # Map bounds from verified metadata
    lmap = LunarMap(args.test_map_dir)
    bounds = lmap.bounds
    print(f"map bounds (m)    : x=[{bounds['xmin']}, {bounds['xmax']}], "
          f"y=[{bounds['ymin']}, {bounds['ymax']}]")

    # Build + validate
    try:
        submission = build_submission(predictions, exp_ids)
    except Exception as e:
        print(f"\nBUILD FAILED: {e}")
        sys.exit(1)

    issues = validate_submission(submission, exp_ids, bounds=bounds)
    report = format_validation_report(
        issues, n_entries=len(submission), n_expected=len(exp_ids),
        source=str(args.output))
    print("\n" + report)

    report_path = args.output.with_suffix(".validation_report.txt")
    report_path.write_text(report + "\n", encoding="utf-8")

    if issues:
        print(f"\nINVALID — not writing submission file. Report: {report_path}")
        sys.exit(1)

    write_submission(submission, args.output)
    print(f"\nWrote (NOT submitted): {args.output}")
    print(f"Validation report  : {report_path}")
    print("\nREMINDER: submission to Kelvins is a HUMAN-ONLY action with")
    print("mandatory AI disclosure on Discussion #121.")


if __name__ == "__main__":
    main()
