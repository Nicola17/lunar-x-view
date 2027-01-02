#!/usr/bin/env python3
"""Smoke evaluation for polar-bearing geometry prototype.

Runs CPU-only evaluation on a tiny subset (default: 8 panos) with num_workers=0.
Reports ORACLE-LOCAL and END-TO-END metrics separately.

Usage:
    python scripts/polar_smoke.py --data-root /path/to/lunar-x-view \
        --mode both --n-panos 8 --pano-cache 800x81

Modes:
    oracle-local  : diagnostic around true position (isolates matcher quality)
    end-to-end    : coarse grid over full map (realistic challenge scenario)
    both          : run both modes
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from polar_geometry import (
    PolarSamplingConfig,
    evaluate_oracle_local,
    evaluate_end_to_end,
    summarize_eval_results,
    extract_pano_profiles_direct,
    CAMERA_HEIGHT_M,
    MAP_RESOLUTION_M_PER_PX,
    PANO_WIDTH_CACHE,
    PANO_HEIGHT_CACHE,
    PANO_WIDTH_FULL,
    PANO_HEIGHT_FULL,
)
from data_loading import LunarMap


def load_pano(pano_path: Path, cache: str) -> tuple[np.ndarray, int, int]:
    """Load a panorama at the specified cache resolution."""
    img = Image.open(pano_path)
    arr = np.array(img)
    h, w = arr.shape
    return arr, w, h


def find_pano_dir(data_root: Path, cache: str) -> Path:
    """Find the panorama directory for the given cache level."""
    train_dir = data_root / "train_extracted" / "train"
    if not train_dir.exists():
        train_dir = data_root / "train"

    if cache == "full":
        pano_dir = train_dir / "panoramas"
    elif cache == "800x81":
        pano_dir = train_dir / "panoramas_800x81"
    elif cache == "200x81":
        pano_dir = train_dir / "panoramas_200x81"
    else:
        raise ValueError(f"Unknown cache: {cache}")

    if not pano_dir.exists():
        raise FileNotFoundError(f"Pano directory not found: {pano_dir}")
    return pano_dir


def main():
    parser = argparse.ArgumentParser(description="Polar geometry smoke evaluation")
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Root containing train_extracted/train/")
    parser.add_argument("--mode", choices=["oracle-local", "end-to-end", "both"],
                        default="both", help="Evaluation mode")
    parser.add_argument("--n-panos", type=int, default=8,
                        help="Number of panos to evaluate (max 8 for smoke)")
    parser.add_argument("--pano-cache", choices=["full", "800x81", "200x81"],
                        default="800x81", help="Pano resolution cache")
    parser.add_argument("--method", choices=["ncc", "census"], default="ncc",
                        help="Matching method")
    parser.add_argument("--n-bearings", type=int, default=72,
                        help="Number of bearing bins (angular resolution)")
    parser.add_argument("--n-distances", type=int, default=32,
                        help="Number of distance bins (radial resolution)")
    parser.add_argument("--min-distance", type=float, default=10.0,
                        help="Minimum sampling distance in meters")
    parser.add_argument("--max-distance", type=float, default=200.0,
                        help="Maximum sampling distance in meters")
    parser.add_argument("--oracle-radius", type=float, default=200.0,
                        help="Oracle-local search radius in meters")
    parser.add_argument("--coarse-stride", type=int, default=8,
                        help="Coarse grid stride in pixels")
    parser.add_argument("--top-k", type=int, default=10,
                        help="Top-K candidates for end-to-end refinement")
    parser.add_argument("--max-candidates", type=int, default=500,
                        help="Max candidates for end-to-end (0=all)")
    parser.add_argument("--horizon-row", type=float, default=None,
                        help="Horizon row override (default: pano_height/2)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output JSON path for results")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for pano selection")

    args = parser.parse_args()

    if args.n_panos > 8:
        print(f"WARNING: n-panos={args.n_panos} exceeds smoke limit of 8. Clamping to 8.")
        args.n_panos = 8

    print("=" * 70)
    print("Polar-Bearing Geometry Prototype — Smoke Evaluation")
    print("=" * 70)
    print(f"Data root:    {args.data_root}")
    print(f"Mode:         {args.mode}")
    print(f"Panos:        {args.n_panos}")
    print(f"Pano cache:   {args.pano_cache}")
    print(f"Method:       {args.method}")
    print(f"Bearings:     {args.n_bearings}")
    print(f"Distances:    {args.n_distances} ({args.min_distance}-{args.max_distance}m)")
    print(f"Device:       CPU (num_workers=0)")
    print("=" * 70)

    # Load map
    print("\nLoading map...")
    t0 = time.time()
    train_dir = args.data_root / "train_extracted" / "train"
    if not train_dir.exists():
        train_dir = args.data_root / "train"
    lmap = LunarMap(train_dir / "map")
    map_img = lmap.image
    map_h, map_w = map_img.shape
    print(f"  Map: {map_w}×{map_h} px ({lmap.width_m:.0f}×{lmap.height_m:.0f} m)")
    print(f"  Bounds: x=[{lmap.xmin}, {lmap.xmax}], y=[{lmap.ymin}, {lmap.ymax}]")
    print(f"  Load time: {time.time() - t0:.1f}s")

    # Load labels
    labels_df = pd.read_csv(train_dir / "labels.csv")
    print(f"  Labels: {len(labels_df)} rows")

    # Find pano directory
    pano_dir = find_pano_dir(args.data_root, args.pano_cache)
    pano_files = sorted(pano_dir.glob("*.png"))
    print(f"  Panos found: {len(pano_files)} in {pano_dir.name}/")

    # Select subset of panos (seeded random)
    rng = np.random.default_rng(args.seed)
    n_select = min(args.n_panos, len(pano_files))
    indices = rng.choice(len(pano_files), size=n_select, replace=False)
    selected_files = [pano_files[i] for i in sorted(indices)]

    # Build label lookup
    label_map = {}
    for _, row in labels_df.iterrows():
        label_map[row.iloc[0]] = (float(row.iloc[1]), float(row.iloc[2]))

    # Determine pano dimensions
    if args.pano_cache == "full":
        pano_w, pano_h = PANO_WIDTH_FULL, PANO_HEIGHT_FULL
    elif args.pano_cache == "800x81":
        pano_w, pano_h = PANO_WIDTH_CACHE, PANO_HEIGHT_CACHE
    else:
        pano_w, pano_h = 200, 81

    horizon_row = args.horizon_row if args.horizon_row is not None else pano_h / 2.0

    # Polar sampling config
    config = PolarSamplingConfig(
        n_bearings=args.n_bearings,
        n_distances=args.n_distances,
        min_distance_m=args.min_distance,
        max_distance_m=args.max_distance,
        log_spacing=True,
        camera_height_m=CAMERA_HEIGHT_M,
        map_resolution_m_per_px=MAP_RESOLUTION_M_PER_PX,
    )

    print(f"\nConfig: bearings={config.n_bearings}, distances={config.n_distances}")
    print(f"  Distance bins: {config.distance_bins_m()[0]:.1f} ... {config.distance_bins_m()[-1]:.1f} m (log-spaced)")
    print(f"  Horizon row: {horizon_row} (hypothesis)")

    # Run evaluation
    all_results = {"oracle-local": [], "end-to-end": []}
    timing = {"oracle-local": 0.0, "end-to-end": 0.0}

    modes = ["oracle-local", "end-to-end"] if args.mode == "both" else [args.mode]

    for mode in modes:
        print(f"\n{'=' * 70}")
        print(f"Mode: {mode.upper()}")
        print(f"{'=' * 70}")

        for i, pano_file in enumerate(selected_files):
            pano_id = pano_file.name
            if pano_id not in label_map:
                print(f"  [{i+1}/{n_select}] {pano_id}: no label, skipping")
                continue

            true_x, true_y = label_map[pano_id]

            # Load pano
            pano, actual_w, actual_h = load_pano(pano_file, args.pano_cache)

            t_start = time.time()

            if mode == "oracle-local":
                result = evaluate_oracle_local(
                    map_img, pano, true_x, true_y,
                    config,
                    lmap.xmin, lmap.ymax, lmap.resolution,
                    actual_w, actual_h,
                    oracle_radius_m=args.oracle_radius,
                    coarse_stride_px=args.coarse_stride,
                    method=args.method,
                    horizon_row=horizon_row,
                )
            else:
                result = evaluate_end_to_end(
                    map_img, pano, true_x, true_y,
                    config,
                    lmap.xmin, lmap.ymax, lmap.resolution,
                    actual_w, actual_h,
                    map_w, map_h,
                    coarse_stride_px=args.coarse_stride,
                    top_k=args.top_k,
                    method=args.method,
                    horizon_row=horizon_row,
                    max_candidates=args.max_candidates,
                )

            elapsed = time.time() - t_start
            timing[mode] += elapsed
            result.pano_id = pano_id
            all_results[mode].append(result)

            rank_str = f" rank={result.rank_of_true}" if result.rank_of_true else ""
            print(f"  [{i+1}/{n_select}] {pano_id}: err={result.error_m:8.1f}m "
                  f"pen={result.penalty:.3f} score={result.match_score:.3f} "
                  f"({elapsed:.1f}s){rank_str}")

        # Summary for this mode
        if all_results[mode]:
            summary = summarize_eval_results(all_results[mode])
            print(f"\n  Summary ({mode}):")
            print(f"    n={summary['n']}")
            print(f"    median error:  {summary['median_error_m']:8.1f} m")
            print(f"    mean error:    {summary['mean_error_m']:8.1f} m")
            print(f"    p90 error:     {summary['p90_error_m']:8.1f} m")
            print(f"    within 5m:     {summary['frac_within_5m']*100:.1f}%")
            print(f"    within 100m:   {summary['frac_within_100m']*100:.1f}%")
            print(f"    mean penalty:  {summary['official_score_mean']:.4f}")
            print(f"    mean score:    {summary['mean_match_score']:.4f}")
            print(f"    total time:    {timing[mode]:.1f}s ({timing[mode]/summary['n']:.1f}s/pano)")

    # Overall summary
    print(f"\n{'=' * 70}")
    print("OVERALL SUMMARY")
    print(f"{'=' * 70}")

    for mode in modes:
        if all_results[mode]:
            summary = summarize_eval_results(all_results[mode])
            label = "ORACLE-LOCAL (diagnostic)" if mode == "oracle-local" else "END-TO-END (realistic)"
            print(f"\n  {label}:")
            print(f"    median={summary['median_error_m']:.1f}m  "
                  f"mean={summary['mean_error_m']:.1f}m  "
                  f"within5m={summary['frac_within_5m']*100:.1f}%  "
                  f"within100m={summary['frac_within_100m']*100:.1f}%  "
                  f"penalty={summary['official_score_mean']:.4f}")

    # Decision gates
    print(f"\n{'=' * 70}")
    print("DECISION GATES (pre-registered)")
    print(f"{'=' * 70}")

    if all_results["oracle-local"]:
        s = summarize_eval_results(all_results["oracle-local"])
        gate = "PASS" if s["median_error_m"] <= 50.0 else "FAIL"
        print(f"  Oracle-local median <= 50m:  {s['median_error_m']:.1f}m  [{gate}]")
        if gate == "FAIL":
            print(f"    -> Matcher quality insufficient. Debug before scaling up.")

    if all_results["end-to-end"]:
        s = summarize_eval_results(all_results["end-to-end"])
        gate = "PASS" if s["median_error_m"] <= 500.0 else "FAIL"
        print(f"  End-to-end median <= 500m:   {s['median_error_m']:.1f}m  [{gate}]")
        if gate == "FAIL":
            print(f"    -> PRE-REGISTERED ABANDONMENT: end-to-end median >500m.")
            print(f"       Pivot to DINOv3 retrieval or ring-negative approach.")

    # Save results
    if args.output:
        output_data = {
            "config": {
                "data_root": str(args.data_root),
                "mode": args.mode,
                "n_panos": args.n_panos,
                "pano_cache": args.pano_cache,
                "method": args.method,
                "n_bearings": args.n_bearings,
                "n_distances": args.n_distances,
                "min_distance_m": args.min_distance,
                "max_distance_m": args.max_distance,
                "horizon_row": horizon_row,
            },
            "results": {},
            "timing": timing,
        }
        for mode in modes:
            if all_results[mode]:
                output_data["results"][mode] = {
                    "summary": summarize_eval_results(all_results[mode]),
                    "per_pano": [
                        {
                            "pano_id": r.pano_id,
                            "true_x_m": r.true_x_m,
                            "true_y_m": r.true_y_m,
                            "pred_x_m": r.pred_x_m,
                            "pred_y_m": r.pred_y_m,
                            "error_m": r.error_m,
                            "penalty": r.penalty,
                            "match_score": r.match_score,
                            "rank_of_true": r.rank_of_true,
                        }
                        for r in all_results[mode]
                    ],
                }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(output_data, f, indent=2)
        print(f"\nResults saved to: {args.output}")

    print(f"\n{'=' * 70}")
    print("Smoke evaluation complete.")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
