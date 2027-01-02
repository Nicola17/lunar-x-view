#!/usr/bin/env python3
"""
Aggregate spatial/bias diagnostics for full test predictions (CPU-only, no labels).

Reads raw test predictions + official submission JSON + test map metadata +
TRAIN labels (for distribution comparison only — test labels are held out and
must not be derived). Outputs aggregate statistics as JSON + markdown tables
to a gitignored cache directory. NO raw predictions, coordinates per-ID, or
submission JSON are written to any committed file.

Diagnostics performed:
  1. Raw-vs-official ID/coordinate consistency + 10,000-entry format check
  2. Spatial: unique positions, grid occupancy at 5/40/160 m, largest cluster
     counts, nearest-neighbor distance distribution, coarse ROI4 region grid
     coverage, map-edge/boundary fraction, TRAIN label spatial comparison
  3. Bias/sanity: filename index vs x/y/top-1 similarity (Spearman + Pearson),
     similarity vs map region and boundary distance
  4. Collapse assessment: does healthy similarity hide spatial collapse,
     severe clustering, region starvation, or boundary bias?

Usage:
    python scripts/diagnose_test_predictions.py \
        --predictions cache/resnet_newmodel_test_inference/test_predictions_raw.json \
        --official cache/resnet_newmodel_submission_official.json \
        --test-map-dir "C:/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/test_extracted/test/map" \
        --train-labels "C:/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/train_extracted/train/labels.csv" \
        --train-map-dir "C:/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/train_extracted/train/map" \
        --output-dir cache/test_prediction_diagnostics

CPU-only, num_workers=0, modest memory. Stop if free RAM < 3 GB.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

# ---------------------------------------------------------------------------
# Pure diagnostic functions (importable by tests)
# ---------------------------------------------------------------------------


def verify_id_consistency(raw_predictions: dict, official: dict) -> dict:
    """Verify raw predictions and official JSON have identical IDs/coordinates."""
    raw_ids = set(raw_predictions["predictions"].keys())
    off_ids = set(official.keys())
    missing_in_official = sorted(raw_ids - off_ids)
    extra_in_official = sorted(off_ids - raw_ids)
    coord_mismatches = []
    for pid in sorted(raw_ids & off_ids):
        rx, ry = raw_predictions["predictions"][pid]["x"], raw_predictions["predictions"][pid]["y"]
        ox, oy = official[pid]["x"], official[pid]["y"]
        if not (math.isclose(rx, ox, rel_tol=0, abs_tol=1e-9) and
                math.isclose(ry, oy, rel_tol=0, abs_tol=1e-9)):
            coord_mismatches.append(pid)
    return {
        "n_raw": len(raw_ids),
        "n_official": len(off_ids),
        "missing_in_official": missing_in_official[:10],
        "extra_in_official": extra_in_official[:10],
        "n_coord_mismatches": len(coord_mismatches),
        "coord_mismatch_examples": coord_mismatches[:10],
        "ids_identical": not missing_in_official and not extra_in_official,
        "coords_identical": len(coord_mismatches) == 0,
        "format_valid_10000": len(raw_ids) == 10_000 and len(off_ids) == 10_000,
    }


def grid_occupancy(xs: np.ndarray, ys: np.ndarray, cell_m: float) -> dict:
    """Occupied grid cells at a given rounding resolution."""
    gx = np.round(xs / cell_m).astype(np.int64)
    gy = np.round(ys / cell_m).astype(np.int64)
    cells = set(zip(gx.tolist(), gy.tolist()))
    # Count per-cell multiplicities
    from collections import Counter
    counts = Counter(zip(gx.tolist(), gy.tolist()))
    multiplicities = np.array(list(counts.values()))
    return {
        "cell_size_m": cell_m,
        "n_unique_cells": len(cells),
        "n_points": len(xs),
        "occupancy_ratio": len(cells) / len(xs) if len(xs) else 0.0,
        "max_per_cell": int(multiplicities.max()) if len(multiplicities) else 0,
        "mean_per_cell": float(multiplicities.mean()) if len(multiplicities) else 0.0,
        "cells_with_gt1": int((multiplicities > 1).sum()),
        "cells_with_gt5": int((multiplicities > 5).sum()),
        "cells_with_gt20": int((multiplicities > 20).sum()),
        "p99_multiplicity": float(np.percentile(multiplicities, 99)) if len(multiplicities) else 0.0,
    }


def nearest_neighbor_distances(xs: np.ndarray, ys: np.ndarray) -> dict:
    """Nearest-neighbor distance distribution (exact, O(n log n) via scipy)."""
    from scipy.spatial import cKDTree
    points = np.column_stack([xs, ys])
    tree = cKDTree(points)
    # k=2 because the first neighbor is the point itself (distance 0)
    dists, _ = tree.query(points, k=2)
    nn = dists[:, 1]
    return {
        "min_m": float(nn.min()),
        "p1_m": float(np.percentile(nn, 1)),
        "p5_m": float(np.percentile(nn, 5)),
        "p25_m": float(np.percentile(nn, 25)),
        "p50_m": float(np.percentile(nn, 50)),
        "p75_m": float(np.percentile(nn, 75)),
        "p95_m": float(np.percentile(nn, 95)),
        "p99_m": float(np.percentile(nn, 99)),
        "max_m": float(nn.max()),
        "mean_m": float(nn.mean()),
        "frac_below_5m": float((nn < 5.0).mean()),
        "frac_below_40m": float((nn < 40.0).mean()),
        "frac_below_160m": float((nn < 160.0).mean()),
        "n_exact_duplicates": int((nn == 0.0).sum()),
    }


def region_grid_coverage(xs: np.ndarray, ys: np.ndarray,
                         bounds: dict, n_x: int = 8, n_y: int = 8) -> dict:
    """Coarse region grid coverage: how many cells are occupied, min/max/mean per cell."""
    xmin, xmax = bounds["xmin"], bounds["xmax"]
    ymin, ymax = bounds["ymin"], bounds["ymax"]
    x_edges = np.linspace(xmin, xmax, n_x + 1)
    y_edges = np.linspace(ymin, ymax, n_y + 1)
    xi = np.clip(np.digitize(xs, x_edges) - 1, 0, n_x - 1)
    yi = np.clip(np.digitize(ys, y_edges) - 1, 0, n_y - 1)
    from collections import Counter
    counts = Counter(zip(xi.tolist(), yi.tolist()))
    all_cells = [(i, j) for i in range(n_x) for j in range(n_y)]
    cell_counts = np.array([counts.get(c, 0) for c in all_cells])
    occupied = cell_counts[cell_counts > 0]
    return {
        "grid": f"{n_x}x{n_y}",
        "n_cells_total": n_x * n_y,
        "n_cells_occupied": int((cell_counts > 0).sum()),
        "n_cells_empty": int((cell_counts == 0).sum()),
        "coverage_ratio": float((cell_counts > 0).mean()),
        "min_per_occupied_cell": int(occupied.min()) if len(occupied) else 0,
        "max_per_cell": int(cell_counts.max()),
        "mean_per_occupied_cell": float(occupied.mean()) if len(occupied) else 0.0,
        "median_per_occupied_cell": float(np.median(occupied)) if len(occupied) else 0.0,
        "empty_cell_indices": [list(c) for c in all_cells if counts.get(c, 0) == 0][:20],
        "cell_counts_matrix": cell_counts.reshape(n_y, n_x).tolist(),
    }


def boundary_fraction(xs: np.ndarray, ys: np.ndarray, bounds: dict,
                      margins_m: list[float] | None = None) -> dict:
    """Fraction of predictions within given distance of any map edge."""
    if margins_m is None:
        margins_m = [40.0, 160.0, 500.0, 1000.0]
    xmin, xmax = bounds["xmin"], bounds["xmax"]
    ymin, ymax = bounds["ymin"], bounds["ymax"]
    dist_to_edge = np.minimum.reduce([
        xs - xmin, xmax - xs, ys - ymin, ymax - ys,
    ])
    result = {"margins": {}}
    for m in margins_m:
        result["margins"][f"within_{int(m)}m"] = float((dist_to_edge < m).mean())
    result["min_dist_to_edge_m"] = float(dist_to_edge.min())
    result["median_dist_to_edge_m"] = float(np.median(dist_to_edge))
    result["max_dist_to_edge_m"] = float(dist_to_edge.max())
    return result


def filename_index_association(ids: list[str], xs: np.ndarray, ys: np.ndarray,
                               sims: np.ndarray) -> dict:
    """Association of filename index with x, y, top-1 similarity (bias diagnostic)."""
    from scipy.stats import pearsonr, spearmanr
    indices = np.array([int(Path(pid).stem) for pid in ids], dtype=np.float64)
    result = {}
    for name, vals in [("x", xs), ("y", ys), ("top1_similarity", sims)]:
        pr, p_p = pearsonr(indices, vals)
        sr, p_s = spearmanr(indices, vals)
        result[name] = {
            "pearson_r": float(pr), "pearson_p": float(p_p),
            "spearman_r": float(sr), "spearman_p": float(p_s),
        }
    return result


def similarity_vs_region(xs: np.ndarray, ys: np.ndarray, sims: np.ndarray,
                         bounds: dict, n_x: int = 4, n_y: int = 4) -> dict:
    """Mean/std top-1 similarity per coarse map region."""
    xmin, xmax = bounds["xmin"], bounds["xmax"]
    ymin, ymax = bounds["ymin"], bounds["ymax"]
    x_edges = np.linspace(xmin, xmax, n_x + 1)
    y_edges = np.linspace(ymin, ymax, n_y + 1)
    xi = np.clip(np.digitize(xs, x_edges) - 1, 0, n_x - 1)
    yi = np.clip(np.digitize(ys, y_edges) - 1, 0, n_y - 1)
    regions = {}
    for i in range(n_x):
        for j in range(n_y):
            mask = (xi == i) & (yi == j)
            n = int(mask.sum())
            if n > 0:
                regions[f"x{i}_y{j}"] = {
                    "n": n,
                    "sim_mean": float(sims[mask].mean()),
                    "sim_std": float(sims[mask].std()),
                    "sim_min": float(sims[mask].min()),
                    "sim_max": float(sims[mask].max()),
                }
            else:
                regions[f"x{i}_y{j}"] = {"n": 0}
    # Also: similarity vs boundary distance correlation
    dist_to_edge = np.minimum.reduce([
        xs - xmin, xmax - xs, ys - ymin, ymax - ys,
    ])
    from scipy.stats import spearmanr
    sr, p_s = spearmanr(dist_to_edge, sims)
    return {
        "regions": regions,
        "sim_vs_boundary_dist_spearman_r": float(sr),
        "sim_vs_boundary_dist_spearman_p": float(p_s),
    }


def train_distribution_comparison(train_xs: np.ndarray, train_ys: np.ndarray,
                                   test_xs: np.ndarray, test_ys: np.ndarray,
                                   train_bounds: dict, test_bounds: dict) -> dict:
    """Compare TRAIN label spatial distribution with TEST prediction distribution."""
    def _summary(xs, ys, bounds):
        return {
            "n": len(xs),
            "x_mean": float(xs.mean()), "x_std": float(xs.std()),
            "y_mean": float(ys.mean()), "y_std": float(ys.std()),
            "x_min": float(xs.min()), "x_max": float(xs.max()),
            "y_min": float(ys.min()), "y_max": float(ys.max()),
            "x_range_frac_of_map": float((xs.max() - xs.min()) / (bounds["xmax"] - bounds["xmin"])),
            "y_range_frac_of_map": float((ys.max() - ys.min()) / (bounds["ymax"] - bounds["ymin"])),
        }
    # Normalized position within map (0..1) for shape comparison
    def _normalized(xs, ys, bounds):
        nx = (xs - bounds["xmin"]) / (bounds["xmax"] - bounds["xmin"])
        ny = (ys - bounds["ymin"]) / (bounds["ymax"] - bounds["ymin"])
        return nx, ny
    tnx, tny = _normalized(train_xs, train_ys, train_bounds)
    snx, sny = _normalized(test_xs, test_ys, test_bounds)
    # 2D histogram comparison (8x8 normalized grid)
    H_train, _, _ = np.histogram2d(tnx, tny, bins=8, range=[[0, 1], [0, 1]])
    H_test, _, _ = np.histogram2d(snx, sny, bins=8, range=[[0, 1], [0, 1]])
    H_train_norm = H_train / H_train.sum()
    H_test_norm = H_test / H_test.sum()
    # Jensen-Shannon-like divergence (symmetric KL)
    eps = 1e-10
    M = 0.5 * (H_train_norm + H_test_norm)
    kl_tm = np.sum(H_train_norm * np.log((H_train_norm + eps) / (M + eps)))
    kl_mt = np.sum(H_test_norm * np.log((H_test_norm + eps) / (M + eps)))
    js_div = 0.5 * (kl_tm + kl_mt)
    return {
        "train": _summary(train_xs, train_ys, train_bounds),
        "test_predictions": _summary(test_xs, test_ys, test_bounds),
        "normalized_8x8_js_divergence": float(js_div),
        "train_normalized_x_hist": H_train_norm.sum(axis=1).tolist(),
        "test_normalized_x_hist": H_test_norm.sum(axis=1).tolist(),
        "train_normalized_y_hist": H_train_norm.sum(axis=0).tolist(),
        "test_normalized_y_hist": H_test_norm.sum(axis=0).tolist(),
    }


def unique_position_count(xs: np.ndarray, ys: np.ndarray, tol_m: float = 0.01) -> dict:
    """Count unique positions at a given tolerance (rounding to tol_m grid)."""
    gx = np.round(xs / tol_m).astype(np.int64)
    gy = np.round(ys / tol_m).astype(np.int64)
    n_unique = len(set(zip(gx.tolist(), gy.tolist())))
    return {
        "tolerance_m": tol_m,
        "n_unique_positions": n_unique,
        "n_total": len(xs),
        "unique_ratio": n_unique / len(xs) if len(xs) else 0.0,
        "n_duplicates": len(xs) - n_unique,
    }


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--official", type=Path, required=True)
    p.add_argument("--test-map-dir", type=Path, required=True)
    p.add_argument("--train-labels", type=Path, required=True)
    p.add_argument("--train-map-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # --- Load data ---
    print("Loading raw predictions...")
    with open(args.predictions, "r", encoding="utf-8") as f:
        raw = json.load(f)
    print("Loading official submission JSON...")
    with open(args.official, "r", encoding="utf-8") as f:
        official = json.load(f)
    print("Loading test map metadata...")
    with open(args.test_map_dir / "test_map_metadata.json", "r", encoding="utf-8") as f:
        test_meta = json.load(f)
    print("Loading train map metadata...")
    with open(args.train_map_dir / "train_map_metadata.json", "r", encoding="utf-8") as f:
        train_meta = json.load(f)
    print("Loading train labels...")
    train_df = pd.read_csv(args.train_labels)

    test_bounds = test_meta["bounds_metres"]
    train_bounds = train_meta["bounds_metres"]

    # --- Extract arrays ---
    preds = raw["predictions"]
    ids = sorted(preds.keys())
    xs = np.array([preds[pid]["x"] for pid in ids], dtype=np.float64)
    ys = np.array([preds[pid]["y"] for pid in ids], dtype=np.float64)
    sims = np.array([preds[pid]["top1_similarity"] for pid in ids], dtype=np.float64)
    top1_xs = np.array([preds[pid]["top1_x"] for pid in ids], dtype=np.float64)
    top1_ys = np.array([preds[pid]["top1_y"] for pid in ids], dtype=np.float64)

    train_xs = train_df["x"].to_numpy(dtype=np.float64)
    train_ys = train_df["y"].to_numpy(dtype=np.float64)

    results: dict = {}

    # --- 1. ID/coordinate consistency ---
    print("\n=== 1. ID/coordinate consistency ===")
    results["consistency"] = verify_id_consistency(raw, official)
    print(json.dumps(results["consistency"], indent=2))

    # --- 2. Spatial diagnostics ---
    print("\n=== 2. Spatial diagnostics ===")
    results["spatial"] = {
        "unique_positions": unique_position_count(xs, ys, tol_m=0.01),
        "grid_5m": grid_occupancy(xs, ys, 5.0),
        "grid_40m": grid_occupancy(xs, ys, 40.0),
        "grid_160m": grid_occupancy(xs, ys, 160.0),
        "nearest_neighbor": nearest_neighbor_distances(xs, ys),
        "region_grid_8x8": region_grid_coverage(xs, ys, test_bounds, 8, 8),
        "region_grid_4x4": region_grid_coverage(xs, ys, test_bounds, 4, 4),
        "boundary": boundary_fraction(xs, ys, test_bounds),
        "top1_unique_positions": unique_position_count(top1_xs, top1_ys, tol_m=0.01),
        "top1_grid_160m": grid_occupancy(top1_xs, top1_ys, 160.0),
        "top1_nearest_neighbor": nearest_neighbor_distances(top1_xs, top1_ys),
    }
    print(json.dumps(results["spatial"], indent=2, default=str))

    # --- 3. Bias diagnostics ---
    print("\n=== 3. Bias diagnostics ===")
    results["bias"] = {
        "filename_index": filename_index_association(ids, xs, ys, sims),
        "similarity_vs_region_4x4": similarity_vs_region(xs, ys, sims, test_bounds, 4, 4),
    }
    print(json.dumps(results["bias"], indent=2, default=str))

    # --- 4. TRAIN comparison ---
    print("\n=== 4. TRAIN distribution comparison ===")
    results["train_comparison"] = train_distribution_comparison(
        train_xs, train_ys, xs, ys, train_bounds, test_bounds)
    print(json.dumps(results["train_comparison"], indent=2, default=str))

    # --- 5. Similarity distribution summary ---
    results["similarity_summary"] = {
        "mean": float(sims.mean()), "std": float(sims.std()),
        "min": float(sims.min()), "max": float(sims.max()),
        "p5": float(np.percentile(sims, 5)),
        "p25": float(np.percentile(sims, 25)),
        "p50": float(np.percentile(sims, 50)),
        "p75": float(np.percentile(sims, 75)),
        "p95": float(np.percentile(sims, 95)),
        "frac_above_0.99": float((sims > 0.99).mean()),
        "frac_below_0.10": float((sims < 0.10).mean()),
    }

    # --- Write aggregate results (NO per-ID data) ---
    out_path = args.output_dir / "diagnostics_aggregate.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nAggregate results written to {out_path}")

    # --- Write markdown summary ---
    md_path = args.output_dir / "diagnostics_summary.md"
    _write_markdown_summary(results, md_path, test_bounds, train_bounds)
    print(f"Markdown summary written to {md_path}")


def _write_markdown_summary(results: dict, path: Path, test_bounds: dict, train_bounds: dict):
    """Write a human-readable markdown summary of aggregate diagnostics."""
    c = results["consistency"]
    s = results["spatial"]
    b = results["bias"]
    t = results["train_comparison"]
    sim = results["similarity_summary"]

    lines = []
    lines.append("# Test Prediction Diagnostics — Aggregate Summary\n")
    lines.append("## 1. Consistency Check\n")
    lines.append(f"- Raw entries: {c['n_raw']}, Official entries: {c['n_official']}")
    lines.append(f"- IDs identical: {c['ids_identical']}")
    lines.append(f"- Coordinates identical: {c['coords_identical']}")
    lines.append(f"- 10,000-entry format valid: {c['format_valid_10000']}\n")

    lines.append("## 2. Spatial Diagnostics (soft centroid x,y)\n")
    up = s["unique_positions"]
    lines.append(f"### Unique positions (tol=1cm): {up['n_unique_positions']}/{up['n_total']} "
                 f"({up['unique_ratio']:.4f}), duplicates={up['n_duplicates']}\n")
    for grid_key in ["grid_5m", "grid_40m", "grid_160m"]:
        g = s[grid_key]
        lines.append(f"### Grid @ {g['cell_size_m']:.0f} m")
        lines.append(f"- Unique cells: {g['n_unique_cells']}/{g['n_points']} "
                     f"(occupancy {g['occupancy_ratio']:.4f})")
        lines.append(f"- Max per cell: {g['max_per_cell']}, mean: {g['mean_per_cell']:.2f}")
        lines.append(f"- Cells with >1: {g['cells_with_gt1']}, >5: {g['cells_with_gt5']}, "
                     f">20: {g['cells_with_gt20']}, p99 multiplicity: {g['p99_multiplicity']:.1f}\n")
    nn = s["nearest_neighbor"]
    lines.append("### Nearest-neighbor distances (m)")
    lines.append(f"- min={nn['min_m']:.2f}, p1={nn['p1_m']:.2f}, p5={nn['p5_m']:.2f}, "
                 f"p25={nn['p25_m']:.2f}, p50={nn['p50_m']:.2f}, p75={nn['p75_m']:.2f}, "
                 f"p95={nn['p95_m']:.2f}, p99={nn['p99_m']:.2f}, max={nn['max_m']:.2f}")
    lines.append(f"- mean={nn['mean_m']:.2f}")
    lines.append(f"- frac<5m={nn['frac_below_5m']:.4f}, frac<40m={nn['frac_below_40m']:.4f}, "
                 f"frac<160m={nn['frac_below_160m']:.4f}")
    lines.append(f"- exact duplicates (NN=0): {nn['n_exact_duplicates']}\n")
    rg = s["region_grid_8x8"]
    lines.append(f"### Region grid {rg['grid']}")
    lines.append(f"- Occupied: {rg['n_cells_occupied']}/{rg['n_cells_total']} "
                 f"(coverage {rg['coverage_ratio']:.4f}), empty: {rg['n_cells_empty']}")
    lines.append(f"- Min/occupied: {rg['min_per_occupied_cell']}, max: {rg['max_per_cell']}, "
                 f"mean: {rg['mean_per_occupied_cell']:.1f}, median: {rg['median_per_occupied_cell']:.1f}")
    if rg["empty_cell_indices"]:
        lines.append(f"- Empty cells (first 20): {rg['empty_cell_indices']}\n")
    else:
        lines.append("")
    bf = s["boundary"]
    lines.append("### Boundary fraction")
    for k, v in bf["margins"].items():
        lines.append(f"- {k}: {v:.4f}")
    lines.append(f"- min dist to edge: {bf['min_dist_to_edge_m']:.1f} m, "
                 f"median: {bf['median_dist_to_edge_m']:.1f} m, "
                 f"max: {bf['max_dist_to_edge_m']:.1f} m\n")

    lines.append("### Top-1 (argmax) position diagnostics")
    t1up = s["top1_unique_positions"]
    lines.append(f"- Unique top-1 positions: {t1up['n_unique_positions']}/{t1up['n_total']} "
                 f"({t1up['unique_ratio']:.4f})")
    t1g = s["top1_grid_160m"]
    lines.append(f"- Top-1 grid @160m: {t1g['n_unique_cells']} unique cells, "
                 f"max per cell: {t1g['max_per_cell']}")
    t1nn = s["top1_nearest_neighbor"]
    lines.append(f"- Top-1 NN p50: {t1nn['p50_m']:.2f} m, exact duplicates: {t1nn['n_exact_duplicates']}\n")

    lines.append("## 3. Bias Diagnostics\n")
    fi = b["filename_index"]
    lines.append("### Filename index association (Spearman r / p)")
    for name in ["x", "y", "top1_similarity"]:
        r = fi[name]
        lines.append(f"- {name}: spearman_r={r['spearman_r']:.4f} (p={r['spearman_p']:.2e}), "
                     f"pearson_r={r['pearson_r']:.4f} (p={r['pearson_p']:.2e})")
    lines.append("")
    svr = b["similarity_vs_region_4x4"]
    lines.append(f"### Similarity vs boundary distance: spearman_r={svr['sim_vs_boundary_dist_spearman_r']:.4f} "
                 f"(p={svr['sim_vs_boundary_dist_spearman_p']:.2e})\n")
    lines.append("### Similarity per 4x4 region (n, mean, std)")
    for rname, rdata in sorted(svr["regions"].items()):
        if rdata["n"] > 0:
            lines.append(f"- {rname}: n={rdata['n']}, mean={rdata['sim_mean']:.4f}, "
                         f"std={rdata['sim_std']:.4f}, min={rdata['sim_min']:.4f}, max={rdata['sim_max']:.4f}")
        else:
            lines.append(f"- {rname}: n=0 (EMPTY)")
    lines.append("")

    lines.append("## 4. TRAIN vs TEST Spatial Distribution\n")
    lines.append(f"- TRAIN n={t['train']['n']}, TEST n={t['test_predictions']['n']}")
    lines.append(f"- TRAIN x range: [{t['train']['x_min']:.1f}, {t['train']['x_max']:.1f}] "
                 f"({t['train']['x_range_frac_of_map']:.3f} of map width)")
    lines.append(f"- TEST  x range: [{t['test_predictions']['x_min']:.1f}, {t['test_predictions']['x_max']:.1f}] "
                 f"({t['test_predictions']['x_range_frac_of_map']:.3f} of map width)")
    lines.append(f"- TRAIN y range: [{t['train']['y_min']:.1f}, {t['train']['y_max']:.1f}] "
                 f"({t['train']['y_range_frac_of_map']:.3f} of map height)")
    lines.append(f"- TEST  y range: [{t['test_predictions']['y_min']:.1f}, {t['test_predictions']['y_max']:.1f}] "
                 f"({t['test_predictions']['y_range_frac_of_map']:.3f} of map height)")
    lines.append(f"- Normalized 8x8 JS divergence: {t['normalized_8x8_js_divergence']:.4f}\n")

    lines.append("## 5. Similarity Distribution\n")
    lines.append(f"- mean={sim['mean']:.4f}, std={sim['std']:.4f}, "
                 f"min={sim['min']:.4f}, max={sim['max']:.4f}")
    lines.append(f"- p5={sim['p5']:.4f}, p25={sim['p25']:.4f}, p50={sim['p50']:.4f}, "
                 f"p75={sim['p75']:.4f}, p95={sim['p95']:.4f}")
    lines.append(f"- frac>0.99: {sim['frac_above_0.99']:.4f}, frac<0.10: {sim['frac_below_0.10']:.4f}\n")

    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
