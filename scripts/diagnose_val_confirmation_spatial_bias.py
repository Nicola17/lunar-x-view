#!/usr/bin/env python3
"""
Validation/confirmation spatial-bias diagnostics on frozen newmodel embeddings.

Context: docs/test-prediction-diagnostics.md found a spatial skew in the 10,000
full test predictions (ROI4) but could not attribute it without test labels, and
its Sections 4/6 contained unsupported validation claims (top-1 similarity
"inferred", val spatial uniformity asserted without measurement). This script
resolves that gap using the existing frozen stride-32 embeddings and the ALLOWED
val (seed 42, 1,589 queries) and confirmation (seed 123, 1,187 queries) labels
from the alternative-approaches workspace (read-only).

What it does:
  1. Reproduces the published newmodel val/confirmation baseline metrics
     (cache/pr10/readout_baselines_newmodel.json) with the validated PR #10
     read-out tooling, and reports any mismatch instead of forcing agreement.
     Stride-32 frozen-readout metrics are kept distinct from the earlier
     stride-8 checkpoint eval (docs/newmodel-backbone-results.md).
  2. Generates top-1 and default soft-centroid (k=10, tau=0.05) predicted xy
     for every val/confirmation query from the frozen gallery/query embeddings.
  3. Measures predicted-vs-true spatial distributions on both splits:
     4x4/8x8 occupancy, normalized histograms + JS divergence, mean dx/dy bias,
     paired radial (center-pull) bias, regional (4x4 by true cell) median error
     and official penalty, and conditional coverage of the top-20%-y and
     right-15%-x map regions given the true query lies in them.
  4. Writes AGGREGATE outputs only (no per-query predictions) to a gitignored
     cache directory.

True xy is used only for val/confirmation analysis, never for test. No test
labels are derived or exploited. CPU-only, num_workers=0, modest memory.
Stops if free RAM falls below the gate (default 3 GB).

Usage:
    python scripts/diagnose_val_confirmation_spatial_bias.py \
        --val-npz "C:/Users/nicol/orca/workspaces/solution/alternative-approaches/cache/newmodel_frozen_val.npz" \
        --conf-npz "C:/Users/nicol/orca/workspaces/solution/alternative-approaches/cache/newmodel_frozen_confirmation.npz" \
        --pr10-dir "C:/Users/nicol/orca/workspaces/solution/alternative-approaches/cache/pr10" \
        --published-json "C:/Users/nicol/orca/workspaces/solution/alternative-approaches/cache/pr10/readout_baselines_newmodel.json" \
        --output-dir cache/val_confirmation_spatial_bias
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import sys
from pathlib import Path

import numpy as np

# ROI3 (train/val/confirmation) map bounds, from
# train_extracted/train/map/train_map_metadata.json (bounds_metres).
ROI3_BOUNDS = {"xmin": -3990.0, "xmax": 3980.0, "ymin": -9855.0, "ymax": 9855.0}

# Official scoring constants (src/scoring.py; identical to PR #10
# readout_optimizer.py): 0 within 5 m, 1 beyond 100 m, gated exponential between.
PENALTY_FREE_RADIUS_M = 5.0
PENALTY_MAX_RADIUS_M = 100.0
BETA = math.log(100) / 160

# Region definitions (fractions of the map extent, same convention as the
# test-prediction diagnostics: "top ~20% y", "right ~15% x").
TOP_Y_FRAC = 0.20    # topmost 20% of map height:  y > ymin + 0.80 * H
RIGHT_X_FRAC = 0.15  # rightmost 15% of map width: x > xmin + 0.85 * W

DEFAULT_SOFT_K = 10
DEFAULT_SOFT_TAU = 0.05


# ---------------------------------------------------------------------------
# Resource guard
# ---------------------------------------------------------------------------

def free_ram_gb() -> float:
    """Free physical RAM in GiB (Windows GlobalMemoryStatusEx)."""
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    s = MEMORYSTATUSEX()
    s.dwLength = ctypes.sizeof(s)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.ullAvailPhys / 1024**3


# ---------------------------------------------------------------------------
# Official penalty (mirrors src/scoring.py and PR #10 penalty_array)
# ---------------------------------------------------------------------------

def official_penalty(errors_m: np.ndarray) -> np.ndarray:
    """Vectorized official penalty for an array of errors in meters."""
    e = np.asarray(errors_m, dtype=np.float64)
    out = np.ones_like(e)
    free = e <= PENALTY_FREE_RADIUS_M
    out[free] = 0.0
    mid = (~free) & (e < PENALTY_MAX_RADIUS_M)
    if np.any(mid):
        num = 1.0 - np.exp(-BETA * (e[mid] - PENALTY_FREE_RADIUS_M))
        den = 1.0 - math.exp(-BETA * (PENALTY_MAX_RADIUS_M - PENALTY_FREE_RADIUS_M))
        out[mid] = num / den
    return out


# ---------------------------------------------------------------------------
# Local prediction functions (mirror PR #10 readout_optimizer; cross-checked
# against the validated PR #10 implementations in main() before use)
# ---------------------------------------------------------------------------

def _topk_chunked(query_emb: np.ndarray, gallery_emb: np.ndarray, k: int,
                  chunk: int = 256):
    """Chunked top-k cosine similarities/indices (embeddings L2-normalized)."""
    q = np.asarray(query_emb, dtype=np.float64)
    g = np.asarray(gallery_emb, dtype=np.float64)
    n = g.shape[0]
    k = min(k, n)
    sims_out = np.empty((q.shape[0], k), dtype=np.float64)
    idx_out = np.empty((q.shape[0], k), dtype=np.int64)
    for i in range(0, q.shape[0], chunk):
        s = q[i:i + chunk] @ g.T
        c = s.shape[0]
        if k < n:
            part = np.argpartition(-s, k - 1, axis=1)[:, :k]
            part_sims = np.take_along_axis(s, part, axis=1)
            order = np.argsort(-part_sims, axis=1)
            idx = np.take_along_axis(part, order, axis=1)
            vals = np.take_along_axis(part_sims, order, axis=1)
        else:
            order = np.argsort(-s, axis=1)
            idx = order
            vals = np.take_along_axis(s, order, axis=1)
        sims_out[i:i + c] = vals
        idx_out[i:i + c] = idx
    return sims_out, idx_out


def predict_top1(query_emb: np.ndarray, gallery_emb: np.ndarray,
                 gallery_pos: np.ndarray, chunk: int = 256):
    """Top-1 argmax predicted xy + top-1 similarity per query."""
    sims, idx = _topk_chunked(query_emb, gallery_emb, 1, chunk)
    return np.asarray(gallery_pos, dtype=np.float64)[idx[:, 0]], sims[:, 0]


def predict_soft_centroid(query_emb: np.ndarray, gallery_emb: np.ndarray,
                          gallery_pos: np.ndarray, k: int = DEFAULT_SOFT_K,
                          tau: float = DEFAULT_SOFT_TAU, chunk: int = 256):
    """Default read-out: softmax(sims/tau)-weighted mean of top-k positions."""
    sims, idx = _topk_chunked(query_emb, gallery_emb, k, chunk)
    s = sims[:, :k]
    w = np.exp((s - s.max(axis=1, keepdims=True)) / tau)
    w /= w.sum(axis=1, keepdims=True)
    pos = np.asarray(gallery_pos, dtype=np.float64)[idx[:, :k]]
    return (w[:, :, None] * pos).sum(axis=1)


def softmax_ess(topk_sims: np.ndarray, k: int, tau: float) -> dict:
    """Effective number of neighbors (1/sum(w^2)) of the softmax top-k weights.

    ESS near k means near-uniform weights (averaging regresses toward the
    gallery centroid); ESS near 1 means the top-1 dominates.
    """
    s = np.asarray(topk_sims, dtype=np.float64)[:, :k]
    w = np.exp((s - s.max(axis=1, keepdims=True)) / tau)
    w /= w.sum(axis=1, keepdims=True)
    ess = 1.0 / (w ** 2).sum(axis=1)
    return {
        "k": int(k), "tau": float(tau),
        "ess_mean": float(ess.mean()), "ess_median": float(np.median(ess)),
        "ess_min": float(ess.min()), "ess_max": float(ess.max()),
    }


# ---------------------------------------------------------------------------
# Spatial-bias metric functions (pure; importable by tests)
# ---------------------------------------------------------------------------

def js_divergence(p_counts, q_counts) -> float:
    """Jensen-Shannon divergence (nats) between two count histograms."""
    p = np.asarray(p_counts, dtype=np.float64).ravel()
    q = np.asarray(q_counts, dtype=np.float64).ravel()
    p = p / p.sum()
    q = q / q.sum()
    eps = 1e-10
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log((p + eps) / (m + eps)))
    kl_qm = np.sum(q * np.log((q + eps) / (m + eps)))
    return float(0.5 * (kl_pm + kl_qm))


def _normalized_xy(xy: np.ndarray, bounds: dict):
    xy = np.asarray(xy, dtype=np.float64)
    nx = (xy[:, 0] - bounds["xmin"]) / (bounds["xmax"] - bounds["xmin"])
    ny = (xy[:, 1] - bounds["ymin"]) / (bounds["ymax"] - bounds["ymin"])
    return nx, ny


def normalized_hist_js(pred_xy: np.ndarray, true_xy: np.ndarray, bounds: dict,
                       bins: int) -> dict:
    """Normalized (map-fraction) 2D histograms of predicted vs true + JS divergence."""
    pnx, pny = _normalized_xy(pred_xy, bounds)
    tnx, tny = _normalized_xy(true_xy, bounds)
    Hp, _, _ = np.histogram2d(pnx, pny, bins=bins, range=[[0, 1], [0, 1]])
    Ht, _, _ = np.histogram2d(tnx, tny, bins=bins, range=[[0, 1], [0, 1]])
    return {
        "bins": int(bins),
        "js_divergence": js_divergence(Hp, Ht),
        "pred_hist": Hp.astype(int).tolist(),
        "true_hist": Ht.astype(int).tolist(),
        "pred_x_marginal": Hp.sum(axis=1).astype(int).tolist(),
        "true_x_marginal": Ht.sum(axis=1).astype(int).tolist(),
        "pred_y_marginal": Hp.sum(axis=0).astype(int).tolist(),
        "true_y_marginal": Ht.sum(axis=0).astype(int).tolist(),
    }


def occupancy_grid(xy: np.ndarray, bounds: dict, n_x: int, n_y: int) -> dict:
    """Coarse region-grid occupancy: per-cell counts, occupied/empty cells."""
    xy = np.asarray(xy, dtype=np.float64)
    nx, ny = _normalized_xy(xy, bounds)
    xi = np.clip((nx * n_x).astype(int), 0, n_x - 1)
    yi = np.clip((ny * n_y).astype(int), 0, n_y - 1)
    counts = np.zeros((n_y, n_x), dtype=np.int64)
    for a, b in zip(yi.tolist(), xi.tolist()):
        counts[a, b] += 1
    empty = [[int(i), int(j)] for j in range(n_x) for i in range(n_y)
             if counts[i, j] == 0]
    occupied = counts[counts > 0]
    return {
        "grid": f"{n_x}x{n_y}",
        "n_cells_total": int(n_x * n_y),
        "n_cells_occupied": int((counts > 0).sum()),
        "n_cells_empty": int((counts == 0).sum()),
        "max_per_cell": int(counts.max()),
        "median_per_occupied_cell": float(np.median(occupied)) if occupied.size else 0.0,
        "empty_cells": empty,
        "cell_counts_matrix": counts.tolist(),
    }


def mean_bias(pred_xy: np.ndarray, true_xy: np.ndarray) -> dict:
    """Mean signed dx/dy (predicted - true) and error summaries."""
    pred_xy = np.asarray(pred_xy, dtype=np.float64)
    true_xy = np.asarray(true_xy, dtype=np.float64)
    dx = pred_xy[:, 0] - true_xy[:, 0]
    dy = pred_xy[:, 1] - true_xy[:, 1]
    err = np.linalg.norm(pred_xy - true_xy, axis=1)
    return {
        "mean_dx_m": float(dx.mean()),
        "mean_dy_m": float(dy.mean()),
        "median_dx_m": float(np.median(dx)),
        "median_dy_m": float(np.median(dy)),
        "mean_error_m": float(err.mean()),
        "median_error_m": float(np.median(err)),
        "official_score_mean": float(official_penalty(err).mean()),
    }


def paired_radial_bias(pred_xy: np.ndarray, true_xy: np.ndarray,
                       center) -> dict:
    """Paired radial bias: ||pred - center|| - ||true - center|| per query.

    Negative values mean predictions sit closer to the map center than the
    true position (center pull); positive means pushed outward.
    """
    pred_xy = np.asarray(pred_xy, dtype=np.float64)
    true_xy = np.asarray(true_xy, dtype=np.float64)
    c = np.asarray(center, dtype=np.float64)
    diff = (np.linalg.norm(pred_xy - c, axis=1)
            - np.linalg.norm(true_xy - c, axis=1))
    return {
        "center": [float(c[0]), float(c[1])],
        "mean_radial_diff_m": float(diff.mean()),
        "median_radial_diff_m": float(np.median(diff)),
        "p25_radial_diff_m": float(np.percentile(diff, 25)),
        "p75_radial_diff_m": float(np.percentile(diff, 75)),
        "frac_pulled_inward": float((diff < 0).mean()),
    }


def regional_error_table(pred_xy: np.ndarray, true_xy: np.ndarray, bounds: dict,
                         n_x: int = 4, n_y: int = 4) -> list:
    """Per-region error statistics, regions defined by the TRUE query cell.

    Each entry: n, median/mean error, mean official penalty, mean signed
    dx/dy. Regions with no true queries are reported with n=0.
    """
    pred_xy = np.asarray(pred_xy, dtype=np.float64)
    true_xy = np.asarray(true_xy, dtype=np.float64)
    tnx, tny = _normalized_xy(true_xy, bounds)
    xi = np.clip((tnx * n_x).astype(int), 0, n_x - 1)
    yi = np.clip((tny * n_y).astype(int), 0, n_y - 1)
    dx = pred_xy[:, 0] - true_xy[:, 0]
    dy = pred_xy[:, 1] - true_xy[:, 1]
    err = np.linalg.norm(pred_xy - true_xy, axis=1)
    pen = official_penalty(err)
    table = []
    for j in range(n_y):
        for i in range(n_x):
            m = (xi == i) & (yi == j)
            n = int(m.sum())
            entry = {"cell": f"x{i}_y{j}", "n": n}
            if n:
                entry.update({
                    "median_error_m": float(np.median(err[m])),
                    "mean_error_m": float(err[m].mean()),
                    "mean_official_penalty": float(pen[m].mean()),
                    "mean_dx_m": float(dx[m].mean()),
                    "mean_dy_m": float(dy[m].mean()),
                })
            table.append(entry)
    return table


def region_threshold(bounds: dict, axis: str, frac: float, side: str) -> float:
    """Coordinate threshold for a map-edge region covering `frac` of the extent.

    side="top"/"right" selects the high-coordinate edge (top y / right x).
    """
    if axis == "y":
        lo, hi = bounds["ymin"], bounds["ymax"]
    elif axis == "x":
        lo, hi = bounds["xmin"], bounds["xmax"]
    else:
        raise ValueError(axis)
    if side in ("top", "right"):
        return lo + (1.0 - frac) * (hi - lo)
    if side in ("bottom", "left"):
        return lo + frac * (hi - lo)
    raise ValueError(side)


def conditional_coverage(pred_xy: np.ndarray, true_xy: np.ndarray, bounds: dict,
                         axis: str, frac: float, side: str) -> dict:
    """Coverage of a map-edge region conditional on the true query being in it.

    Reports P(pred in region | true in region) (recall of the region),
    P(true in region | pred in region) (precision), and the unconditional
    predicted/true mass fractions. None when the conditioning set is empty.
    """
    pred_xy = np.asarray(pred_xy, dtype=np.float64)
    true_xy = np.asarray(true_xy, dtype=np.float64)
    thr = region_threshold(bounds, axis, frac, side)
    col = 0 if axis == "x" else 1
    if side in ("top", "right"):
        t_in = true_xy[:, col] > thr
        p_in = pred_xy[:, col] > thr
    else:
        t_in = true_xy[:, col] < thr
        p_in = pred_xy[:, col] < thr
    n_t = int(t_in.sum())
    n_p = int(p_in.sum())
    return {
        "axis": axis, "frac": float(frac), "side": side,
        "threshold_m": float(thr),
        "n_true_in_region": n_t,
        "frac_true_in_region": float(t_in.mean()),
        "n_pred_in_region": n_p,
        "frac_pred_in_region": float(p_in.mean()),
        "coverage_pred_given_true": (float(p_in[t_in].mean()) if n_t else None),
        "precision_true_given_pred": (float(t_in[p_in].mean()) if n_p else None),
    }


def similarity_summary(sims: np.ndarray) -> dict:
    """Distribution summary of top-1 similarities."""
    s = np.asarray(sims, dtype=np.float64)
    return {
        "mean": float(s.mean()), "std": float(s.std()),
        "min": float(s.min()), "max": float(s.max()),
        "p5": float(np.percentile(s, 5)), "p25": float(np.percentile(s, 25)),
        "p50": float(np.percentile(s, 50)), "p75": float(np.percentile(s, 75)),
        "p95": float(np.percentile(s, 95)),
        "frac_above_0.99": float((s > 0.99).mean()),
        "frac_below_0.10": float((s < 0.10).mean()),
    }


def analyze_predictions(pred_xy: np.ndarray, true_xy: np.ndarray, bounds: dict,
                        center=None) -> dict:
    """Full aggregate spatial-bias analysis for one read-out on one split."""
    if center is None:
        center = [(bounds["xmin"] + bounds["xmax"]) / 2.0,
                  (bounds["ymin"] + bounds["ymax"]) / 2.0]
    return {
        "mean_bias": mean_bias(pred_xy, true_xy),
        "paired_radial_bias": paired_radial_bias(pred_xy, true_xy, center),
        "occupancy_pred_4x4": occupancy_grid(pred_xy, bounds, 4, 4),
        "occupancy_true_4x4": occupancy_grid(true_xy, bounds, 4, 4),
        "occupancy_pred_8x8": occupancy_grid(pred_xy, bounds, 8, 8),
        "occupancy_true_8x8": occupancy_grid(true_xy, bounds, 8, 8),
        "hist_js_4x4": normalized_hist_js(pred_xy, true_xy, bounds, 4),
        "hist_js_8x8": normalized_hist_js(pred_xy, true_xy, bounds, 8),
        "regional_error_4x4": regional_error_table(pred_xy, true_xy, bounds, 4, 4),
        "coverage_top20pct_y": conditional_coverage(
            pred_xy, true_xy, bounds, "y", TOP_Y_FRAC, "top"),
        "coverage_right15pct_x": conditional_coverage(
            pred_xy, true_xy, bounds, "x", RIGHT_X_FRAC, "right"),
    }


# ---------------------------------------------------------------------------
# PR #10 tooling import (read-only; bytecode writing disabled)
# ---------------------------------------------------------------------------

def load_pr10_tools(pr10_dir: Path):
    """Import the validated PR #10 read-out modules without writing bytecode."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(pr10_dir))
    import readout_optimizer as ro
    import readout_baselines as rb
    return ro, rb


def reproduce_baselines(npz_path: Path, split_key: str, published: dict,
                        ro, rb) -> dict:
    """Reproduce published baseline metrics for one split; report mismatches."""
    d = np.load(npz_path)
    q, g = d["query_emb"], d["gallery_emb"]
    gp, txy = d["gallery_pos"], d["true_xy"]
    topk_sims, topk_idx = ro.precompute_topk(q, g, ro.TOP_K_MAX)

    reproduced = {"split": split_key, "n_queries": int(q.shape[0]),
                  "variants": {}, "ranking": {}}
    for label, family, params in rb.BASELINES:
        m = ro.evaluate_candidate(family, params, topk_sims, topk_idx, gp, txy)
        reproduced["variants"][label] = m
    reproduced["ranking"] = rb.exact_rank_diagnostics(q, g, gp, txy)

    # Compare against published numbers; collect mismatches (do not force).
    pub = published.get(split_key)
    comparisons = []
    mismatches = []
    if pub is None:
        mismatches.append(f"published key '{split_key}' not found")
    else:
        def _cmp(section, key, pub_val, rep_val, tol):
            diff = abs(float(pub_val) - float(rep_val))
            ok = diff <= tol
            comparisons.append({"metric": f"{section}.{key}",
                                "published": float(pub_val),
                                "reproduced": float(rep_val),
                                "abs_diff": diff, "match": ok})
            if not ok:
                mismatches.append(f"{section}.{key}: published={pub_val} "
                                  f"reproduced={rep_val} (diff={diff:.3e})")

        for label, pub_m in pub["variants"].items():
            rep_m = reproduced["variants"].get(label)
            if rep_m is None:
                mismatches.append(f"variant '{label}' missing in reproduction")
                continue
            for k, v in pub_m.items():
                tol = 1e-6 if k.endswith("_m") else 1e-9
                _cmp(f"variants.{label}", k, v, rep_m[k], tol)
        for k, v in pub["ranking"].items():
            _cmp("ranking", k, v, reproduced["ranking"][k],
                 1e-6 if k.endswith("_m") else 1e-9)

    reproduced["comparison"] = comparisons
    reproduced["mismatches"] = mismatches
    reproduced["all_match"] = len(mismatches) == 0
    return reproduced


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--val-npz", type=Path, required=True)
    p.add_argument("--conf-npz", type=Path, required=True)
    p.add_argument("--pr10-dir", type=Path, required=True,
                   help="read-only dir with PR #10 readout_optimizer.py / readout_baselines.py")
    p.add_argument("--published-json", type=Path, required=True,
                   help="read-only published baseline JSON to reproduce")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--ram-gate-gb", type=float, default=3.0)
    return p.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    ram_start = free_ram_gb()
    print(f"Free RAM at start: {ram_start:.2f} GiB (gate: {args.ram_gate_gb:.1f} GiB)")
    if ram_start < args.ram_gate_gb:
        print("ABORT: free RAM below gate; stopping per resource policy.")
        sys.exit(2)

    with open(args.published_json, "r", encoding="utf-8") as f:
        published = json.load(f)

    ro, rb = load_pr10_tools(args.pr10_dir)

    results = {"ram_start_gb": ram_start, "splits": {}, "baseline_reproduction": {}}

    for split_key, npz_path in [("newmodel_val", args.val_npz),
                                ("newmodel_conf", args.conf_npz)]:
        print(f"\n=== {split_key}: {npz_path.name} ===")
        d = np.load(npz_path)
        q, g = d["query_emb"], d["gallery_emb"]
        gp, txy = d["gallery_pos"], d["true_xy"]
        print(f"queries {q.shape}, gallery {g.shape}, gallery_pos {gp.shape}, true_xy {txy.shape}")

        # --- 1. Baseline reproduction with validated PR #10 tooling ---
        repro = reproduce_baselines(npz_path, split_key, published, ro, rb)
        results["baseline_reproduction"][split_key] = repro
        print(f"baseline reproduction: all_match={repro['all_match']} "
              f"({len(repro['comparison'])} metrics compared)")
        for m in repro["mismatches"]:
            print(f"  MISMATCH: {m}")

        # --- 2. Predictions (local implementations cross-checked vs PR #10) ---
        topk_sims, topk_idx = ro.precompute_topk(q, g, ro.TOP_K_MAX)
        pr10_top1 = ro.readout_top1(topk_sims, topk_idx, gp, {})
        pr10_soft = ro.readout_soft_centroid(topk_sims, topk_idx, gp,
                                             {"k": DEFAULT_SOFT_K, "tau": DEFAULT_SOFT_TAU})
        local_top1, top1_sims = predict_top1(q, g, gp)
        local_soft = predict_soft_centroid(q, g, gp, DEFAULT_SOFT_K, DEFAULT_SOFT_TAU)
        xcheck = {
            "top1_max_abs_diff_m": float(np.abs(local_top1 - pr10_top1).max()),
            "soft_max_abs_diff_m": float(np.abs(local_soft - pr10_soft).max()),
        }
        print(f"local-vs-PR10 prediction cross-check: {xcheck}")
        if max(xcheck.values()) > 1e-6:
            print("ABORT: local prediction functions disagree with PR #10 tooling.")
            sys.exit(3)

        # local penalty must match PR #10 penalty on real errors
        err_probe = np.linalg.norm(local_soft - txy, axis=1)
        pen_diff = float(np.abs(official_penalty(err_probe)
                                - ro.penalty_array(err_probe)).max())
        print(f"local-vs-PR10 penalty max abs diff: {pen_diff:.3e}")
        if pen_diff > 1e-12:
            print("ABORT: local official penalty disagrees with PR #10.")
            sys.exit(3)

        # --- 3. Spatial-bias analysis (aggregate only) ---
        center = [(ROI3_BOUNDS["xmin"] + ROI3_BOUNDS["xmax"]) / 2.0,
                  (ROI3_BOUNDS["ymin"] + ROI3_BOUNDS["ymax"]) / 2.0]
        split_res = {
            "n_queries": int(q.shape[0]),
            "gallery_size": int(g.shape[0]),
            "gallery_centroid": [float(gp[:, 0].mean()), float(gp[:, 1].mean())],
            "map_center": center,
            "top1_similarity": similarity_summary(top1_sims),
            "softmax_ess_k10_tau0.05": softmax_ess(topk_sims, DEFAULT_SOFT_K, DEFAULT_SOFT_TAU),
            "prediction_crosscheck": xcheck,
            "top1": analyze_predictions(local_top1, txy, ROI3_BOUNDS, center),
            "soft_centroid_k10": analyze_predictions(local_soft, txy, ROI3_BOUNDS, center),
        }
        results["splits"][split_key] = split_res

        for readout in ["top1", "soft_centroid_k10"]:
            a = split_res[readout]
            mb = a["mean_bias"]
            rb_ = a["paired_radial_bias"]
            cov_y = a["coverage_top20pct_y"]
            cov_x = a["coverage_right15pct_x"]
            print(f"  [{readout}] median_err={mb['median_error_m']:.1f} m "
                  f"official={mb['official_score_mean']:.6f} "
                  f"mean_dx={mb['mean_dx_m']:+.1f} mean_dy={mb['mean_dy_m']:+.1f} "
                  f"radial_diff_mean={rb_['mean_radial_diff_m']:+.1f} m "
                  f"(inward {rb_['frac_pulled_inward']:.1%})")
            print(f"      JS 4x4={a['hist_js_4x4']['js_divergence']:.4f} "
                  f"8x8={a['hist_js_8x8']['js_divergence']:.4f} | "
                  f"top20y coverage={cov_y['coverage_pred_given_true']} "
                  f"(n_true={cov_y['n_true_in_region']}) | "
                  f"right15x coverage={cov_x['coverage_pred_given_true']} "
                  f"(n_true={cov_x['n_true_in_region']})")

    # --- Write aggregate outputs (NO per-query data) ---
    ram_end = free_ram_gb()
    results["ram_end_gb"] = ram_end
    out_json = args.output_dir / "aggregate_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nAggregate results written to {out_json}")

    md_path = args.output_dir / "summary.md"
    _write_markdown_summary(results, md_path)
    print(f"Markdown summary written to {md_path}")
    print(f"Free RAM at end: {ram_end:.2f} GiB")
    if ram_end < args.ram_gate_gb:
        print("WARNING: free RAM fell below gate during run.")


def _write_markdown_summary(results: dict, path: Path):
    """Human-readable aggregate summary (no per-query data)."""
    L = []
    L.append("# Val/Confirmation Spatial-Bias Diagnostics — Aggregate Summary\n")
    L.append(f"Free RAM: start {results['ram_start_gb']:.2f} GiB, "
             f"end {results['ram_end_gb']:.2f} GiB\n")

    L.append("## Baseline reproduction vs published JSON\n")
    for split_key, repro in results["baseline_reproduction"].items():
        L.append(f"### {split_key} (n={repro['n_queries']})")
        L.append(f"- all_match: **{repro['all_match']}** "
                 f"({len(repro['comparison'])} metrics compared)")
        for m in repro["mismatches"]:
            L.append(f"- MISMATCH: {m}")
        for label in ["top1", "baseline_k10"]:
            v = repro["variants"][label]
            L.append(f"- {label}: official={v['official_score_mean']:.6f} "
                     f"median={v['median_error_m']:.1f} m mean={v['mean_error_m']:.1f} m "
                     f"frac100={v['frac_within_100m']:.4f}")
        r = repro["ranking"]
        L.append(f"- ranking: median_rank={r['median_rank_of_true']:.0f} "
                 f"recall@1={r['recall_at_1']:.4f} recall@10={r['recall_at_10']:.4f} "
                 f"recall@100={r['recall_at_100']:.4f} "
                 f"grid_floor={r['grid_floor_official_score_mean']:.5f}\n")

    for split_key, s in results["splits"].items():
        L.append(f"## {split_key} (n={s['n_queries']}, gallery={s['gallery_size']})\n")
        sim = s["top1_similarity"]
        L.append(f"- top-1 similarity: mean={sim['mean']:.4f} std={sim['std']:.4f} "
                 f"min={sim['min']:.4f} max={sim['max']:.4f}")
        ess = s["softmax_ess_k10_tau0.05"]
        L.append(f"- softmax ESS (k=10, tau=0.05): mean={ess['ess_mean']:.2f} "
                 f"median={ess['ess_median']:.2f} (near 10 => near-uniform weights)")
        L.append(f"- gallery centroid: ({s['gallery_centroid'][0]:.1f}, "
                 f"{s['gallery_centroid'][1]:.1f}); map center: "
                 f"({s['map_center'][0]:.1f}, {s['map_center'][1]:.1f})\n")
        for readout in ["top1", "soft_centroid_k10"]:
            a = s[readout]
            mb = a["mean_bias"]
            rbias = a["paired_radial_bias"]
            L.append(f"### {readout}")
            L.append(f"- median error {mb['median_error_m']:.1f} m, "
                     f"mean {mb['mean_error_m']:.1f} m, "
                     f"official {mb['official_score_mean']:.6f}")
            L.append(f"- mean dx {mb['mean_dx_m']:+.1f} m, mean dy {mb['mean_dy_m']:+.1f} m")
            L.append(f"- paired radial diff vs map center: mean "
                     f"{rbias['mean_radial_diff_m']:+.1f} m, median "
                     f"{rbias['median_radial_diff_m']:+.1f} m, inward fraction "
                     f"{rbias['frac_pulled_inward']:.3f}")
            L.append(f"- JS divergence pred-vs-true: 4x4 "
                     f"{a['hist_js_4x4']['js_divergence']:.4f}, 8x8 "
                     f"{a['hist_js_8x8']['js_divergence']:.4f}")
            for cov_key, label in [("coverage_top20pct_y", "top-20%-y"),
                                   ("coverage_right15pct_x", "right-15%-x")]:
                c = a[cov_key]
                cov = c["coverage_pred_given_true"]
                cov_s = f"{cov:.4f}" if cov is not None else "n/a (no true queries)"
                L.append(f"- {label} region (threshold {c['threshold_m']:.1f} m): "
                         f"n_true={c['n_true_in_region']} "
                         f"({c['frac_true_in_region']:.3f}), "
                         f"frac_pred={c['frac_pred_in_region']:.3f}, "
                         f"P(pred in | true in)={cov_s}")
            L.append("- regional error (4x4 by true cell):")
            L.append("  | cell | n | median err (m) | mean penalty | mean dx | mean dy |")
            L.append("  |---|---|---|---|---|---|")
            for e in a["regional_error_4x4"]:
                if e["n"]:
                    L.append(f"  | {e['cell']} | {e['n']} | {e['median_error_m']:.1f} | "
                             f"{e['mean_official_penalty']:.4f} | {e['mean_dx_m']:+.1f} | "
                             f"{e['mean_dy_m']:+.1f} |")
                else:
                    L.append(f"  | {e['cell']} | 0 | - | - | - | - |")
            L.append("")

    path.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
