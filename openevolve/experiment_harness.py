#!/usr/bin/env python3
"""Experiment harness for systematic read-out variant evaluation.

Evaluates arbitrary read-out functions against the frozen embeddings and
computes the full metric suite. Used for overnight iteration on ESA
challenge improvements when OpenEvolve LLM evolution is unavailable.

Usage:
    PY openevolve/experiment_harness.py --embeddings cache/frozen_val.npz \
        --variant <name> [--params JSON]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# Official challenge penalty constants (mirror src/scoring.py)
PENALTY_FREE_RADIUS_M = 5.0
PENALTY_MAX_RADIUS_M = 100.0
BETA = float(np.log(100) / 160)


def penalty(error_m):
    """Official gated exponential penalty for one error in meters (0..1)."""
    if error_m <= PENALTY_FREE_RADIUS_M:
        return 0.0
    if error_m >= PENALTY_MAX_RADIUS_M:
        return 1.0
    num = 1.0 - np.exp(-BETA * (error_m - PENALTY_FREE_RADIUS_M))
    den = 1.0 - np.exp(-BETA * (PENALTY_MAX_RADIUS_M - PENALTY_FREE_RADIUS_M))
    return float(num / den)


def compute_metrics(est_xy, true_xy):
    """Compute full metric suite from estimated and true positions."""
    est_xy = np.asarray(est_xy, dtype=np.float64)
    true_xy = np.asarray(true_xy, dtype=np.float64)
    errors = np.linalg.norm(est_xy - true_xy, axis=1)
    penalties = np.array([penalty(float(e)) for e in errors])
    return {
        "median_error_m": float(np.median(errors)),
        "mean_error_m": float(errors.mean()),
        "p90_error_m": float(np.percentile(errors, 90)),
        "max_error_m": float(errors.max()),
        "frac_within_5m": float((errors <= PENALTY_FREE_RADIUS_M).mean()),
        "frac_within_100m": float((errors <= PENALTY_MAX_RADIUS_M).mean()),
        "frac_within_160m": float((errors <= 160.0).mean()),
        "frac_within_320m": float((errors <= 320.0).mean()),
        "official_score_mean": float(penalties.mean()),
        "combined_score": 1.0 - float(penalties.mean()),
    }


# ---------------------------------------------------------------------------
# Read-out variant implementations
# ---------------------------------------------------------------------------

def readout_baseline(query_emb, gallery_emb, gallery_pos, top_k=10, temperature=0.05, **kw):
    """Baseline: soft top-k centroid (mirrors src/localization.py: knn_localize)."""
    sims = query_emb @ gallery_emb.T
    k = min(int(top_k), sims.shape[1])
    topk_idx = np.argsort(-sims, axis=1)[:, :k]
    topk_sims = np.take_along_axis(sims, topk_idx, axis=1)
    w = np.exp(topk_sims / float(temperature))
    w /= w.sum(axis=1, keepdims=True)
    pos = gallery_pos[topk_idx]
    return (w[:, :, None] * pos).sum(axis=1)


def readout_top1(query_emb, gallery_emb, gallery_pos, **kw):
    """Hard top-1 argmax."""
    sims = query_emb @ gallery_emb.T
    top1_idx = np.argmax(sims, axis=1)
    return gallery_pos[top1_idx]


def readout_full_softmax(query_emb, gallery_emb, gallery_pos, temperature=0.05, **kw):
    """Softmax over the FULL similarity distribution (not just top-k)."""
    sims = query_emb @ gallery_emb.T
    w = np.exp(sims / float(temperature))
    w /= w.sum(axis=1, keepdims=True)
    return w @ gallery_pos


def readout_threshold(query_emb, gallery_emb, gallery_pos, threshold=0.5, temperature=0.05, **kw):
    """Use all gallery positions above a similarity threshold."""
    sims = query_emb @ gallery_emb.T
    result = np.zeros((query_emb.shape[0], 2))
    for i in range(query_emb.shape[0]):
        mask = sims[i] >= threshold
        if mask.sum() == 0:
            # Fallback to top-1
            result[i] = gallery_pos[np.argmax(sims[i])]
        else:
            s = sims[i][mask]
            w = np.exp(s / float(temperature))
            w /= w.sum()
            result[i] = (w[:, None] * gallery_pos[mask]).sum(axis=0)
    return result


def readout_adaptive_topk(query_emb, gallery_emb, gallery_pos, min_k=1, max_k=100,
                          gap_threshold=0.05, temperature=0.05, **kw):
    """Adaptive top-k: include neighbors until similarity gap exceeds threshold."""
    sims = query_emb @ gallery_emb.T
    result = np.zeros((query_emb.shape[0], 2))
    for i in range(query_emb.shape[0]):
        order = np.argsort(-sims[i])
        sorted_sims = sims[i][order]
        # Find k where the gap between consecutive similarities exceeds threshold
        k = min_k
        for j in range(min_k, min(max_k, len(sorted_sims) - 1)):
            if sorted_sims[j] - sorted_sims[j + 1] > gap_threshold:
                k = j + 1
                break
            k = j + 1
        k = min(k, max_k)
        topk_idx = order[:k]
        topk_sims = sorted_sims[:k]
        w = np.exp(topk_sims / float(temperature))
        w /= w.sum()
        result[i] = (w[:, None] * gallery_pos[topk_idx]).sum(axis=0)
    return result


def readout_similarity_calibrated(query_emb, gallery_emb, gallery_pos, top_k=10,
                                   temperature=0.05, calibration="zscore", **kw):
    """Calibrate similarities per-query before softmax (z-score or min-max)."""
    sims = query_emb @ gallery_emb.T
    k = min(int(top_k), sims.shape[1])
    topk_idx = np.argsort(-sims, axis=1)[:, :k]
    topk_sims = np.take_along_axis(sims, topk_idx, axis=1)

    if calibration == "zscore":
        # Z-score normalize using full row statistics
        row_mean = sims.mean(axis=1, keepdims=True)
        row_std = sims.std(axis=1, keepdims=True) + 1e-8
        cal_sims = (topk_sims - row_mean) / row_std
    elif calibration == "minmax":
        row_min = sims.min(axis=1, keepdims=True)
        row_max = sims.max(axis=1, keepdims=True)
        cal_sims = (topk_sims - row_min) / (row_max - row_min + 1e-8)
    elif calibration == "softmax_full":
        # Use softmax over full row as calibration
        full_w = np.exp(sims / float(temperature))
        full_w /= full_w.sum(axis=1, keepdims=True)
        cal_sims = np.take_along_axis(full_w, topk_idx, axis=1)
        # Already normalized, use directly as weights
        pos = gallery_pos[topk_idx]
        return (cal_sims[:, :, None] * pos).sum(axis=1)
    else:
        cal_sims = topk_sims

    w = np.exp(cal_sims / float(temperature))
    w /= w.sum(axis=1, keepdims=True)
    pos = gallery_pos[topk_idx]
    return (w[:, :, None] * pos).sum(axis=1)


def readout_grid_interpolate(query_emb, gallery_emb, gallery_pos, top_k=4,
                              temperature=0.05, **kw):
    """Grid-aware bilinear interpolation using top-k neighbors.

    Instead of a weighted centroid, find the grid cell containing the
    highest-similarity match and bilinearly interpolate using the 4
    surrounding grid points weighted by their similarities.
    """
    sims = query_emb @ gallery_emb.T
    result = np.zeros((query_emb.shape[0], 2))

    # Build grid structure from gallery_pos
    unique_x = np.unique(gallery_pos[:, 0])
    unique_y = np.unique(gallery_pos[:, 1])
    x_to_idx = {x: i for i, x in enumerate(unique_x)}
    y_to_idx = {y: i for i, y in enumerate(unique_y)}

    # Map each gallery position to grid indices
    grid_i = np.array([x_to_idx[x] for x in gallery_pos[:, 0]])
    grid_j = np.array([y_to_idx[y] for y in gallery_pos[:, 1]])

    for qi in range(query_emb.shape[0]):
        order = np.argsort(-sims[qi])
        top1_idx = order[0]
        top1_pos = gallery_pos[top1_idx]
        gi, gj = grid_i[top1_idx], grid_j[top1_idx]

        # Find the 4 surrounding grid points
        candidates = []
        for di in [-1, 0, 1]:
            for dj in [-1, 0, 1]:
                ni, nj = gi + di, gj + dj
                if 0 <= ni < len(unique_x) and 0 <= nj < len(unique_y):
                    # Find gallery index at this grid position
                    mask = (grid_i == ni) & (grid_j == nj)
                    if mask.any():
                        gidx = np.where(mask)[0][0]
                        candidates.append((gidx, sims[qi, gidx], di, dj))

        if len(candidates) == 0:
            result[qi] = top1_pos
            continue

        # Weight by similarity (softmax)
        cand_sims = np.array([c[1] for c in candidates])
        w = np.exp(cand_sims / float(temperature))
        w /= w.sum()
        cand_pos = np.array([gallery_pos[c[0]] for c in candidates])
        result[qi] = (w[:, None] * cand_pos).sum(axis=0)

    return result


def readout_robust_centroid(query_emb, gallery_emb, gallery_pos, top_k=10,
                             temperature=0.05, method="median", trim_frac=0.2, **kw):
    """Robust centroid aggregation: median, trimmed mean, or Huber-like."""
    sims = query_emb @ gallery_emb.T
    k = min(int(top_k), sims.shape[1])
    topk_idx = np.argsort(-sims, axis=1)[:, :k]
    topk_sims = np.take_along_axis(sims, topk_idx, axis=1)
    pos = gallery_pos[topk_idx]  # (Q, k, 2)

    if method == "median":
        # Component-wise median of top-k positions
        return np.median(pos, axis=1)
    elif method == "trimmed_mean":
        # Trim extreme positions then take similarity-weighted mean
        w = np.exp(topk_sims / float(temperature))
        w /= w.sum(axis=1, keepdims=True)
        result = np.zeros((query_emb.shape[0], 2))
        for i in range(query_emb.shape[0]):
            p = pos[i]
            # Compute distances from median
            med = np.median(p, axis=0)
            dists = np.linalg.norm(p - med, axis=1)
            # Keep only the closest (1-trim_frac) fraction
            threshold = np.percentile(dists, (1 - trim_frac) * 100)
            keep = dists <= threshold
            if keep.sum() == 0:
                keep[np.argmin(dists)] = True
            w_keep = w[i][keep]
            w_keep /= w_keep.sum()
            result[i] = (w_keep[:, None] * p[keep]).sum(axis=0)
        return result
    elif method == "huber":
        # Iteratively reweighted least squares with Huber weights
        w = np.exp(topk_sims / float(temperature))
        w /= w.sum(axis=1, keepdims=True)
        result = np.zeros((query_emb.shape[0], 2))
        for i in range(query_emb.shape[0]):
            p = pos[i]
            est = (w[i][:, None] * p).sum(axis=0)
            for _ in range(5):
                dists = np.linalg.norm(p - est, axis=1)
                # Huber weights: downweight outliers
                huber_w = np.where(dists <= 160.0, 1.0, 160.0 / (dists + 1e-8))
                combined_w = w[i] * huber_w
                combined_w /= combined_w.sum()
                est = (combined_w[:, None] * p).sum(axis=0)
            result[i] = est
        return result
    else:
        # Fallback to standard weighted mean
        w = np.exp(topk_sims / float(temperature))
        w /= w.sum(axis=1, keepdims=True)
        return (w[:, :, None] * pos).sum(axis=1)


def readout_kernel_density(query_emb, gallery_emb, gallery_pos, bandwidth=160.0,
                            temperature=0.05, **kw):
    """Kernel density estimation: weight all gallery positions by similarity
    and a spatial kernel around the top match."""
    sims = query_emb @ gallery_emb.T
    result = np.zeros((query_emb.shape[0], 2))

    for i in range(query_emb.shape[0]):
        top1_idx = np.argmax(sims[i])
        top1_pos = gallery_pos[top1_idx]

        # Spatial kernel: Gaussian around top-1 position
        dists = np.linalg.norm(gallery_pos - top1_pos, axis=1)
        spatial_w = np.exp(-0.5 * (dists / bandwidth) ** 2)

        # Combine with similarity weights
        sim_w = np.exp(sims[i] / float(temperature))
        combined = spatial_w * sim_w
        combined /= combined.sum()

        result[i] = (combined[:, None] * gallery_pos).sum(axis=0)

    return result


def readout_multi_scale(query_emb, gallery_emb, gallery_pos, scales=[1, 2, 4],
                         temperature=0.05, **kw):
    """Multi-scale read-out: compute centroids at multiple top-k scales
    and combine them."""
    sims = query_emb @ gallery_emb.T
    result = np.zeros((query_emb.shape[0], 2))

    all_estimates = []
    for scale in scales:
        k = min(scale * 10, sims.shape[1])
        topk_idx = np.argsort(-sims, axis=1)[:, :k]
        topk_sims = np.take_along_axis(sims, topk_idx, axis=1)
        w = np.exp(topk_sims / float(temperature))
        w /= w.sum(axis=1, keepdims=True)
        pos = gallery_pos[topk_idx]
        est = (w[:, :, None] * pos).sum(axis=1)
        all_estimates.append(est)

    # Average across scales
    result = np.mean(all_estimates, axis=0)
    return result


def readout_confidence_weighted(query_emb, gallery_emb, gallery_pos, top_k=10,
                                 temperature=0.05, **kw):
    """Weight the centroid by prediction confidence (top-1 similarity).

    High-confidence predictions use a sharp read-out (top-1), low-confidence
    ones use a broader average."""
    sims = query_emb @ gallery_emb.T
    k = min(int(top_k), sims.shape[1])
    topk_idx = np.argsort(-sims, axis=1)[:, :k]
    topk_sims = np.take_along_axis(sims, topk_idx, axis=1)
    pos = gallery_pos[topk_idx]

    # Confidence = top-1 similarity
    confidence = topk_sims[:, 0]  # (Q,)

    # Adaptive temperature: high confidence -> low temp (sharp), low confidence -> high temp (smooth)
    # Map confidence [0.5, 0.9] to temperature [0.2, 0.01]
    adaptive_temp = 0.2 - (confidence - 0.5) / 0.4 * 0.19
    adaptive_temp = np.clip(adaptive_temp, 0.01, 0.5)

    result = np.zeros((query_emb.shape[0], 2))
    for i in range(query_emb.shape[0]):
        w = np.exp(topk_sims[i] / adaptive_temp[i])
        w /= w.sum()
        result[i] = (w[:, None] * pos[i]).sum(axis=0)

    return result


VARIANTS = {
    "baseline": readout_baseline,
    "top1": readout_top1,
    "full_softmax": readout_full_softmax,
    "threshold": readout_threshold,
    "adaptive_topk": readout_adaptive_topk,
    "similarity_calibrated": readout_similarity_calibrated,
    "grid_interpolate": readout_grid_interpolate,
    "robust_centroid": readout_robust_centroid,
    "kernel_density": readout_kernel_density,
    "multi_scale": readout_multi_scale,
    "confidence_weighted": readout_confidence_weighted,
}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--embeddings", required=True, help="path to frozen .npz")
    p.add_argument("--variant", required=True, choices=list(VARIANTS.keys()))
    p.add_argument("--params", default="{}", help="JSON dict of variant params")
    p.add_argument("--output", default=None, help="optional JSON output path")
    args = p.parse_args()

    params = json.loads(args.params)
    data = np.load(args.embeddings)
    query_emb = data["query_emb"].astype(np.float64)
    gallery_emb = data["gallery_emb"].astype(np.float64)
    gallery_pos = data["gallery_pos"]
    true_xy = data["true_xy"]

    fn = VARIANTS[args.variant]
    t0 = time.time()
    est = fn(query_emb, gallery_emb, gallery_pos, **params)
    elapsed = time.time() - t0

    metrics = compute_metrics(est, true_xy)
    metrics["variant"] = args.variant
    metrics["params"] = params
    metrics["eval_time_s"] = round(elapsed, 3)

    print(json.dumps(metrics, indent=2))

    if args.output:
        Path(args.output).write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
