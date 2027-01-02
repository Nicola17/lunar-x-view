#!/usr/bin/env python3
"""Focused exp5 read-out evaluation — baseline + key variants on val + confirmation.

Re-baselines the read-out methods on the fresh exp5 (ResNet-18, panoramas_800x81)
frozen embeddings. Runs a FOCUSED set of credential-free NumPy variants (not the
180+ exp1 sweep) and compares against the exp1 baseline.

Variants tested (selected from the exp1 sweep as the most promising categories):
  - baseline:   soft top-k centroid (k=10, t=0.05) — mirrors src/localization.py
  - top1:       hard argmax
  - top1_k1:    soft centroid with k=1 (equivalent to top1 but via softmax path)
  - k5, k20:    soft centroid with different k
  - density_peak: best exp1 variant (kernel density peak finding)
  - full_softmax: softmax over full similarity distribution
  - grid_interpolate: bilinear grid interpolation

Also computes ranking-quality metrics (median rank of true match, recall@k)
to determine whether the exp5 embedding space has more localizable signal
than exp1, independent of read-out choice.

Usage:
    PY openevolve/eval_exp5_focused.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

# Official challenge penalty constants (mirror src/scoring.py)
PENALTY_FREE_RADIUS_M = 5.0
PENALTY_MAX_RADIUS_M = 100.0
BETA = float(np.log(100) / 160)

CACHE = Path(__file__).resolve().parent.parent / "cache"


def penalty(error_m):
    if error_m <= PENALTY_FREE_RADIUS_M:
        return 0.0
    if error_m >= PENALTY_MAX_RADIUS_M:
        return 1.0
    num = 1.0 - np.exp(-BETA * (error_m - PENALTY_FREE_RADIUS_M))
    den = 1.0 - np.exp(-BETA * (PENALTY_MAX_RADIUS_M - PENALTY_FREE_RADIUS_M))
    return float(num / den)


def compute_metrics(est_xy, true_xy):
    est_xy = np.asarray(est_xy, dtype=np.float64)
    true_xy = np.asarray(true_xy, dtype=np.float64)
    errors = np.linalg.norm(est_xy - true_xy, axis=1)
    penalties = np.array([penalty(float(e)) for e in errors])
    return {
        "median_error_m": float(np.median(errors)),
        "mean_error_m": float(errors.mean()),
        "p90_error_m": float(np.percentile(errors, 90)),
        "frac_within_5m": float((errors <= PENALTY_FREE_RADIUS_M).mean()),
        "frac_within_100m": float((errors <= PENALTY_MAX_RADIUS_M).mean()),
        "official_score_mean": float(penalties.mean()),
    }


# ---------------------------------------------------------------------------
# Read-out variants (chunked for memory safety)
# ---------------------------------------------------------------------------

def _sims_chunked(query_emb, gallery_emb, chunk=256):
    """Compute (Q, N) similarity matrix in chunks to bound memory."""
    Q = query_emb.shape[0]
    N = gallery_emb.shape[0]
    sims = np.empty((Q, N), dtype=np.float64)
    for i in range(0, Q, chunk):
        sims[i:i + chunk] = query_emb[i:i + chunk] @ gallery_emb.T
    return sims


def readout_baseline(query_emb, gallery_emb, gallery_pos, top_k=10, temperature=0.05):
    """Soft top-k centroid (mirrors src/localization.py: knn_localize)."""
    sims = _sims_chunked(query_emb, gallery_emb)
    k = min(int(top_k), sims.shape[1])
    topk_idx = np.argsort(-sims, axis=1)[:, :k]
    topk_sims = np.take_along_axis(sims, topk_idx, axis=1)
    w = np.exp(topk_sims / float(temperature))
    w /= w.sum(axis=1, keepdims=True)
    pos = gallery_pos[topk_idx]
    return (w[:, :, None] * pos).sum(axis=1)


def readout_top1(query_emb, gallery_emb, gallery_pos, **kw):
    """Hard top-1 argmax."""
    sims = _sims_chunked(query_emb, gallery_emb)
    return gallery_pos[np.argmax(sims, axis=1)]


def readout_full_softmax(query_emb, gallery_emb, gallery_pos, temperature=0.05, **kw):
    """Softmax over the FULL similarity distribution."""
    sims = _sims_chunked(query_emb, gallery_emb)
    w = np.exp(sims / float(temperature))
    w /= w.sum(axis=1, keepdims=True)
    return w @ gallery_pos


def readout_grid_interpolate(query_emb, gallery_emb, gallery_pos, top_k=4,
                             temperature=0.05, **kw):
    """Grid-aware bilinear interpolation using top-1 + neighbors."""
    sims = _sims_chunked(query_emb, gallery_emb)
    result = np.zeros((query_emb.shape[0], 2))

    unique_x = np.unique(gallery_pos[:, 0])
    unique_y = np.unique(gallery_pos[:, 1])
    x_to_idx = {x: i for i, x in enumerate(unique_x)}
    y_to_idx = {y: i for i, y in enumerate(unique_y)}
    grid_i = np.array([x_to_idx[x] for x in gallery_pos[:, 0]])
    grid_j = np.array([y_to_idx[y] for y in gallery_pos[:, 1]])

    # Precompute grid lookup: (gi, gj) -> gallery index
    grid_lookup = {}
    for idx in range(len(gallery_pos)):
        grid_lookup[(grid_i[idx], grid_j[idx])] = idx

    for qi in range(query_emb.shape[0]):
        top1_idx = np.argmax(sims[qi])
        gi, gj = grid_i[top1_idx], grid_j[top1_idx]
        candidates = []
        for di in [-1, 0, 1]:
            for dj in [-1, 0, 1]:
                key = (gi + di, gj + dj)
                if key in grid_lookup:
                    gidx = grid_lookup[key]
                    candidates.append((gidx, sims[qi, gidx]))
        if not candidates:
            result[qi] = gallery_pos[top1_idx]
            continue
        cand_sims = np.array([c[1] for c in candidates])
        w = np.exp(cand_sims / float(temperature))
        w /= w.sum()
        cand_pos = np.array([gallery_pos[c[0]] for c in candidates])
        result[qi] = (w[:, None] * cand_pos).sum(axis=0)
    return result


def readout_density_peak(query_emb, gallery_emb, gallery_pos, bandwidth=160.0,
                         temperature=0.05, **kw):
    """Kernel density peak: spatial kernel around top-1 weighted by similarity.

    Best variant from the exp1 sweep (0.63% improvement). Vectorized version.
    """
    sims = _sims_chunked(query_emb, gallery_emb)
    Q = query_emb.shape[0]
    result = np.zeros((Q, 2))
    for i in range(Q):
        top1_idx = np.argmax(sims[i])
        top1_pos = gallery_pos[top1_idx]
        dists = np.linalg.norm(gallery_pos - top1_pos, axis=1)
        spatial_w = np.exp(-0.5 * (dists / bandwidth) ** 2)
        sim_w = np.exp(sims[i] / float(temperature))
        combined = spatial_w * sim_w
        combined /= combined.sum()
        result[i] = (combined[:, None] * gallery_pos).sum(axis=0)
    return result


# ---------------------------------------------------------------------------
# Ranking quality metrics
# ---------------------------------------------------------------------------

def ranking_quality(query_emb, gallery_emb, gallery_pos, true_xy, chunk=256):
    """Compute ranking quality: how well does similarity rank the true location?

    For each query, find the nearest gallery position to the true xy, then
    compute its rank in the similarity-sorted order. Also recall@k: fraction
    of queries where a gallery position within 160m (1 grid cell) of true xy
    appears in the top-k.
    """
    Q = query_emb.shape[0]
    N = gallery_emb.shape[0]

    # For each query, find gallery positions within 160m of true xy
    # (160m = 1 grid cell at stride 32px = 160m)
    ranks_of_nearest = []
    recall = {1: 0, 5: 0, 10: 0, 100: 0}

    for i in range(0, Q, chunk):
        q = query_emb[i:i + chunk].astype(np.float64)
        t = true_xy[i:i + chunk]
        sims = q @ gallery_emb.astype(np.float64).T  # (q, N)

        for j in range(sims.shape[0]):
            # Distance from true xy to all gallery positions
            dists = np.linalg.norm(gallery_pos - t[j], axis=1)
            near_mask = dists <= 160.0
            if not near_mask.any():
                # No gallery position within 160m — use nearest
                nearest_idx = np.argmin(dists)
                near_mask[nearest_idx] = True

            # Rank of the best (highest-sim) near-true gallery position
            near_sims = sims[j][near_mask]
            best_near_sim = near_sims.max()
            rank = int((sims[j] > best_near_sim).sum()) + 1
            ranks_of_nearest.append(rank)

            order = np.argsort(-sims[j])
            for k in recall:
                topk = order[:k]
                if near_mask[topk].any():
                    recall[k] += 1

    ranks = np.array(ranks_of_nearest)
    n = len(ranks)
    return {
        "median_rank_of_true": float(np.median(ranks)),
        "mean_rank_of_true": float(ranks.mean()),
        "recall_at_1": recall[1] / n,
        "recall_at_5": recall[5] / n,
        "recall_at_10": recall[10] / n,
        "recall_at_100": recall[100] / n,
        "top1_within_160m": float(recall[1] / n),
    }


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

VARIANTS = {
    "baseline_k10": lambda q, g, p: readout_baseline(q, g, p, top_k=10, temperature=0.05),
    "baseline_k5": lambda q, g, p: readout_baseline(q, g, p, top_k=5, temperature=0.05),
    "baseline_k20": lambda q, g, p: readout_baseline(q, g, p, top_k=20, temperature=0.05),
    "top1": readout_top1,
    "full_softmax": readout_full_softmax,
    "grid_interpolate": readout_grid_interpolate,
    "density_peak": readout_density_peak,
}


def evaluate_split(name, npz_path):
    """Evaluate all variants on one split. Returns dict of results."""
    print(f"\n{'=' * 70}")
    print(f"Split: {name}")
    print(f"{'=' * 70}")
    data = np.load(npz_path)
    query_emb = data["query_emb"].astype(np.float64)
    gallery_emb = data["gallery_emb"].astype(np.float64)
    gallery_pos = data["gallery_pos"]
    true_xy = data["true_xy"]
    Q = query_emb.shape[0]
    print(f"  Q={Q} queries, N={gallery_emb.shape[0]} gallery, D={query_emb.shape[1]}")

    results = {"split": name, "n_queries": Q, "variants": {}, "ranking": {}}

    # Ranking quality (independent of read-out)
    print(f"\n  Ranking quality (similarity vs true location):")
    t0 = time.time()
    rq = ranking_quality(query_emb, gallery_emb, gallery_pos, true_xy)
    results["ranking"] = rq
    print(f"    median rank of true: {rq['median_rank_of_true']:.0f} / {gallery_emb.shape[0]}")
    print(f"    mean rank of true:   {rq['mean_rank_of_true']:.0f}")
    print(f"    recall@1 (within 160m):  {rq['recall_at_1']:.4f}")
    print(f"    recall@5 (within 160m):  {rq['recall_at_5']:.4f}")
    print(f"    recall@10 (within 160m): {rq['recall_at_10']:.4f}")
    print(f"    recall@100 (within 160m): {rq['recall_at_100']:.4f}")
    print(f"    ({time.time() - t0:.1f}s)")

    # Read-out variants
    print(f"\n  Read-out variants:")
    print(f"    {'variant':<20} {'median_m':>10} {'mean_m':>10} {'<=100m':>8} {'penalty':>10} {'time_s':>8}")
    print(f"    {'-' * 20} {'-' * 10} {'-' * 10} {'-' * 8} {'-' * 10} {'-' * 8}")
    for vname, fn in VARIANTS.items():
        t0 = time.time()
        est = fn(query_emb, gallery_emb, gallery_pos)
        elapsed = time.time() - t0
        m = compute_metrics(est, true_xy)
        results["variants"][vname] = {**m, "eval_time_s": round(elapsed, 2)}
        print(f"    {vname:<20} {m['median_error_m']:>10.1f} {m['mean_error_m']:>10.1f} "
              f"{m['frac_within_100m']:>8.4f} {m['official_score_mean']:>10.6f} {elapsed:>8.1f}")

    return results


def main():
    print("=" * 70)
    print("Focused exp5 read-out evaluation")
    print("=" * 70)

    all_results = {}

    # exp5 val split
    all_results["exp5_val"] = evaluate_split(
        "exp5_val", CACHE / "frozen_val_exp5.npz")

    # exp5 confirmation split
    all_results["exp5_conf"] = evaluate_split(
        "exp5_conf", CACHE / "frozen_confirmation_exp5.npz")

    # exp1 val split (for comparison)
    exp1_val_path = CACHE / "frozen_val.npz"
    if exp1_val_path.exists():
        all_results["exp1_val"] = evaluate_split(
            "exp1_val", exp1_val_path)

    # exp1 confirmation split (for comparison)
    exp1_conf_path = CACHE / "frozen_confirmation.npz"
    if exp1_conf_path.exists():
        all_results["exp1_conf"] = evaluate_split(
            "exp1_conf", exp1_conf_path)

    # Save results
    out_path = CACHE / "exp5_focused_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved: {out_path}")

    # Summary comparison table
    print(f"\n{'=' * 70}")
    print("SUMMARY: exp5 vs exp1 (baseline k=10 soft centroid)")
    print(f"{'=' * 70}")
    print(f"{'split':<14} {'median_m':>10} {'mean_m':>10} {'<=100m':>8} {'penalty':>10} {'med_rank':>10} {'rec@1':>8}")
    print(f"{'-' * 14} {'-' * 10} {'-' * 10} {'-' * 8} {'-' * 10} {'-' * 10} {'-' * 8}")
    for split_name in ["exp1_val", "exp1_conf", "exp5_val", "exp5_conf"]:
        if split_name not in all_results:
            continue
        r = all_results[split_name]
        b = r["variants"].get("baseline_k10", {})
        rk = r.get("ranking", {})
        print(f"{split_name:<14} {b.get('median_error_m', 0):>10.1f} "
              f"{b.get('mean_error_m', 0):>10.1f} "
              f"{b.get('frac_within_100m', 0):>8.4f} "
              f"{b.get('official_score_mean', 0):>10.6f} "
              f"{rk.get('median_rank_of_true', 0):>10.0f} "
              f"{rk.get('recall_at_1', 0):>8.4f}")

    # Best variant per split
    print(f"\n{'=' * 70}")
    print("BEST VARIANT per split (by official_score_mean, lower=better)")
    print(f"{'=' * 70}")
    for split_name, r in all_results.items():
        variants = r["variants"]
        best_name = min(variants, key=lambda v: variants[v]["official_score_mean"])
        best = variants[best_name]
        baseline = variants.get("baseline_k10", {})
        delta = baseline.get("official_score_mean", 0) - best["official_score_mean"]
        print(f"  {split_name}: {best_name} penalty={best['official_score_mean']:.6f} "
              f"(baseline={baseline.get('official_score_mean', 0):.6f}, "
              f"delta={delta:.6f}, {delta / max(baseline.get('official_score_mean', 1), 1e-9) * 100:.2f}%)")


if __name__ == "__main__":
    main()
