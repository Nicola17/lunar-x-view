#!/usr/bin/env python3
"""Oracle analysis, ensemble methods, and spatial prior experiments."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from experiment_harness import compute_metrics, penalty


def oracle_analysis(query_emb, gallery_emb, gallery_pos, true_xy):
    """Compute oracle upper bounds for various read-out strategies."""
    sims = query_emb @ gallery_emb.T
    Q, N = sims.shape

    print("=" * 70)
    print("ORACLE ANALYSIS (upper bounds)")
    print("=" * 70)
    print()

    # Oracle 1: nearest gallery position to true_xy
    dists_to_true = np.linalg.norm(gallery_pos[None, :, :] - true_xy[:, None, :], axis=2)
    closest_idx = np.argmin(dists_to_true, axis=1)
    oracle_pos = gallery_pos[closest_idx]
    m = compute_metrics(oracle_pos, true_xy)
    print(f"Oracle (nearest gallery to true): penalty={m['official_score_mean']:.6f} "
          f"median={m['median_error_m']:.1f}m <100m={m['frac_within_100m']:.4f}")

    # Oracle 2: best possible top-k centroid (choose k gallery positions closest to true)
    for k in [1, 5, 10, 20, 50]:
        result = np.zeros((Q, 2))
        for i in range(Q):
            d = dists_to_true[i]
            best_k = np.argsort(d)[:k]
            result[i] = gallery_pos[best_k].mean(axis=0)
        m = compute_metrics(result, true_xy)
        print(f"Oracle (mean of {k} nearest gallery): penalty={m['official_score_mean']:.6f} "
              f"median={m['median_error_m']:.1f}m <100m={m['frac_within_100m']:.4f}")

    # Oracle 3: what if we could perfectly rank by similarity?
    # (i.e., the similarity ranking perfectly correlates with distance)
    print()
    print("--- Similarity ranking quality ---")
    ranks = []
    for i in range(Q):
        order = np.argsort(-sims[i])
        rank = int(np.where(order == closest_idx[i])[0][0]) + 1
        ranks.append(rank)
    ranks = np.array(ranks)
    print(f"Rank of nearest-to-true in similarity ranking:")
    print(f"  median={np.median(ranks):.0f} mean={ranks.mean():.0f} "
          f"top-1={100*(ranks==1).mean():.1f}% top-10={100*(ranks<=10).mean():.1f}% "
          f"top-100={100*(ranks<=100).mean():.1f}%")

    # What penalty would we get if we used the true rank position?
    # (i.e., pick the gallery position at the rank where the true match actually is)
    result = np.zeros((Q, 2))
    for i in range(Q):
        order = np.argsort(-sims[i])
        # Find where the closest-to-true position ranks
        true_rank = int(np.where(order == closest_idx[i])[0][0])
        # Use top-(true_rank+1) centroid
        k = min(true_rank + 1, N)
        topk = order[:k]
        result[i] = gallery_pos[topk].mean(axis=0)
    m = compute_metrics(result, true_xy)
    print(f"\nOracle (centroid up to true rank): penalty={m['official_score_mean']:.6f} "
          f"median={m['median_error_m']:.1f}m")

    return ranks


def spatial_prior_analysis(gallery_pos, true_xy):
    """Analyze spatial distribution of true positions vs gallery."""
    print()
    print("=" * 70)
    print("SPATIAL PRIOR ANALYSIS")
    print("=" * 70)
    print()

    # Gallery centroid
    gallery_centroid = gallery_pos.mean(axis=0)
    true_centroid = true_xy.mean(axis=0)
    print(f"Gallery centroid: ({gallery_centroid[0]:.1f}, {gallery_centroid[1]:.1f})")
    print(f"True xy centroid: ({true_centroid[0]:.1f}, {true_centroid[1]:.1f})")
    print(f"Centroid offset: {np.linalg.norm(gallery_centroid - true_centroid):.1f}m")

    # What if we just predict the true centroid for everything?
    m = compute_metrics(np.tile(true_centroid, (len(true_xy), 1)), true_xy)
    print(f"\nPredict true centroid for all: penalty={m['official_score_mean']:.6f} "
          f"median={m['median_error_m']:.1f}m")

    # What if we predict the gallery centroid?
    m = compute_metrics(np.tile(gallery_centroid, (len(true_xy), 1)), true_xy)
    print(f"Predict gallery centroid for all: penalty={m['official_score_mean']:.6f} "
          f"median={m['median_error_m']:.1f}m")

    # Spatial spread
    gallery_std = gallery_pos.std(axis=0)
    true_std = true_xy.std(axis=0)
    print(f"\nGallery std: ({gallery_std[0]:.1f}, {gallery_std[1]:.1f})")
    print(f"True xy std: ({true_std[0]:.1f}, {true_std[1]:.1f})")

    # Check if true positions are clustered
    from scipy.spatial import cKDTree
    tree = cKDTree(true_xy)
    dists, _ = tree.query(true_xy, k=2)
    nn_dists = dists[:, 1]  # distance to nearest neighbor
    print(f"\nTrue xy nearest-neighbor distance: median={np.median(nn_dists):.1f}m "
          f"mean={nn_dists.mean():.1f}m")


def ensemble_readout(query_emb, gallery_emb, gallery_pos, true_xy):
    """Try ensemble of multiple read-out variants."""
    print()
    print("=" * 70)
    print("ENSEMBLE EXPERIMENTS")
    print("=" * 70)
    print()

    from experiment_harness import VARIANTS
    from advanced_variants_fast import ADVANCED_FAST_VARIANTS

    sims = query_emb @ gallery_emb.T
    Q = query_emb.shape[0]

    # Collect predictions from diverse variants
    predictions = {}

    # Top-1
    top1_idx = np.argmax(sims, axis=1)
    predictions["top1"] = gallery_pos[top1_idx]

    # Baseline top-k=10
    predictions["baseline_k10"] = VARIANTS["baseline"](
        query_emb, gallery_emb, gallery_pos, top_k=10, temperature=0.05)

    # Baseline top-k=1 (same as top1)
    predictions["baseline_k1"] = VARIANTS["baseline"](
        query_emb, gallery_emb, gallery_pos, top_k=1, temperature=0.05)

    # Density peak (best so far)
    predictions["density_peak"] = ADVANCED_FAST_VARIANTS["density_peak_fast"](
        query_emb, gallery_emb, gallery_pos, top_k=100, temperature=0.05, bandwidth=320.0)

    # Bayesian
    predictions["bayesian"] = ADVANCED_FAST_VARIANTS["bayesian_fast"](
        query_emb, gallery_emb, gallery_pos, top_k=100, temperature=0.05, prior_sigma=320.0)

    # Spatial consensus
    predictions["consensus"] = ADVANCED_FAST_VARIANTS["spatial_consensus_fast"](
        query_emb, gallery_emb, gallery_pos, top_k=50, temperature=0.05, consensus_radius=160.0)

    # Reciprocal rank
    predictions["recip_rank"] = ADVANCED_FAST_VARIANTS["reciprocal_rank_fast"](
        query_emb, gallery_emb, gallery_pos, top_k=50)

    # Evaluate individual variants
    print("Individual variant performance:")
    for name, pred in predictions.items():
        m = compute_metrics(pred, true_xy)
        print(f"  {name:20s} penalty={m['official_score_mean']:.6f} median={m['median_error_m']:.1f}m")

    # Simple average ensemble
    print("\nEnsemble (simple average):")
    all_preds = np.stack(list(predictions.values()))  # (V, Q, 2)
    avg_pred = all_preds.mean(axis=0)
    m = compute_metrics(avg_pred, true_xy)
    print(f"  avg_all     penalty={m['official_score_mean']:.6f} median={m['median_error_m']:.1f}m")

    # Median ensemble
    med_pred = np.median(all_preds, axis=0)
    m = compute_metrics(med_pred, true_xy)
    print(f"  median_all  penalty={m['official_score_mean']:.6f} median={m['median_error_m']:.1f}m")

    # Best subset: top1 + density_peak
    subset = np.stack([predictions["top1"], predictions["density_peak"]])
    m = compute_metrics(subset.mean(axis=0), true_xy)
    print(f"  top1+dp     penalty={m['official_score_mean']:.6f} median={m['median_error_m']:.1f}m")

    # Best subset: density_peak + bayesian + consensus
    subset = np.stack([predictions["density_peak"], predictions["bayesian"], predictions["consensus"]])
    m = compute_metrics(subset.mean(axis=0), true_xy)
    print(f"  dp+bay+cons penalty={m['official_score_mean']:.6f} median={m['median_error_m']:.1f}m")

    return predictions


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--embeddings", default="cache/frozen_val.npz")
    args = p.parse_args()

    data = np.load(args.embeddings)
    query_emb = data["query_emb"].astype(np.float64)
    gallery_emb = data["gallery_emb"].astype(np.float64)
    gallery_pos = data["gallery_pos"]
    true_xy = data["true_xy"]

    oracle_analysis(query_emb, gallery_emb, gallery_pos, true_xy)
    spatial_prior_analysis(gallery_pos, true_xy)
    ensemble_readout(query_emb, gallery_emb, gallery_pos, true_xy)


if __name__ == "__main__":
    main()
