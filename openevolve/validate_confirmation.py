#!/usr/bin/env python3
"""Validate best variants on confirmation split + learned calibration experiment."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from experiment_harness import compute_metrics, VARIANTS
from advanced_variants_fast import ADVANCED_FAST_VARIANTS


def validate_on_confirmation():
    """Run best variants on both val and confirmation splits."""
    print("=" * 80)
    print("CONFIRMATION SPLIT VALIDATION")
    print("=" * 80)
    print()

    val_data = np.load("cache/frozen_val.npz")
    conf_data = np.load("cache/frozen_confirmation.npz")

    variants_to_test = [
        ("baseline_k10", VARIANTS["baseline"], {"top_k": 10, "temperature": 0.05}),
        ("top1", VARIANTS["top1"], {}),
        ("density_peak", ADVANCED_FAST_VARIANTS["density_peak_fast"],
         {"top_k": 100, "temperature": 0.05, "bandwidth": 320.0}),
        ("bayesian", ADVANCED_FAST_VARIANTS["bayesian_fast"],
         {"top_k": 100, "temperature": 0.05, "prior_sigma": 320.0}),
        ("spatial_consensus", ADVANCED_FAST_VARIANTS["spatial_consensus_fast"],
         {"top_k": 50, "temperature": 0.05, "consensus_radius": 160.0}),
        ("kernel_density", VARIANTS["kernel_density"],
         {"bandwidth": 320.0, "temperature": 0.1}),
    ]

    print(f"{'Variant':<20s} {'Split':<12s} {'Penalty':<12s} {'Median':<12s} {'<100m':<10s}")
    print("-" * 70)

    results = []
    for name, fn, params in variants_to_test:
        for split_name, data in [("val", val_data), ("confirmation", conf_data)]:
            q = data["query_emb"].astype(np.float64)
            g = data["gallery_emb"].astype(np.float64)
            gp = data["gallery_pos"]
            txy = data["true_xy"]
            est = fn(q, g, gp, **params)
            m = compute_metrics(est, txy)
            results.append({
                "variant": name, "split": split_name, "params": params,
                **m
            })
            print(f"{name:<20s} {split_name:<12s} {m['official_score_mean']:<12.6f} "
                  f"{m['median_error_m']:<12.1f} {m['frac_within_100m']:<10.4f}")

    return results


def learned_calibration_experiment():
    """Try to learn a calibration on half the val split, test on the other half.

    This checks if there's ANY learnable signal in the embeddings.
    """
    print()
    print("=" * 80)
    print("LEARNED CALIBRATION EXPERIMENT")
    print("=" * 80)
    print()

    data = np.load("cache/frozen_val.npz")
    q = data["query_emb"].astype(np.float64)
    g = data["gallery_emb"].astype(np.float64)
    gp = data["gallery_pos"]
    txy = data["true_xy"]

    Q = len(q)
    rng = np.random.default_rng(42)
    perm = rng.permutation(Q)
    train_idx = perm[:Q // 2]
    test_idx = perm[Q // 2:]

    sims = q @ g.T  # (Q, N)

    # Feature extraction: for each query, compute statistics of the similarity distribution
    def extract_features(sims_row, gallery_pos):
        """Extract features from a single query's similarity row."""
        order = np.argsort(-sims_row)
        topk_sims = sims_row[order[:100]]
        topk_pos = gallery_pos[order[:100]]

        features = []
        # Top-1 similarity and position
        features.extend([topk_sims[0], topk_pos[0, 0], topk_pos[0, 1]])
        # Similarity statistics
        features.extend([topk_sims.mean(), topk_sims.std(), topk_sims.min(), topk_sims.max()])
        # Top-k position statistics
        for k in [5, 10, 20, 50]:
            w = np.exp(topk_sims[:k] / 0.05)
            w /= w.sum()
            centroid = (w[:, None] * topk_pos[:k]).sum(axis=0)
            features.extend(centroid)
        # Similarity gap between top-1 and top-2
        features.append(topk_sims[0] - topk_sims[1])
        # Number of positions above various thresholds
        for th in [0.3, 0.5, 0.7]:
            features.append(float((sims_row > th).sum()))
        return features

    print("Extracting features...")
    X = np.array([extract_features(sims[i], gp) for i in range(Q)])
    print(f"Feature matrix: {X.shape}")

    # Try ridge regression from features to true position
    from scipy.linalg import solve

    X_train = X[train_idx]
    y_train = txy[train_idx]
    X_test = X[test_idx]
    y_test = txy[test_idx]

    # Add bias term
    X_train_b = np.column_stack([X_train, np.ones(len(X_train))])
    X_test_b = np.column_stack([X_test, np.ones(len(X_test))])

    # Ridge regression
    for alpha in [0.01, 0.1, 1.0, 10.0, 100.0]:
        A = X_train_b.T @ X_train_b + alpha * np.eye(X_train_b.shape[1])
        b = X_train_b.T @ y_train
        W = solve(A, b, assume_a='pos')
        pred = X_test_b @ W
        m = compute_metrics(pred, y_test)
        print(f"  Ridge alpha={alpha:6.2f}: penalty={m['official_score_mean']:.6f} "
              f"median={m['median_error_m']:.1f}m <100m={m['frac_within_100m']:.4f}")

    # Also try: just predict the training set centroid
    train_centroid = y_train.mean(axis=0)
    pred = np.tile(train_centroid, (len(y_test), 1))
    m = compute_metrics(pred, y_test)
    print(f"  Train centroid:      penalty={m['official_score_mean']:.6f} "
          f"median={m['median_error_m']:.1f}m")

    # Baseline top-1 on test split for comparison
    top1_idx = np.argmax(sims[test_idx], axis=1)
    pred = gp[top1_idx]
    m = compute_metrics(pred, y_test)
    print(f"  Top-1 on test:       penalty={m['official_score_mean']:.6f} "
          f"median={m['median_error_m']:.1f}m")


def main():
    results = validate_on_confirmation()
    learned_calibration_experiment()

    # Save results
    Path("cache/confirmation_validation.json").write_text(json.dumps(results, indent=2))
    print(f"\nResults saved to cache/confirmation_validation.json")


if __name__ == "__main__":
    main()
