#!/usr/bin/env python3
"""Systematic sweep of read-out variants against frozen embeddings.

Runs all variants with multiple parameter settings and reports results
sorted by official_score_mean (lower is better).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from experiment_harness import (VARIANTS, compute_metrics, penalty,
                                 PENALTY_FREE_RADIUS_M, PENALTY_MAX_RADIUS_M)


def run_sweep(embeddings_path, output_path=None):
    data = np.load(embeddings_path)
    query_emb = data["query_emb"].astype(np.float64)
    gallery_emb = data["gallery_emb"].astype(np.float64)
    gallery_pos = data["gallery_pos"]
    true_xy = data["true_xy"]

    results = []

    def evaluate(name, fn, params):
        t0 = time.time()
        try:
            est = fn(query_emb, gallery_emb, gallery_pos, **params)
            elapsed = time.time() - t0
            m = compute_metrics(est, true_xy)
            m["variant"] = name
            m["params"] = params
            m["eval_time_s"] = round(elapsed, 3)
            m["status"] = "ok"
        except Exception as e:
            m = {"variant": name, "params": params, "status": f"error: {e}"}
        results.append(m)
        score = m.get("official_score_mean", "N/A")
        med = m.get("median_error_m", "N/A")
        print(f"  {name:30s} {json.dumps(params):50s} penalty={score if isinstance(score, str) else f'{score:.6f}'} median={med if isinstance(med, str) else f'{med:.1f}'}m")
        return m

    print("=" * 100)
    print("READOUT VARIANT SWEEP")
    print("=" * 100)
    print()

    # --- Baseline sweeps ---
    print("--- Top-k sweep (temperature=0.05) ---")
    for k in [1, 3, 5, 10, 20, 50, 100, 200, 500]:
        evaluate("baseline", VARIANTS["baseline"], {"top_k": k, "temperature": 0.05})
    print()

    print("--- Temperature sweep (top_k=10) ---")
    for t in [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]:
        evaluate("baseline", VARIANTS["baseline"], {"top_k": 10, "temperature": t})
    print()

    print("--- Top-1 argmax ---")
    evaluate("top1", VARIANTS["top1"], {})
    print()

    # --- Full softmax ---
    print("--- Full softmax (all gallery positions) ---")
    for t in [0.01, 0.02, 0.05, 0.1, 0.2]:
        evaluate("full_softmax", VARIANTS["full_softmax"], {"temperature": t})
    print()

    # --- Threshold ---
    print("--- Similarity threshold ---")
    for th in [0.3, 0.4, 0.5, 0.6, 0.7]:
        evaluate("threshold", VARIANTS["threshold"], {"threshold": th, "temperature": 0.05})
    print()

    # --- Adaptive top-k ---
    print("--- Adaptive top-k ---")
    for gap in [0.01, 0.02, 0.05, 0.1, 0.2]:
        evaluate("adaptive_topk", VARIANTS["adaptive_topk"],
                 {"min_k": 1, "max_k": 200, "gap_threshold": gap, "temperature": 0.05})
    print()

    # --- Similarity calibration ---
    print("--- Similarity calibration ---")
    for cal in ["zscore", "minmax", "softmax_full"]:
        for t in [0.05, 0.1, 0.5, 1.0]:
            evaluate("similarity_calibrated", VARIANTS["similarity_calibrated"],
                     {"top_k": 10, "temperature": t, "calibration": cal})
    print()

    # --- Grid interpolation ---
    print("--- Grid interpolation ---")
    for t in [0.01, 0.05, 0.1, 0.2]:
        evaluate("grid_interpolate", VARIANTS["grid_interpolate"],
                 {"top_k": 4, "temperature": t})
    print()

    # --- Robust centroid ---
    print("--- Robust centroid aggregation ---")
    for method in ["median", "trimmed_mean", "huber"]:
        for k in [5, 10, 20, 50]:
            params = {"top_k": k, "temperature": 0.05, "method": method}
            if method == "trimmed_mean":
                params["trim_frac"] = 0.2
            evaluate("robust_centroid", VARIANTS["robust_centroid"], params)
    print()

    # --- Kernel density ---
    print("--- Kernel density estimation ---")
    for bw in [80.0, 160.0, 320.0, 640.0]:
        for t in [0.02, 0.05, 0.1]:
            evaluate("kernel_density", VARIANTS["kernel_density"],
                     {"bandwidth": bw, "temperature": t})
    print()

    # --- Multi-scale ---
    print("--- Multi-scale ---")
    for scales in [[1, 2], [1, 2, 4], [1, 3, 5, 10], [2, 5, 10, 20]]:
        evaluate("multi_scale", VARIANTS["multi_scale"],
                 {"scales": scales, "temperature": 0.05})
    print()

    # --- Confidence weighted ---
    print("--- Confidence weighted ---")
    for k in [5, 10, 20]:
        evaluate("confidence_weighted", VARIANTS["confidence_weighted"],
                 {"top_k": k, "temperature": 0.05})
    print()

    # --- Summary ---
    print("=" * 100)
    print("SUMMARY (sorted by official_score_mean, lower is better)")
    print("=" * 100)
    ok_results = [r for r in results if r.get("status") == "ok"]
    ok_results.sort(key=lambda r: r["official_score_mean"])
    print()
    print(f"{'Rank':<6} {'Variant':<25} {'Params':<45} {'Penalty':<12} {'Median':<12} {'<100m':<8} {'Time':<8}")
    print("-" * 120)
    for i, r in enumerate(ok_results[:30]):
        params_str = json.dumps(r["params"])
        if len(params_str) > 43:
            params_str = params_str[:40] + "..."
        print(f"{i+1:<6} {r['variant']:<25} {params_str:<45} "
              f"{r['official_score_mean']:<12.6f} {r['median_error_m']:<12.1f} "
              f"{r['frac_within_100m']:<8.4f} {r['eval_time_s']:<8.2f}")

    # Find best
    if ok_results:
        best = ok_results[0]
        baseline = next((r for r in ok_results if r["variant"] == "baseline"
                        and r["params"].get("top_k") == 10
                        and r["params"].get("temperature") == 0.05), None)
        print()
        print("=" * 100)
        print("BEST RESULT")
        print("=" * 100)
        print(json.dumps(best, indent=2))
        if baseline:
            improvement = (baseline["official_score_mean"] - best["official_score_mean"])
            pct = improvement / baseline["official_score_mean"] * 100
            print(f"\nImprovement over baseline: {improvement:.6f} ({pct:.2f}%)")

    if output_path:
        Path(output_path).write_text(json.dumps(results, indent=2))
        print(f"\nFull results written to: {output_path}")

    return results


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--embeddings", default="cache/frozen_val.npz")
    p.add_argument("--output", default="cache/sweep_results.json")
    args = p.parse_args()
    run_sweep(args.embeddings, args.output)
