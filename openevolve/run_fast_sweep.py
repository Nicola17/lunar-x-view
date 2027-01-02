#!/usr/bin/env python3
"""Run fast advanced read-out variants sweep."""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from experiment_harness import compute_metrics
from advanced_variants_fast import ADVANCED_FAST_VARIANTS


def run_fast_sweep(embeddings_path, output_path=None):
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
            import traceback
            m = {"variant": name, "params": params, "status": f"error: {e}",
                 "traceback": traceback.format_exc()}
        results.append(m)
        score = m.get("official_score_mean", "N/A")
        med = m.get("median_error_m", "N/A")
        status = m.get("status", "ok")
        if status != "ok":
            print(f"  {name:30s} {json.dumps(params):50s} ERROR: {status[:80]}")
        else:
            print(f"  {name:30s} {json.dumps(params):50s} penalty={score:.6f} median={med:.1f}m t={elapsed:.2f}s")
        return m

    print("=" * 100)
    print("FAST ADVANCED READOUT VARIANT SWEEP")
    print("=" * 100)
    print()

    print("--- Spatial smoothing (fast) ---")
    for sigma in [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]:
        for k in [5, 10, 20, 50]:
            evaluate("spatial_smooth_fast", ADVANCED_FAST_VARIANTS["spatial_smooth_fast"],
                     {"top_k": k, "temperature": 0.05, "smooth_sigma": sigma})
    print()

    print("--- Reciprocal rank (fast) ---")
    for k in [5, 10, 20, 50, 100, 200, 500]:
        evaluate("reciprocal_rank_fast", ADVANCED_FAST_VARIANTS["reciprocal_rank_fast"],
                 {"top_k": k})
    print()

    print("--- Bayesian (fast) ---")
    for k in [20, 50, 100, 200]:
        for sigma in [160.0, 320.0, 500.0, 1000.0, 2000.0]:
            evaluate("bayesian_fast", ADVANCED_FAST_VARIANTS["bayesian_fast"],
                     {"top_k": k, "temperature": 0.05, "prior_sigma": sigma})
    print()

    print("--- Spatial consensus (fast) ---")
    for k in [20, 50, 100]:
        for radius in [160.0, 320.0, 640.0, 1280.0]:
            evaluate("spatial_consensus_fast", ADVANCED_FAST_VARIANTS["spatial_consensus_fast"],
                     {"top_k": k, "temperature": 0.05, "consensus_radius": radius})
    print()

    print("--- Density peak (fast) ---")
    for k in [50, 100, 200]:
        for bw in [80.0, 160.0, 320.0, 640.0]:
            evaluate("density_peak_fast", ADVANCED_FAST_VARIANTS["density_peak_fast"],
                     {"top_k": k, "temperature": 0.05, "bandwidth": bw})
    print()

    print("--- Graph propagation (fast) ---")
    for iters in [3, 5, 10, 20]:
        for alpha in [0.3, 0.5, 0.7, 0.9]:
            evaluate("graph_propagation_fast", ADVANCED_FAST_VARIANTS["graph_propagation_fast"],
                     {"top_k": 10, "temperature": 0.05, "num_iters": iters, "alpha": alpha})
    print()

    # Summary
    print("=" * 100)
    print("SUMMARY (sorted by official_score_mean, lower is better)")
    print("=" * 100)
    ok_results = [r for r in results if r.get("status") == "ok"]
    ok_results.sort(key=lambda r: r["official_score_mean"])
    print()
    for i, r in enumerate(ok_results[:25]):
        params_str = json.dumps(r["params"])
        if len(params_str) > 55:
            params_str = params_str[:52] + "..."
        print(f"{i+1:3d}. {r['variant']:<30s} penalty={r['official_score_mean']:.6f} "
              f"median={r['median_error_m']:.0f}m <100m={r['frac_within_100m']:.4f} "
              f"params={params_str}")

    errors = [r for r in results if r.get("status") != "ok"]
    if errors:
        print(f"\n{len(errors)} errors:")
        for r in errors[:5]:
            print(f"  {r['variant']} {json.dumps(r['params'])}: {r['status'][:100]}")

    if output_path:
        Path(output_path).write_text(json.dumps(results, indent=2))
        print(f"\nFull results written to: {output_path}")

    return results


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--embeddings", default="cache/frozen_val.npz")
    p.add_argument("--output", default="cache/fast_sweep_results.json")
    args = p.parse_args()
    run_fast_sweep(args.embeddings, args.output)
