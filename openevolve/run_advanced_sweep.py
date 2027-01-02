#!/usr/bin/env python3
"""Run advanced read-out variants sweep."""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from experiment_harness import compute_metrics
from advanced_variants import ADVANCED_VARIANTS


def run_advanced_sweep(embeddings_path, output_path=None):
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
            print(f"  {name:25s} {json.dumps(params):50s} ERROR: {status[:80]}")
        else:
            print(f"  {name:25s} {json.dumps(params):50s} penalty={score:.6f} median={med:.1f}m")
        return m

    print("=" * 100)
    print("ADVANCED READOUT VARIANT SWEEP")
    print("=" * 100)
    print()

    # Spatial smoothing
    print("--- Spatial smoothing ---")
    for sigma in [0.5, 1.0, 1.5, 2.0, 3.0]:
        for k in [5, 10, 20]:
            evaluate("spatial_smooth", ADVANCED_VARIANTS["spatial_smooth"],
                     {"top_k": k, "temperature": 0.05, "smooth_sigma": sigma})
    print()

    # Spatial consensus
    print("--- Spatial consensus ---")
    for k in [20, 50, 100, 200]:
        for radius in [160.0, 320.0, 640.0]:
            evaluate("spatial_consensus", ADVANCED_VARIANTS["spatial_consensus"],
                     {"top_k": k, "temperature": 0.05, "consensus_radius": radius})
    print()

    # Graph propagation
    print("--- Graph propagation ---")
    for iters in [3, 5, 10]:
        for alpha in [0.3, 0.5, 0.7]:
            evaluate("graph_propagation", ADVANCED_VARIANTS["graph_propagation"],
                     {"top_k": 10, "temperature": 0.05, "num_iters": iters, "alpha": alpha})
    print()

    # Density peak
    print("--- Density peak ---")
    for k in [50, 100, 200]:
        for bw in [80.0, 160.0, 320.0]:
            evaluate("density_peak", ADVANCED_VARIANTS["density_peak"],
                     {"top_k": k, "temperature": 0.05, "bandwidth": bw})
    print()

    # Bayesian
    print("--- Bayesian with spatial prior ---")
    for k in [20, 50, 100]:
        for sigma in [160.0, 320.0, 500.0, 1000.0]:
            evaluate("bayesian", ADVANCED_VARIANTS["bayesian"],
                     {"top_k": k, "temperature": 0.05, "prior_sigma": sigma})
    print()

    # Reciprocal rank
    print("--- Reciprocal rank fusion ---")
    for k in [10, 20, 50, 100, 200]:
        evaluate("reciprocal_rank", ADVANCED_VARIANTS["reciprocal_rank"],
                 {"top_k": k})
    print()

    # Summary
    print("=" * 100)
    print("SUMMARY (sorted by official_score_mean, lower is better)")
    print("=" * 100)
    ok_results = [r for r in results if r.get("status") == "ok"]
    ok_results.sort(key=lambda r: r["official_score_mean"])
    print()
    for i, r in enumerate(ok_results[:20]):
        params_str = json.dumps(r["params"])
        if len(params_str) > 50:
            params_str = params_str[:47] + "..."
        print(f"{i+1:3d}. {r['variant']:<25s} penalty={r['official_score_mean']:.6f} "
              f"median={r['median_error_m']:.0f}m <100m={r['frac_within_100m']:.4f} "
              f"params={params_str}")

    errors = [r for r in results if r.get("status") != "ok"]
    if errors:
        print(f"\n{len(errors)} errors:")
        for r in errors:
            print(f"  {r['variant']} {json.dumps(r['params'])}: {r['status'][:100]}")

    if output_path:
        Path(output_path).write_text(json.dumps(results, indent=2))
        print(f"\nFull results written to: {output_path}")

    return results


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--embeddings", default="cache/frozen_val.npz")
    p.add_argument("--output", default="cache/advanced_sweep_results.json")
    args = p.parse_args()
    run_advanced_sweep(args.embeddings, args.output)
