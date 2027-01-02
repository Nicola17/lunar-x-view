#!/usr/bin/env python3
"""
Validation-only bounded read-out-family evaluation on frozen newmodel embeddings.

Context: docs/test-prediction-diagnostics.md (Sections 4/6/7, corrected at
commit 1be1419) measured a systematic center pull in the current soft-centroid
read-out on known labels (val mean paired radial diff -1334 m, 67% of queries
pulled inward; confirmation -1262 m, 75%) caused by near-uniform softmax
weights averaging toward the gallery centroid, plus regional starvation. The
coordinator authorized a bounded, validation-only follow-up: evaluate the
existing PR #10 read-out families at their documented default configurations
on the seed-42 VALIDATION split only, to determine whether an existing
read-out removes the measured bias before any confirmation or test work.

Scope freeze (fixed before any candidate was scored):
- Candidates: the PR #10 read-out implementations (read-only tooling at
  cache/pr10/readout_optimizer.py) at their documented default configurations,
  plus the top-1 and current soft-centroid (k=10, tau=0.05) baselines.
  The documented per-family parameter set is the canonical one in PR #10's
  committed test suite (prototypes/test_readout_optimizer.py,
  TestReadoutFamilies.test_all_families_finite_and_shaped) — the only
  per-family parameterization documented in PR #10 (the optimizer's search
  ranges are sampling distributions, not defaults). No tuning, no grid search.
- Split: seed-42 validation only (1,589 queries), frozen stride-32 embeddings
  (read-only newmodel_frozen_val.npz). NO confirmation-split scoring, NO test
  inference, NO test-prediction modification in this phase.
- Stride-32 frozen-readout metrics are kept distinct from the earlier stride-8
  checkpoint eval (docs/newmodel-backbone-results.md); they are not comparable.

What it does:
  1. Reproduces the published newmodel val baselines (all variants + ranking,
     cache/pr10/readout_baselines_newmodel.json) with the validated PR #10
     tooling and reports any mismatch instead of forcing agreement.
  2. Evaluates every frozen candidate on the val split and reports, per
     candidate: official mean penalty, median/mean error, fractions within
     5 m and 100 m, mean/median paired radial difference from the map center,
     fraction pulled inward, and conditional coverage of the top-20%-y and
     right-15%-x map regions where validation support exists (the val split
     has zero true queries in the right-15%-x region; reported as n/a).
  3. Compares every candidate against BOTH baselines (top-1 and soft-centroid
     k=10 tau=0.05), including the explicit center-pull reduction in meters.
  4. Writes AGGREGATE outputs only (no per-query predictions) to a gitignored
     cache directory.

True xy is used only for validation analysis, never for test. No test labels
are derived or exploited. CPU-only, num_workers=0, no GPU, no training.
Stops if free RAM falls below the gate (default 3 GB).

Usage:
    python scripts/evaluate_val_readout_families.py \
        --val-npz "C:/Users/nicol/orca/workspaces/solution/alternative-approaches/cache/newmodel_frozen_val.npz" \
        --pr10-dir "C:/Users/nicol/orca/workspaces/solution/alternative-approaches/cache/pr10" \
        --published-json "C:/Users/nicol/orca/workspaces/solution/alternative-approaches/cache/pr10/readout_baselines_newmodel.json" \
        --output-dir cache/val_readout_family_evaluation
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Reuse the validated metric/resource functions from the earlier
# val/confirmation spatial-bias diagnostics script (same repo, committed at
# 05db08c): official penalty, paired radial (center-pull) bias, conditional
# region coverage, RAM guard, PR #10 tooling loader, baseline reproduction.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_val_confirmation_spatial_bias import (  # noqa: E402
    ROI3_BOUNDS,
    RIGHT_X_FRAC,
    TOP_Y_FRAC,
    conditional_coverage,
    free_ram_gb,
    load_pr10_tools,
    official_penalty,
    paired_radial_bias,
    reproduce_baselines,
)

PENALTY_FREE_RADIUS_M = 5.0
PENALTY_MAX_RADIUS_M = 100.0

DEFAULT_SOFT_K = 10
DEFAULT_SOFT_TAU = 0.05

# ---------------------------------------------------------------------------
# Candidate freeze (fixed before any candidate was scored; do not edit after
# seeing results). Source of the per-family parameter sets: PR #10's committed
# test suite prototypes/test_readout_optimizer.py,
# TestReadoutFamilies.test_all_families_finite_and_shaped — the only
# per-family parameterization documented in PR #10. Baselines: top-1 argmax
# and the current default soft centroid (k=10, tau=0.05, configs/default.yaml
# eval.*), matching the published readout_baselines_newmodel.json labels.
# ---------------------------------------------------------------------------

CANDIDATES = [
    ("top1", "top1", {}),
    ("soft_centroid_k10_tau0.05", "soft_centroid",
     {"k": DEFAULT_SOFT_K, "tau": DEFAULT_SOFT_TAU}),
    ("trimmed_k10_tau0.05_r100", "trimmed",
     {"k": 10, "tau": 0.05, "radius": 100.0}),
    ("geom_median_k10_tau0.05", "geom_median",
     {"k": 10, "tau": 0.05}),
    ("consensus_k10_r100", "consensus",
     {"k": 10, "radius": 100.0}),
    ("dist_decay_k10_tau0.05_s50", "dist_decay",
     {"k": 10, "tau": 0.05, "sigma": 50.0}),
]

BASELINE_LABELS = ["top1", "soft_centroid_k10_tau0.05"]

PUBLISHED_VARIANT_LABEL = {
    "top1": "top1",
    "soft_centroid_k10_tau0.05": "baseline_k10",
}


# ---------------------------------------------------------------------------
# Pure metric functions (importable by tests; no PR #10 dependency)
# ---------------------------------------------------------------------------


def error_metrics_local(est_xy: np.ndarray, true_xy: np.ndarray) -> dict:
    """Error statistics + official penalty (mirrors PR #10 error_metrics).

    Cross-checked against ro.error_metrics on real data in main() before use.
    """
    est_xy = np.asarray(est_xy, dtype=np.float64)
    true_xy = np.asarray(true_xy, dtype=np.float64)
    err = np.linalg.norm(est_xy - true_xy, axis=1)
    pen = official_penalty(err)
    return {
        "median_error_m": float(np.median(err)),
        "mean_error_m": float(err.mean()),
        "p90_error_m": float(np.percentile(err, 90)),
        "max_error_m": float(err.max()),
        "frac_within_5m": float((err <= PENALTY_FREE_RADIUS_M).mean()),
        "frac_within_100m": float((err <= PENALTY_MAX_RADIUS_M).mean()),
        "official_score_mean": float(pen.mean()),
    }


def candidate_spatial_metrics(est_xy: np.ndarray, true_xy: np.ndarray,
                              bounds: dict, center=None) -> dict:
    """Full required metric set for one candidate's predicted xy.

    Includes the official penalty / error metrics, the paired radial
    (center-pull) bias vs the map center, and conditional coverage of the
    top-20%-y and right-15%-x regions (None when the val split has no true
    queries in the region — no validation support).
    """
    est_xy = np.asarray(est_xy, dtype=np.float64)
    true_xy = np.asarray(true_xy, dtype=np.float64)
    if center is None:
        center = [(bounds["xmin"] + bounds["xmax"]) / 2.0,
                  (bounds["ymin"] + bounds["ymax"]) / 2.0]
    out = error_metrics_local(est_xy, true_xy)
    out["paired_radial_bias"] = paired_radial_bias(est_xy, true_xy, center)
    out["coverage_top20pct_y"] = conditional_coverage(
        est_xy, true_xy, bounds, "y", TOP_Y_FRAC, "top")
    out["coverage_right15pct_x"] = conditional_coverage(
        est_xy, true_xy, bounds, "x", RIGHT_X_FRAC, "right")
    return out


def center_pull_reduction_m(candidate_mean_radial_diff_m: float,
                            baseline_mean_radial_diff_m: float) -> float:
    """Reduction of the inward center pull vs a baseline, in meters.

    Paired radial diff is ||pred - center|| - ||true - center||; negative
    means pulled inward. reduction = candidate - baseline, so a POSITIVE
    value means the candidate pulls inward LESS than the baseline (e.g.
    baseline -1334 m, candidate -100 m -> +1234 m reduction).
    """
    return float(candidate_mean_radial_diff_m - baseline_mean_radial_diff_m)


def compare_to_baseline(candidate: dict, baseline: dict) -> dict:
    """Delta of a candidate vs one baseline across the required signals."""
    c_rad = candidate["paired_radial_bias"]
    b_rad = baseline["paired_radial_bias"]

    def _cov_delta(key):
        c = candidate[key]["coverage_pred_given_true"]
        b = baseline[key]["coverage_pred_given_true"]
        if c is None or b is None:
            return None
        return float(c - b)

    return {
        "delta_official_score_mean": float(
            candidate["official_score_mean"] - baseline["official_score_mean"]),
        "delta_median_error_m": float(
            candidate["median_error_m"] - baseline["median_error_m"]),
        "delta_mean_error_m": float(
            candidate["mean_error_m"] - baseline["mean_error_m"]),
        "delta_frac_within_100m": float(
            candidate["frac_within_100m"] - baseline["frac_within_100m"]),
        "delta_mean_radial_diff_m": float(
            c_rad["mean_radial_diff_m"] - b_rad["mean_radial_diff_m"]),
        "center_pull_reduction_m": center_pull_reduction_m(
            c_rad["mean_radial_diff_m"], b_rad["mean_radial_diff_m"]),
        "delta_frac_pulled_inward": float(
            c_rad["frac_pulled_inward"] - b_rad["frac_pulled_inward"]),
        "delta_coverage_top20pct_y": _cov_delta("coverage_top20pct_y"),
        "delta_coverage_right15pct_x": _cov_delta("coverage_right15pct_x"),
    }


def evaluate_candidates(topk_sims: np.ndarray, topk_idx: np.ndarray,
                        gallery_pos: np.ndarray, true_xy: np.ndarray,
                        bounds: dict, readouts: dict, candidates: list,
                        center=None) -> dict:
    """Apply every frozen candidate read-out and compute its metric set.

    `readouts` maps family name -> callable(topk_sims, topk_idx, gallery_pos,
    params) (in main: the validated PR #10 READOUTS dict; in tests: stubs).
    Candidates whose estimate contains non-finite values are recorded as
    {"error": "non_finite_estimate"} and excluded from comparisons.
    """
    results = {}
    for label, family, params in candidates:
        est = np.asarray(readouts[family](topk_sims, topk_idx, gallery_pos,
                                          params), dtype=np.float64)
        if est.shape != (true_xy.shape[0], 2) or not np.all(np.isfinite(est)):
            results[label] = {"family": family, "params": params,
                              "error": "non_finite_or_wrong_shape_estimate"}
            continue
        m = candidate_spatial_metrics(est, true_xy, bounds, center)
        results[label] = {"family": family, "params": params, "metrics": m}
    return results


def build_comparison_table(candidate_results: dict,
                           baseline_labels: list) -> dict:
    """Per-candidate comparison vs each baseline (skips errored candidates)."""
    table = {}
    baselines = {b: candidate_results[b]["metrics"] for b in baseline_labels
                 if b in candidate_results and "metrics" in candidate_results[b]}
    for label, res in candidate_results.items():
        if "metrics" not in res:
            table[label] = {"error": res.get("error", "unknown")}
            continue
        entry = {}
        for b in baseline_labels:
            if b in baselines and label != b:
                entry[f"vs_{b}"] = compare_to_baseline(res["metrics"],
                                                       baselines[b])
        table[label] = entry
    return table


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--val-npz", type=Path, required=True)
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

    results = {"ram_start_gb": ram_start, "split": "newmodel_val",
               "candidate_freeze": [
                   {"label": l, "family": f, "params": p}
                   for l, f, p in CANDIDATES],
               "baseline_labels": BASELINE_LABELS}

    d = np.load(args.val_npz)
    q, g = d["query_emb"], d["gallery_emb"]
    gp, txy = d["gallery_pos"], d["true_xy"]
    print(f"val: queries {q.shape}, gallery {g.shape}, "
          f"gallery_pos {gp.shape}, true_xy {txy.shape}")
    results["n_queries"] = int(q.shape[0])
    results["gallery_size"] = int(g.shape[0])

    # --- 1. Reproduce published val baselines exactly; report mismatches ---
    print("\n=== Baseline reproduction (published newmodel_val) ===")
    repro = reproduce_baselines(args.val_npz, "newmodel_val", published, ro, rb)
    results["baseline_reproduction"] = {
        "all_match": repro["all_match"],
        "n_compared": len(repro["comparison"]),
        "mismatches": repro["mismatches"],
    }
    print(f"all_match={repro['all_match']} ({len(repro['comparison'])} metrics compared)")
    for m in repro["mismatches"]:
        print(f"  MISMATCH: {m}")

    # --- 2. Precompute top-K and cross-check local metrics vs PR #10 ---
    topk_sims, topk_idx = ro.precompute_topk(q, g, ro.TOP_K_MAX)
    probe_est = ro.readout_soft_centroid(topk_sims, topk_idx, gp,
                                         {"k": DEFAULT_SOFT_K,
                                          "tau": DEFAULT_SOFT_TAU})
    mine = error_metrics_local(probe_est, txy)
    ref = ro.error_metrics(probe_est, txy)
    metric_xcheck = {k: float(abs(mine[k] - ref[k])) for k in ref}
    max_diff = max(metric_xcheck.values())
    print(f"local-vs-PR10 error_metrics max abs diff: {max_diff:.3e}")
    results["error_metrics_crosscheck_max_abs_diff"] = max_diff
    if max_diff > 1e-9:
        print("ABORT: local error metrics disagree with PR #10 tooling.")
        sys.exit(3)

    # --- 3. Evaluate all frozen candidates on the val split ---
    center = [(ROI3_BOUNDS["xmin"] + ROI3_BOUNDS["xmax"]) / 2.0,
              (ROI3_BOUNDS["ymin"] + ROI3_BOUNDS["ymax"]) / 2.0]
    print("\n=== Candidate evaluation (val split, frozen stride-32 embeddings) ===")
    cand_results = evaluate_candidates(topk_sims, topk_idx, gp, txy,
                                       ROI3_BOUNDS, ro.READOUTS, CANDIDATES,
                                       center)
    results["map_center"] = center
    results["gallery_centroid"] = [float(gp[:, 0].mean()), float(gp[:, 1].mean())]
    results["candidates"] = cand_results

    ram_mid = free_ram_gb()
    results["ram_after_evaluation_gb"] = ram_mid
    print(f"Free RAM after evaluation: {ram_mid:.2f} GiB")
    if ram_mid < args.ram_gate_gb:
        print("WARNING: free RAM fell below gate during run.")

    # --- 4. Comparison vs BOTH baselines ---
    table = build_comparison_table(cand_results, BASELINE_LABELS)
    results["comparison_vs_baselines"] = table

    # --- Console table ---
    print(f"\n{'candidate':28s} {'official':>9s} {'medErr':>8s} {'meanErr':>8s} "
          f"{'f<=5m':>7s} {'f<=100m':>8s} {'radMean':>9s} {'radMed':>8s} "
          f"{'inward':>7s} {'covTopY':>8s} {'covRightX':>10s}")
    for label, res in cand_results.items():
        if "metrics" not in res:
            print(f"{label:28s} ERROR: {res.get('error')}")
            continue
        m = res["metrics"]
        r = m["paired_radial_bias"]
        cy = m["coverage_top20pct_y"]["coverage_pred_given_true"]
        cx = m["coverage_right15pct_x"]["coverage_pred_given_true"]
        print(f"{label:28s} {m['official_score_mean']:9.6f} "
              f"{m['median_error_m']:8.1f} {m['mean_error_m']:8.1f} "
              f"{m['frac_within_5m']:7.4f} {m['frac_within_100m']:8.4f} "
              f"{r['mean_radial_diff_m']:+9.1f} {r['median_radial_diff_m']:+8.1f} "
              f"{r['frac_pulled_inward']:7.3f} "
              f"{cy if cy is not None else float('nan'):8.4f} "
              f"{cx if cx is not None else float('nan'):10.4f}")

    print("\n=== Center-pull reduction vs baselines (positive = less inward pull) ===")
    for label, entry in table.items():
        if "error" in entry:
            continue
        for b in BASELINE_LABELS:
            key = f"vs_{b}"
            if key in entry:
                e = entry[key]
                print(f"  {label:28s} vs {b:26s} "
                      f"pull_reduction={e['center_pull_reduction_m']:+8.1f} m "
                      f"dOfficial={e['delta_official_score_mean']:+.6f} "
                      f"dMedianErr={e['delta_median_error_m']:+8.1f} m "
                      f"dInward={e['delta_frac_pulled_inward']:+.3f}")

    # --- 5. Aggregate outputs only (NO per-query data) ---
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


def _fmt_cov(cov: dict) -> str:
    c = cov["coverage_pred_given_true"]
    if c is None:
        return (f"n/a (no val support: n_true={cov['n_true_in_region']}, "
                f"threshold {cov['threshold_m']:.1f} m)")
    return (f"{c:.4f} (n_true={cov['n_true_in_region']}, "
            f"frac_pred={cov['frac_pred_in_region']:.4f})")


def _write_markdown_summary(results: dict, path: Path):
    """Human-readable aggregate summary (no per-query data)."""
    L = []
    L.append("# Val Read-Out Family Evaluation — Aggregate Summary\n")
    L.append(f"Split: {results['split']} (n={results['n_queries']}, "
             f"gallery={results['gallery_size']}, frozen stride-32 embeddings)\n")
    L.append(f"Free RAM: start {results['ram_start_gb']:.2f} GiB, "
             f"after eval {results['ram_after_evaluation_gb']:.2f} GiB, "
             f"end {results['ram_end_gb']:.2f} GiB\n")

    repro = results["baseline_reproduction"]
    L.append("## Baseline reproduction vs published JSON\n")
    L.append(f"- all_match: **{repro['all_match']}** "
             f"({repro['n_compared']} metrics compared)")
    for m in repro["mismatches"]:
        L.append(f"- MISMATCH: {m}")
    L.append("")

    L.append("## Candidate freeze (fixed before scoring)\n")
    L.append("| label | family | params |")
    L.append("|---|---|---|")
    for c in results["candidate_freeze"]:
        L.append(f"| {c['label']} | {c['family']} | {c['params']} |")
    L.append("")

    L.append("## Aggregate validation table\n")
    L.append("| candidate | official | median err (m) | mean err (m) | "
             "frac<=5m | frac<=100m | radial mean (m) | radial median (m) | "
             "frac inward | cov top-20%-y | cov right-15%-x |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for label, res in results["candidates"].items():
        if "metrics" not in res:
            L.append(f"| {label} | ERROR: {res.get('error')} | | | | | | | | | |")
            continue
        m = res["metrics"]
        r = m["paired_radial_bias"]
        L.append(
            f"| {label} | {m['official_score_mean']:.6f} | "
            f"{m['median_error_m']:.1f} | {m['mean_error_m']:.1f} | "
            f"{m['frac_within_5m']:.4f} | {m['frac_within_100m']:.4f} | "
            f"{r['mean_radial_diff_m']:+.1f} | {r['median_radial_diff_m']:+.1f} | "
            f"{r['frac_pulled_inward']:.3f} | "
            f"{_fmt_cov(m['coverage_top20pct_y'])} | "
            f"{_fmt_cov(m['coverage_right15pct_x'])} |")
    L.append("")

    L.append("## Comparison vs baselines\n")
    for label, entry in results["comparison_vs_baselines"].items():
        if "error" in entry:
            L.append(f"### {label}: ERROR {entry['error']}\n")
            continue
        L.append(f"### {label}")
        L.append("| vs baseline | dOfficial | dMedian err (m) | dMean err (m) | "
                 "d frac<=100m | center-pull reduction (m) | d frac inward | "
                 "d cov top-20%-y | d cov right-15%-x |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for b in results["baseline_labels"]:
            key = f"vs_{b}"
            if key not in entry:
                continue
            e = entry[key]
            dy = e["delta_coverage_top20pct_y"]
            dx = e["delta_coverage_right15pct_x"]
            L.append(
                f"| {b} | {e['delta_official_score_mean']:+.6f} | "
                f"{e['delta_median_error_m']:+.1f} | {e['delta_mean_error_m']:+.1f} | "
                f"{e['delta_frac_within_100m']:+.4f} | "
                f"{e['center_pull_reduction_m']:+.1f} | "
                f"{e['delta_frac_pulled_inward']:+.3f} | "
                f"{dy if dy is not None else 'n/a'} | "
                f"{dx if dx is not None else 'n/a'} |")
        L.append("")

    path.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
