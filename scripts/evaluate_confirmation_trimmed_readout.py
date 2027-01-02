#!/usr/bin/env python3
"""
One-time seed-123 confirmation of the trimmed read-out only (HOLD remains).

Context: docs/val-readout-family-evaluation.md (commit b0a1289) measured on the
seed-42 VALIDATION split that the PR #10 trimmed read-out (k=10, tau=0.05,
radius=100 m) removes ~98% of the soft-centroid center pull (mean paired
radial -20.5 m vs -1334.3 m) with the best official penalty in the table.
The coordinator authorized a ONE-TIME confirmation scoring of that single
frozen candidate on the seed-123 confirmation split, with top-1 and the
current soft-centroid (k=10, tau=0.05) as reference baselines.

HOLD remains in effect. The candidate was selected using seed-42 validation
only. Confirmation was previously used to diagnose the soft-centroid bias,
so this run is NOT used for further candidate selection or tuning.

Candidate freeze (fixed before any confirmation scoring; do not edit after
seeing results):
- Score ONLY trimmed k=10, tau=0.05, radius=100 m as the new candidate.
- Include top-1 and current soft-centroid k=10 tau=0.05 as reference baselines.
- DO NOT score geom_median, consensus, dist_decay, or any new variant.
- DO NOT change radius, k, tau, or any other parameter after seeing results.

Pre-fixed PASS guards (written into the report BEFORE scoring; evaluated
explicitly; NOT moved after seeing results):
  Guard 1 (center pull):
    abs(trimmed mean paired radial diff) <= 0.25 * abs(soft mean paired radial diff)
    AND abs(trimmed inward fraction - top-1 inward fraction) <= 0.10
  Guard 2 (right-15%-x restoration):
    trimmed conditional coverage >= 0.40
    AND trimmed predicted mass within [0.09, 0.16] inclusive
    (true mass 0.123; top-1 reference 0.117; soft 0.014)
  Guard 3 (localization):
    trimmed official mean penalty <= top-1 official + 0.0005
    AND trimmed median error <= 1.10 * top-1 median error
ALL three guards must pass for the read-out replacement to pass confirmation.

What it does:
  1. Reproduces the published newmodel_conf baselines (all variants + ranking,
     cache/pr10/readout_baselines_newmodel.json) with the validated PR #10
     tooling — 53/53 metrics — and reports any mismatch instead of forcing
     agreement. Also cross-checks the published spatial-bias reference numbers
     (radial diff, inward fraction, right-15%-x coverage/mass) for top-1 and
     soft-centroid against the prior validated pipeline output.
  2. Scores the single frozen candidate (trimmed k=10 tau=0.05 r=100) plus the
     two reference baselines on the confirmation split and reports the full
     metric set per read-out.
  3. Evaluates each pre-fixed guard explicitly (PASS/FAIL with measured values
     vs thresholds) and the overall confirmation verdict.
  4. Reports secondary evidence: frac<=5m, frac<=100m, mean error, top-20%-y
     coverage, and full 4x4 regional error tables.
  5. Writes AGGREGATE outputs only (no per-query predictions) to a gitignored
     cache directory.

True xy is used only for confirmation analysis, never for test. No test labels
are derived or exploited. No test inference, no test-prediction modification,
no GPU, no training, no pseudo-labeling, no submission. CPU-only,
num_workers=0. Stops if free RAM falls below the gate (default 3 GB).

Usage:
    python scripts/evaluate_confirmation_trimmed_readout.py \
        --conf-npz "C:/Users/nicol/orca/workspaces/solution/alternative-approaches/cache/newmodel_frozen_confirmation.npz" \
        --pr10-dir "C:/Users/nicol/orca/workspaces/solution/alternative-approaches/cache/pr10" \
        --published-json "C:/Users/nicol/orca/workspaces/solution/alternative-approaches/cache/pr10/readout_baselines_newmodel.json" \
        --output-dir cache/confirmation_trimmed_readout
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
# region coverage, regional error tables, RAM guard, PR #10 tooling loader,
# baseline reproduction.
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
    regional_error_table,
    reproduce_baselines,
)

PENALTY_FREE_RADIUS_M = 5.0
PENALTY_MAX_RADIUS_M = 100.0

DEFAULT_SOFT_K = 10
DEFAULT_SOFT_TAU = 0.05

# ---------------------------------------------------------------------------
# Candidate freeze (fixed before any confirmation scoring; do not edit after
# seeing results). ONLY the trimmed candidate selected on val plus the two
# reference baselines. No geom_median, consensus, dist_decay, or new variants.
# ---------------------------------------------------------------------------

CANDIDATES = [
    ("top1", "top1", {}),
    ("soft_centroid_k10_tau0.05", "soft_centroid",
     {"k": DEFAULT_SOFT_K, "tau": DEFAULT_SOFT_TAU}),
    ("trimmed_k10_tau0.05_r100", "trimmed",
     {"k": 10, "tau": 0.05, "radius": 100.0}),
]

BASELINE_LABELS = ["top1", "soft_centroid_k10_tau0.05"]
CANDIDATE_LABEL = "trimmed_k10_tau0.05_r100"

# ---------------------------------------------------------------------------
# Pre-fixed PASS guards (written before scoring; do not move after seeing
# results). Each guard is a pure function of the measured metrics so it can be
# unit-tested at its pass/fail boundaries with synthetic inputs.
# ---------------------------------------------------------------------------

# Guard 1 (center pull) thresholds
G1_RADIAL_RATIO_MAX = 0.25   # abs(trimmed radial) <= 0.25 * abs(soft radial)
G1_INWARD_DIFF_MAX = 0.10    # abs(trimmed inward - top1 inward) <= 0.10

# Guard 2 (right-15%-x restoration) thresholds
G2_COVERAGE_MIN = 0.40       # trimmed conditional coverage >= 0.40
G2_MASS_LO = 0.09            # trimmed predicted mass >= 0.09
G2_MASS_HI = 0.16            # trimmed predicted mass <= 0.16 (inclusive)

# Guard 3 (localization) thresholds
G3_OFFICIAL_SLACK = 0.0005   # trimmed official <= top1 official + 0.0005
G3_MEDIAN_RATIO_MAX = 1.10   # trimmed median <= 1.10 * top1 median

# Published confirmation reference values (from the prior validated pipeline,
# docs/test-prediction-diagnostics.md Sections 4/6/7 and
# cache/val_confirmation_spatial_bias/): used only to cross-check baseline
# reproduction, never as guard inputs.
PUBLISHED_CONF_REFERENCES = {
    "top1": {
        "official_score_mean": 0.987046,
        "median_error_m": 2444.3,
        "mean_radial_diff_m": 319.9,
        "frac_pulled_inward": 0.489,
        "right15x_coverage": 0.4726,
        "right15x_pred_mass": 0.117,
    },
    "soft_centroid_k10_tau0.05": {
        "official_score_mean": 0.999106,
        "median_error_m": 2109.2,
        "mean_radial_diff_m": -1262.0,
        "frac_pulled_inward": 0.751,
        "right15x_coverage": 0.1164,
        "right15x_pred_mass": 0.014,
    },
    "true_right15x_mass": 0.123,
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
    """Full required metric set for one read-out's predicted xy.

    Includes the official penalty / error metrics, the paired radial
    (center-pull) bias vs the map center, conditional coverage of the
    top-20%-y and right-15%-x regions, and the full 4x4 regional error table
    (secondary evidence).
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
    out["regional_error_4x4"] = regional_error_table(
        est_xy, true_xy, bounds, 4, 4)
    return out


# ---------------------------------------------------------------------------
# Pre-fixed guard evaluation (pure functions; unit-tested at boundaries)
# ---------------------------------------------------------------------------


def evaluate_guard_1_center_pull(trimmed_metrics: dict,
                                 soft_metrics: dict,
                                 top1_metrics: dict) -> dict:
    """Guard 1: center pull removed and inward fraction near top-1.

    PASS iff BOTH:
      abs(trimmed mean radial diff) <= 0.25 * abs(soft mean radial diff)
      abs(trimmed inward fraction - top-1 inward fraction) <= 0.10
    """
    t_rad = abs(trimmed_metrics["paired_radial_bias"]["mean_radial_diff_m"])
    s_rad = abs(soft_metrics["paired_radial_bias"]["mean_radial_diff_m"])
    t_in = trimmed_metrics["paired_radial_bias"]["frac_pulled_inward"]
    t1_in = top1_metrics["paired_radial_bias"]["frac_pulled_inward"]

    radial_ok = t_rad <= G1_RADIAL_RATIO_MAX * s_rad
    inward_diff = abs(t_in - t1_in)
    inward_ok = inward_diff <= G1_INWARD_DIFF_MAX

    return {
        "guard": "guard_1_center_pull",
        "pass": bool(radial_ok and inward_ok),
        "checks": {
            "abs_trimmed_radial_m": t_rad,
            "abs_soft_radial_m": s_rad,
            "radial_ratio": (t_rad / s_rad) if s_rad > 0 else float("inf"),
            "radial_ratio_max": G1_RADIAL_RATIO_MAX,
            "radial_ok": bool(radial_ok),
            "trimmed_inward": t_in,
            "top1_inward": t1_in,
            "inward_diff": inward_diff,
            "inward_diff_max": G1_INWARD_DIFF_MAX,
            "inward_ok": bool(inward_ok),
        },
    }


def evaluate_guard_2_right_region(trimmed_metrics: dict) -> dict:
    """Guard 2: right-15%-x regional restoration.

    PASS iff BOTH:
      trimmed conditional coverage (P(pred in region | true in region)) >= 0.40
      trimmed predicted mass (frac_pred_in_region) within [0.09, 0.16] inclusive
    """
    cov = trimmed_metrics["coverage_right15pct_x"]
    coverage = cov["coverage_pred_given_true"]
    mass = cov["frac_pred_in_region"]

    coverage_ok = (coverage is not None) and (coverage >= G2_COVERAGE_MIN)
    mass_ok = (G2_MASS_LO <= mass <= G2_MASS_HI)

    return {
        "guard": "guard_2_right15x_restoration",
        "pass": bool(coverage_ok and mass_ok),
        "checks": {
            "trimmed_coverage": coverage,
            "coverage_min": G2_COVERAGE_MIN,
            "coverage_ok": bool(coverage_ok),
            "trimmed_pred_mass": mass,
            "mass_lo": G2_MASS_LO,
            "mass_hi": G2_MASS_HI,
            "mass_ok": bool(mass_ok),
            "n_true_in_region": cov["n_true_in_region"],
        },
    }


def evaluate_guard_3_localization(trimmed_metrics: dict,
                                  top1_metrics: dict) -> dict:
    """Guard 3: localization not degraded vs top-1.

    PASS iff BOTH:
      trimmed official mean penalty <= top-1 official + 0.0005
      trimmed median error <= 1.10 * top-1 median error
    """
    t_off = trimmed_metrics["official_score_mean"]
    t1_off = top1_metrics["official_score_mean"]
    t_med = trimmed_metrics["median_error_m"]
    t1_med = top1_metrics["median_error_m"]

    official_ok = t_off <= t1_off + G3_OFFICIAL_SLACK
    median_ok = t_med <= G3_MEDIAN_RATIO_MAX * t1_med

    return {
        "guard": "guard_3_localization",
        "pass": bool(official_ok and median_ok),
        "checks": {
            "trimmed_official": t_off,
            "top1_official": t1_off,
            "official_slack": G3_OFFICIAL_SLACK,
            "official_ok": bool(official_ok),
            "trimmed_median_m": t_med,
            "top1_median_m": t1_med,
            "median_ratio": (t_med / t1_med) if t1_med > 0 else float("inf"),
            "median_ratio_max": G3_MEDIAN_RATIO_MAX,
            "median_ok": bool(median_ok),
        },
    }


def evaluate_all_guards(trimmed_metrics: dict, soft_metrics: dict,
                        top1_metrics: dict) -> dict:
    """Evaluate all three pre-fixed guards and the overall verdict."""
    g1 = evaluate_guard_1_center_pull(trimmed_metrics, soft_metrics,
                                      top1_metrics)
    g2 = evaluate_guard_2_right_region(trimmed_metrics)
    g3 = evaluate_guard_3_localization(trimmed_metrics, top1_metrics)
    all_pass = g1["pass"] and g2["pass"] and g3["pass"]
    return {
        "guards": [g1, g2, g3],
        "all_pass": bool(all_pass),
        "verdict": ("CONFIRMATION PASSED — biased-readout replacement "
                    "validated on confirmation" if all_pass else
                    "CONFIRMATION FAILED — HOLD remains; read-out tuning on "
                    "this confirmation split is exhausted"),
    }


# ---------------------------------------------------------------------------
# Published-reference cross-check (baseline reproduction evidence)
# ---------------------------------------------------------------------------


def crosscheck_published_references(metrics_by_label: dict) -> dict:
    """Cross-check measured baseline metrics vs published reference values.

    Returns per-label, per-metric abs diffs and an all_match flag. Used only
    as reproduction evidence; never as guard input.
    """
    comparisons = []
    mismatches = []
    tol = {"official_score_mean": 1e-6, "median_error_m": 0.05,
           "mean_radial_diff_m": 0.05, "frac_pulled_inward": 1e-3,
           "right15x_coverage": 1e-3, "right15x_pred_mass": 1e-3}

    for label, refs in PUBLISHED_CONF_REFERENCES.items():
        if label == "true_right15x_mass":
            continue
        m = metrics_by_label.get(label)
        if m is None:
            mismatches.append(f"{label}: missing metrics")
            continue
        measured = {
            "official_score_mean": m["official_score_mean"],
            "median_error_m": m["median_error_m"],
            "mean_radial_diff_m": m["paired_radial_bias"]["mean_radial_diff_m"],
            "frac_pulled_inward": m["paired_radial_bias"]["frac_pulled_inward"],
            "right15x_coverage":
                m["coverage_right15pct_x"]["coverage_pred_given_true"],
            "right15x_pred_mass":
                m["coverage_right15pct_x"]["frac_pred_in_region"],
        }
        for key, pub_val in refs.items():
            meas_val = measured[key]
            if meas_val is None:
                mismatches.append(f"{label}.{key}: measured None")
                continue
            diff = abs(float(pub_val) - float(meas_val))
            ok = diff <= tol[key]
            comparisons.append({"metric": f"{label}.{key}",
                                "published": float(pub_val),
                                "measured": float(meas_val),
                                "abs_diff": diff, "match": ok})
            if not ok:
                mismatches.append(
                    f"{label}.{key}: published={pub_val} "
                    f"measured={meas_val} (diff={diff:.3e})")

    # true right-region mass cross-check (from any read-out's coverage block;
    # frac_true_in_region is read-out independent)
    any_m = next(iter(metrics_by_label.values()))
    true_mass = any_m["coverage_right15pct_x"]["frac_true_in_region"]
    pub_true_mass = PUBLISHED_CONF_REFERENCES["true_right15x_mass"]
    diff = abs(pub_true_mass - true_mass)
    ok = diff <= 1e-3
    comparisons.append({"metric": "true_right15x_mass",
                        "published": pub_true_mass,
                        "measured": true_mass,
                        "abs_diff": diff, "match": ok})
    if not ok:
        mismatches.append(f"true_right15x_mass: published={pub_true_mass} "
                          f"measured={true_mass}")

    return {"comparison": comparisons, "mismatches": mismatches,
            "all_match": len(mismatches) == 0}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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

    results = {"ram_start_gb": ram_start, "split": "newmodel_conf",
               "candidate_freeze": [
                   {"label": l, "family": f, "params": p}
                   for l, f, p in CANDIDATES],
               "baseline_labels": BASELINE_LABELS,
               "candidate_label": CANDIDATE_LABEL,
               "prefixed_guards": {
                   "guard_1_center_pull": {
                       "radial_ratio_max": G1_RADIAL_RATIO_MAX,
                       "inward_diff_max": G1_INWARD_DIFF_MAX},
                   "guard_2_right15x_restoration": {
                       "coverage_min": G2_COVERAGE_MIN,
                       "mass_lo": G2_MASS_LO, "mass_hi": G2_MASS_HI},
                   "guard_3_localization": {
                       "official_slack": G3_OFFICIAL_SLACK,
                       "median_ratio_max": G3_MEDIAN_RATIO_MAX},
               }}

    d = np.load(args.conf_npz)
    q, g = d["query_emb"], d["gallery_emb"]
    gp, txy = d["gallery_pos"], d["true_xy"]
    print(f"conf: queries {q.shape}, gallery {g.shape}, "
          f"gallery_pos {gp.shape}, true_xy {txy.shape}")
    results["n_queries"] = int(q.shape[0])
    results["gallery_size"] = int(g.shape[0])

    # --- 1. Reproduce published conf baselines exactly; report mismatches ---
    print("\n=== Baseline reproduction (published newmodel_conf) ===")
    repro = reproduce_baselines(args.conf_npz, "newmodel_conf", published, ro, rb)
    results["baseline_reproduction"] = {
        "all_match": repro["all_match"],
        "n_compared": len(repro["comparison"]),
        "mismatches": repro["mismatches"],
    }
    print(f"all_match={repro['all_match']} ({len(repro['comparison'])} metrics compared)")
    for m in repro["mismatches"]:
        print(f"  MISMATCH: {m}")
    if not repro["all_match"]:
        print("ABORT: published baselines not reproduced; stopping before "
              "candidate scoring.")
        sys.exit(4)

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

    # --- 3. Score the frozen candidate set on the confirmation split ---
    center = [(ROI3_BOUNDS["xmin"] + ROI3_BOUNDS["xmax"]) / 2.0,
              (ROI3_BOUNDS["ymin"] + ROI3_BOUNDS["ymax"]) / 2.0]
    print("\n=== Confirmation scoring (seed-123, frozen stride-32 embeddings) ===")
    print(f"Candidate freeze: {[c[0] for c in CANDIDATES]}")
    metrics_by_label = {}
    for label, family, params in CANDIDATES:
        est = np.asarray(ro.READOUTS[family](topk_sims, topk_idx, gp, params),
                         dtype=np.float64)
        if est.shape != (txy.shape[0], 2) or not np.all(np.isfinite(est)):
            print(f"  {label}: ERROR non-finite or wrong-shape estimate")
            results.setdefault("errors", {})[label] = \
                "non_finite_or_wrong_shape_estimate"
            continue
        m = candidate_spatial_metrics(est, txy, ROI3_BOUNDS, center)
        metrics_by_label[label] = m
        r = m["paired_radial_bias"]
        cx = m["coverage_right15pct_x"]
        print(f"  {label:28s} official={m['official_score_mean']:.6f} "
              f"median={m['median_error_m']:8.1f} mean={m['mean_error_m']:8.1f} "
              f"f<=5m={m['frac_within_5m']:.4f} f<=100m={m['frac_within_100m']:.4f} "
              f"radial={r['mean_radial_diff_m']:+9.1f} inward={r['frac_pulled_inward']:.3f} "
              f"rightX_cov={cx['coverage_pred_given_true']} "
              f"rightX_mass={cx['frac_pred_in_region']:.4f}")

    results["map_center"] = center
    results["gallery_centroid"] = [float(gp[:, 0].mean()), float(gp[:, 1].mean())]
    results["metrics"] = metrics_by_label

    ram_mid = free_ram_gb()
    results["ram_after_scoring_gb"] = ram_mid
    print(f"Free RAM after scoring: {ram_mid:.2f} GiB")
    if ram_mid < args.ram_gate_gb:
        print("WARNING: free RAM fell below gate during run.")

    # --- 4. Cross-check published spatial-bias reference values ---
    print("\n=== Published reference cross-check (baselines) ===")
    xcheck = crosscheck_published_references(metrics_by_label)
    results["published_reference_crosscheck"] = {
        "all_match": xcheck["all_match"],
        "n_compared": len(xcheck["comparison"]),
        "mismatches": xcheck["mismatches"],
    }
    print(f"all_match={xcheck['all_match']} ({len(xcheck['comparison'])} references compared)")
    for m in xcheck["mismatches"]:
        print(f"  MISMATCH: {m}")

    # --- 5. Evaluate the pre-fixed guards ---
    print("\n=== Pre-fixed guard evaluation ===")
    if CANDIDATE_LABEL not in metrics_by_label:
        print("ABORT: candidate missing; cannot evaluate guards.")
        sys.exit(5)
    guard_result = evaluate_all_guards(
        metrics_by_label[CANDIDATE_LABEL],
        metrics_by_label["soft_centroid_k10_tau0.05"],
        metrics_by_label["top1"])
    results["guard_evaluation"] = guard_result
    for g in guard_result["guards"]:
        status = "PASS" if g["pass"] else "FAIL"
        print(f"  [{status}] {g['guard']}")
        for k, v in g["checks"].items():
            print(f"      {k}: {v}")
    print(f"  OVERALL: {guard_result['verdict']}")

    # --- 6. Aggregate outputs only (NO per-query data) ---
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
        return (f"n/a (no support: n_true={cov['n_true_in_region']})")
    return (f"{c:.4f} (n_true={cov['n_true_in_region']}, "
            f"mass={cov['frac_pred_in_region']:.4f})")


def _write_markdown_summary(results: dict, path: Path):
    """Human-readable aggregate summary (no per-query data)."""
    L = []
    L.append("# Confirmation Trimmed Read-Out Evaluation — Aggregate Summary\n")
    L.append(f"Split: {results['split']} (n={results['n_queries']}, "
             f"gallery={results['gallery_size']}, frozen stride-32 embeddings)\n")
    L.append(f"Free RAM: start {results['ram_start_gb']:.2f} GiB, "
             f"after scoring {results['ram_after_scoring_gb']:.2f} GiB, "
             f"end {results['ram_end_gb']:.2f} GiB\n")

    repro = results["baseline_reproduction"]
    L.append("## Baseline reproduction vs published JSON\n")
    L.append(f"- all_match: **{repro['all_match']}** "
             f"({repro['n_compared']} metrics compared)")
    for m in repro["mismatches"]:
        L.append(f"- MISMATCH: {m}")
    L.append("")

    xcheck = results["published_reference_crosscheck"]
    L.append("## Published spatial-bias reference cross-check\n")
    L.append(f"- all_match: **{xcheck['all_match']}** "
             f"({xcheck['n_compared']} references compared)")
    for m in xcheck["mismatches"]:
        L.append(f"- MISMATCH: {m}")
    L.append("")

    L.append("## Candidate freeze (fixed before scoring)\n")
    L.append("| label | family | params |")
    L.append("|---|---|---|")
    for c in results["candidate_freeze"]:
        L.append(f"| {c['label']} | {c['family']} | {c['params']} |")
    L.append("")

    L.append("## Aggregate confirmation table (seed-123, n=%d)\n"
             % results["n_queries"])
    L.append("| read-out | official | median err (m) | mean err (m) | "
             "frac<=5m | frac<=100m | radial mean (m) | radial median (m) | "
             "frac inward | cov top-20%-y | cov right-15%-x |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for label, m in results["metrics"].items():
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

    L.append("## Pre-fixed guard evaluation\n")
    L.append("| guard | PASS/FAIL | key measurements |")
    L.append("|---|---|---|")
    for g in results["guard_evaluation"]["guards"]:
        status = "PASS" if g["pass"] else "FAIL"
        checks = "; ".join(f"{k}={v}" for k, v in g["checks"].items()
                           if not k.endswith("_ok") and k != "guard")
        L.append(f"| {g['guard']} | **{status}** | {checks} |")
    L.append("")
    L.append(f"**Overall verdict: {results['guard_evaluation']['verdict']}**\n")

    L.append("## Regional error tables (4x4 by true cell, secondary evidence)\n")
    for label, m in results["metrics"].items():
        L.append(f"### {label}")
        L.append("| cell | n | median err (m) | mean penalty | mean dx | mean dy |")
        L.append("|---|---|---|---|---|---|")
        for e in m["regional_error_4x4"]:
            if e["n"]:
                L.append(f"| {e['cell']} | {e['n']} | {e['median_error_m']:.1f} | "
                         f"{e['mean_official_penalty']:.4f} | "
                         f"{e['mean_dx_m']:+.1f} | {e['mean_dy_m']:+.1f} |")
            else:
                L.append(f"| {e['cell']} | 0 | - | - | - | - |")
        L.append("")

    path.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
