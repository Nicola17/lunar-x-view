#!/usr/bin/env python3
"""Baseline-only read-out evaluation on frozen embeddings (no search sweep).

Uses the PR #10 tooling (readout_optimizer.py, materialized next to this
script from origin/Nicola17/alternative-approaches via Git objects) for:
- chunked top-K cosine precomputation (precompute_topk),
- the fixed read-out baselines (READOUTS: top1, soft_centroid, uniform_topk),
- official-penalty error metrics (error_metrics / penalty_array, equivalent
  to src/scoring.py per the PR #10 unit tests).

Adds exact full-gallery rank/recall diagnostics in the same format as the
exp5 re-baseline (openevolve-integration cache/exp5_focused_results.json):
rank of the gallery position nearest to each true xy in the query's
similarity-sorted gallery list (exact over the full gallery, chunked),
recall@k = fraction with rank < k. readout_optimizer.py's own
oracle_diagnostics caps ranks at TOP_K_MAX=128; exact ranks are required for
direct comparison with the exp5 focused results (their mean rank 181 > 128
proves exact computation).

Usage:
    python readout_baselines.py --npz <frozen.npz> --split <label> --out <json>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

_here = Path(__file__).resolve().parent
# readout_optimizer.py (PR #10 tooling) is materialized into cache/pr10/ by
# scripts/materialize_pr10_tooling.py. When this script runs from cache/pr10/
# it sits next to readout_optimizer.py; when run from scripts/ it must find
# it in cache/pr10/.
_candidates = [_here, _here.parent / "cache" / "pr10",
               _here.parent.parent / "cache" / "pr10"]
for _c in _candidates:
    if (_c / "readout_optimizer.py").exists():
        sys.path.insert(0, str(_c))
        break
else:
    raise ImportError(
        "readout_optimizer.py not found. Run "
        "scripts/materialize_pr10_tooling.py first to materialize PR #10 tooling "
        "into cache/pr10/.")
import readout_optimizer as ro  # PR #10 tooling


def exact_rank_diagnostics(query_emb, gallery_emb, gallery_pos, true_xy,
                           chunk=256, within_m=160.0):
    """Rank diagnostics matching the exp5 re-baseline format exactly.

    Primary definition (validated to reproduce cache/exp5_focused_results.json
    on the exp5 confirmation npz): the 1-based rank, in the query's
    similarity-sorted gallery list, of the FIRST gallery position within
    ``within_m`` (160 m = one 32-px grid stride) of the true xy;
    recall@k = fraction with rank <= k. Computed exactly over the full
    gallery, chunked to bound memory.

    Secondary: rank of the nearest gallery position (readout_optimizer's
    oracle-rank definition, exact over the full gallery).
    """
    q = np.asarray(query_emb, dtype=np.float64)
    g = np.asarray(gallery_emb, dtype=np.float64)
    pos = np.asarray(gallery_pos, dtype=np.float64)
    txy = np.asarray(true_xy, dtype=np.float64)
    n_q = q.shape[0]
    n_g = g.shape[0]
    first_within = np.empty(n_q, dtype=np.int64)   # 0-based rank of first within within_m
    nearest_rank = np.empty(n_q, dtype=np.int64)   # 0-based rank of nearest position
    nearest_dist = np.empty(n_q, dtype=np.float64)
    for i in range(0, n_q, chunk):
        s = q[i:i + chunk] @ g.T                    # (c, N)
        t = txy[i:i + chunk]
        dist = np.linalg.norm(t[:, None, :] - pos[None, :, :], axis=2)
        c = s.shape[0]
        order = np.argsort(-s, axis=1)
        j = dist.argmin(axis=1)
        nearest_rank[i:i + c] = (s > s[np.arange(c), j][:, None]).sum(axis=1)
        nearest_dist[i:i + c] = dist[np.arange(c), j]
        within = dist <= within_m
        for k in range(c):
            w = within[k][order[k]]
            idx = np.nonzero(w)[0]
            first_within[i + k] = idx[0] if len(idx) else n_g
    r1 = (first_within + 1).astype(np.float64)       # 1-based, exp5 format
    rn = nearest_rank.astype(np.float64)
    return {
        "median_rank_of_true": float(np.median(r1)),
        "mean_rank_of_true": float(r1.mean()),
        "recall_at_1": float((r1 <= 1).mean()),
        "recall_at_5": float((r1 <= 5).mean()),
        "recall_at_10": float((r1 <= 10).mean()),
        "recall_at_100": float((r1 <= 100).mean()),
        "top1_within_160m": float((r1 <= 1).mean()),
        "nearest_pos_rank_median": float(np.median(rn)),
        "nearest_pos_rank_mean": float(rn.mean()),
        "nearest_gallery_dist_median_m": float(np.median(nearest_dist)),
        "grid_floor_official_score_mean": float(
            ro.penalty_array(nearest_dist).mean()),
    }


BASELINES = [
    ("top1", "top1", {}),
    ("baseline_k10", "soft_centroid", {"k": 10, "tau": 0.05}),  # current default
    ("baseline_k5", "soft_centroid", {"k": 5, "tau": 0.05}),  # exp5-focused format
    ("baseline_k20", "soft_centroid", {"k": 20, "tau": 0.05}),
    ("uniform_topk10", "uniform_topk", {"k": 10}),
    ("uniform_topk5", "uniform_topk", {"k": 5}),
]


def evaluate_npz(npz_path, split_label):
    d = np.load(npz_path)
    query_emb, gallery_emb = d["query_emb"], d["gallery_emb"]
    gallery_pos, true_xy = d["gallery_pos"], d["true_xy"]
    print(f"{split_label}: queries {query_emb.shape}, gallery {gallery_emb.shape}")
    topk_sims, topk_idx = ro.precompute_topk(query_emb, gallery_emb, ro.TOP_K_MAX)
    variants = {}
    for label, family, params in BASELINES:
        m = ro.evaluate_candidate(family, params, topk_sims, topk_idx,
                                  gallery_pos, true_xy)
        variants[label] = m
        print(f"  {label:16s} official={m['official_score_mean']:.6f} "
              f"median={m['median_error_m']:.1f} m mean={m['mean_error_m']:.1f} m "
              f"frac5={m['frac_within_5m']:.4f} frac100={m['frac_within_100m']:.4f}")
    ranking = exact_rank_diagnostics(query_emb, gallery_emb, gallery_pos, true_xy)
    print(f"  ranking: median_rank={ranking['median_rank_of_true']:.1f} "
          f"mean_rank={ranking['mean_rank_of_true']:.1f} "
          f"recall@1={ranking['recall_at_1']:.4f} "
          f"recall@10={ranking['recall_at_10']:.4f} "
          f"recall@100={ranking['recall_at_100']:.4f}")
    return {"split": split_label, "n_queries": int(query_emb.shape[0]),
            "variants": variants, "ranking": ranking}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz", required=True, help="frozen .npz to evaluate")
    p.add_argument("--split", required=True, help="split label for the JSON")
    p.add_argument("--out", required=True, help="output JSON path (appended key)")
    args = p.parse_args()
    result = evaluate_npz(args.npz, args.split)
    out_path = Path(args.out)
    data = {}
    if out_path.is_file():
        with open(out_path) as f:
            data = json.load(f)
    data[args.split] = result
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2, default=float)
    print(f"saved: {out_path} (key: {args.split})")


if __name__ == "__main__":
    main()
