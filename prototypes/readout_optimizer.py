#!/usr/bin/env python3
"""Credential-free NumPy optimizer for the kNN localization read-out.

Context: PR #7 (draft, branch `openevolve-integration`) established that the
current cross-view embedding + kNN read-out localizes near chance level
(official mean penalty 0.99976792 on the frozen exp1 val split) and proposed
evolving the read-out with OpenEvolve. OpenEvolve needs an LLM provider, and
no LLM credentials are available. This module is the credential-free
counterpart: a deterministic, seeded NumPy search over a family of read-out
rules, scored directly with the official challenge penalty against frozen
embeddings. Each candidate evaluation is milliseconds on CPU because the
top-K similarity lists are precomputed once.

What it does:
1. Loads a frozen `.npz` (query_emb, gallery_emb, gallery_pos, true_xy) as
   produced by `prototypes/extract_frozen.py`.
2. Precomputes the top-K (K=128) cosine-similarity neighbors of every query.
3. Evaluates fixed baselines (top-1 argmax; the current default soft top-k
   centroid with top_k=10, temperature=0.05) and a seeded random + local
   search over read-out families:
     - soft_centroid(k, tau)      — current read-out (softmax-weighted mean)
     - uniform_topk(k)            — plain mean of top-k positions
     - power(k, p)                — weights ~ (shifted similarity)^p
     - trimmed(k, tau, radius)    — soft centroid with outlier trimming
     - geom_median(k, tau)        — Weiszfeld geometric median, softmax weights
     - consensus(k, radius)       — densest-cluster mode seeking
     - dist_decay(k, tau, sigma)  — softmax x distance-decay from top-1
4. Computes diagnostics that separate "read-out limited" from "embedding
   limited": the oracle rank of the true-nearest gallery position in the
   similarity ranking, and ceiling scores (nearest-gallery floor, oracle
   top-k centroid).
5. Reports the best candidates on the val split and re-scores the top ones on
   the confirmation split (which the search never sees).

All metrics use the official challenge penalty (src/scoring.py): 0 within
5 m, 1 beyond 100 m, gated exponential in between. Lower is better.

Usage:
    python prototypes/readout_optimizer.py \
        --val cache/exp1_frozen_val.npz \
        --conf cache/exp1_frozen_confirmation.npz \
        --out cache/readout_search_exp1.json --seed 0 --n-random 400

Pure NumPy + stdlib; no torch, no network, no credentials.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

# Official scoring constants (src/scoring.py)
PENALTY_FREE_RADIUS_M = 5.0
PENALTY_MAX_RADIUS_M = 100.0
BETA = math.log(100) / 160

TOP_K_MAX = 128  # precomputed neighbor list depth; search k is capped here


# ---------------------------------------------------------------------------
# Official penalty (vectorized; equivalent to src/scoring.py: penalty)
# ---------------------------------------------------------------------------

def penalty_array(errors_m: np.ndarray) -> np.ndarray:
    """Vectorized official penalty for an array of errors in meters."""
    e = np.asarray(errors_m, dtype=np.float64)
    out = np.ones_like(e)
    free = e <= PENALTY_FREE_RADIUS_M
    out[free] = 0.0
    mid = (~free) & (e < PENALTY_MAX_RADIUS_M)
    if np.any(mid):
        num = 1.0 - np.exp(-BETA * (e[mid] - PENALTY_FREE_RADIUS_M))
        den = 1.0 - math.exp(-BETA * (PENALTY_MAX_RADIUS_M - PENALTY_FREE_RADIUS_M))
        out[mid] = num / den
    return out


def error_metrics(est_xy: np.ndarray, true_xy: np.ndarray) -> dict:
    """Error statistics + official penalty (mirrors localization_metrics)."""
    est_xy = np.asarray(est_xy, dtype=np.float64)
    true_xy = np.asarray(true_xy, dtype=np.float64)
    err = np.linalg.norm(est_xy - true_xy, axis=1)
    pen = penalty_array(err)
    return {
        "median_error_m": float(np.median(err)),
        "mean_error_m": float(err.mean()),
        "p90_error_m": float(np.percentile(err, 90)),
        "max_error_m": float(err.max()),
        "frac_within_5m": float((err <= 5.0).mean()),
        "frac_within_100m": float((err <= 100.0).mean()),
        "official_score_mean": float(pen.mean()),
    }


# ---------------------------------------------------------------------------
# Similarity precomputation
# ---------------------------------------------------------------------------

def precompute_topk(query_emb: np.ndarray, gallery_emb: np.ndarray,
                    k_max: int = TOP_K_MAX, chunk: int = 256):
    """Chunked Q x N cosine similarities -> top-k_max sims and indices.

    Embeddings are expected L2-normalized (extraction guarantees this).
    Returns (topk_sims (Q, k_max) float64, topk_idx (Q, k_max) int64).
    """
    q = np.asarray(query_emb, dtype=np.float64)
    g = np.asarray(gallery_emb, dtype=np.float64)
    n = g.shape[0]
    k = min(k_max, n)
    sims_out = np.empty((q.shape[0], k), dtype=np.float64)
    idx_out = np.empty((q.shape[0], k), dtype=np.int64)
    for i in range(0, q.shape[0], chunk):
        s = q[i:i + chunk] @ g.T  # (c, N)
        c = s.shape[0]
        if k < n:
            part = np.argpartition(-s, k - 1, axis=1)[:, :k]
            part_sims = np.take_along_axis(s, part, axis=1)
            order = np.argsort(-part_sims, axis=1)
            idx = np.take_along_axis(part, order, axis=1)
            vals = np.take_along_axis(part_sims, order, axis=1)
        else:
            order = np.argsort(-s, axis=1)
            idx = order
            vals = np.take_along_axis(s, order, axis=1)
        sims_out[i:i + c] = vals
        idx_out[i:i + c] = idx
    return sims_out, idx_out


# ---------------------------------------------------------------------------
# Read-out families. Each takes (topk_sims (Q,K), topk_idx (Q,K), gallery_pos
# (N,2), params) and returns est_xy (Q,2) in meters.
# ---------------------------------------------------------------------------

def _topk_pos(topk_idx, gallery_pos, k):
    return gallery_pos[topk_idx[:, :k]]  # (Q, k, 2)


def readout_top1(topk_sims, topk_idx, gallery_pos, params):
    return gallery_pos[topk_idx[:, 0]]


def readout_soft_centroid(topk_sims, topk_idx, gallery_pos, params):
    """Current read-out: softmax(sims/tau)-weighted mean of top-k positions."""
    k = int(params["k"]); tau = float(params["tau"])
    s = topk_sims[:, :k]
    w = np.exp((s - s.max(axis=1, keepdims=True)) / tau)
    w /= w.sum(axis=1, keepdims=True)
    pos = _topk_pos(topk_idx, gallery_pos, k)
    return (w[:, :, None] * pos).sum(axis=1)


def readout_uniform_topk(topk_sims, topk_idx, gallery_pos, params):
    k = int(params["k"])
    return _topk_pos(topk_idx, gallery_pos, k).mean(axis=1)


def readout_power(topk_sims, topk_idx, gallery_pos, params):
    """Weights proportional to (sim - kth_sim + eps)^p (shifted power)."""
    k = int(params["k"]); p = float(params["p"])
    s = topk_sims[:, :k]
    shifted = s - s[:, -1:] + 1e-12
    w = shifted ** p
    w /= w.sum(axis=1, keepdims=True)
    pos = _topk_pos(topk_idx, gallery_pos, k)
    return (w[:, :, None] * pos).sum(axis=1)


def readout_trimmed(topk_sims, topk_idx, gallery_pos, params):
    """Soft centroid, then drop top-k positions farther than radius from it."""
    k = int(params["k"]); tau = float(params["tau"]); radius = float(params["radius"])
    s = topk_sims[:, :k]
    w = np.exp((s - s.max(axis=1, keepdims=True)) / tau)
    w /= w.sum(axis=1, keepdims=True)
    pos = _topk_pos(topk_idx, gallery_pos, k)
    est = (w[:, :, None] * pos).sum(axis=1)
    d = np.linalg.norm(pos - est[:, None, :], axis=2)  # (Q, k)
    keep = d <= radius
    # never drop everything: always keep the top-1 position
    keep[:, 0] = True
    w2 = w * keep
    w2 /= w2.sum(axis=1, keepdims=True)
    return (w2[:, :, None] * pos).sum(axis=1)


def readout_geom_median(topk_sims, topk_idx, gallery_pos, params):
    """Weiszfeld geometric median of top-k positions, softmax-weighted."""
    k = int(params["k"]); tau = float(params["tau"])
    s = topk_sims[:, :k]
    w = np.exp((s - s.max(axis=1, keepdims=True)) / tau)
    w /= w.sum(axis=1, keepdims=True)
    pos = _topk_pos(topk_idx, gallery_pos, k)  # (Q, k, 2)
    est = (w[:, :, None] * pos).sum(axis=1)    # init at weighted mean
    for _ in range(50):
        d = np.linalg.norm(pos - est[:, None, :], axis=2)  # (Q, k)
        d = np.maximum(d, 1e-9)
        wj = w / d
        new_est = (wj[:, :, None] * pos).sum(axis=1) / wj.sum(axis=1, keepdims=True)
        if np.max(np.abs(new_est - est)) < 1e-9:
            est = new_est
            break
        est = new_est
    return est


def readout_consensus(topk_sims, topk_idx, gallery_pos, params):
    """Mode seeking: densest cluster among top-k, sim-weighted centroid of it."""
    k = int(params["k"]); radius = float(params["radius"])
    pos = _topk_pos(topk_idx, gallery_pos, k)  # (Q, k, 2)
    s = topk_sims[:, :k]
    q = pos.shape[0]
    est = np.empty((q, 2), dtype=np.float64)
    # pairwise distances within each query's top-k: (Q, k, k)
    d = np.linalg.norm(pos[:, :, None, :] - pos[:, None, :, :], axis=3)
    counts = (d <= radius).sum(axis=2)  # (Q, k) neighbors within radius
    # tie-break by similarity: among max-count positions pick the most similar
    best_count = counts.max(axis=1, keepdims=True)
    is_best = counts == best_count
    s_masked = np.where(is_best, s, -np.inf)
    anchor = s_masked.argmax(axis=1)  # (Q,)
    for i in range(q):
        a = anchor[i]
        members = d[i, a] <= radius
        w = np.exp((s[i, members] - s[i, members].max()) / 0.05)
        w /= w.sum()
        est[i] = (w[:, None] * pos[i, members]).sum(axis=0)
    return est


def readout_dist_decay(topk_sims, topk_idx, gallery_pos, params):
    """Softmax weights x Gaussian distance decay from the top-1 position."""
    k = int(params["k"]); tau = float(params["tau"]); sigma = float(params["sigma"])
    s = topk_sims[:, :k]
    w = np.exp((s - s.max(axis=1, keepdims=True)) / tau)
    pos = _topk_pos(topk_idx, gallery_pos, k)
    anchor = pos[:, 0:1, :]
    d = np.linalg.norm(pos - anchor, axis=2)
    w = w * np.exp(-0.5 * (d / sigma) ** 2)
    w /= w.sum(axis=1, keepdims=True)
    return (w[:, :, None] * pos).sum(axis=1)


READOUTS = {
    "top1": readout_top1,
    "soft_centroid": readout_soft_centroid,
    "uniform_topk": readout_uniform_topk,
    "power": readout_power,
    "trimmed": readout_trimmed,
    "geom_median": readout_geom_median,
    "consensus": readout_consensus,
    "dist_decay": readout_dist_decay,
}


# ---------------------------------------------------------------------------
# Diagnostics: oracle rank + ceilings
# ---------------------------------------------------------------------------

def oracle_diagnostics(topk_sims, topk_idx, gallery_pos, true_xy,
                       full_sims=None):
    """Rank of the true-nearest gallery position in the similarity ranking.

    For each query, find the gallery position nearest (in meters) to the true
    position, then find that position's rank (0-based) in the query's
    similarity-sorted gallery list. Small ranks => the embedding already
    surfaces the right neighborhood and the read-out is the bottleneck; large
    ranks => the embedding itself is the bottleneck.

    `full_sims` (Q, N) may be passed to compute exact ranks; otherwise ranks
    are computed within the precomputed top-K list (rank >= K reported as K).
    """
    true_xy = np.asarray(true_xy, dtype=np.float64)
    # nearest gallery position to each true xy (chunked to bound memory)
    nearest_idx = np.empty(true_xy.shape[0], dtype=np.int64)
    nearest_dist = np.empty(true_xy.shape[0], dtype=np.float64)
    for i in range(0, true_xy.shape[0], 256):
        t = true_xy[i:i + 256]
        d = np.linalg.norm(t[:, None, :] - gallery_pos[None, :, :], axis=2)
        j = d.argmin(axis=1)
        nearest_idx[i:i + 256] = j
        nearest_dist[i:i + 256] = d[np.arange(len(j)), j]

    q = topk_sims.shape[0]
    ranks = np.full(q, TOP_K_MAX, dtype=np.int64)
    # rank within precomputed top-K (exact if the position is in the list)
    for i in range(q):
        hit = np.nonzero(topk_idx[i] == nearest_idx[i])[0]
        if len(hit):
            ranks[i] = hit[0]
    if full_sims is not None:
        # exact rank over the full gallery
        for i in range(q):
            s = full_sims[i]
            ranks[i] = int((s > s[nearest_idx[i]]).sum())
    r = ranks.astype(np.float64)
    return {
        "oracle_rank_median": float(np.median(r)),
        "oracle_rank_mean": float(r.mean()),
        "oracle_rank_p90": float(np.percentile(r, 90)),
        "oracle_rank_frac_top1": float((r < 1).mean()),
        "oracle_rank_frac_top5": float((r < 5).mean()),
        "oracle_rank_frac_top10": float((r < 10).mean()),
        "oracle_rank_frac_top50": float((r < 50).mean()),
        "nearest_gallery_dist_median_m": float(np.median(nearest_dist)),
        "nearest_gallery_dist_mean_m": float(nearest_dist.mean()),
        "nearest_gallery_dist_p90_m": float(np.percentile(nearest_dist, 90)),
        "grid_floor_official_score_mean": float(penalty_array(nearest_dist).mean()),
    }


def ceiling_oracle_topk_centroid(gallery_pos, true_xy, ks=(1, 3, 5, 10, 20)):
    """Ceiling: centroid of the k gallery positions nearest to the true xy.

    This is what a *perfect* top-k set selector + uniform centroid read-out
    could achieve on this gallery grid. Any real read-out is bounded below by
    (worse than) the best of these numbers only if its top-k set is perfect.
    """
    true_xy = np.asarray(true_xy, dtype=np.float64)
    out = {}
    for k in ks:
        est = np.empty_like(true_xy)
        for i in range(0, true_xy.shape[0], 256):
            t = true_xy[i:i + 256]
            d = np.linalg.norm(t[:, None, :] - gallery_pos[None, :, :], axis=2)
            kk = min(k, d.shape[1])
            part = np.argpartition(d, kk - 1, axis=1)[:, :kk]
            est[i:i + 256] = gallery_pos[part].mean(axis=1)
        m = error_metrics(est, true_xy)
        out[f"oracle_top{int(k)}_centroid_official_score_mean"] = m["official_score_mean"]
        out[f"oracle_top{int(k)}_centroid_median_error_m"] = m["median_error_m"]
    return out


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def _sample_params(rng, family):
    """Sample a hyperparameter dict for a read-out family."""
    k = int(rng.integers(2, TOP_K_MAX + 1))
    if family == "top1":
        return {}
    if family == "soft_centroid":
        return {"k": k, "tau": float(10 ** rng.uniform(-2.3, 0.3))}
    if family == "uniform_topk":
        return {"k": k}
    if family == "power":
        return {"k": k, "p": float(rng.uniform(0.5, 8.0))}
    if family == "trimmed":
        return {"k": k, "tau": float(10 ** rng.uniform(-2.3, 0.3)),
                "radius": float(rng.uniform(20.0, 500.0))}
    if family == "geom_median":
        return {"k": k, "tau": float(10 ** rng.uniform(-2.3, 0.3))}
    if family == "consensus":
        return {"k": k, "radius": float(rng.uniform(20.0, 400.0))}
    if family == "dist_decay":
        return {"k": k, "tau": float(10 ** rng.uniform(-2.3, 0.3)),
                "sigma": float(10 ** rng.uniform(1.0, 2.7))}
    raise ValueError(family)


def _perturb(rng, family, params):
    """Local perturbation of a parameter dict (for refinement)."""
    out = dict(params)
    if "k" in out:
        out["k"] = int(np.clip(out["k"] + rng.integers(-8, 9), 2, TOP_K_MAX))
    for key, lo, hi, log in (("tau", 0.005, 2.0, True), ("p", 0.5, 8.0, False),
                             ("radius", 20.0, 500.0, False),
                             ("sigma", 10.0, 500.0, True)):
        if key in out:
            if log:
                out[key] = float(np.clip(out[key] * 10 ** rng.uniform(-0.3, 0.3), lo, hi))
            else:
                out[key] = float(np.clip(out[key] + rng.uniform(-0.15, 0.15) * (hi - lo), lo, hi))
    return out


def evaluate_candidate(family, params, topk_sims, topk_idx, gallery_pos, true_xy):
    est = READOUTS[family](topk_sims, topk_idx, gallery_pos, params)
    if not np.all(np.isfinite(est)):
        return None
    return error_metrics(est, true_xy)


def run_search(val_npz: Path, conf_npz: Path | None, out_path: Path,
               seed: int = 0, n_random: int = 400, n_refine: int = 200,
               top_report: int = 10):
    rng = np.random.default_rng(seed)
    val = np.load(val_npz)
    query_emb, gallery_emb = val["query_emb"], val["gallery_emb"]
    gallery_pos, true_xy = val["gallery_pos"], val["true_xy"]

    print(f"val queries: {query_emb.shape}, gallery: {gallery_emb.shape}")
    print("precomputing top-%d neighbor lists..." % TOP_K_MAX)
    topk_sims, topk_idx = precompute_topk(query_emb, gallery_emb, TOP_K_MAX)

    results = {"val_npz": str(val_npz), "seed": seed, "n_random": n_random,
               "n_refine": n_refine, "baselines": {}, "diagnostics": {},
               "candidates": [], "best": None, "confirmation": {}}

    # ----- fixed baselines -----
    baselines = [
        ("top1", {}),
        ("soft_centroid", {"k": 10, "tau": 0.05}),   # current default (configs/default.yaml eval.*)
        ("soft_centroid", {"k": 5, "tau": 0.07}),
        ("uniform_topk", {"k": 10}),
        ("uniform_topk", {"k": 5}),
    ]
    for family, params in baselines:
        m = evaluate_candidate(family, params, topk_sims, topk_idx, gallery_pos, true_xy)
        key = f"{family}({params})"
        results["baselines"][key] = m
        print(f"baseline {key:45s} official={m['official_score_mean']:.6f} "
              f"median={m['median_error_m']:.1f} m")

    # ----- diagnostics -----
    print("computing oracle-rank diagnostics + ceilings...")
    diag = oracle_diagnostics(topk_sims, topk_idx, gallery_pos, true_xy)
    diag.update(ceiling_oracle_topk_centroid(gallery_pos, true_xy))
    results["diagnostics"] = diag
    for k, v in diag.items():
        print(f"  {k}: {v}")

    # ----- random search -----
    families = [f for f in READOUTS if f != "top1"]
    print(f"random search: {n_random} candidates over {families}...")
    best = None  # (score, family, params, metrics)
    for i in range(n_random):
        family = families[int(rng.integers(0, len(families)))]
        params = _sample_params(rng, family)
        m = evaluate_candidate(family, params, topk_sims, topk_idx, gallery_pos, true_xy)
        if m is None:
            continue
        cand = {"family": family, "params": params, "val": m}
        results["candidates"].append(cand)
        if best is None or m["official_score_mean"] < best[0]:
            best = (m["official_score_mean"], family, params, m)
            print(f"  [{i}] new best {family}({params}) official={best[0]:.6f}")

    # ----- local refinement around the best -----
    if best is not None:
        print(f"local refinement: {n_refine} perturbations of {best[1]}({best[2]})...")
        cur_score, cur_family, cur_params, cur_m = best
        for i in range(n_refine):
            params = _perturb(rng, cur_family, cur_params)
            m = evaluate_candidate(cur_family, params, topk_sims, topk_idx,
                                   gallery_pos, true_xy)
            if m is None:
                continue
            cand = {"family": cur_family, "params": params, "val": m}
            results["candidates"].append(cand)
            if m["official_score_mean"] < cur_score:
                cur_score, cur_params, cur_m = m["official_score_mean"], params, m
                print(f"  [{i}] refined {cur_family}({cur_params}) official={cur_score:.6f}")
        best = (cur_score, cur_family, cur_params, cur_m)

    # ----- report top candidates -----
    results["candidates"].sort(key=lambda c: c["val"]["official_score_mean"])
    top = results["candidates"][:top_report]
    results["best"] = ({"family": best[1], "params": best[2], "val": best[3]}
                       if best else None)
    print("\ntop candidates (val split):")
    for c in top:
        print(f"  {c['family']}({c['params']}) official={c['val']['official_score_mean']:.6f} "
              f"median={c['val']['median_error_m']:.1f} m "
              f"frac100={c['val']['frac_within_100m']:.4f}")

    # ----- confirmation split (never seen by the search) -----
    if conf_npz is not None and Path(conf_npz).is_file() and best is not None:
        conf = np.load(conf_npz)
        cs, ci = precompute_topk(conf["query_emb"], conf["gallery_emb"], TOP_K_MAX)
        cpos, ctrue = conf["gallery_pos"], conf["true_xy"]
        print(f"\nconfirmation split ({cs.shape[0]} queries, held out from search):")
        for label, family, params in [
            ("baseline soft_centroid(k=10,tau=0.05)", "soft_centroid", {"k": 10, "tau": 0.05}),
            ("baseline top1", "top1", {}),
            ("best", best[1], best[2]),
        ]:
            m = evaluate_candidate(family, params, cs, ci, cpos, ctrue)
            results["confirmation"][label] = {"family": family, "params": params, "metrics": m}
            print(f"  {label:38s} official={m['official_score_mean']:.6f} "
                  f"median={m['median_error_m']:.1f} m frac100={m['frac_within_100m']:.4f}")
        # also re-score the top-5 val candidates on confirmation
        for c in top[:5]:
            m = evaluate_candidate(c["family"], c["params"], cs, ci, cpos, ctrue)
            key = f"top5:{c['family']}({c['params']})"
            results["confirmation"][key] = {"family": c["family"], "params": c["params"],
                                             "metrics": m}
            print(f"  {key[:60]:60s} official={m['official_score_mean']:.6f} "
                  f"median={m['median_error_m']:.1f} m")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"\nsaved: {out_path}")
    return results


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--val", required=True, help="frozen val .npz")
    p.add_argument("--conf", default=None, help="frozen confirmation .npz (optional)")
    p.add_argument("--out", required=True, help="output JSON path")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-random", type=int, default=400)
    p.add_argument("--n-refine", type=int, default=200)
    args = p.parse_args()
    run_search(Path(args.val), Path(args.conf) if args.conf else None,
               Path(args.out), seed=args.seed,
               n_random=args.n_random, n_refine=args.n_refine)


if __name__ == "__main__":
    main()
