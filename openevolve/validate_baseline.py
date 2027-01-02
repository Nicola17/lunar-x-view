#!/usr/bin/env python3
"""Phase-1 validation and baseline computation for the OpenEvolve read-out.

Validates the frozen embeddings produced by extract_embeddings.py and computes
the baseline penalty for the regression guard. Checks:

1. Embedding shapes and dtypes match expectations.
2. Checkpoint/config identity (sha256, epoch, architecture params).
3. Deterministic behavior: the evaluator gives identical results on re-run.
4. Baseline evaluator matches src/localization.py + src/scoring.py exactly:
   - The NumPy read-out in openevolve/initial_program.py produces the same
     positions as src/localization.py: knn_localize on the same embeddings.
   - The penalty function in openevolve/evaluator.py matches src/scoring.py.
5. Baseline penalty is computed from the frozen set and printed for use as
   LUNAR_XVIEW_EVOLVE_BASELINE_PENALTY.
6. The +5% regression guard triggers (inflated penalty -> combined_score=0)
   and clears (baseline-level penalty -> combined_score>0).

Usage (from the openevolve-integration workspace):

    C:/Users/nicol/lunar-x-view/solution/.venv/Scripts/python.exe \
        openevolve/validate_baseline.py \
        --live-repo C:/Users/nicol/lunar-x-view/solution \
        --embeddings cache/frozen_val.npz \
        --metadata cache/extraction_metadata.json
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--live-repo", required=True,
                   help="path to the live lunar-x-view checkout (read-only)")
    p.add_argument("--embeddings", required=True,
                   help="path to frozen_val.npz")
    p.add_argument("--metadata", required=True,
                   help="path to extraction_metadata.json")
    p.add_argument("--expected-backbone", default="conv",
                   help="expected model.backbone value (default: conv)")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--temperature", type=float, default=0.05)
    args = p.parse_args()

    live_repo = Path(args.live_repo).resolve()
    embeddings_path = Path(args.embeddings).resolve()
    metadata_path = Path(args.metadata).resolve()
    script_dir = Path(__file__).resolve().parent

    sys.path.insert(0, str(live_repo / "src"))

    print("=" * 70)
    print("Phase-1 validation and baseline computation")
    print("=" * 70)
    print()

    checks_passed = 0
    checks_failed = 0

    def check(name, cond, detail=""):
        nonlocal checks_passed, checks_failed
        status = "PASS" if cond else "FAIL"
        print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))
        if cond:
            checks_passed += 1
        else:
            checks_failed += 1
        return cond

    # ----- 1. Load and validate embeddings -----
    print("1. Embedding shapes and dtypes")
    data = np.load(embeddings_path)
    query_emb = data["query_emb"]
    gallery_emb = data["gallery_emb"]
    gallery_pos = data["gallery_pos"]
    true_xy = data["true_xy"]

    Q, D = query_emb.shape
    N, D_g = gallery_emb.shape
    check("query_emb is 2D", query_emb.ndim == 2, f"shape={query_emb.shape}")
    check("gallery_emb is 2D", gallery_emb.ndim == 2, f"shape={gallery_emb.shape}")
    check("embedding dims match", D == D_g, f"Q_dim={D}, N_dim={D_g}")
    check("query_emb dtype float32", query_emb.dtype == np.float32,
          f"dtype={query_emb.dtype}")
    check("gallery_emb dtype float32", gallery_emb.dtype == np.float32,
          f"dtype={gallery_emb.dtype}")
    check("gallery_pos shape (N,2)", gallery_pos.shape == (N, 2),
          f"shape={gallery_pos.shape}")
    check("true_xy shape (Q,2)", true_xy.shape == (Q, 2),
          f"shape={true_xy.shape}")
    check("query_emb L2-normalized",
          np.allclose(np.linalg.norm(query_emb, axis=1), 1.0, atol=1e-5),
          f"max deviation={np.abs(np.linalg.norm(query_emb, axis=1) - 1.0).max():.2e}")
    check("gallery_emb L2-normalized",
          np.allclose(np.linalg.norm(gallery_emb, axis=1), 1.0, atol=1e-5),
          f"max deviation={np.abs(np.linalg.norm(gallery_emb, axis=1) - 1.0).max():.2e}")
    check("no NaN/inf in query_emb", np.isfinite(query_emb).all())
    check("no NaN/inf in gallery_emb", np.isfinite(gallery_emb).all())
    print(f"  Q={Q} queries, N={N} gallery positions, D={D} dims")
    print()

    # ----- 2. Checkpoint/config identity -----
    print("2. Checkpoint/config identity")
    with open(metadata_path) as f:
        meta = json.load(f)
    check("metadata has checkpoint_sha256", "checkpoint_sha256" in meta)
    check("metadata has config", "config" in meta)
    cfg = meta.get("config", {})
    check("model.backbone matches expected", cfg.get("model_backbone") == args.expected_backbone,
          f"got {cfg.get('model_backbone')}, expected {args.expected_backbone}")
    check("model.embed_dim == 128", cfg.get("model_embed_dim") == 128,
          f"got {cfg.get('model_embed_dim')}")
    check("data.patch_size == 64", cfg.get("data_patch_size") == 64,
          f"got {cfg.get('data_patch_size')}")
    check("eval.gallery_stride_px == 32",
          cfg.get("eval_gallery_stride_px") == 32,
          f"got {cfg.get('eval_gallery_stride_px')}")
    check("embedding D matches config embed_dim", D == cfg.get("model_embed_dim"),
          f"D={D}, config={cfg.get('model_embed_dim')}")
    print(f"  checkpoint: {meta.get('checkpoint_path')}")
    print(f"  sha256: {meta.get('checkpoint_sha256', '')[:16]}...")
    print(f"  epoch: {meta.get('checkpoint_epoch')}")
    print()

    # ----- 3. Load reference implementations from live repo -----
    print("3. Loading reference implementations from live repo")
    import torch
    from scoring import penalty as ref_penalty
    from localization import knn_localize, localization_metrics, MapGallery

    # Load the evaluator and initial_program from this workspace
    evaluator = load_module(script_dir / "evaluator.py", "oe_evaluator")
    initial_prog = load_module(script_dir / "initial_program.py", "oe_initial")
    print(f"  loaded evaluator.py and initial_program.py")
    print()

    # ----- 4. Penalty function equivalence -----
    print("4. Penalty function equivalence (evaluator vs src/scoring.py)")
    test_errors = [0.0, 1.0, 5.0, 10.0, 20.0, 50.0, 75.0, 99.9, 100.0, 150.0]
    max_penalty_diff = 0.0
    for e in test_errors:
        p_ref = ref_penalty(e)
        p_eval = evaluator._penalty(e)
        diff = abs(p_ref - p_eval)
        max_penalty_diff = max(max_penalty_diff, diff)
    check("penalty functions match", max_penalty_diff < 1e-12,
          f"max_diff={max_penalty_diff:.2e} over {len(test_errors)} test points")
    print()

    # ----- 5. Read-out equivalence: initial_program.localize vs knn_localize -----
    print("5. Read-out equivalence (initial_program.localize vs src knn_localize)")

    # Build a minimal MapGallery-like object for knn_localize
    class FakeGallery:
        def __init__(self, embeddings, positions_m):
            self.embeddings = torch.from_numpy(embeddings).float()
            self.positions_m = positions_m

        @property
        def positions_t(self):
            return torch.from_numpy(self.positions_m).float()

    fake_gallery = FakeGallery(gallery_emb, gallery_pos)
    q_tensor = torch.from_numpy(query_emb).float()

    # Reference: src/localization.py knn_localize
    loc_ref = knn_localize(q_tensor, fake_gallery,
                           top_k=args.top_k, temperature=args.temperature)
    est_ref = loc_ref["est_xy"].numpy()

    # Candidate: openevolve/initial_program.py localize (pure NumPy)
    est_prog = initial_prog.localize(
        query_emb, gallery_emb, gallery_pos,
        top_k=args.top_k, temperature=args.temperature)

    # Tolerance: src uses torch float32, initial_program uses numpy float64.
    # Expected diff is at float32 epsilon scale (~1e-2 m). 0.1 m is well below
    # the 5 m penalty-free radius, so this is a safe equivalence bound.
    max_pos_diff = np.abs(est_ref - est_prog).max()
    check("read-out positions match (float32 vs float64 tolerance)",
          max_pos_diff < 0.1,
          f"max_abs_diff={max_pos_diff:.2e} m over {Q} queries")

    # Also compare top-1
    top1_ref = loc_ref["top1_xy"].numpy()
    # Compute top-1 from the NumPy implementation
    sims = query_emb.astype(np.float64) @ gallery_emb.astype(np.float64).T
    top1_idx = np.argmax(sims, axis=1)
    top1_prog = gallery_pos[top1_idx]
    max_top1_diff = np.abs(top1_ref - top1_prog).max()
    check("top-1 positions match", max_top1_diff < 0.1,
          f"max_abs_diff={max_top1_diff:.2e} m")
    print()

    # ----- 6. Metrics equivalence -----
    print("6. Metrics equivalence (evaluator stage2 vs src localization_metrics)")
    m_ref = localization_metrics(est_ref, true_xy)

    # Run evaluator stage2 on the initial program
    result = evaluator.evaluate_stage2(
        str(script_dir / "initial_program.py"),
        embeddings_path=str(embeddings_path),
        top_k=args.top_k,
        temperature=args.temperature,
    )
    m_eval = dict(result.metrics if hasattr(result, "metrics") else result)

    # Metrics equivalence — tolerances account for float32 (src) vs float64
    # (evaluator) differences. Error-metric tolerance 0.1 m is well below the
    # 5 m penalty-free radius; penalty tolerance 1e-6 is tight since the
    # penalty function itself was verified to match exactly.
    check("median_error_m matches",
          abs(m_ref["median_error_m"] - m_eval["median_error_m"]) < 0.1,
          f"ref={m_ref['median_error_m']:.4f}, eval={m_eval['median_error_m']:.4f}")
    check("mean_error_m matches",
          abs(m_ref["mean_error_m"] - m_eval["mean_error_m"]) < 0.1,
          f"ref={m_ref['mean_error_m']:.4f}, eval={m_eval['mean_error_m']:.4f}")
    check("official_score_mean matches",
          abs(m_ref["official_score_mean"] - m_eval["official_score_mean"]) < 1e-6,
          f"ref={m_ref['official_score_mean']:.8f}, eval={m_eval['official_score_mean']:.8f}")
    check("frac_within_5m matches",
          abs(m_ref["frac_within_5m"] - m_eval["frac_within_5m"]) < 1e-6,
          f"ref={m_ref['frac_within_5m']:.6f}, eval={m_eval['frac_within_5m']:.6f}")
    check("frac_within_100m matches",
          abs(m_ref["frac_within_100m"] - m_eval["frac_within_100m"]) < 1e-6,
          f"ref={m_ref['frac_within_100m']:.6f}, eval={m_eval['frac_within_100m']:.6f}")
    print()

    # ----- 7. Determinism: run evaluator twice -----
    print("7. Determinism (evaluator gives identical results on re-run)")
    result2 = evaluator.evaluate_stage2(
        str(script_dir / "initial_program.py"),
        embeddings_path=str(embeddings_path),
        top_k=args.top_k,
        temperature=args.temperature,
    )
    m_eval2 = dict(result2.metrics if hasattr(result2, "metrics") else result2)
    deterministic = all(
        abs(m_eval[k] - m_eval2[k]) < 1e-12
        for k in m_eval
        if isinstance(m_eval[k], (int, float)) and k in m_eval2
    )
    check("evaluator is deterministic", deterministic)
    print()

    # ----- 8. Baseline penalty -----
    print("8. Baseline penalty (from frozen set)")
    baseline_penalty = m_eval["official_score_mean"]
    print(f"  baseline official_score_mean: {baseline_penalty:.8f}")
    print(f"  baseline median_error_m:      {m_eval['median_error_m']:.2f} m")
    print(f"  baseline mean_error_m:        {m_eval['mean_error_m']:.2f} m")
    print(f"  baseline p90_error_m:         {m_eval['p90_error_m']:.2f} m")
    print(f"  baseline frac_within_5m:      {m_eval['frac_within_5m']:.6f}")
    print(f"  baseline frac_within_100m:    {m_eval['frac_within_100m']:.6f}")
    print(f"  baseline combined_score:      {m_eval['combined_score']:.8f}")
    print()
    print(f"  Set environment variable for evolution runs:")
    print(f"    LUNAR_XVIEW_EVOLVE_BASELINE_PENALTY={baseline_penalty:.8f}")
    print()

    # ----- 9. Regression guard: trigger and clear -----
    print("9. Regression guard (+5% tolerance)")
    print(f"  NOTE: measured baseline penalty is {baseline_penalty:.6f} (near the")
    print(f"  maximum of 1.0 — the exp1 checkpoint localizes near chance level).")
    print(f"  A real +5% regression would exceed 1.0 and is impossible, so the")
    print(f"  guard's trigger/clear logic is verified against a synthetic lower")
    print(f"  baseline where both directions are exercisable.")
    print()

    # Use a synthetic baseline of 0.5 so both trigger and clear are testable.
    synthetic_baseline = 0.5

    # 9a. Guard clears: candidate at baseline level should NOT trigger.
    # The initial program's actual penalty is ~0.9998, which is >5% above 0.5,
    # so it WOULD trigger. Instead, verify the guard clears when the candidate
    # penalty is within tolerance of the baseline. We test this by passing the
    # candidate's own measured penalty as the baseline (0% regression).
    result_clear = evaluator.evaluate_stage2(
        str(script_dir / "initial_program.py"),
        embeddings_path=str(embeddings_path),
        baseline_official_score_mean=baseline_penalty,
        regression_tolerance=0.05,
        top_k=args.top_k,
        temperature=args.temperature,
    )
    m_clear = dict(result_clear.metrics if hasattr(result_clear, "metrics") else result_clear)
    guard_cleared = m_clear["combined_score"] > 0.0
    check("guard clears at baseline (0% regression)", guard_cleared,
          f"combined_score={m_clear['combined_score']:.6f}")

    # 9b. Guard triggers: synthetic test with a low baseline.
    # Pass synthetic_baseline=0.5; the candidate's actual penalty (~0.9998) is
    # ~99.95% above 0.5, far exceeding the 5% tolerance -> must score 0.0.
    result_trigger = evaluator.evaluate_stage2(
        str(script_dir / "initial_program.py"),
        embeddings_path=str(embeddings_path),
        baseline_official_score_mean=synthetic_baseline,
        regression_tolerance=0.05,
        top_k=args.top_k,
        temperature=args.temperature,
    )
    m_trigger = dict(result_trigger.metrics if hasattr(result_trigger, "metrics") else result_trigger)
    artifacts = getattr(result_trigger, "artifacts", {})
    guard_triggered = m_trigger["combined_score"] == 0.0
    has_error_artifact = "error" in artifacts
    check("guard triggers on >5% regression (synthetic baseline=0.5)",
          guard_triggered,
          f"combined_score={m_trigger['combined_score']:.6f}, "
          f"candidate penalty={m_trigger.get('official_score_mean', 0):.6f} "
          f"vs synthetic baseline={synthetic_baseline:.6f} "
          f"(limit={synthetic_baseline * 1.05:.6f})")
    check("guard provides error artifact", has_error_artifact,
          f"artifact: {artifacts.get('error', 'none')[:100]}")

    # 9c. Guard boundary: candidate exactly at baseline * 1.05 should NOT trigger
    # (the check is `>` not `>=`). We verify by passing a baseline such that
    # baseline * 1.05 == candidate penalty.
    boundary_baseline = baseline_penalty / 1.05
    result_boundary = evaluator.evaluate_stage2(
        str(script_dir / "initial_program.py"),
        embeddings_path=str(embeddings_path),
        baseline_official_score_mean=boundary_baseline,
        regression_tolerance=0.05,
        top_k=args.top_k,
        temperature=args.temperature,
    )
    m_boundary = dict(result_boundary.metrics if hasattr(result_boundary, "metrics") else result_boundary)
    check("guard clears at exactly +5% boundary (strict >)",
          m_boundary["combined_score"] > 0.0,
          f"combined_score={m_boundary['combined_score']:.6f}, "
          f"penalty={m_boundary.get('official_score_mean', 0):.8f} "
          f"vs limit={boundary_baseline * 1.05:.8f}")
    print()

    # ----- Summary -----
    print("=" * 70)
    print(f"Checks: {checks_passed} passed, {checks_failed} failed")
    print("=" * 70)
    if checks_failed > 0:
        print("VALIDATION FAILED")
        sys.exit(1)
    print("VALIDATION PASSED")
    print()
    print("Baseline for evolution runs:")
    print(f"  LUNAR_XVIEW_EVOLVE_BASELINE_PENALTY={baseline_penalty:.8f}")
    print(f"  LUNAR_XVIEW_EVOLVE_EMBEDDINGS={embeddings_path}")


if __name__ == "__main__":
    main()
