"""Evaluator stub for the lunar-x-view OpenEvolve read-out evolution.

Implements the contract proposed in docs/openevolve-integration.md:

- ``evaluate_stage1`` (static screen, no data needed): the candidate file
  must parse, define ``localize()`` with the required signature, and pass a
  seeded synthetic smoke run producing a finite (Q, 2) output. Failures
  score ``combined_score`` 0.0 and return the error as an artifact (artifact
  feedback reaches the next LLM prompt when ``prompt.include_artifacts``
  is on).
- ``evaluate_stage2`` (frozen-embedding score): runs the candidate read-out
  against frozen query/gallery embeddings precomputed once from a reference
  checkpoint (NOT committed to git) and scores the returned positions with
  the official challenge penalty. Every metric is recomputed from the
  returned positions — candidate-reported values are never trusted (cf.
  algorithmicsuperintelligence/openevolve#514).
- ``evaluate``: stage 1, then stage 2 (the entry point OpenEvolve calls when
  ``evaluator.cascade_evaluation`` is off, as in openevolve/config.yaml).

Stage 2 setup (phase 1, not part of this PR): provide a .npz with keys
``query_emb``, ``gallery_emb``, ``gallery_pos``, ``true_xy`` via
``evaluator.evaluator_args.embeddings_path``, the CLI ``--evaluator-args``
JSON, or the ``LUNAR_XVIEW_EVOLVE_EMBEDDINGS`` env var. Without it, stage 2
returns ``combined_score`` 0.0 with a setup artifact. Store the .npz under
``cache/`` (gitignored) — never commit it.

Regression guard: if ``baseline_official_score_mean`` is given (parameter,
or ``LUNAR_XVIEW_EVOLVE_BASELINE_PENALTY`` env var), a candidate whose mean
official penalty regresses by more than ``regression_tolerance`` (default
5%) relative to the baseline scores ``combined_score`` 0.0.
"""

import ast
import importlib.util
import inspect
import os
import traceback
from pathlib import Path

import numpy as np

try:
    from openevolve.evaluation_result import EvaluationResult
except ImportError:  # allows static validation without openevolve installed
    EvaluationResult = None


class _FallbackResult(dict):
    """Plain-dict stand-in for EvaluationResult when openevolve is absent.

    Still a dict (metrics), but carries .metrics/.artifacts so static checks
    can inspect artifacts exactly like the real EvaluationResult.
    """

    def __init__(self, metrics, artifacts=None):
        super().__init__(metrics)
        self.metrics = dict(metrics)
        self.artifacts = dict(artifacts or {})

REQUIRED_PARAMS = ["query_emb", "gallery_emb", "gallery_pos", "top_k", "temperature"]

# Official challenge penalty constants (mirror src/scoring.py; keep in sync).
PENALTY_FREE_RADIUS_M = 5.0
PENALTY_MAX_RADIUS_M = 100.0
BETA = float(np.log(100) / 160)


def _result(metrics, artifacts=None):
    """EvaluationResult when openevolve is installed, else a dict stand-in."""
    if EvaluationResult is not None:
        return EvaluationResult(metrics=metrics, artifacts=artifacts or {})
    return _FallbackResult(metrics, artifacts)


def _metrics_of(result):
    return dict(result.metrics if hasattr(result, "metrics") else result)


def _penalty(error_m):
    """Official gated exponential penalty for one error in meters (0..1)."""
    if error_m <= PENALTY_FREE_RADIUS_M:
        return 0.0
    if error_m >= PENALTY_MAX_RADIUS_M:
        return 1.0
    num = 1.0 - np.exp(-BETA * (error_m - PENALTY_FREE_RADIUS_M))
    den = 1.0 - np.exp(-BETA * (PENALTY_MAX_RADIUS_M - PENALTY_FREE_RADIUS_M))
    return float(num / den)


def _load_module(program_path):
    spec = importlib.util.spec_from_file_location("candidate_program", program_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synthetic_smoke(localize):
    """Seeded synthetic run: checks output shape, finiteness, sanity."""
    rng = np.random.default_rng(0)
    n_gallery, dim, n_query = 64, 8, 16
    gallery_emb = rng.normal(size=(n_gallery, dim))
    gallery_emb /= np.linalg.norm(gallery_emb, axis=1, keepdims=True)
    gallery_pos = rng.uniform(0, 1000, size=(n_gallery, 2))
    query_emb = gallery_emb[:n_query] + 0.01 * rng.normal(size=(n_query, dim))
    query_emb /= np.linalg.norm(query_emb, axis=1, keepdims=True)
    est = np.asarray(
        localize(query_emb, gallery_emb, gallery_pos, top_k=5, temperature=0.05),
        dtype=np.float64)
    if est.shape != (n_query, 2):
        raise ValueError(f"expected output shape ({n_query}, 2), got {est.shape}")
    if not np.isfinite(est).all():
        raise ValueError("output contains NaN or inf")
    return est


def evaluate_stage1(program_path):
    """Static screen: parse, signature check, synthetic smoke run."""
    try:
        source = Path(program_path).read_text()
        ast.parse(source)
    except Exception as e:
        return _result(
            {"combined_score": 0.0, "stage1_passed": 0.0},
            {"error": f"stage1 parse failed: {e}"})
    try:
        module = _load_module(program_path)
        localize = getattr(module, "localize", None)
        if localize is None:
            raise AttributeError("program does not define localize()")
        params = list(inspect.signature(localize).parameters)
        missing = [p for p in REQUIRED_PARAMS if p not in params]
        if missing:
            raise TypeError(f"localize() missing required parameters: {missing}")
        _synthetic_smoke(localize)
    except Exception as e:
        return _result(
            {"combined_score": 0.0, "stage1_passed": 0.0},
            {"error": f"stage1 failed: {type(e).__name__}: {e}",
             "traceback": traceback.format_exc()})
    return _result({"combined_score": 1.0, "stage1_passed": 1.0})


def evaluate_stage2(program_path, embeddings_path=None,
                    baseline_official_score_mean=None,
                    regression_tolerance=0.05, top_k=10, temperature=0.05):
    """Score the candidate read-out against frozen embeddings."""
    embeddings_path = (embeddings_path
                       or os.environ.get("LUNAR_XVIEW_EVOLVE_EMBEDDINGS", ""))
    if not embeddings_path or not Path(embeddings_path).is_file():
        return _result(
            {"combined_score": 0.0, "stage2_passed": 0.0},
            {"error": "stage2 not configured: provide a frozen-embeddings .npz "
                      "(keys: query_emb, gallery_emb, gallery_pos, true_xy) via "
                      "evaluator_args.embeddings_path, --evaluator-args, or "
                      "LUNAR_XVIEW_EVOLVE_EMBEDDINGS; see "
                      "docs/openevolve-integration.md (phase 1 setup)"})
    if baseline_official_score_mean is None:
        env_baseline = os.environ.get("LUNAR_XVIEW_EVOLVE_BASELINE_PENALTY", "")
        baseline_official_score_mean = float(env_baseline) if env_baseline else None

    try:
        data = np.load(embeddings_path)
        query_emb, gallery_emb = data["query_emb"], data["gallery_emb"]
        gallery_pos, true_xy = data["gallery_pos"], data["true_xy"]
        module = _load_module(program_path)
        est = np.asarray(
            module.localize(query_emb, gallery_emb, gallery_pos,
                            top_k=top_k, temperature=temperature),
            dtype=np.float64)
        if est.shape != true_xy.shape:
            raise ValueError(f"expected output shape {true_xy.shape}, got {est.shape}")
        if not np.isfinite(est).all():
            raise ValueError("output contains NaN or inf")
    except Exception as e:
        return _result(
            {"combined_score": 0.0, "stage2_passed": 0.0},
            {"error": f"stage2 failed: {type(e).__name__}: {e}",
             "traceback": traceback.format_exc()})

    errors = np.linalg.norm(est - true_xy, axis=1)
    penalties = np.array([_penalty(float(e)) for e in errors])
    mean_penalty = float(penalties.mean())
    metrics = {
        "median_error_m": float(np.median(errors)),
        "mean_error_m": float(errors.mean()),
        "p90_error_m": float(np.percentile(errors, 90)),
        "frac_within_5m": float((errors <= PENALTY_FREE_RADIUS_M).mean()),
        "frac_within_100m": float((errors <= PENALTY_MAX_RADIUS_M).mean()),
        "official_score_mean": mean_penalty,
        "combined_score": 1.0 - mean_penalty,  # higher is better, in [0, 1]
        "stage2_passed": 1.0,
    }
    artifacts = {}
    if baseline_official_score_mean is not None:
        metrics["baseline_official_score_mean"] = float(baseline_official_score_mean)
        limit = float(baseline_official_score_mean) * (1.0 + float(regression_tolerance))
        if mean_penalty > limit:
            metrics["combined_score"] = 0.0
            artifacts["error"] = (
                f"regression guard: mean penalty {mean_penalty:.4f} exceeds baseline "
                f"{float(baseline_official_score_mean):.4f} by more than "
                f"{float(regression_tolerance):.0%}")
    return _result(metrics, artifacts)


def evaluate(program_path, embeddings_path=None, baseline_official_score_mean=None,
             regression_tolerance=0.05, top_k=10, temperature=0.05):
    """Full evaluation: stage 1 screen, then stage 2 frozen-embedding score.

    Extra keyword arguments are forwarded from ``evaluator.evaluator_args``
    (OpenEvolve inspects this signature and fails fast on unknown keys).
    """
    stage1 = evaluate_stage1(program_path)
    metrics = _metrics_of(stage1)
    if metrics.get("combined_score", 0.0) < 1.0:
        return stage1
    stage2 = evaluate_stage2(
        program_path, embeddings_path=embeddings_path,
        baseline_official_score_mean=baseline_official_score_mean,
        regression_tolerance=regression_tolerance,
        top_k=top_k, temperature=temperature)
    metrics.update(_metrics_of(stage2))
    artifacts = {}
    for r in (stage1, stage2):
        a = getattr(r, "artifacts", None)
        if a:
            artifacts.update(a)
    return _result(metrics, artifacts)
