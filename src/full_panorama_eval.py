"""
Full-panorama final-challenge evaluation matrix.

Designed to isolate **input resolution** and **read-out** effects on real
full-panorama localization performance, close to the final ESA challenge
setup, beyond the subsampled fast-iteration data.

Evaluation matrix axes
----------------------
1. **Input resolution** (panorama cache):
   - ``200x81``  : anisotropic 4:1 subsample (1.8°/px horizontal, 0.45°/px vertical)
   - ``800x81``  : isotropic ~8.7x reduction (0.45°/px both axes, 4x horizontal detail)
   - ``full``    : native 6965x706 (0.0517°/px) — **available** at the Synology
     data root (10,808 train + 10,000 test files, verified 2027-01-02).
     Existing checkpoints require fixed input sizes and cannot consume full-res
     directly; the full-res originals serve as ground truth for cache
     validation and as source material for generating new caches.

2. **Gallery stride** (map-patch grid spacing):
   - ``32 px`` (160 m) : current default, 5,856 positions over the train map
   - ``8 px``  (40 m)  : final-challenge target, ~93,120 positions (16x compute)
   Grid-ceiling numbers from docs/project-notes.md §16 are reported alongside
   to distinguish grid-limited from matcher-limited performance.

3. **Checkpoint** (model):
   - ``exp1-infonce`` best-epoch=12       : stable ConvEncoder baseline
   - ``exp4-resnet18-infonce`` best-epoch=06 : unstable-but-strong ResNet18 challenger
   - ``exp5-resnet18-infonce-800x81`` best-epoch=11 : 800x81 resolution variant

4. **Read-out** (position estimation from kNN):
   - soft top-k centroid (softmax-weighted, sub-grid precision)
   - top-1 argmax (plain nearest gallery center)
   Both are always reported; they are separate concerns from the grid stride.

Metrics per cell: official score (mean penalty + sum), median/mean/p90 error
in meters, fraction within 5 m and 100 m, recall@1/5/10 (pair retrieval),
mean top-1 gallery similarity, gallery position count, query count.

Stride-8 grid error and gallery behavior are treated as **separate concerns**:
the grid ceiling (perfect-matcher argmax error on a given stride) is computed
analytically and reported next to each cell's actual metrics.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from localization import MapGallery, knn_localize, localization_metrics
from scoring import penalty, PENALTY_FREE_RADIUS_M, PENALTY_MAX_RADIUS_M
from triplet_module import health_metrics, retrieval_metrics

# ---------------------------------------------------------------------------
# Grid ceiling: perfect-matcher argmax error on a square grid of a given stride
# (from docs/project-notes.md §16, recomputed here for arbitrary map/stride).
# ---------------------------------------------------------------------------


def grid_ceiling_metrics(map_width_m: float, map_height_m: float,
                         stride_m: float, patch_size_m: float) -> dict:
    """Perfect-matcher argmax ceiling for a square gallery grid.

    For a query at a uniformly random map position, the nearest grid center
    is at most ``stride_m / sqrt(2)`` away (half-diagonal of a grid cell).
    We compute the exact distribution by sampling the cell offsets.

    Args:
        map_width_m, map_height_m: usable map extent in meters
        stride_m: grid spacing in meters
        patch_size_m: gallery patch width in meters (centers stay half a
            patch from the edges)

    Returns dict with max/mean/median error, frac within 5m/100m, mean penalty.
    """
    half = patch_size_m / 2.0
    usable_w = max(0.0, map_width_m - 2 * half)
    usable_h = max(0.0, map_height_m - 2 * half)
    if usable_w <= 0 or usable_h <= 0 or stride_m <= 0:
        return {"error": "degenerate geometry"}

    # Sample offset within one grid cell (uniform), compute distance to nearest center
    rng = np.random.default_rng(0)
    n_samples = 100_000
    ox = rng.uniform(-stride_m / 2, stride_m / 2, n_samples)
    oy = rng.uniform(-stride_m / 2, stride_m / 2, n_samples)
    dist = np.sqrt(ox ** 2 + oy ** 2)
    penalties = np.array([penalty(float(d)) for d in dist])

    return {
        "stride_m": stride_m,
        "max_error_m": float(stride_m / np.sqrt(2)),
        "mean_error_m": float(dist.mean()),
        "median_error_m": float(np.median(dist)),
        "frac_within_5m": float((dist <= PENALTY_FREE_RADIUS_M).mean()),
        "frac_within_100m": float((dist <= PENALTY_MAX_RADIUS_M).mean()),
        "mean_penalty": float(penalties.mean()),
        "positions_estimate": int((usable_w / stride_m) * (usable_h / stride_m)),
    }


# ---------------------------------------------------------------------------
# Evaluation cell: one (checkpoint, pano_cache, gallery_stride) combination
# ---------------------------------------------------------------------------


@dataclass
class EvalCell:
    """One cell of the evaluation matrix."""
    name: str
    checkpoint_path: str
    config_paths: list
    pano_dirname: str
    gallery_stride_px: int
    description: str = ""
    # filled during evaluation:
    metrics: dict = field(default_factory=dict)
    grid_ceiling: dict = field(default_factory=dict)
    runtime_s: float = 0.0
    status: str = "pending"  # pending | ok | blocked | error
    error_message: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "checkpoint_path": self.checkpoint_path,
            "config_paths": self.config_paths,
            "pano_dirname": self.pano_dirname,
            "gallery_stride_px": self.gallery_stride_px,
            "description": self.description,
            "metrics": self.metrics,
            "grid_ceiling": self.grid_ceiling,
            "runtime_s": self.runtime_s,
            "status": self.status,
            "error_message": self.error_message,
        }


@dataclass
class EvalMatrix:
    """The full evaluation matrix: a list of cells + shared settings."""
    cells: list = field(default_factory=list)
    top_k: int = 10
    temperature: float = 0.05
    batch_size: int = 64
    subset_val: int = 0
    seed: int = 42
    patch_size: int = 64
    results_dir: str = ""

    def to_dict(self) -> dict:
        return {
            "top_k": self.top_k,
            "temperature": self.temperature,
            "batch_size": self.batch_size,
            "subset_val": self.subset_val,
            "seed": self.seed,
            "patch_size": self.patch_size,
            "cells": [c.to_dict() for c in self.cells],
        }


# ---------------------------------------------------------------------------
# Matrix definition from config
# ---------------------------------------------------------------------------

# Checkpoint registry: maps a short name to (checkpoint path, config paths, pano cache)
# Paths are relative to the read-only source checkout unless absolute.
CHECKPOINT_REGISTRY = {
    "exp1-infonce": {
        "checkpoint": "checkpoints/exp1-infonce/best-epoch=12.ckpt",
        "configs": ["configs/default.yaml"],
        "pano_dirname": "panoramas_200x81",
        "description": "Stable baseline: ConvEncoder + InfoNCE, 200x81 panos, best epoch 12",
    },
    "exp4-resnet18-infonce": {
        "checkpoint": "checkpoints/exp4-resnet18-infonce/best-epoch=06.ckpt",
        "configs": ["configs/default.yaml", "configs/exp4_resnet18_infonce.yaml"],
        "pano_dirname": "panoramas_200x81",
        "description": "Unstable-but-strong challenger: ResNet18 ImageNet + InfoNCE, 200x81, best epoch 06",
    },
    "exp5-resnet18-infonce-800x81": {
        "checkpoint": "checkpoints/exp5-resnet18-infonce-800x81/best-epoch=11.ckpt",
        "configs": ["configs/default.yaml", "configs/exp5_resnet18_infonce_800x81.yaml"],
        "pano_dirname": "panoramas_800x81",
        "description": "Resolution variant: ResNet18 + InfoNCE, 800x81 isotropic panos, best epoch 11",
    },
}

# Gallery strides to evaluate (in pixels; 5 m/px map resolution)
GALLERY_STRIDES_PX = [32, 8]  # 160 m (current) and 40 m (final-challenge target)


def build_default_matrix(source_repo: Path,
                         strides_px: Optional[list] = None,
                         checkpoints: Optional[list] = None) -> EvalMatrix:
    """Build the default full-panorama evaluation matrix.

    Args:
        source_repo: path to the read-only source checkout (for checkpoints/configs)
        strides_px: gallery strides to evaluate (default [32, 8])
        checkpoints: checkpoint names to include (default all in registry)

    Returns an EvalMatrix with one cell per (checkpoint, stride) combination.
    """
    strides_px = strides_px or GALLERY_STRIDES_PX
    checkpoints = checkpoints or list(CHECKPOINT_REGISTRY.keys())
    matrix = EvalMatrix()
    for ckpt_name in checkpoints:
        if ckpt_name not in CHECKPOINT_REGISTRY:
            continue
        reg = CHECKPOINT_REGISTRY[ckpt_name]
        for stride in strides_px:
            cell = EvalCell(
                name=f"{ckpt_name}/stride{stride}",
                checkpoint_path=str(source_repo / reg["checkpoint"]),
                config_paths=[str(source_repo / c) for c in reg["configs"]],
                pano_dirname=reg["pano_dirname"],
                gallery_stride_px=stride,
                description=reg["description"],
            )
            matrix.cells.append(cell)
    return matrix


# ---------------------------------------------------------------------------
# Single-cell evaluation
# ---------------------------------------------------------------------------


def evaluate_cell(cell: EvalCell, model, datamodule, cfg, device: str = "cpu",
                  top_k: int = 10, temperature: float = 0.05,
                  batch_size: int = 64, subset_val: int = 0,
                  patch_size: int = 64, seed: int = 42) -> EvalCell:
    """Evaluate one matrix cell: encode queries, build gallery, kNN, score.

    Args:
        cell: the EvalCell to fill in (mutated and returned)
        model: CrossViewTripletModule with loaded checkpoint weights
        datamodule: PairDataModule after setup() (provides val_ds + lmap)
        cfg: full experiment config
        device: torch device string
        top_k, temperature, batch_size, subset_val, patch_size, seed: eval params

    Returns the same cell with metrics, grid_ceiling, runtime_s, status filled.
    """
    t0 = time.time()
    try:
        from evaluate import encode_queries

        lmap = datamodule.lmap
        stride_m = cell.gallery_stride_px * lmap.resolution
        patch_m = patch_size * lmap.resolution

        # Grid ceiling for this stride (analytical, no model needed)
        cell.grid_ceiling = grid_ceiling_metrics(
            lmap.width_m, lmap.height_m, stride_m, patch_m)

        # Encode validation queries
        q = encode_queries(model, datamodule.val_ds, batch_size=batch_size,
                           max_samples=subset_val, device=device)
        xy = q["xy"]
        n_queries = len(q["pano_ids"])

        # Part 1: pair retrieval + health metrics
        m1 = retrieval_metrics(q["z_pano"], q["z_patch"], xy)
        h1 = health_metrics(q["z_pano"], q["z_patch"],
                            q["z_pano_raw"], q["z_patch_raw"])

        # Part 2: gallery + kNN localization
        gallery = MapGallery(
            lmap, model, patch_size=patch_size,
            stride_px=cell.gallery_stride_px,
            max_positions=0, batch_size=batch_size, seed=seed,
        ).build(device=device)
        n_gallery = gallery.embeddings.shape[0]

        loc = knn_localize(q["z_pano"], gallery, top_k=top_k,
                           temperature=temperature)
        est_xy = loc["est_xy"].numpy()
        top1_xy = loc["top1_xy"].numpy()

        m_soft = localization_metrics(est_xy, xy)
        m_top1 = localization_metrics(top1_xy, xy)
        errors_soft = m_soft.pop("errors_m")
        m_top1.pop("errors_m")

        # Assemble flat metrics dict
        metrics = {
            "n_queries": n_queries,
            "n_gallery": n_gallery,
            "gallery_stride_px": cell.gallery_stride_px,
            "gallery_stride_m": stride_m,
            # pair retrieval (part 1)
            "recall_top1": m1["recall_top1"],
            "recall_top5": m1["recall_top5"],
            "recall_top10": m1["recall_top10"],
            "pair_median_error_m": m1["median_error_m"],
            "pair_frac_within_100m": m1["frac_within_100m"],
            "pano_participation_ratio": h1["pano_participation_ratio"],
            # localization soft centroid (part 2)
            "soft_median_error_m": m_soft["median_error_m"],
            "soft_mean_error_m": m_soft["mean_error_m"],
            "soft_p90_error_m": m_soft["p90_error_m"],
            "soft_max_error_m": m_soft["max_error_m"],
            "soft_frac_within_5m": m_soft["frac_within_5m"],
            "soft_frac_within_100m": m_soft["frac_within_100m"],
            "soft_official_score_mean": m_soft["official_score_mean"],
            "soft_official_score_sum": m_soft["official_score_sum"],
            # localization top-1 argmax (part 2)
            "top1_median_error_m": m_top1["median_error_m"],
            "top1_mean_error_m": m_top1["mean_error_m"],
            "top1_frac_within_5m": m_top1["frac_within_5m"],
            "top1_frac_within_100m": m_top1["frac_within_100m"],
            "top1_official_score_mean": m_top1["official_score_mean"],
            "top1_official_score_sum": m_top1["official_score_sum"],
            "top1_sim_mean": float(loc["top1_sim"].mean()),
        }
        cell.metrics = metrics
        cell.status = "ok"
    except FileNotFoundError as e:
        cell.status = "blocked"
        cell.error_message = str(e)
    except Exception as e:
        cell.status = "error"
        cell.error_message = f"{type(e).__name__}: {e}"
    cell.runtime_s = time.time() - t0
    return cell


# ---------------------------------------------------------------------------
# Matrix runner + report
# ---------------------------------------------------------------------------


def run_matrix(matrix: EvalMatrix, source_repo: Path, data_root: Optional[Path] = None,
               device: str = "cpu", dry_run: bool = False,
               progress_callback=None) -> EvalMatrix:
    """Run all cells of the evaluation matrix.

    Args:
        matrix: the EvalMatrix to run (mutated in place)
        source_repo: path to read-only source checkout (checkpoints, configs, src)
        data_root: data root override (default: auto-detect)
        device: torch device
        dry_run: if True, only validate paths and configs without running eval
        progress_callback: optional callable(cell, index, total) for progress

    Returns the matrix with all cells filled in.
    """
    import sys
    sys.path.insert(0, str(source_repo / "src"))

    from config import load_config, resolve_data_root
    from lit_data import PairDataModule
    from triplet_module import CrossViewTripletModule

    total = len(matrix.cells)
    for i, cell in enumerate(matrix.cells):
        if progress_callback:
            progress_callback(cell, i, total)

        ckpt_path = Path(cell.checkpoint_path)
        if not ckpt_path.exists():
            cell.status = "blocked"
            cell.error_message = f"checkpoint not found: {ckpt_path}"
            continue

        # Check pano cache availability
        try:
            root = resolve_data_root(str(data_root) if data_root else None)
            from config import find_train_dir
            train_dir = find_train_dir(root)
            pano_dir = train_dir / cell.pano_dirname
            if not pano_dir.is_dir():
                cell.status = "blocked"
                cell.error_message = f"pano cache not found: {pano_dir}"
                continue
        except Exception as e:
            cell.status = "blocked"
            cell.error_message = f"data root resolution failed: {e}"
            continue

        if dry_run:
            cell.status = "ok"
            cell.metrics = {"dry_run": True, "n_queries": 0, "n_gallery": 0}
            continue

        # Load config + model + data for this cell
        try:
            cfg = load_config(cell.config_paths, [])
            # Override pano cache and eval params for this cell
            cfg.data.pano_dirname = cell.pano_dirname
            cfg.eval.gallery_stride_px = cell.gallery_stride_px
            cfg.eval.top_k = matrix.top_k
            cfg.eval.temperature = matrix.temperature
            cfg.eval.batch_size = matrix.batch_size
            cfg.eval.subset_val = matrix.subset_val
            cfg.data.patch_size = matrix.patch_size
            if data_root:
                cfg.data.root = str(data_root)

            datamodule = PairDataModule(cfg)
            datamodule.setup()

            model = CrossViewTripletModule(cfg)
            state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model.load_state_dict(state["state_dict"])
            model.eval()
            model.to(device)

            evaluate_cell(cell, model, datamodule, cfg, device=device,
                          top_k=matrix.top_k, temperature=matrix.temperature,
                          batch_size=matrix.batch_size,
                          subset_val=matrix.subset_val,
                          patch_size=matrix.patch_size, seed=matrix.seed)
        except Exception as e:
            cell.status = "error"
            cell.error_message = f"{type(e).__name__}: {e}"

    return matrix


def format_matrix_report(matrix: EvalMatrix) -> str:
    """Format the evaluation matrix results as a human-readable report."""
    lines = [
        "",
        "============================================================",
        "  FULL-PANORAMA FINAL-CHALLENGE EVALUATION MATRIX",
        "============================================================",
        f"cells: {len(matrix.cells)} | top_k={matrix.top_k} | "
        f"temp={matrix.temperature} | batch={matrix.batch_size}",
        "",
    ]

    # Group by checkpoint
    by_ckpt = {}
    for cell in matrix.cells:
        ckpt = cell.name.split("/")[0]
        by_ckpt.setdefault(ckpt, []).append(cell)

    for ckpt, cells in by_ckpt.items():
        lines.append(f"--- {ckpt} ---")
        for cell in cells:
            stride_m = cell.gallery_stride_px * 5
            if cell.status == "blocked":
                lines.append(f"  stride {cell.gallery_stride_px}px ({stride_m}m): "
                             f"BLOCKED — {cell.error_message}")
                continue
            if cell.status == "error":
                lines.append(f"  stride {cell.gallery_stride_px}px ({stride_m}m): "
                             f"ERROR — {cell.error_message}")
                continue
            if cell.status == "pending":
                lines.append(f"  stride {cell.gallery_stride_px}px ({stride_m}m): pending")
                continue

            m = cell.metrics
            gc = cell.grid_ceiling
            lines.append(
                f"  stride {cell.gallery_stride_px}px ({stride_m}m) "
                f"[{cell.runtime_s:.0f}s, {m.get('n_gallery', 0)} gallery pos, "
                f"{m.get('n_queries', 0)} queries]")
            if gc:
                lines.append(
                    f"    grid ceiling : max {gc.get('max_error_m', 0):.0f}m | "
                    f"mean {gc.get('mean_error_m', 0):.0f}m | "
                    f"<=100m {gc.get('frac_within_100m', 0):.1%} | "
                    f"mean penalty {gc.get('mean_penalty', 0):.3f}")
            lines.append(
                f"    soft centroid: median {m.get('soft_median_error_m', 0):.0f}m | "
                f"mean {m.get('soft_mean_error_m', 0):.0f}m | "
                f"<=5m {m.get('soft_frac_within_5m', 0):.3f} | "
                f"<=100m {m.get('soft_frac_within_100m', 0):.3f} | "
                f"penalty {m.get('soft_official_score_mean', 0):.4f}")
            lines.append(
                f"    top-1 argmax : median {m.get('top1_median_error_m', 0):.0f}m | "
                f"<=5m {m.get('top1_frac_within_5m', 0):.3f} | "
                f"<=100m {m.get('top1_frac_within_100m', 0):.3f} | "
                f"penalty {m.get('top1_official_score_mean', 0):.4f} | "
                f"sim {m.get('top1_sim_mean', 0):.3f}")
            lines.append(
                f"    pair retrieval: R@1 {m.get('recall_top1', 0):.3f} | "
                f"R@5 {m.get('recall_top5', 0):.3f} | "
                f"R@10 {m.get('recall_top10', 0):.3f} | "
                f"median {m.get('pair_median_error_m', 0):.0f}m")
        lines.append("")

    lines.append("============================================================")
    return "\n".join(lines)


def save_matrix_results(matrix: EvalMatrix, out_path: Path) -> None:
    """Save matrix results as JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(matrix.to_dict(), f, indent=2, default=str)
