#!/usr/bin/env python3
"""
Full-panorama final-challenge evaluation matrix — CLI entry point.

Runs the evaluation matrix defined in src/full_panorama_eval.py: for each
(checkpoint, gallery stride) cell, encode validation queries, build a map-patch
gallery, kNN-localize, and score with the official challenge penalty.

This script is designed to be run in two modes:

  --dry-run   : validate all checkpoint/config/data paths without running any
                model inference (CPU-only, seconds). Use this to verify the
                harness is correctly wired before committing GPU time.

  (full run)  : execute all cells. Requires GPU for the stride-8 cells
                (~93k gallery positions). The coordinator approves this run
                separately when the GPU is free.

Usage:
    # Validate harness wiring (no GPU, no heavy compute)
    python scripts/evaluate_full_panorama.py --dry-run

    # Run a single cell on CPU (smoke test)
    python scripts/evaluate_full_panorama.py --cell exp1-infonce/stride32 \
        --subset-val 32 --device cpu

    # Full matrix on GPU (coordinator-approved only)
    python scripts/evaluate_full_panorama.py --device cuda \
        --source-repo /path/to/lunar-x-view/solution \
        --data-root /path/to/data

    # List available cells
    python scripts/evaluate_full_panorama.py --list
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

# Default read-only source checkout (override with --source-repo)
DEFAULT_SOURCE_REPO = Path("C:/Users/nicol/lunar-x-view/solution")


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source-repo", type=Path, default=DEFAULT_SOURCE_REPO,
                   help="path to read-only source checkout with checkpoints/ and configs/")
    p.add_argument("--data-root", type=Path, default=None,
                   help="data root override (default: auto-detect)")
    p.add_argument("--device", default="cpu",
                   help="torch device: cpu | cuda | mps (default: cpu)")
    p.add_argument("--dry-run", action="store_true",
                   help="validate paths/configs only, no model inference")
    p.add_argument("--list", action="store_true",
                   help="list evaluation cells and exit")
    p.add_argument("--cell", default=None,
                   help="run only the named cell (e.g. exp1-infonce/stride32)")
    p.add_argument("--strides", type=int, nargs="+", default=None,
                   help="gallery strides in px (default: 32 8)")
    p.add_argument("--checkpoints", nargs="+", default=None,
                   help="checkpoint names (default: all in registry)")
    p.add_argument("--subset-val", type=int, default=0,
                   help="cap validation queries (seeded) for quick runs")
    p.add_argument("--batch-size", type=int, default=64,
                   help="encoding batch size")
    p.add_argument("--top-k", type=int, default=10,
                   help="kNN neighbors for soft centroid read-out")
    p.add_argument("--temperature", type=float, default=0.05,
                   help="softmax temperature over top-k similarities")
    p.add_argument("--patch-size", type=int, default=64,
                   help="gallery patch side in px")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, default=None,
                   help="write results JSON to this path")
    p.add_argument("--cache-dir", type=Path, default=None,
                   help="directory for generated artifacts (default: cache/full-panorama-eval)")
    return p.parse_args()


def main():
    args = parse_args()

    from full_panorama_eval import (CHECKPOINT_REGISTRY, build_default_matrix,
                                    format_matrix_report, run_matrix,
                                    save_matrix_results)

    source_repo = Path(args.source_repo)
    if not source_repo.is_dir():
        print(f"error: source repo not found: {source_repo}", file=sys.stderr)
        sys.exit(1)

    # Build the matrix
    matrix = build_default_matrix(
        source_repo,
        strides_px=args.strides,
        checkpoints=args.checkpoints,
    )
    matrix.top_k = args.top_k
    matrix.temperature = args.temperature
    matrix.batch_size = args.batch_size
    matrix.subset_val = args.subset_val
    matrix.patch_size = args.patch_size
    matrix.seed = args.seed

    # Filter to a single cell if requested
    if args.cell:
        matrix.cells = [c for c in matrix.cells if c.name == args.cell]
        if not matrix.cells:
            print(f"error: no cell named {args.cell!r}", file=sys.stderr)
            print("available cells:", file=sys.stderr)
            for c in build_default_matrix(source_repo).cells:
                print(f"  {c.name}", file=sys.stderr)
            sys.exit(1)

    if args.list:
        print("Evaluation matrix cells:")
        for cell in matrix.cells:
            ckpt_exists = Path(cell.checkpoint_path).exists()
            status = "OK" if ckpt_exists else "MISSING"
            print(f"  {cell.name:45s} [{status}] {cell.description}")
            print(f"    checkpoint: {cell.checkpoint_path}")
            print(f"    pano cache: {cell.pano_dirname}  stride: {cell.gallery_stride_px}px")
        print(f"\nCheckpoint registry: {list(CHECKPOINT_REGISTRY.keys())}")
        return

    # Set up cache dir for artifacts
    cache_dir = args.cache_dir or (REPO_ROOT / "cache" / "full-panorama-eval")
    cache_dir.mkdir(parents=True, exist_ok=True)
    matrix.results_dir = str(cache_dir)

    mode = "DRY RUN (path validation only)" if args.dry_run else f"FULL RUN on {args.device}"
    print(f"Full-panorama evaluation matrix — {mode}")
    print(f"source repo : {source_repo}")
    print(f"data root   : {args.data_root or 'auto-detect'}")
    print(f"cache dir   : {cache_dir}")
    print(f"cells       : {len(matrix.cells)}")
    print()

    def on_progress(cell, i, total):
        print(f"[{i + 1}/{total}] {cell.name} ...", flush=True)

    run_matrix(matrix, source_repo, data_root=args.data_root,
               device=args.device, dry_run=args.dry_run,
               progress_callback=on_progress)

    report = format_matrix_report(matrix)
    print(report)

    # Save results
    out_path = args.output or (cache_dir / "matrix_results.json")
    save_matrix_results(matrix, out_path)
    print(f"\nresults written to {out_path}")

    # Summary of blocked/error cells
    blocked = [c for c in matrix.cells if c.status == "blocked"]
    errors = [c for c in matrix.cells if c.status == "error"]
    if blocked:
        print(f"\n{len(blocked)} blocked cell(s):")
        for c in blocked:
            print(f"  {c.name}: {c.error_message}")
    if errors:
        print(f"\n{len(errors)} error cell(s):")
        for c in errors:
            print(f"  {c.name}: {c.error_message}")

    ok = [c for c in matrix.cells if c.status == "ok"]
    print(f"\n{len(ok)}/{len(matrix.cells)} cells completed OK")


if __name__ == "__main__":
    main()
