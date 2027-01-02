#!/usr/bin/env python3
"""
Build a downscaled test-panorama cache with the EXACT same BOX area-average
resampling as the verified train caches (src/pano_cache.py, extracted from
scripts/convert_panoramas.py).

Smoke mode (default): converts at most 8 images and verifies dimensions, IDs,
determinism (same input -> same SHA-256 on re-run), and pixel/checksum
equivalence against the train conversion implementation.

Full 10,000-image conversion is GATED: it requires a separate coordinator
signal after disk/RAM review. Pass --allow-full to override the gate.

Usage (smoke, 8 images, 800x81 — matches exp5 train cache geometry):
    python scripts/build_test_cache.py \
        --input  /path/to/test_extracted/test/panoramas \
        --output cache/test_panoramas_800x81 \
        --max-dim 800 --aniso 1 --resample box

Usage (explicit size, e.g. aspect-preserving 224x224 for DINOv3):
    python scripts/build_test_cache.py \
        --input  ... --output cache/test_panoramas_224x224 \
        --out-width 224 --out-height 224 --resample box

Verification against the train cache (run from repo root):
    python scripts/build_test_cache.py --verify-train-equivalence \
        --train-cache /path/to/train_extracted/train/panoramas_800x81 \
        --train-full  /path/to/train_extracted/train/panoramas
"""

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from pano_cache import (  # noqa: E402
    PANO_FULL_HEIGHT,
    PANO_FULL_WIDTH,
    array_checksum,
    convert_one,
    file_sha256,
    representative_pixels,
    target_size,
    target_size_explicit,
)

SMOKE_LIMIT = 8


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, default=None,
                   help="dir with full-res test panorama PNGs (read-only source)")
    p.add_argument("--output", type=Path, default=None,
                   help="dir for converted PNGs (inside this workspace's gitignored cache/)")
    p.add_argument("--max-dim", type=int, default=800,
                   help="cap on the longest side (default 800 -> 800x81 with aniso=1)")
    p.add_argument("--aniso", type=float, default=1.0,
                   help="x:y reduction ratio; 1 = isotropic (default 1)")
    p.add_argument("--out-width", type=int, default=None,
                   help="explicit output width (overrides --max-dim/--aniso)")
    p.add_argument("--out-height", type=int, default=None,
                   help="explicit output height (overrides --max-dim/--aniso)")
    p.add_argument("--resample", choices=["box", "bilinear", "lanczos"], default="box")
    p.add_argument("--limit", type=int, default=SMOKE_LIMIT,
                   help=f"max images to convert (default {SMOKE_LIMIT} = smoke)")
    p.add_argument("--allow-full", action="store_true",
                   help="override the smoke gate (requires coordinator signal)")
    p.add_argument("--force", action="store_true", help="overwrite existing outputs")
    p.add_argument("--verify-train-equivalence", action="store_true",
                   help="verify new code reproduces an existing train cache byte-for-byte")
    p.add_argument("--train-cache", type=Path, default=None,
                   help="existing train cache dir (e.g. panoramas_800x81) for equivalence check")
    p.add_argument("--train-full", type=Path, default=None,
                   help="full-res train panoramas dir (source for the equivalence check)")
    p.add_argument("--seed", type=int, default=0, help="seed for pano selection / pixel sampling")
    return p.parse_args()


def verify_train_equivalence(train_cache: Path, train_full: Path, size, resample: str,
                             n: int = SMOKE_LIMIT, seed: int = 0) -> bool:
    """Re-convert n train panos with the new module and compare to the existing cache.

    Checks: (a) file SHA-256 identical, (b) pixel-array SHA-256 identical,
    (c) representative pixels identical. Any mismatch = the new code is NOT
    equivalent to the verified train conversion.
    """
    import numpy as np
    from PIL import Image

    print("=" * 70)
    print("TRAIN-CACHE EQUIVALENCE VERIFICATION")
    print("=" * 70)
    print(f"  train cache (reference): {train_cache}")
    print(f"  train full-res (source): {train_full}")
    print(f"  target size: {size}, resample: {resample}")

    cache_files = sorted(train_cache.glob("*.png"))
    if not cache_files:
        print("  ERROR: no PNGs in train cache dir")
        return False

    rng = np.random.default_rng(seed)
    indices = sorted(rng.choice(len(cache_files), size=min(n, len(cache_files)),
                                replace=False).tolist())

    all_ok = True
    with __import__("tempfile").TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for i in indices:
            ref = cache_files[i]
            src = train_full / ref.name
            if not src.exists():
                print(f"  [{ref.name}] SKIP: full-res source not found")
                continue
            out = tmp / ref.name
            status, _ = convert_one((str(src), str(out), size, resample, True))
            if status != "ok":
                print(f"  [{ref.name}] ERROR: conversion failed: {status}")
                all_ok = False
                continue

            ref_sha = file_sha256(ref)
            new_sha = file_sha256(out)
            file_match = ref_sha == new_sha

            with Image.open(ref) as im:
                ref_arr = np.array(im)
            with Image.open(out) as im:
                new_arr = np.array(im)
            arr_match = array_checksum(ref_arr) == array_checksum(new_arr)
            px_ref = representative_pixels(ref_arr, n=8, seed=seed)
            px_new = representative_pixels(new_arr, n=8, seed=seed)
            px_match = px_ref == px_new
            dims_ok = ref_arr.shape == new_arr.shape == (size[1], size[0])

            ok = file_match and arr_match and px_match and dims_ok
            all_ok = all_ok and ok
            print(f"  [{ref.name}] shape={new_arr.shape} "
                  f"file_sha={'OK' if file_match else 'MISMATCH'} "
                  f"pixels={'OK' if arr_match else 'MISMATCH'} "
                  f"spot={'OK' if px_match else 'MISMATCH'} "
                  f"dims={'OK' if dims_ok else 'MISMATCH'} -> {'PASS' if ok else 'FAIL'}")
            if not file_match:
                print(f"      ref sha256: {ref_sha}")
                print(f"      new sha256: {new_sha}")

    print("-" * 70)
    print(f"  RESULT: {'PASS — new code is byte-identical to the train cache' if all_ok else 'FAIL'}")
    print("=" * 70)
    return all_ok


def main():
    args = parse_args()

    if args.verify_train_equivalence:
        if not args.train_cache or not args.train_full:
            sys.exit("--verify-train-equivalence requires --train-cache and --train-full")
        if args.out_width and args.out_height:
            size = target_size_explicit(PANO_FULL_WIDTH, PANO_FULL_HEIGHT,
                                        args.out_width, args.out_height)
        else:
            size = target_size(PANO_FULL_WIDTH, PANO_FULL_HEIGHT, args.max_dim, args.aniso)
        ok = verify_train_equivalence(args.train_cache, args.train_full, size,
                                      args.resample, n=args.limit, seed=args.seed)
        sys.exit(0 if ok else 1)

    if not args.input or not args.output:
        sys.exit("--input and --output are required (or use --verify-train-equivalence)")

    files = sorted(args.input.glob("*.png"))
    if not files:
        sys.exit(f"no PNGs found in {args.input}")

    # Gate: full conversion requires explicit override
    if args.limit > SMOKE_LIMIT and not args.allow_full:
        sys.exit(
            f"GATED: --limit {args.limit} exceeds the smoke limit of {SMOKE_LIMIT}.\n"
            f"Full 10,000-image conversion requires a separate coordinator signal\n"
            f"after disk/RAM review. Pass --allow-full only when authorized.")

    n = min(args.limit, len(files))
    selected = files[:n]

    if args.out_width and args.out_height:
        size = target_size_explicit(PANO_FULL_WIDTH, PANO_FULL_HEIGHT,
                                    args.out_width, args.out_height)
    else:
        # Derive size from the actual first image (handles any input resolution)
        from PIL import Image
        with Image.open(selected[0]) as im:
            size = target_size(im.width, im.height, args.max_dim, args.aniso)

    args.output.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("TEST CACHE GENERATION" + (" (SMOKE)" if n <= SMOKE_LIMIT else ""))
    print("=" * 70)
    print(f"  input : {args.input} ({len(files)} PNGs total)")
    print(f"  output: {args.output}")
    print(f"  converting: {n} image(s)")
    print(f"  target size: {size[0]}x{size[1]} (W x H), resample={args.resample}")
    print(f"  source is READ-ONLY; outputs stay in this workspace's gitignored cache/")
    print("-" * 70)

    t0 = time.time()
    counts = {"ok": 0, "skip": 0, "error": 0}
    results = []
    for f in selected:
        dst = args.output / f.name
        status, name = convert_one((str(f), str(dst), size, args.resample, args.force))
        counts[status] += 1
        results.append((f.name, status, dst))
        print(f"  [{f.name}] {status}")

    elapsed = time.time() - t0
    print("-" * 70)
    print(f"  done in {elapsed:.1f}s: {counts}")

    # --- verification: dimensions, IDs, determinism, checksums ---
    print("-" * 70)
    print("VERIFICATION")
    print("-" * 70)
    import numpy as np
    from PIL import Image

    all_ok = True
    checksums = {}
    for name, status, dst in results:
        if status == "error" or not dst.exists():
            all_ok = False
            continue
        with Image.open(dst) as im:
            arr = np.array(im)
            dims_ok = im.size == size and im.mode == "L"
        sha = file_sha256(dst)
        checksums[name] = sha
        px = representative_pixels(arr, n=4, seed=args.seed)
        print(f"  [{name}] shape={arr.shape} mode={'L' if arr.ndim == 2 else '?'} "
              f"dims={'OK' if dims_ok else 'FAIL'} sha256={sha[:16]}... "
              f"spot_px={list(px.values())}")
        all_ok = all_ok and dims_ok

    # Determinism: re-convert the first image to a temp dir and compare SHA-256
    if results and counts["ok"] > 0:
        import tempfile
        first_name, _, first_dst = results[0]
        src = args.input / first_name
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            again = tmp / first_name
            convert_one((str(src), str(again), size, args.resample, True))
            det_ok = file_sha256(again) == checksums.get(first_name)
            print(f"  determinism (re-convert {first_name}): "
                  f"{'OK — identical SHA-256' if det_ok else 'FAIL — non-deterministic!'}")
            all_ok = all_ok and det_ok

    # ID check: output IDs must exactly match the selected input IDs
    out_ids = sorted(p.name for p in args.output.glob("*.png"))
    in_ids = sorted(f.name for f in selected)
    ids_ok = out_ids == in_ids
    print(f"  ID set matches input selection: {'OK' if ids_ok else 'FAIL'}")
    all_ok = all_ok and ids_ok

    print("-" * 70)
    print(f"  RESULT: {'PASS' if all_ok else 'FAIL'}")
    print("=" * 70)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
