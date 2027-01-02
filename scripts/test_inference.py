#!/usr/bin/env python3
"""
Model-agnostic test-region inference CLI.

Accepts config/checkpoint/device, runs deterministic preprocessing
(num_workers=0, batch <= 64), and writes raw predictions + a validation
report into this workspace's gitignored cache/ directory.

Smoke usage (at most 8 test panos, CPU, exp5 best checkpoint read-only):
    python scripts/test_inference.py \
        --checkpoint /path/to/exp5-resnet18-infonce-800x81/best-epoch=11.ckpt \
        --config configs/exp5_resnet18_infonce_800x81.yaml \
        --test-map-dir /path/to/test_extracted/test/map \
        --pano-cache-dir cache/test_panoramas_800x81 \
        --output-dir cache/test_inference_smoke \
        --max-panoramas 8 --device cpu

Full run is GATED (requires coordinator signal after resource review):
pass --allow-full and --max-panoramas 10000 only when authorized.

The checkpoint is read from its original location (read-only); nothing is
written outside this workspace. No submission is made by this script.
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

SMOKE_MAX_PANOS = 8


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True,
                   help="path to a Lightning .ckpt (read-only)")
    p.add_argument("--config", action="append", default=[],
                   help="YAML config layered on configs/default.yaml; repeatable. "
                        "Pass the same config(s) the checkpoint was trained with.")
    p.add_argument("--test-map-dir", type=Path, required=True,
                   help="dir with test map.png + test_map_metadata.json (read-only)")
    p.add_argument("--pano-cache-dir", type=Path, required=True,
                   help="dir with downscaled test panorama PNGs (from build_test_cache.py)")
    p.add_argument("--output-dir", type=Path, required=True,
                   help="output dir inside this workspace's gitignored cache/")
    p.add_argument("--device", default="cpu", help="cpu | cuda | mps (default cpu)")
    p.add_argument("--batch-size", type=int, default=8,
                   help="encoding batch size (clamped to <=64; default 8 for smoke)")
    p.add_argument("--max-panoramas", type=int, default=SMOKE_MAX_PANOS,
                   help=f"max test panos to process (default {SMOKE_MAX_PANOS} = smoke; "
                        f"0 = all)")
    p.add_argument("--allow-full", action="store_true",
                   help="override the smoke gate (requires coordinator signal)")
    p.add_argument("--gallery-stride-px", type=int, default=32,
                   help="gallery grid stride in px (32 px = 160 m at 5 m/px)")
    p.add_argument("--gallery-patch-size", type=int, default=64,
                   help="gallery patch side in px (64 px = 320 m)")
    p.add_argument("--gallery-max-positions", type=int, default=0,
                   help=">0 caps gallery positions (seeded subsample, for smoke)")
    p.add_argument("--top-k", type=int, default=10,
                   help="kNN neighbors for the soft centroid read-out")
    p.add_argument("--temperature", type=float, default=0.05,
                   help="softmax temperature over top-k similarities")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("overrides", nargs="*",
                   help="config dotlist overrides, e.g. model.embed_dim=128")
    return p.parse_intermixed_args()


def main():
    args = parse_args()

    if args.max_panoramas > SMOKE_MAX_PANOS and not args.allow_full:
        sys.exit(
            f"GATED: --max-panoramas {args.max_panoramas} exceeds the smoke limit of "
            f"{SMOKE_MAX_PANOS}.\nFull test inference requires a separate coordinator\n"
            f"signal after disk/RAM review. Pass --allow-full only when authorized.")

    # Safety: output dir must be inside this workspace's cache/
    out = args.output_dir.resolve()
    cache_root = (REPO_ROOT / "cache").resolve()
    if cache_root not in out.parents and out != cache_root:
        sys.exit(f"REFUSED: --output-dir must be inside {cache_root} (gitignored). "
                 f"Got: {out}")

    config_paths = [REPO_ROOT / "configs" / "default.yaml"] + [
        (REPO_ROOT / c) if not Path(c).is_absolute() else Path(c) for c in args.config]

    from test_inference import run_test_inference

    run_test_inference(
        checkpoint_path=args.checkpoint,
        config_paths=config_paths,
        test_map_dir=args.test_map_dir,
        pano_cache_dir=args.pano_cache_dir,
        output_dir=args.output_dir,
        overrides=args.overrides,
        device=args.device,
        batch_size=args.batch_size,
        max_panoramas=args.max_panoramas,
        gallery_stride_px=args.gallery_stride_px,
        gallery_patch_size=args.gallery_patch_size,
        gallery_max_positions=args.gallery_max_positions,
        top_k=args.top_k,
        temperature=args.temperature,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
