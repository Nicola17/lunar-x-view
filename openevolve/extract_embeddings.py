#!/usr/bin/env python3
"""Phase-1 frozen-embedding extraction for the OpenEvolve read-out evolution.

Extracts query and gallery embeddings from a reference checkpoint on the
spatially-blocked validation split, plus a confirmation split (same blocking,
different seed) that evolution never sees. Everything is computed on CPU with
batch_size <= 64, num_workers=0, float32 — safe to run while exp5 uses the GPU.

Reads the live lunar-x-view checkout STRICTLY READ-ONLY. All outputs (.npz
files, metadata) are written to this workspace's cache/ directory (gitignored).

Usage (from the openevolve-integration workspace):

    # exp1 (ConvEncoder, panoramas_200x81):
    C:/Users/nicol/lunar-x-view/solution/.venv/Scripts/python.exe \
        openevolve/extract_embeddings.py \
        --live-repo C:/Users/nicol/lunar-x-view/solution \
        --checkpoint checkpoints/exp1-infonce/best-epoch=12.ckpt \
        --config configs/default.yaml \
        --override loss.type=infonce \
        --output-dir cache/

    # exp5 (ResNet-18, panoramas_800x81):
    C:/Users/nicol/lunar-x-view/solution/.venv/Scripts/python.exe \
        openevolve/extract_embeddings.py \
        --live-repo C:/Users/nicol/lunar-x-view/solution \
        --checkpoint checkpoints/exp5-resnet18-infonce-800x81/best-epoch=11.ckpt \
        --config configs/default.yaml configs/exp5_resnet18_infonce_800x81.yaml \
        --output-dir cache/ --output-suffix _exp5

Outputs (all under --output-dir, gitignored; suffix from --output-suffix):
    frozen_val{suffix}.npz           — val-split query/gallery embeddings + positions
    frozen_confirmation{suffix}.npz  — confirmation-split query embeddings + positions
    extraction_metadata{suffix}.json — checkpoint hash, config, shapes, timestamp

The .npz keys match what openevolve/evaluator.py expects:
    query_emb    (Q, D) float32 L2-normalized panorama embeddings
    gallery_emb  (N, D) float32 L2-normalized map-patch embeddings
    gallery_pos  (N, 2) float64 gallery patch centers in meters
    true_xy      (Q, 2) float64 true query positions in meters
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    """SHA-256 of a file, for checkpoint/config identity records."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--live-repo", required=True,
                   help="path to the live lunar-x-view checkout (read-only)")
    p.add_argument("--checkpoint", required=True,
                   help="checkpoint path relative to --live-repo")
    p.add_argument("--config", nargs="+", required=True,
                   help="config YAML path(s) relative to --live-repo, merged left-to-right "
                        "(e.g. configs/default.yaml configs/exp5_resnet18_infonce_800x81.yaml)")
    p.add_argument("--override", nargs="*", default=None,
                   help="dotlist config overrides applied last (e.g. loss.type=infonce)")
    p.add_argument("--output-dir", default="cache",
                   help="output directory for .npz files (default: cache/)")
    p.add_argument("--output-suffix", default="",
                   help="suffix for output filenames (e.g. '_exp5' -> frozen_val_exp5.npz)")
    p.add_argument("--batch-size", type=int, default=64,
                   help="encoding batch size (default: 64, must be <= 64)")
    p.add_argument("--gallery-stride-px", type=int, default=32,
                   help="gallery grid stride in px (default: 32 = 160 m)")
    p.add_argument("--confirmation-seed", type=int, default=123,
                   help="seed for the confirmation split (default: 123, != 42)")
    p.add_argument("--determinism-check", action="store_true",
                   help="re-encode the first 2 batches and verify bitwise equality")
    args = p.parse_args()

    if args.batch_size > 64:
        print(f"ERROR: batch_size {args.batch_size} > 64 (CPU-only constraint)")
        sys.exit(1)

    live_repo = Path(args.live_repo).resolve()
    ckpt_path = live_repo / args.checkpoint
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not ckpt_path.is_file():
        print(f"ERROR: checkpoint not found: {ckpt_path}")
        sys.exit(1)

    # Add the live repo's src/ to the path so we use its exact code.
    sys.path.insert(0, str(live_repo / "src"))

    import torch
    from config import load_config, resolve_data_root, find_train_dir
    from data_loading import LunarMap
    from pair_dataset import PanoMapPairDataset, spatial_block_split
    from triplet_module import CrossViewTripletModule
    from localization import MapGallery
    from evaluate import encode_queries
    import pandas as pd

    print("=" * 70)
    print("Phase-1 frozen-embedding extraction (CPU-only)")
    print("=" * 70)
    print(f"Live repo     : {live_repo}")
    print(f"Checkpoint    : {ckpt_path}")
    print(f"Output dir    : {output_dir}")
    print(f"Batch size    : {args.batch_size} (CPU constraint: <= 64)")
    print(f"Gallery stride: {args.gallery_stride_px} px")
    print(f"Device        : cpu")
    print()

    # ----- Load the resolved config -----
    config_paths = [str(live_repo / c) for c in args.config]
    overrides = list(args.override) if args.override else []
    cfg = load_config(config_paths, overrides)
    print(f"Config: {' + '.join(args.config)}" +
          (f" + overrides {overrides}" if overrides else ""))
    print(f"  model.backbone={cfg.model.backbone}  embed_dim={cfg.model.embed_dim}  "
          f"bn_neck={cfg.model.bn_neck}")
    print(f"  data.patch_size={cfg.data.patch_size}  "
          f"pano_dirname={cfg.data.pano_dirname}")
    print(f"  eval.gallery_stride_px={cfg.eval.gallery_stride_px}  "
          f"top_k={cfg.eval.top_k}  temperature={cfg.eval.temperature}")
    print()

    # ----- Load data (read-only) -----
    data_root = resolve_data_root(cfg.data.get("root") or None)
    train_dir = find_train_dir(data_root)
    lmap = LunarMap(train_dir / "map")
    labels = pd.read_csv(train_dir / "labels.csv")
    print(f"Data root: {data_root}")
    print(f"Map: {lmap.shape} px ({lmap.width_m:.0f} x {lmap.height_m:.0f} m)")
    print(f"Labels: {len(labels)} panoramas")
    print()

    # ----- Load model from checkpoint -----
    print("Loading model from checkpoint...")
    model = CrossViewTripletModule(cfg)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["state_dict"])
    model.eval()
    print(f"  epoch {state.get('epoch', '?')}, "
          f"global_step {state.get('global_step', '?')}")
    ckpt_sha = sha256_file(ckpt_path)
    print(f"  sha256: {ckpt_sha[:16]}...")
    print()

    # ----- Build val split (seed 42, same as training) -----
    tr_idx, val_idx = spatial_block_split(
        labels, lmap.bounds, float(cfg.data.val_fraction),
        int(cfg.data.grid), int(cfg.seed))
    print(f"Val split (seed={cfg.seed}): {len(val_idx)} panoramas")

    # ----- Build confirmation split (different seed) -----
    conf_seed = args.confirmation_seed
    tr_idx_c, val_idx_c = spatial_block_split(
        labels, lmap.bounds, float(cfg.data.val_fraction),
        int(cfg.data.grid), conf_seed)
    print(f"Confirmation split (seed={conf_seed}): {len(val_idx_c)} panoramas")
    overlap = len(set(val_idx.tolist()) & set(val_idx_c.tolist()))
    print(f"  overlap with val split: {overlap} panoramas")
    print()

    # ----- Build datasets (same construction as PairDataModule.setup) -----
    pano_dir = train_dir / str(cfg.data.pano_dirname)
    common = dict(
        pano_dir=pano_dir,
        labels_csv=train_dir / "labels.csv",
        lunar_map=lmap,
        patch_size=int(cfg.data.patch_size),
        downscale=int(cfg.data.pano_downscale),
    )
    val_ds = PanoMapPairDataset(
        **common, indices=val_idx,
        yaw_augment=False, photometric=False, jitter_m=0.0,
        hard_negatives=0, seed=int(cfg.seed) + 1,
        edge_margin_m=float(cfg.data.edge_margin_m),
    )
    conf_ds = PanoMapPairDataset(
        **common, indices=val_idx_c,
        yaw_augment=False, photometric=False, jitter_m=0.0,
        hard_negatives=0, seed=conf_seed + 1,
        edge_margin_m=float(cfg.data.edge_margin_m),
    )
    print(f"val_ds: {len(val_ds)} samples (after edge_margin filter)")
    print(f"conf_ds: {len(conf_ds)} samples (after edge_margin filter)")
    print()

    # ----- Extract query embeddings (CPU, batch <= 64, num_workers=0) -----
    device = "cpu"
    print(f"Encoding {len(val_ds)} val query panoramas on {device}...")
    q_val = encode_queries(model, val_ds, batch_size=args.batch_size,
                           max_samples=0, device=device)
    print(f"  query_emb: {q_val['z_pano'].shape} {q_val['z_pano'].dtype}")
    print(f"  true_xy:   {q_val['xy'].shape} {q_val['xy'].dtype}")

    print(f"Encoding {len(conf_ds)} confirmation query panoramas on {device}...")
    q_conf = encode_queries(model, conf_ds, batch_size=args.batch_size,
                            max_samples=0, device=device)
    print(f"  query_emb: {q_conf['z_pano'].shape} {q_conf['z_pano'].dtype}")
    print()

    # ----- Determinism check: re-encode first 2 batches -----
    if args.determinism_check:
        print("Determinism check: re-encoding first 2 batches...")
        from torch.utils.data import DataLoader
        dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=0)
        batches = []
        for i, batch in enumerate(dl):
            if i >= 2:
                break
            batches.append(batch)
        with torch.no_grad():
            for i, batch in enumerate(batches):
                pano = batch["pano"].to(device)
                _, z1 = model.encode_pano(pano)
                _, z2 = model.encode_pano(pano)
                same = torch.equal(z1, z2)
                max_diff = (z1 - z2).abs().max().item()
                print(f"  batch {i}: identical={same}, max_diff={max_diff:.2e}")
                if not same:
                    print("  ERROR: non-deterministic encoding detected!")
                    sys.exit(1)
        # Also verify against the stored embeddings
        z_stored = q_val["z_pano"][:args.batch_size * 2]
        z_fresh = torch.cat([
            model.encode_pano(b["pano"].to(device))[1]
            for b in batches
        ])
        match = torch.allclose(z_stored, z_fresh, atol=1e-6)
        max_diff = (z_stored - z_fresh).abs().max().item()
        print(f"  stored vs fresh (first {z_fresh.shape[0]}): "
              f"allclose={match}, max_diff={max_diff:.2e}")
        if not match:
            print("  ERROR: stored embeddings don't match fresh encoding!")
            sys.exit(1)
        print("  Determinism: OK")
        print()

    # ----- Build gallery (stride 32, CPU) -----
    patch_size = int(cfg.eval.get("gallery_patch_size") or cfg.data.patch_size)
    print(f"Building gallery (patch={patch_size}px, "
          f"stride={args.gallery_stride_px}px) on {device}...")
    gallery = MapGallery(
        lmap, model, patch_size=patch_size,
        stride_px=args.gallery_stride_px,
        region_px=None,
        max_positions=0,
        batch_size=args.batch_size,
        seed=int(cfg.seed),
    ).build(device=device)
    print(f"  gallery_emb: {gallery.embeddings.shape} {gallery.embeddings.dtype}")
    print(f"  gallery_pos: {gallery.positions_m.shape} {gallery.positions_m.dtype}")
    print()

    # ----- Save frozen embeddings -----
    suffix = args.output_suffix
    val_npz = output_dir / f"frozen_val{suffix}.npz"
    np.savez(
        val_npz,
        query_emb=q_val["z_pano"].numpy().astype(np.float32),
        gallery_emb=gallery.embeddings.numpy().astype(np.float32),
        gallery_pos=gallery.positions_m.astype(np.float64),
        true_xy=q_val["xy"].astype(np.float64),
    )
    print(f"Saved: {val_npz}")

    conf_npz = output_dir / f"frozen_confirmation{suffix}.npz"
    np.savez(
        conf_npz,
        query_emb=q_conf["z_pano"].numpy().astype(np.float32),
        gallery_emb=gallery.embeddings.numpy().astype(np.float32),
        gallery_pos=gallery.positions_m.astype(np.float64),
        true_xy=q_conf["xy"].astype(np.float64),
    )
    print(f"Saved: {conf_npz}")
    print()

    # ----- Save metadata -----
    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "live_repo": str(live_repo),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "checkpoint_epoch": int(state.get("epoch", -1)),
        "checkpoint_global_step": int(state.get("global_step", -1)),
        "config": {
            "base": args.config,
            "overrides": overrides,
            "model_backbone": str(cfg.model.backbone),
            "model_embed_dim": int(cfg.model.embed_dim),
            "model_bn_neck": bool(cfg.model.bn_neck),
            "model_pretrained": bool(cfg.model.get("pretrained", False)),
            "data_patch_size": int(cfg.data.patch_size),
            "data_pano_dirname": str(cfg.data.pano_dirname),
            "data_val_fraction": float(cfg.data.val_fraction),
            "data_grid": int(cfg.data.grid),
            "data_edge_margin_m": float(cfg.data.edge_margin_m),
            "seed": int(cfg.seed),
            "eval_gallery_stride_px": int(cfg.eval.gallery_stride_px),
            "eval_top_k": int(cfg.eval.top_k),
            "eval_temperature": float(cfg.eval.temperature),
        },
        "extraction": {
            "device": device,
            "batch_size": args.batch_size,
            "num_workers": 0,
            "dtype": "float32",
            "gallery_stride_px": args.gallery_stride_px,
            "confirmation_seed": conf_seed,
        },
        "shapes": {
            "val_query_emb": list(q_val["z_pano"].shape),
            "val_true_xy": list(q_val["xy"].shape),
            "conf_query_emb": list(q_conf["z_pano"].shape),
            "conf_true_xy": list(q_conf["xy"].shape),
            "gallery_emb": list(gallery.embeddings.shape),
            "gallery_pos": list(gallery.positions_m.shape),
        },
        "files": {
            "frozen_val_npz": str(val_npz),
            "frozen_confirmation_npz": str(conf_npz),
        },
    }
    meta_path = output_dir / f"extraction_metadata{suffix}.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved: {meta_path}")
    print()
    print("=" * 70)
    print("Extraction complete.")
    print(f"  val queries:      {q_val['z_pano'].shape[0]} x {q_val['z_pano'].shape[1]}")
    print(f"  conf queries:     {q_conf['z_pano'].shape[0]} x {q_conf['z_pano'].shape[1]}")
    print(f"  gallery:          {gallery.embeddings.shape[0]} x {gallery.embeddings.shape[1]}")
    print("=" * 70)


if __name__ == "__main__":
    main()
