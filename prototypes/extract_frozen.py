#!/usr/bin/env python3
"""CPU-only frozen-embedding extraction for read-out experiments (alternative-approaches).

Adapted from PR #7's `openevolve/extract_embeddings.py` (branch
`openevolve-integration`), generalized so any checkpoint + config pair can be
frozen, not just exp1-infonce. Used here to (a) reproduce the PR #7 exp1
frozen embeddings as a validation of this script, and (b) freeze the
exp4-resnet18-infonce checkpoint so both backbones can be compared under an
identical, optimized read-out.

Constraints honored (per tasking):
- CPU only: device is hardcoded to "cpu" and CUDA_VISIBLE_DEVICES is cleared
  before torch is imported. No GPU jobs, no training.
- The live checkout (C:/Users/nicol/lunar-x-view/solution) is read STRICTLY
  READ-ONLY: its src/ is imported in place, nothing is written there, and its
  MLFlow database is never touched (no logger is constructed).
- All outputs (.npz, metadata) go to this workspace's gitignored cache/.
- batch_size <= 64, num_workers=0, float32.

Usage (from this workspace):

    PY=C:/Users/nicol/lunar-x-view/solution/.venv/Scripts/python.exe
    $PY prototypes/extract_frozen.py \
        --live-repo C:/Users/nicol/lunar-x-view/solution \
        --checkpoint checkpoints/exp1-infonce/best-epoch=12.ckpt \
        --config configs/default.yaml --override loss.type=infonce \
        --output-dir cache --prefix exp1 --determinism-check

    $PY prototypes/extract_frozen.py \
        --live-repo C:/Users/nicol/lunar-x-view/solution \
        --checkpoint checkpoints/exp4-resnet18-infonce/best-epoch=06.ckpt \
        --config configs/exp4_resnet18_infonce.yaml \
        --override model.pretrained=false \
        --output-dir cache --prefix exp4 --determinism-check

`model.pretrained=false` is safe for checkpoint extraction: the architecture
is identical and load_state_dict overwrites every parameter and Buffer
(including BatchNorm running stats), so the ImageNet init is never used. It
only prevents a torchvision weight download.

Outputs (under --output-dir, gitignored):
    <prefix>_frozen_val.npz           query_emb, gallery_emb, gallery_pos, true_xy
    <prefix>_frozen_confirmation.npz  same gallery, confirmation-split queries
    <prefix>_extraction_metadata.json checkpoint sha256, resolved config, shapes
"""

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# Force CPU before torch is imported anywhere.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np


def sha256_file(path: Path) -> str:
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
    p.add_argument("--config", action="append", default=[],
                   help="YAML config relative to --live-repo, layered on "
                        "configs/default.yaml; repeatable (default: just default.yaml)")
    p.add_argument("--override", action="append", default=[],
                   help="dotlist override, e.g. loss.type=infonce; repeatable")
    p.add_argument("--output-dir", default="cache",
                   help="output directory for .npz files (default: cache/)")
    p.add_argument("--prefix", default="frozen",
                   help="output filename prefix (default: frozen)")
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

    # Add the live repo's src/ to the path so we use its exact code (read-only).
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
    print("Frozen-embedding extraction (CPU-only, read-only live checkout)")
    print("=" * 70)
    print(f"Live repo     : {live_repo}")
    print(f"Checkpoint    : {ckpt_path}")
    print(f"Output dir    : {output_dir}  (prefix: {args.prefix})")
    print(f"Batch size    : {args.batch_size} (CPU constraint: <= 64)")
    print(f"Gallery stride: {args.gallery_stride_px} px")
    print(f"Device        : cpu (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r})")
    print()

    # ----- Resolve config: default.yaml base + --config layers + --override dotlist -----
    config_paths = [str(live_repo / "configs" / "default.yaml")] + [
        str(live_repo / c) if not Path(c).is_absolute() else c for c in args.config]
    cfg = load_config(config_paths, args.override)
    print(f"Config files: {[Path(c).name for c in config_paths]}")
    print(f"Overrides   : {args.override}")
    print(f"  model.backbone={cfg.model.backbone}  embed_dim={cfg.model.embed_dim}  "
          f"bn_neck={cfg.model.bn_neck}  pretrained={cfg.model.get('pretrained')}")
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

    # ----- Build gallery (CPU) -----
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
    val_npz = output_dir / f"{args.prefix}_frozen_val.npz"
    np.savez(
        val_npz,
        query_emb=q_val["z_pano"].numpy().astype(np.float32),
        gallery_emb=gallery.embeddings.numpy().astype(np.float32),
        gallery_pos=gallery.positions_m.astype(np.float64),
        true_xy=q_val["xy"].astype(np.float64),
    )
    print(f"Saved: {val_npz}")

    conf_npz = output_dir / f"{args.prefix}_frozen_confirmation.npz"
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
            "files": [str(Path(c).name) for c in config_paths],
            "overrides": args.override,
            "model_backbone": str(cfg.model.backbone),
            "model_embed_dim": int(cfg.model.embed_dim),
            "model_bn_neck": bool(cfg.model.bn_neck),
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
    meta_path = output_dir / f"{args.prefix}_extraction_metadata.json"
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
