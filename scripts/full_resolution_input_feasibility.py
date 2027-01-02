#!/usr/bin/env python3
"""
Bounded full-resolution input feasibility smoke for the existing newmodel
ResNet-18 InfoNCE checkpoint — preparation only, NO training.

Objective: determine whether the existing newmodel best-epoch=11 checkpoint
can strict-load and encode a controlled 2x panorama input (1600x162 versus
the current 800x81), and measure the resource cost before any resolution
training ablation is considered. No architecture change: ResNet is fully
convolutional + global average pool, so the same weights accept any input
size; this script measures whether that works in practice and what it costs.

Scope freeze (bounded work, fixed before running):
- CPU only (CUDA_VISIBLE_DEVICES cleared before torch import), num_workers=0,
  project venv, no downloads (model.pretrained=false; justified by the
  strict-load overwrite verification in phase B), no shared-venv changes.
- At most 8 TRAIN/validation panoramas with allowed labels (seed-42 spatial
  block split, edge-margin filtered, same rules as the training datamodule).
  No test panoramas, no test labels.
- Small 800x81 and 1600x162 caches built with the existing deterministic BOX
  area-average path (src/pano_cache.py); 800x81 outputs verified
  byte/pixel-identical against the existing verified train cache.
- Strict checkpoint load with explicit overwrite verification, then encoding
  smoke at both resolutions (batch 1), per-image runtime, free/peak RAM,
  embedding shapes, finite values, determinism.
- Optional end-to-end shape/bounds/finite smoke: one <=500-position gallery
  (map patches are resolution-independent) + the same <=8 queries at each
  pano resolution. NOT an accuracy evaluation; no localization metrics are
  computed or reported.
- STOP immediately if free RAM falls below the guard (default 3 GiB).
- NOT run (documented as blockers in the report): 3200x353, native
  6965x706, full cache build, full validation, full test inference,
  training, pseudo-labeling, submission.

All generated outputs stay in the gitignored cache/ directory. Read-only
inputs: the checkpoint, the training config, the full-resolution TRAIN
panoramas, and the resolved project data root (verified 800x81 cache, map,
labels).

Usage:
    python scripts/full_resolution_input_feasibility.py \
        --full-res-dir "C:/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/train_extracted/train/panoramas" \
        --checkpoint "C:/Users/nicol/orca/workspaces/solution/alternative-approaches/checkpoints/newmodel-resnet18-infonce-800x81-lr5e4/best-epoch=11.ckpt" \
        --train-config "C:/Users/nicol/orca/workspaces/solution/alternative-approaches/configs/newmodel_resnet18_infonce_800x81_lr5e4.yaml" \
        --output-dir cache/full_resolution_input_feasibility
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only, before torch import

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import torch
from PIL import Image

from config import find_train_dir, load_config, resolve_data_root
from data_loading import LunarMap
from encoders import ResNetEncoder
from evaluate import encode_queries
from localization import MapGallery, knn_localize
from pair_dataset import PanoMapPairDataset, spatial_block_split
from pano_cache import (
    PANO_FULL_HEIGHT,
    PANO_FULL_WIDTH,
    array_checksum,
    convert_one,
    file_sha256,
    target_size,
)
from triplet_module import CrossViewTripletModule

# Controlled resolutions: current cache vs the 2x proposal. Both are
# isotropic (aniso=1) BOX area-average reductions of the 6965x706 originals.
RESOLUTIONS = {
    "800x81": dict(max_dim=800, aniso=1.0),
    "1600x162": dict(max_dim=1600, aniso=1.0),
}

DEFAULT_RAM_GUARD_GB = 3.0
DEFAULT_MAX_PANORAMAS = 8
DEFAULT_GALLERY_POSITIONS = 500


# ---------------------------------------------------------------------------
# Resource guards (Windows GlobalMemoryStatusEx / GetProcessMemoryInfo)
# ---------------------------------------------------------------------------

def free_ram_gb() -> float:
    """Free physical RAM in GiB (Windows GlobalMemoryStatusEx)."""
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    s = MEMORYSTATUSEX()
    s.dwLength = ctypes.sizeof(s)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.ullAvailPhys / 1024**3


def process_memory_gb():
    """Current/peak working set of this process in GiB (None if unavailable)."""
    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                               ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = kernel32.GetCurrentProcess()
        ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        if not ok:
            return None
        return {
            "working_set_gb": counters.WorkingSetSize / 1024**3,
            "peak_working_set_gb": counters.PeakWorkingSetSize / 1024**3,
        }
    except Exception:  # noqa: BLE001 - "where available"
        return None


class RamGuardTripped(RuntimeError):
    """Free RAM fell below the stop guard; the smoke must stop immediately."""


def check_ram_guard(threshold_gb: float, phase: str) -> float:
    """Return free RAM; raise RamGuardTripped if below the stop guard."""
    free = free_ram_gb()
    if free < threshold_gb:
        raise RamGuardTripped(
            f"free RAM {free:.2f} GiB below guard {threshold_gb:.2f} GiB at phase {phase!r}; "
            "stopping immediately")
    return free


# ---------------------------------------------------------------------------
# Panorama selection (deterministic, allowed labels only)
# ---------------------------------------------------------------------------

def select_panoramas(labels, bounds, n_train=4, n_val=4, seed=42,
                     val_fraction=0.15, grid=8, edge_margin_m=250.0):
    """Select <= n_train + n_val TRAIN/val panoramas with allowed labels.

    Uses the same seed-42 spatial block split and edge-margin rule as the
    training datamodule (lit_data.py / PanoMapPairDataset), then a seeded
    subsample. Returns a list of dicts: index (positional into labels),
    pano_id, split, x, y. Deterministic for a fixed seed and labels file.
    """
    tr_idx, val_idx = spatial_block_split(labels, bounds, val_fraction, grid, seed)
    x = labels["x"].to_numpy()
    y = labels["y"].to_numpy()
    d_min = np.minimum.reduce([
        x - bounds["xmin"], bounds["xmax"] - x,
        y - bounds["ymin"], bounds["ymax"] - y,
    ])
    ok = d_min >= edge_margin_m
    tr_idx = tr_idx[ok[tr_idx]]
    val_idx = val_idx[ok[val_idx]]
    rng = np.random.default_rng(seed)
    tr_sel = np.sort(rng.choice(tr_idx, size=min(n_train, len(tr_idx)), replace=False))
    va_sel = np.sort(rng.choice(val_idx, size=min(n_val, len(val_idx)), replace=False))
    out = []
    for idx, split in [(int(i), "train") for i in tr_sel] + [(int(i), "val") for i in va_sel]:
        row = labels.iloc[idx]
        out.append({
            "index": idx,
            "pano_id": str(row["panorama_id"]),
            "split": split,
            "x": float(row["x"]),
            "y": float(row["y"]),
        })
    return out


# ---------------------------------------------------------------------------
# Phase A: bounded cache build + equivalence verification
# ---------------------------------------------------------------------------

def build_and_verify_caches(selected, full_res_dir: Path, verified_cache_dir: Path,
                            output_dir: Path, ram_guard_gb: float):
    """Build small 800x81 + 1600x162 caches; verify 800x81 vs the verified cache.

    Returns (report_dict, cache_dirs) where cache_dirs maps resolution tag to
    the generated cache directory.
    """
    report = {"resolutions": {}, "equivalence": []}
    cache_dirs = {}
    for tag, spec in RESOLUTIONS.items():
        size = target_size(PANO_FULL_WIDTH, PANO_FULL_HEIGHT, spec["max_dim"], spec["aniso"])
        cache_dir = output_dir / f"panoramas_{tag}"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_dirs[tag] = cache_dir
        entries = []
        for sel in selected:
            check_ram_guard(ram_guard_gb, f"cache-build:{tag}:{sel['pano_id']}")
            src = full_res_dir / sel["pano_id"]
            dst = cache_dir / sel["pano_id"]
            if not src.is_file():
                raise FileNotFoundError(f"full-resolution source missing: {src}")
            with Image.open(src) as im:
                src_size, src_mode = im.size, im.mode
            t0 = time.perf_counter()
            status, _ = convert_one((str(src), str(dst), size, "box", True))
            dt = time.perf_counter() - t0
            if status != "ok":
                raise RuntimeError(f"cache conversion failed for {sel['pano_id']}: {status}")
            with Image.open(dst) as im:
                out_size, out_mode = im.size, im.mode
                arr = np.array(im)
            entries.append({
                "pano_id": sel["pano_id"],
                "split": sel["split"],
                "src_size": list(src_size),
                "src_mode": src_mode,
                "out_size": list(out_size),
                "out_mode": out_mode,
                "expected_size": list(size),
                "file_sha256": file_sha256(dst),
                "array_sha256": array_checksum(arr),
                "convert_seconds": dt,
                "convert_bytes": dst.stat().st_size,
            })
        report["resolutions"][tag] = {
            "target_size_wh": list(size),
            "max_dim": spec["max_dim"],
            "aniso": spec["aniso"],
            "resample": "box",
            "entries": entries,
        }

    # Equivalence: generated 800x81 must be byte- and pixel-identical to the
    # existing verified train cache for the same IDs.
    tag = "800x81"
    gen_dir = cache_dirs[tag]
    for sel in selected:
        pid = sel["pano_id"]
        gen = gen_dir / pid
        ver = verified_cache_dir / pid
        if not ver.is_file():
            raise FileNotFoundError(f"verified cache file missing: {ver}")
        same_bytes = file_sha256(gen) == file_sha256(ver)
        with Image.open(gen) as im:
            a = np.array(im)
        with Image.open(ver) as im:
            b = np.array(im)
        same_pixels = bool(a.shape == b.shape and array_checksum(a) == array_checksum(b)
                           and np.array_equal(a, b))
        report["equivalence"].append({
            "pano_id": pid,
            "byte_identical": same_bytes,
            "pixel_identical": same_pixels,
            "generated_sha256": file_sha256(gen),
            "verified_sha256": file_sha256(ver),
        })
    return report, cache_dirs


# ---------------------------------------------------------------------------
# Phase B: strict checkpoint load + overwrite verification
# ---------------------------------------------------------------------------

def _param_fingerprint(model) -> float:
    """Cheap fingerprint of all parameter values (detects init differences)."""
    total = 0.0
    for p in model.parameters():
        total += float(p.detach().double().sum())
    return total


def verify_strict_load(cfg, state_dict, ram_guard_gb: float):
    """Strict-load the checkpoint and verify it overwrites ALL params/buffers.

    Builds two models with different init seeds (pretrained=false, so no
    download), strict-loads the same state dict into both, and verifies:
    1. strict=True succeeds (exact key coverage: no missing/unexpected keys);
    2. the two inits differed before loading (fingerprint), so a successful
       load genuinely overwrote init values;
    3. after loading, all parameters are bit-identical across the two
       instances and forward outputs match exactly at BOTH resolutions
       (800x81 and 1600x162 probes) — init no longer matters;
    4. non-persistent buffers (input_mean/input_std) hold the ImageNet
       constants (they are init-time constants, not checkpoint keys).

    Returns (model, report_dict).
    """
    check_ram_guard(ram_guard_gb, "strict-load:build")
    torch.manual_seed(123)
    m1 = CrossViewTripletModule(cfg)
    torch.manual_seed(999)
    m2 = CrossViewTripletModule(cfg)
    fp1_before = _param_fingerprint(m1)
    fp2_before = _param_fingerprint(m2)
    inits_differ = fp1_before != fp2_before

    check_ram_guard(ram_guard_gb, "strict-load:load")
    m1.load_state_dict(state_dict, strict=True)
    m2.load_state_dict(state_dict, strict=True)

    model_keys = set(m1.state_dict().keys())
    ckpt_keys = set(state_dict.keys())
    missing = sorted(model_keys - ckpt_keys)
    unexpected = sorted(ckpt_keys - model_keys)

    params_identical = all(
        torch.equal(p1.detach(), p2.detach())
        for (_, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()))
    buffers_identical = all(
        torch.equal(b1.detach(), b2.detach())
        for (_, b1), (_, b2) in zip(m1.named_buffers(), m2.named_buffers()))
    fp1_after = _param_fingerprint(m1)
    load_changed_values = fp1_after != fp1_before

    m1.eval()
    m2.eval()
    probes = {}
    for tag, (h, w) in {"800x81": (81, 800), "1600x162": (162, 1600)}.items():
        g = torch.Generator().manual_seed(42)
        probe = torch.rand(1, 1, h, w, generator=g)
        with torch.no_grad():
            raw1, z1 = m1.encode_pano(probe)
            raw2, z2 = m2.encode_pano(probe)
        probes[tag] = {
            "probe_shape": [1, 1, h, w],
            "embed_shape": list(z1.shape),
            "finite": bool(torch.isfinite(z1).all() and torch.isfinite(raw1).all()),
            "cross_instance_identical": bool(torch.equal(z1, z2) and torch.equal(raw1, raw2)),
        }

    enc = m1.pano_encoder
    imagenet_const_ok = bool(
        torch.equal(enc.input_mean.flatten(), torch.tensor(ResNetEncoder.IMAGENET_MEAN))
        and torch.equal(enc.input_std.flatten(), torch.tensor(ResNetEncoder.IMAGENET_STD)))

    report = {
        "strict_load_ok": True,
        "state_dict_keys": len(ckpt_keys),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "inits_differed_before_load": inits_differ,
        "load_changed_values": load_changed_values,
        "params_identical_across_inits": params_identical,
        "buffers_identical_across_inits": buffers_identical,
        "imagenet_norm_buffers_are_constants": imagenet_const_ok,
        "probes": probes,
        "pretrained_false_justified": bool(
            not missing and not unexpected and inits_differ and load_changed_values
            and params_identical and buffers_identical
            and all(p["cross_instance_identical"] for p in probes.values())),
    }
    return m1, m2, report


# ---------------------------------------------------------------------------
# Phase C: encoding smoke at both resolutions (batch 1, per-image timing)
# ---------------------------------------------------------------------------

def encoding_smoke(model, model2, cache_dirs, selected, ram_guard_gb: float):
    """Encode every selected panorama at each resolution; measure cost.

    Batch 1 throughout (per-image runtime; most memory-conservative). Checks
    embedding shape, finite values, repeat-determinism, and cross-instance
    determinism (model vs the second strict-loaded instance) on the first ID.
    """
    report = {}
    for tag, cache_dir in cache_dirs.items():
        check_ram_guard(ram_guard_gb, f"encode:{tag}:start")
        free_before = free_ram_gb()
        entries = []
        for i, sel in enumerate(selected):
            check_ram_guard(ram_guard_gb, f"encode:{tag}:{sel['pano_id']}")
            pid = sel["pano_id"]
            with Image.open(cache_dir / pid) as im:
                arr = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
            t = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0).unsqueeze(0)
            t0 = time.perf_counter()
            with torch.no_grad():
                raw, z = model.encode_pano(t)
            dt = time.perf_counter() - t0
            with torch.no_grad():
                raw_r, z_r = model.encode_pano(t)
            entry = {
                "pano_id": pid,
                "split": sel["split"],
                "input_shape": list(t.shape),
                "embed_shape": list(z.shape),
                "finite": bool(torch.isfinite(z).all() and torch.isfinite(raw).all()),
                "raw_norm": float(raw.norm(dim=1).mean()),
                "encode_seconds": dt,
                "repeat_deterministic": bool(torch.equal(z, z_r) and torch.equal(raw, raw_r)),
            }
            if i == 0 and model2 is not None:
                with torch.no_grad():
                    raw2, z2 = model2.encode_pano(t)
                entry["cross_instance_deterministic"] = bool(
                    torch.equal(z, z2) and torch.equal(raw, raw2))
            entries.append(entry)
        free_after = free_ram_gb()
        times = [e["encode_seconds"] for e in entries]
        report[tag] = {
            "batch_size": 1,
            "n_images": len(entries),
            "entries": entries,
            "encode_seconds_mean": float(np.mean(times)),
            "encode_seconds_max": float(np.max(times)),
            "encode_seconds_total": float(np.sum(times)),
            "free_ram_gb_before": free_before,
            "free_ram_gb_after": free_after,
            "process_memory": process_memory_gb(),
        }
    return report


# ---------------------------------------------------------------------------
# Phase D: bounded end-to-end gallery + query smoke (shape/bounds/finite only)
# ---------------------------------------------------------------------------

def gallery_smoke(model, lmap, labels_csv, selected, cache_dirs, cfg,
                  max_positions: int, ram_guard_gb: float):
    """One <=max_positions gallery + the same queries at each pano resolution.

    Shape/bounds/finite verification ONLY — no localization metrics are
    computed (this is not an accuracy evaluation). The gallery encodes 64x64
    map patches (patch tower, resolution-independent), so it is built once
    and reused for both query resolutions.
    """
    check_ram_guard(ram_guard_gb, "gallery:build")
    patch_size = int(cfg.data.patch_size)
    free_before = free_ram_gb()
    t0 = time.perf_counter()
    gallery = MapGallery(
        lmap, model, patch_size=patch_size, stride_px=int(cfg.eval.gallery_stride_px),
        max_positions=max_positions, batch_size=64, seed=int(cfg.seed)).build(device="cpu")
    gallery_seconds = time.perf_counter() - t0
    g = gallery.embeddings
    gallery_report = {
        "positions": int(g.shape[0]),
        "embed_shape": list(g.shape),
        "finite": bool(torch.isfinite(g).all()),
        "build_seconds": gallery_seconds,
        "patch_size": patch_size,
        "stride_px": int(cfg.eval.gallery_stride_px),
        "max_positions_cap": max_positions,
    }

    indices = [s["index"] for s in selected]
    bounds = lmap.bounds
    eps = 1e-3
    per_resolution = {}
    for tag, cache_dir in cache_dirs.items():
        check_ram_guard(ram_guard_gb, f"gallery:queries:{tag}")
        ds = PanoMapPairDataset(
            pano_dir=cache_dir, labels_csv=labels_csv, lunar_map=lmap,
            indices=indices, patch_size=patch_size, downscale=1,
            yaw_augment=False, photometric=False, jitter_m=0.0,
            hard_negatives=0, seed=int(cfg.seed), edge_margin_m=0.0)
        t0 = time.perf_counter()
        q = encode_queries(model, ds, batch_size=1, max_samples=0, device="cpu")
        query_seconds = time.perf_counter() - t0
        loc = knn_localize(q["z_pano"], gallery, top_k=int(cfg.eval.top_k),
                           temperature=float(cfg.eval.temperature))
        est = loc["est_xy"].numpy()
        top1 = loc["top1_xy"].numpy()

        def _in_bounds(xy):
            return bool(
                (xy[:, 0] >= bounds["xmin"] - eps).all()
                and (xy[:, 0] <= bounds["xmax"] + eps).all()
                and (xy[:, 1] >= bounds["ymin"] - eps).all()
                and (xy[:, 1] <= bounds["ymax"] + eps).all())

        per_resolution[tag] = {
            "n_queries": int(q["z_pano"].shape[0]),
            "z_pano_shape": list(q["z_pano"].shape),
            "z_patch_shape": list(q["z_patch"].shape),
            "z_pano_finite": bool(torch.isfinite(q["z_pano"]).all()),
            "z_patch_finite": bool(torch.isfinite(q["z_patch"]).all()),
            "est_xy_shape": list(est.shape),
            "est_xy_finite": bool(np.isfinite(est).all()),
            "est_xy_in_map_bounds": _in_bounds(est),
            "top1_xy_finite": bool(np.isfinite(top1).all()),
            "top1_xy_in_map_bounds": _in_bounds(top1),
            "top1_sim_finite": bool(torch.isfinite(loc["top1_sim"]).all()),
            "query_encode_seconds": query_seconds,
            "pano_input_hw": [int(ds[0]["pano"].shape[-2]), int(ds[0]["pano"].shape[-1])],
        }
    return {
        "gallery": gallery_report,
        "per_resolution": per_resolution,
        "free_ram_gb_before": free_before,
        "free_ram_gb_after": free_ram_gb(),
        "process_memory": process_memory_gb(),
        "note": "shape/bounds/finite verification only; no accuracy metrics computed",
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--full-res-dir", type=Path, required=True,
                   help="dir with full-resolution TRAIN panorama PNGs (read-only)")
    p.add_argument("--checkpoint", type=Path, required=True,
                   help="newmodel .ckpt to strict-load (read-only)")
    p.add_argument("--train-config", type=Path, required=True,
                   help="training config YAML the checkpoint was produced with (read-only)")
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "cache" / "full_resolution_input_feasibility",
                   help="gitignored output dir for generated caches + report")
    p.add_argument("--max-panoramas", type=int, default=DEFAULT_MAX_PANORAMAS,
                   help="cap on selected TRAIN+val panoramas (default 8)")
    p.add_argument("--gallery-positions", type=int, default=DEFAULT_GALLERY_POSITIONS,
                   help="cap on gallery positions (default 500); 0 skips phase D")
    p.add_argument("--ram-guard-gb", type=float, default=DEFAULT_RAM_GUARD_GB,
                   help="stop if free RAM falls below this many GiB (default 3.0)")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "task": "bounded full-resolution input feasibility smoke (preparation only, no training)",
        "ram_guard_gb": args.ram_guard_gb,
        "status": "started",
        "free_ram_gb_at_start": free_ram_gb(),
        "process_memory_at_start": process_memory_gb(),
        "torch_threads": torch.get_num_threads(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    }
    try:
        check_ram_guard(args.ram_guard_gb, "start")

        # Config: repo default.yaml base + the read-only training config layer,
        # with model.pretrained=false (no downloads). Phase B verifies that the
        # strict checkpoint load overwrites every parameter/buffer, which is
        # what makes pretrained=false safe here.
        cfg = load_config(
            [str(REPO_ROOT / "configs" / "default.yaml"), str(args.train_config)],
            ["model.pretrained=false"])
        report["config"] = {
            "base": str(REPO_ROOT / "configs" / "default.yaml"),
            "layer": str(args.train_config),
            "overrides": ["model.pretrained=false"],
            "backbone": str(cfg.model.backbone),
            "embed_dim": int(cfg.model.embed_dim),
            "loss_type": str(cfg.loss.type),
            "patch_size": int(cfg.data.patch_size),
            "seed": int(cfg.seed),
        }

        # Resolved project data root (read-only): verified cache, map, labels.
        data_root = resolve_data_root(cfg.data.get("root") or None)
        train_dir = find_train_dir(data_root)
        verified_cache_dir = train_dir / str(cfg.data.pano_dirname)
        labels_csv = train_dir / "labels.csv"
        lmap = LunarMap(train_dir / "map")
        import pandas as pd
        labels = pd.read_csv(labels_csv)
        report["data_root"] = str(data_root)
        report["verified_cache_dir"] = str(verified_cache_dir)
        report["full_res_dir"] = str(args.full_res_dir)
        report["checkpoint"] = str(args.checkpoint)

        # Selection: at most --max-panoramas TRAIN/val panoramas, allowed labels.
        n_train = args.max_panoramas // 2
        n_val = args.max_panoramas - n_train
        selected = select_panoramas(
            labels, lmap.bounds, n_train=n_train, n_val=n_val, seed=int(cfg.seed),
            val_fraction=float(cfg.data.val_fraction), grid=int(cfg.data.grid),
            edge_margin_m=float(cfg.data.edge_margin_m))
        report["selected"] = selected
        print(f"selected {len(selected)} panoramas: "
              + ", ".join(f"{s['pano_id']}({s['split']})" for s in selected), flush=True)

        # Phase A: bounded cache build + equivalence vs the verified cache.
        print("phase A: building small 800x81 + 1600x162 caches ...", flush=True)
        cache_report, cache_dirs = build_and_verify_caches(
            selected, args.full_res_dir, verified_cache_dir, out_dir, args.ram_guard_gb)
        report["cache"] = cache_report
        n_eq = len(cache_report["equivalence"])
        n_eq_ok = sum(1 for e in cache_report["equivalence"]
                      if e["byte_identical"] and e["pixel_identical"])
        print(f"  800x81 equivalence: {n_eq_ok}/{n_eq} byte+pixel identical", flush=True)
        if n_eq_ok != n_eq:
            raise RuntimeError("800x81 cache equivalence FAILED against the verified cache")

        # Phase B: strict load + overwrite verification.
        print("phase B: strict checkpoint load + overwrite verification ...", flush=True)
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        state_dict = state["state_dict"]
        report["checkpoint_meta"] = {
            "epoch": state.get("epoch"),
            "global_step": state.get("global_step"),
            "pytorch_lightning_version": state.get("pytorch-lightning_version"),
        }
        model, model2, load_report = verify_strict_load(cfg, state_dict, args.ram_guard_gb)
        report["strict_load"] = load_report
        print(f"  strict load ok; pretrained=false justified: "
              f"{load_report['pretrained_false_justified']}", flush=True)
        if not load_report["pretrained_false_justified"]:
            raise RuntimeError("strict-load overwrite verification FAILED")

        # Phase C: encoding smoke at both resolutions.
        print("phase C: encoding smoke (batch 1, per-image timing) ...", flush=True)
        report["encoding"] = encoding_smoke(model, model2, cache_dirs, selected,
                                            args.ram_guard_gb)
        for tag, r in report["encoding"].items():
            print(f"  {tag}: mean {r['encode_seconds_mean']*1000:.0f} ms/image, "
                  f"max {r['encode_seconds_max']*1000:.0f} ms, "
                  f"free RAM {r['free_ram_gb_before']:.2f}->{r['free_ram_gb_after']:.2f} GiB",
                  flush=True)
        del model2  # second instance no longer needed

        # Phase D: bounded gallery + query end-to-end smoke (optional).
        if args.gallery_positions > 0:
            print(f"phase D: gallery smoke (<= {args.gallery_positions} positions) ...",
                  flush=True)
            report["gallery_smoke"] = gallery_smoke(
                model, lmap, labels_csv, selected, cache_dirs, cfg,
                args.gallery_positions, args.ram_guard_gb)
            gr = report["gallery_smoke"]
            print(f"  gallery: {gr['gallery']['positions']} positions, "
                  f"finite={gr['gallery']['finite']}", flush=True)
            for tag, r in gr["per_resolution"].items():
                print(f"  {tag}: queries={r['n_queries']} est_in_bounds="
                      f"{r['est_xy_in_map_bounds']} finite={r['est_xy_finite']}", flush=True)
        else:
            report["gallery_smoke"] = {"skipped": "gallery-positions=0"}

        report["status"] = "completed"
    except RamGuardTripped as e:
        report["status"] = "stopped_ram_guard"
        report["stop_reason"] = str(e)
        print(f"RAM GUARD TRIPPED: {e}", flush=True)
    except Exception as e:  # noqa: BLE001 - report then fail loudly
        report["status"] = "failed"
        report["error"] = f"{type(e).__name__}: {e}"
        print(f"FAILED: {type(e).__name__}: {e}", flush=True)
        raise
    finally:
        report["free_ram_gb_at_end"] = free_ram_gb()
        report["process_memory_at_end"] = process_memory_gb()
        report_path = out_dir / "report.json"
        report_path.write_text(json.dumps(report, indent=2))
        print(f"report written to {report_path}", flush=True)

    if report["status"] != "completed":
        sys.exit(2)
    print("smoke completed within bounds", flush=True)


if __name__ == "__main__":
    main()
