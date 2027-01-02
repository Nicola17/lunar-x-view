#!/usr/bin/env python3
"""
Gate 1 — GPU memory smoke for the 1600x162 controlled ablation.

Builds the controlled model from configs/newmodel_resnet18_infonce_1600x162.yaml,
runs the intended fp32 forward+backward at the target batch size on random
input of shape (B, 1, 162, 1600), measures peak VRAM, and aborts if peak
exceeds the threshold (default 10 GB on the RTX 4070 12 GB).

This script is NOT executed during CPU-only preparation. It is the explicit,
invokable Gate-1 command referenced in docs/newmodel-1600x162-execution.md §6.
Run it only after owner authorization, on an idle GPU, under scripts/ram_guard.py.

Usage (after authorization, from the workspace root):
    python scripts/ram_guard.py -- \
        python scripts/gpu_memory_smoke_1600x162.py \
            --config configs/newmodel_resnet18_infonce_1600x162.yaml \
            --batch-size 32 --vram-threshold-gb 10

Fallback (if batch 32 exceeds the VRAM threshold):
    python scripts/ram_guard.py -- \
        python scripts/gpu_memory_smoke_1600x162.py \
            --config configs/newmodel_resnet18_infonce_1600x162.yaml \
            --batch-size 16 --accumulate-grad-batches 2 --vram-threshold-gb 10
    # batch 16 x accum 2 = effective batch 32 (preserved)

CPU/mock testing (no GPU required):
    python scripts/gpu_memory_smoke_1600x162.py --validate-args --batch-size 32
    python scripts/gpu_memory_smoke_1600x162.py --validate-args --batch-size 16 --accumulate-grad-batches 2

Exit codes:
    0 = smoke passed (peak VRAM within threshold)
    2 = argument validation failed
    3 = VRAM threshold exceeded (abort; use the batch-16 + accum-2 fallback)
    4 = free-RAM launch gate failed (run under scripts/ram_guard.py instead)
    5 = CUDA unavailable (this script requires a GPU; do not run on CPU-only prep)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

DEFAULT_CONFIG = REPO_ROOT / "configs" / "newmodel_resnet18_infonce_1600x162.yaml"
DEFAULT_BASE = REPO_ROOT / "configs" / "default.yaml"

# Gate-1 constants (from docs/newmodel-1600x162-execution.md §7)
DEFAULT_VRAM_THRESHOLD_GB = 10.0
DEFAULT_BATCH_SIZE = 32
DEFAULT_ACCUM = 1
FALLBACK_BATCH_SIZE = 16
FALLBACK_ACCUM = 2
TARGET_EFFECTIVE_BATCH = 32
INPUT_HW = (162, 1600)  # (H, W) for 1600x162 panoramas
MIN_LAUNCH_RAM_GB = 6.0


# ---------------------------------------------------------------------------
# Pure/validation functions (unit-testable without a GPU)
# ---------------------------------------------------------------------------

def validate_args(batch_size: int, accumulate_grad_batches: int,
                  vram_threshold_gb: float) -> tuple[bool, str]:
    """Validate smoke arguments. Returns (ok, message)."""
    if batch_size <= 0:
        return False, f"batch_size must be > 0, got {batch_size}"
    if accumulate_grad_batches <= 0:
        return False, f"accumulate_grad_batches must be > 0, got {accumulate_grad_batches}"
    if vram_threshold_gb <= 0:
        return False, f"vram_threshold_gb must be > 0, got {vram_threshold_gb}"
    effective = batch_size * accumulate_grad_batches
    if effective != TARGET_EFFECTIVE_BATCH:
        return False, (f"effective batch {effective} != target {TARGET_EFFECTIVE_BATCH}; "
                       f"use batch {TARGET_EFFECTIVE_BATCH}//accum 1 or the "
                       f"fallback batch {FALLBACK_BATCH_SIZE} + accum {FALLBACK_ACCUM}")
    return True, f"args OK: batch={batch_size} accum={accumulate_grad_batches} effective={effective}"


def check_vram_threshold(peak_bytes: int, threshold_gb: float) -> tuple[bool, str]:
    """Return (within_threshold, message) for a measured peak VRAM."""
    peak_gb = peak_bytes / (1024 ** 3)
    if peak_gb <= threshold_gb:
        return True, f"peak VRAM {peak_gb:.2f} GiB <= {threshold_gb:.2f} GiB threshold — PASS"
    return False, (f"peak VRAM {peak_gb:.2f} GiB > {threshold_gb:.2f} GiB threshold — ABORT; "
                   f"use fallback batch={FALLBACK_BATCH_SIZE} "
                   f"accumulate_grad_batches={FALLBACK_ACCUM} (effective batch preserved at "
                   f"{TARGET_EFFECTIVE_BATCH})")


def effective_batch(batch_size: int, accumulate_grad_batches: int) -> int:
    """Effective batch = per-step batch x accumulation steps."""
    return batch_size * accumulate_grad_batches


def is_fallback_configuration(batch_size: int, accumulate_grad_batches: int) -> bool:
    """True if this is the documented Gate-1 fallback (batch 16 + accum 2)."""
    return (batch_size == FALLBACK_BATCH_SIZE
            and accumulate_grad_batches == FALLBACK_ACCUM)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(DEFAULT_CONFIG),
                   help="controlled config YAML (layered on configs/default.yaml)")
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                   help=f"per-step batch size (default: {DEFAULT_BATCH_SIZE})")
    p.add_argument("--accumulate-grad-batches", type=int, default=DEFAULT_ACCUM,
                   help=f"gradient accumulation steps (default: {DEFAULT_ACCUM}); "
                        f"fallback: {FALLBACK_BATCH_SIZE} + {FALLBACK_ACCUM} = effective {TARGET_EFFECTIVE_BATCH}")
    p.add_argument("--vram-threshold-gb", type=float, default=DEFAULT_VRAM_THRESHOLD_GB,
                   help=f"abort if peak VRAM exceeds this (default: {DEFAULT_VRAM_THRESHOLD_GB} GB)")
    p.add_argument("--validate-args", action="store_true",
                   help="only validate arguments and exit (no GPU, no model build); "
                        "for CPU-only CI testing")
    p.add_argument("--skip-ram-check", action="store_true",
                   help="skip the free-RAM launch pre-check (only when already under ram_guard.py)")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# GPU smoke execution (requires CUDA; NOT run during CPU-only preparation)
# ---------------------------------------------------------------------------

def run_smoke(args) -> int:
    """Execute the GPU memory smoke. Returns exit code."""
    # Argument validation first (always, even on GPU)
    ok, msg = validate_args(args.batch_size, args.accumulate_grad_batches,
                            args.vram_threshold_gb)
    print(f"[gate1-smoke] {msg}", flush=True)
    if not ok:
        return 2

    if args.validate_args:
        print("[gate1-smoke] --validate-args: argument validation passed; exiting without GPU work.",
              flush=True)
        return 0

    # Free-RAM launch pre-check (unless already under ram_guard.py)
    if not args.skip_ram_check:
        try:
            from ram_guard import read_free_ram_bytes, check_launch_gate
            free = read_free_ram_bytes()
            ok, msg = check_launch_gate(free, int(MIN_LAUNCH_RAM_GB * 1024 ** 3))
            print(f"[gate1-smoke] RAM pre-check: {msg}", flush=True)
            if not ok:
                print("[gate1-smoke] Hint: launch via scripts/ram_guard.py for an enforceable guard.",
                      flush=True)
                return 4
        except ImportError:
            print("[gate1-smoke] WARNING: ram_guard not importable; skipping RAM pre-check.",
                  flush=True)

    # CUDA availability
    import torch
    if not torch.cuda.is_available():
        print("[gate1-smoke] ERROR: CUDA is not available. Gate 1 requires a GPU. "
              "Do not run this during CPU-only preparation.", flush=True)
        return 5

    device = torch.device("cuda")
    print(f"[gate1-smoke] device: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"[gate1-smoke] total VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GiB",
          flush=True)

    # Build the controlled model from config
    from config import load_config
    from triplet_module import CrossViewTripletModule

    config_paths = [str(DEFAULT_BASE)]
    if args.config and Path(args.config).exists():
        config_paths.append(str(args.config))
    cfg = load_config(config_paths, [
        f"data.batch_size={args.batch_size}",
        f"trainer.accumulate_grad_batches={args.accumulate_grad_batches}",
    ])
    print(f"[gate1-smoke] config: batch_size={cfg.data.batch_size} "
          f"accumulate_grad_batches={cfg.trainer.accumulate_grad_batches} "
          f"precision={cfg.trainer.precision}", flush=True)

    model = CrossViewTripletModule(cfg).to(device)
    model.train()

    # Random input at the target resolution: (B, 1, 162, 1600)
    h, w = INPUT_HW
    b = args.batch_size
    print(f"[gate1-smoke] input shape: ({b}, 1, {h}, {w}) fp32", flush=True)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    # Forward + backward at fp32 (the intended training precision)
    x = torch.randn(b, 1, h, w, device=device, dtype=torch.float32)
    # The model expects (pano, patch) pairs; build a synthetic pair batch.
    # CrossViewTripletModule.forward takes a batch dict — inspect its signature.
    # For the smoke we only need to measure the encoder forward+backward VRAM,
    # which dominates. We run the pano encoder on the full-resolution input.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    try:
        # Forward+backward through the panorama encoder (the memory-dominant
        # path at 1600x162). For non-VAE losses (infonce/triplet), pano_encoder
        # is called directly; encode_pano is the public API used in training.
        raw, z = model.encode_pano(x)
        loss = z.pow(2).mean()  # dummy scalar loss to trigger backward
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
    except Exception as e:
        print(f"[gate1-smoke] ERROR during forward+backward: {e}", flush=True)
        return 1

    peak = torch.cuda.max_memory_allocated()
    within, msg = check_vram_threshold(peak, args.vram_threshold_gb)
    print(f"[gate1-smoke] {msg}", flush=True)

    if is_fallback_configuration(args.batch_size, args.accumulate_grad_batches):
        print(f"[gate1-smoke] FALLBACK configuration used: batch={args.batch_size} "
              f"+ accum={args.accumulate_grad_batches} = effective "
              f"{effective_batch(args.batch_size, args.accumulate_grad_batches)}. "
              f"This MUST be disclosed in the run record (MLFlow params) and results doc.",
              flush=True)

    return 0 if within else 3


def main(argv=None) -> int:
    args = parse_args(argv)
    return run_smoke(args)


if __name__ == "__main__":
    sys.exit(main())
