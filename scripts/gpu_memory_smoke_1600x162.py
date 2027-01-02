#!/usr/bin/env python3
"""
Gate 1 — GPU memory smoke for the 1600x162 controlled ablation.

Builds the controlled model from configs/newmodel_resnet18_infonce_1600x162.yaml
and executes a REPRESENTATIVE FULL TRAINING STEP matching the real training
memory profile:

  - Synthetic batch with the actual training keys/shapes:
      pano        (B, 1, 162, 1600)  — panorama tower input
      patch       (B, 1, 64, 64)     — positive patch tower input
      neg_patches (B, 4, 1, 64, 64)  — 4 hard-negative patches per sample
  - Both towers: encode_pano + encode_patch (via the real training_step)
  - Hard-negative encoding: _encode_negs (4 negs/sample, config hard_negatives=4)
  - Symmetric InfoNCE loss, tau=0.07 (config loss.type=infonce, symmetric=true)
  - Real AdamW optimizer from configure_optimizers (lr=5e-4, weight_decay=1e-4)
    including optimizer.step() so optimizer state allocation is in peak VRAM
  - Backward pass through the complete graph

Batch 32 / accum 1: ONE full training step (one micro-batch, one optimizer.step).
Fallback batch 16 / accum 2: TWO micro-batch forward/backward passes, each loss
scaled by 1/2, optimizer.step() after the second — matching real gradient
accumulation semantics. Peak VRAM is measured across ALL micro-batches and the
optimizer step. Effective batch 32 is preserved.

The 10 GB abort threshold applies to the peak measured across this complete
representative step (both towers + hard negatives + InfoNCE + AdamW states),
NOT to a pano-only forward/backward.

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
    # batch 16 x accum 2 = effective batch 32 (preserved); TWO micro-batch
    # forward/backward passes execute, loss scaled 1/2 each, optimizer.step
    # after the second — matching real training accumulation semantics.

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
INPUT_HW = (162, 1600)       # (H, W) for 1600x162 panoramas
PATCH_HW = (64, 64)          # (H, W) for 64px map patches
HARD_NEGATIVES = 4           # config data.hard_negatives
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


def build_synthetic_batch(batch_size: int, device, dtype, hard_negatives: int = HARD_NEGATIVES):
    """Build a synthetic batch matching the real training batch keys/shapes.

    Returns a dict with:
      pano        (B, 1, 162, 1600)
      patch       (B, 1, 64, 64)
      neg_patches (B, N, 1, 64, 64)  where N = hard_negatives (4)
      xy          (B, 2)

    These are the exact keys consumed by CrossViewTripletModule.training_step.
    """
    import torch
    h, w = INPUT_HW
    ph, pw = PATCH_HW
    b = batch_size
    return {
        "pano": torch.randn(b, 1, h, w, device=device, dtype=dtype),
        "patch": torch.randn(b, 1, ph, pw, device=device, dtype=dtype),
        "neg_patches": torch.randn(b, hard_negatives, 1, ph, pw, device=device, dtype=dtype),
        "xy": torch.randn(b, 2, device=device, dtype=dtype),
    }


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
          f"precision={cfg.trainer.precision} "
          f"loss={cfg.loss.type} symmetric={cfg.loss.symmetric} "
          f"tau={cfg.loss.temperature} hard_negatives={cfg.data.hard_negatives}",
          flush=True)

    model = CrossViewTripletModule(cfg).to(device)
    model.train()

    # Real AdamW optimizer from configure_optimizers (NOT SGD).
    # configure_optimizers may return a dict (with scheduler) or a bare optimizer.
    opt_result = model.configure_optimizers()
    if isinstance(opt_result, dict):
        optimizer = opt_result["optimizer"]
    else:
        optimizer = opt_result
    print(f"[gate1-smoke] optimizer: {type(optimizer).__name__} "
          f"lr={optimizer.param_groups[0]['lr']} "
          f"weight_decay={optimizer.param_groups[0]['weight_decay']}", flush=True)

    b = args.batch_size
    accum = args.accumulate_grad_batches
    h, w = INPUT_HW
    ph, pw = PATCH_HW
    n_neg = int(cfg.data.hard_negatives)

    print(f"[gate1-smoke] representative full training step:", flush=True)
    print(f"[gate1-smoke]   pano        ({b}, 1, {h}, {w}) fp32", flush=True)
    print(f"[gate1-smoke]   patch       ({b}, 1, {ph}, {pw}) fp32", flush=True)
    print(f"[gate1-smoke]   neg_patches ({b}, {n_neg}, 1, {ph}, {pw}) fp32", flush=True)
    print(f"[gate1-smoke]   micro-batches={accum}  optimizer.step after micro-batch #{accum}",
          flush=True)
    print(f"[gate1-smoke]   operations: encode_pano + encode_patch + _encode_negs + "
          f"symmetric InfoNCE (tau={cfg.loss.temperature}) + backward + AdamW.step",
          flush=True)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    micro_batches_run = 0
    optimizer_steps_run = 0

    try:
        for micro_idx in range(accum):
            batch = build_synthetic_batch(b, device, torch.float32, hard_negatives=n_neg)

            # Use the REAL training_step path — this executes both towers,
            # hard-negative encoding, and the symmetric InfoNCE loss exactly
            # as in training. self.log() calls are no-ops outside a Trainer.
            loss = model.training_step(batch, micro_idx)

            # Gradient accumulation: scale loss by 1/accum so gradients
            # average across micro-batches (matches Lightning semantics).
            scaled_loss = loss / accum
            scaled_loss.backward()
            micro_batches_run += 1

            # optimizer.step() only after the LAST micro-batch (matches
            # Lightning accumulate_grad_batches semantics). This allocates
            # AdamW state (exp_avg, exp_avg_sq) on first step — included in
            # peak VRAM measurement.
            if micro_idx == accum - 1:
                optimizer.step()
                optimizer.zero_grad()
                optimizer_steps_run += 1

            torch.cuda.synchronize()

    except Exception as e:
        print(f"[gate1-smoke] ERROR during representative step: {e}", flush=True)
        return 1

    peak = torch.cuda.max_memory_allocated()
    within, msg = check_vram_threshold(peak, args.vram_threshold_gb)

    print(f"[gate1-smoke] executed: {micro_batches_run} micro-batch forward/backward pass(es), "
          f"{optimizer_steps_run} optimizer.step() call(s)", flush=True)
    print(f"[gate1-smoke] covered operations: pano tower fwd+bwd, patch tower fwd+bwd, "
          f"{n_neg} hard-negative encodings/sample, symmetric InfoNCE "
          f"(tau={cfg.loss.temperature}), AdamW step (state allocation included)", flush=True)
    print(f"[gate1-smoke] {msg}", flush=True)

    if is_fallback_configuration(args.batch_size, args.accumulate_grad_batches):
        print(f"[gate1-smoke] FALLBACK configuration used: batch={args.batch_size} "
              f"+ accum={args.accumulate_grad_batches} = effective "
              f"{effective_batch(args.batch_size, args.accumulate_grad_batches)}. "
              f"Executed {micro_batches_run} micro-batches with loss scaled 1/{accum} each; "
              f"optimizer.step after micro-batch #{accum}. "
              f"This MUST be disclosed in the run record (MLFlow params) and results doc.",
              flush=True)

    return 0 if within else 3


def main(argv=None) -> int:
    args = parse_args(argv)
    return run_smoke(args)


if __name__ == "__main__":
    sys.exit(main())
