#!/usr/bin/env python3
"""
Gate 1 — GPU memory smoke for the DINOv3 exp6 controlled backbone swap.

Builds the real exp6 model from configs/exp6_dinov3_convnext_tiny.yaml
(with the supplied local DINOv3 weights) and executes a REPRESENTATIVE FULL
TRAINING STEP matching the real training memory profile:

  - Synthetic batch with the actual training keys/shapes:
      pano        (B, 1, 81, 800)   — panorama tower input (native geometry)
      patch       (B, 1, 64, 64)    — positive patch tower input (resized to 224x224 inside encoder)
      neg_patches (B, 4, 1, 64, 64) — 4 hard-negative patches per sample (resized identically)
  - Both independent DINOv3 ConvNeXt-T towers: encode_pano + encode_patch
  - Hard-negative encoding: _encode_negs (4 negs/sample, config hard_negatives=4)
  - Symmetric InfoNCE loss, tau=0.07 (config loss.type=infonce, symmetric=true)
  - Real AdamW optimizer from configure_optimizers (lr=5e-4, weight_decay=1e-4)
    including optimizer.step() so optimizer state allocation is in peak VRAM
  - Backward pass through the complete graph

Default batch 8 (the exp6 config value). NO gradient accumulation and NO
auto-reduction: any batch-size reduction is a NEW CONFOUND (InfoNCE depends
on in-batch negatives) requiring explicit owner pre-registration.

The 10 GB abort threshold applies to the peak measured across this complete
representative step (both towers + hard negatives + InfoNCE + AdamW states).

This script is NOT executed during CPU-only preparation. It is the explicit,
invokable Gate-1 command referenced in docs/dinov3-exp6.md §10. Run it only
after owner authorization, on an idle GPU, under the external ram_guard.py.

Usage (after authorization, from the workspace root):
    PY=C:/Users/nicol/lunar-x-view/solution/.venv/Scripts/python.exe
    GUARD=C:/Users/nicol/orca/workspaces/solution/alternative-approaches/scripts/ram_guard.py
    WEIGHTS=C:/Users/nicol/Downloads/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth
    export PYTHONPATH=C:/Users/nicol/orca/workspaces/solution/full-panorama-challenge/cache/pydeps

    "$PY" "$GUARD" --min-launch-gb 6 --min-stop-gb 1 --poll-interval-s 5 -- \
        "$PY" scripts/gpu_memory_smoke_exp6.py \
            --config configs/exp6_dinov3_convnext_tiny.yaml \
            --weights "$WEIGHTS" \
            --batch-size 8 --vram-threshold-gb 10

CPU/mock testing (no GPU, no downloads, no real weights):
    "$PY" scripts/gpu_memory_smoke_exp6.py --validate-args --batch-size 8
    "$PY" scripts/gpu_memory_smoke_exp6.py --validate-args --batch-size 4

Exit codes:
    0 = smoke passed (peak VRAM within threshold)
    2 = argument validation failed
    3 = VRAM threshold exceeded (abort; batch reduction is a new confound —
        requires explicit owner pre-registration, NOT auto-fallback)
    4 = free-RAM launch gate failed (run under ram_guard.py instead)
    5 = CUDA unavailable (this script requires a GPU; do not run on CPU-only prep)
    6 = weights file not found or invalid
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

DEFAULT_CONFIG = REPO_ROOT / "configs" / "exp6_dinov3_convnext_tiny.yaml"
DEFAULT_BASE = REPO_ROOT / "configs" / "default.yaml"

# Gate-1 constants for exp6 (from docs/dinov3-exp6.md §7/§10)
DEFAULT_VRAM_THRESHOLD_GB = 10.0
DEFAULT_BATCH_SIZE = 8          # exp6 config data.batch_size
DEFAULT_WEIGHTS = r"C:/Users/nicol/Downloads/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth"
INPUT_HW = (81, 800)            # (H, W) for 800x81 panoramas (native geometry)
PATCH_HW = (64, 64)             # (H, W) for 64px map patches (resized to 224x224 inside encoder)
PATCH_TARGET_HW = (224, 224)    # geometry resize target inside the encoder
HARD_NEGATIVES = 4              # config data.hard_negatives
MIN_LAUNCH_RAM_GB = 6.0


# ---------------------------------------------------------------------------
# Pure/validation functions (unit-testable without a GPU)
# ---------------------------------------------------------------------------


def validate_args(batch_size: int, vram_threshold_gb: float,
                  weights_path: str) -> tuple[bool, str]:
    """Validate smoke arguments. Returns (ok, message)."""
    if batch_size <= 0:
        return False, f"batch_size must be > 0, got {batch_size}"
    if vram_threshold_gb <= 0:
        return False, f"vram_threshold_gb must be > 0, got {vram_threshold_gb}"
    if batch_size != DEFAULT_BATCH_SIZE:
        return False, (
            f"batch_size {batch_size} != exp6 config value {DEFAULT_BATCH_SIZE}. "
            f"Any batch-size reduction is a NEW InfoNCE confound (fewer in-batch "
            f"negatives) and requires explicit owner pre-registration — "
            f"this script does not auto-reduce.")
    if not weights_path:
        return False, "weights_path is required (local .pth after DINOv3 License acceptance)"
    return True, f"args OK: batch={batch_size} threshold={vram_threshold_gb}GB weights={Path(weights_path).name}"


def check_vram_threshold(peak_bytes: int, threshold_gb: float) -> tuple[bool, str]:
    """Return (within_threshold, message) for a measured peak VRAM."""
    peak_gb = peak_bytes / (1024 ** 3)
    if peak_gb <= threshold_gb:
        return True, f"peak VRAM {peak_gb:.2f} GiB <= {threshold_gb:.2f} GiB threshold — PASS"
    return False, (
        f"peak VRAM {peak_gb:.2f} GiB > {threshold_gb:.2f} GiB threshold — ABORT. "
        f"DO NOT auto-reduce batch: any batch-size change is a new InfoNCE confound "
        f"requiring explicit owner pre-registration.")


def build_synthetic_batch(batch_size: int, device, dtype, hard_negatives: int = HARD_NEGATIVES):
    """Build a synthetic batch matching the real exp6 training batch keys/shapes.

    Returns a dict with:
      pano        (B, 1, 81, 800)     — native pano geometry
      patch       (B, 1, 64, 64)      — resized to 224x224 inside the encoder
      neg_patches (B, N, 1, 64, 64)   — N = hard_negatives (4), resized identically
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
                   help="exp6 config YAML (layered on configs/default.yaml)")
    p.add_argument("--weights", default=DEFAULT_WEIGHTS,
                   help="local DINOv3 .pth path (after license acceptance)")
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                   help=f"per-step batch size (default: {DEFAULT_BATCH_SIZE} = exp6 config value; "
                        f"any other value is rejected as a new confound)")
    p.add_argument("--vram-threshold-gb", type=float, default=DEFAULT_VRAM_THRESHOLD_GB,
                   help=f"abort if peak VRAM exceeds this (default: {DEFAULT_VRAM_THRESHOLD_GB} GB)")
    p.add_argument("--validate-args", action="store_true",
                   help="only validate arguments and exit (no GPU, no model build, no weights); "
                        "for CPU-only CI testing")
    p.add_argument("--skip-ram-check", action="store_true",
                   help="skip the free-RAM launch pre-check (only when already under ram_guard.py)")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# GPU smoke execution (requires CUDA + real weights; NOT run during CPU-only prep)
# ---------------------------------------------------------------------------


def run_smoke(args) -> int:
    """Execute the GPU memory smoke. Returns exit code."""
    # Argument validation first (always, even on GPU)
    ok, msg = validate_args(args.batch_size, args.vram_threshold_gb, args.weights)
    print(f"[exp6-smoke] {msg}", flush=True)
    if not ok:
        return 2

    if args.validate_args:
        print("[exp6-smoke] --validate-args: argument validation passed; exiting without GPU work.",
              flush=True)
        return 0

    # Verify weights file exists (after validate-args, before GPU work)
    weights_path = Path(args.weights)
    if not weights_path.is_file():
        print(f"[exp6-smoke] ERROR: weights not found: {weights_path}", flush=True)
        print("[exp6-smoke] Accept the DINOv3 License at "
              "https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/ "
              "and download the .pth locally.", flush=True)
        return 6

    # Free-RAM launch pre-check (unless already under ram_guard.py)
    if not args.skip_ram_check:
        try:
            sys.path.insert(0, str(REPO_ROOT.parent / "alternative-approaches" / "scripts"))
            from ram_guard import read_free_ram_bytes, check_launch_gate
            free = read_free_ram_bytes()
            ok, msg = check_launch_gate(free, int(MIN_LAUNCH_RAM_GB * 1024 ** 3))
            print(f"[exp6-smoke] RAM pre-check: {msg}", flush=True)
            if not ok:
                print("[exp6-smoke] Hint: launch via ram_guard.py for an enforceable guard.",
                      flush=True)
                return 4
        except ImportError:
            print("[exp6-smoke] WARNING: ram_guard not importable; skipping RAM pre-check.",
                  flush=True)

    # CUDA availability
    import torch
    if not torch.cuda.is_available():
        print("[exp6-smoke] ERROR: CUDA is not available. Gate 1 requires a GPU. "
              "Do not run this during CPU-only preparation.", flush=True)
        return 5

    device = torch.device("cuda")
    print(f"[exp6-smoke] device: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"[exp6-smoke] total VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GiB",
          flush=True)

    # Build the exp6 model from config with local weights
    from config import load_config
    from triplet_module import CrossViewTripletModule

    config_paths = [str(DEFAULT_BASE)]
    if args.config and Path(args.config).exists():
        config_paths.append(str(args.config))
    cfg = load_config(config_paths, [
        f"data.batch_size={args.batch_size}",
        f"data.num_workers=0",
        f"model.dinov3.weights_path={args.weights}",
    ])
    print(f"[exp6-smoke] config: backbone={cfg.model.backbone} "
          f"batch_size={cfg.data.batch_size} num_workers={cfg.data.num_workers} "
          f"precision={cfg.trainer.precision} "
          f"loss={cfg.loss.type} symmetric={cfg.loss.symmetric} "
          f"tau={cfg.loss.temperature} hard_negatives={cfg.data.hard_negatives}",
          flush=True)
    print(f"[exp6-smoke] geometry: pano={cfg.model.pano.geometry.mode} "
          f"patch={cfg.model.patch.geometry.mode} target={cfg.model.patch.geometry.get('target_hw')}",
          flush=True)

    model = CrossViewTripletModule(cfg).to(device)
    model.train()

    # Real AdamW optimizer from configure_optimizers (NOT SGD).
    opt_result = model.configure_optimizers()
    if isinstance(opt_result, dict):
        optimizer = opt_result["optimizer"]
    else:
        optimizer = opt_result
    print(f"[exp6-smoke] optimizer: {type(optimizer).__name__} "
          f"lr={optimizer.param_groups[0]['lr']} "
          f"weight_decay={optimizer.param_groups[0]['weight_decay']}", flush=True)

    b = args.batch_size
    h, w = INPUT_HW
    ph, pw = PATCH_HW
    n_neg = int(cfg.data.hard_negatives)

    print(f"[exp6-smoke] representative full training step:", flush=True)
    print(f"[exp6-smoke]   pano        ({b}, 1, {h}, {w}) fp32 native", flush=True)
    print(f"[exp6-smoke]   patch       ({b}, 1, {ph}, {pw}) fp32 -> resize {PATCH_TARGET_HW}", flush=True)
    print(f"[exp6-smoke]   neg_patches ({b}, {n_neg}, 1, {ph}, {pw}) fp32 -> resize {PATCH_TARGET_HW}", flush=True)
    print(f"[exp6-smoke]   operations: both DINO towers + _encode_negs + "
          f"symmetric InfoNCE (tau={cfg.loss.temperature}) + backward + AdamW.step",
          flush=True)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    try:
        batch = build_synthetic_batch(b, device, torch.float32, hard_negatives=n_neg)

        # Use the REAL training_step path — this executes both towers,
        # hard-negative encoding, and the symmetric InfoNCE loss exactly
        # as in training. self.log() calls are no-ops outside a Trainer.
        loss = model.training_step(batch, 0)
        loss.backward()

        # optimizer.step() allocates AdamW state (exp_avg, exp_avg_sq) on first
        # step — included in peak VRAM measurement.
        optimizer.step()
        optimizer.zero_grad()

        torch.cuda.synchronize()

    except Exception as e:
        print(f"[exp6-smoke] ERROR during representative step: {e}", flush=True)
        return 1

    peak = torch.cuda.max_memory_allocated()
    within, msg = check_vram_threshold(peak, args.vram_threshold_gb)

    print(f"[exp6-smoke] executed: 1 micro-batch forward/backward, 1 optimizer.step()", flush=True)
    print(f"[exp6-smoke] covered operations: pano tower fwd+bwd (native {h}x{w}), "
          f"patch tower fwd+bwd (resize {PATCH_TARGET_HW}), "
          f"{n_neg} hard-negative encodings/sample, symmetric InfoNCE "
          f"(tau={cfg.loss.temperature}), AdamW step (state allocation included)", flush=True)
    print(f"[exp6-smoke] {msg}", flush=True)

    return 0 if within else 3


def main(argv=None) -> int:
    args = parse_args(argv)
    return run_smoke(args)


if __name__ == "__main__":
    sys.exit(main())
