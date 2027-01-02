#!/usr/bin/env python3
"""
Standalone two-part validation of a trained checkpoint.

Part 1: the same retrieval + embedding-health metrics as training validation.
Part 2: the real localization workflow — precomputed map-patch gallery over a
grid of aerial positions (subset configurable for speed), kNN with soft top-k
centroid read-out, scored in meters with the official challenge penalty.

Usage:
    python scripts/evaluate.py --checkpoint checkpoints/<run>/last.ckpt
    python scripts/evaluate.py --checkpoint checkpoints/<run>/last.ckpt \
        --config configs/smoke.yaml eval.gallery_max_positions=500 eval.subset_val=64
    python scripts/evaluate.py --checkpoint ... --no-mlflow   # quick local check
    python scripts/evaluate.py --checkpoint checkpoints/<run>/best-epoch=NN.ckpt \
        --device auto                                        # gallery encoding on GPU
    python scripts/evaluate.py --checkpoint ... --ema         # EMA shadow weights

Configs work exactly like scripts/train.py (default.yaml base + --config layers
+ key=value overrides) — pass the same configs the checkpoint was trained with
so the model architecture matches. Results are logged to MLFlow as a new run
tagged stage=localization-eval (unless --no-mlflow).
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from lightning.pytorch.loggers import MLFlowLogger

from config import flatten_config, load_config, resolve_artifact_location, resolve_tracking_uri
from evaluate import load_model_from_checkpoint, resolve_device, run_evaluation
from lit_data import PairDataModule
from triplet_module import CrossViewTripletModule


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="path to a .ckpt from scripts/train.py")
    p.add_argument("--config", action="append", default=[],
                   help="YAML config layered on top of configs/default.yaml; repeatable")
    p.add_argument("--no-mlflow", action="store_true", help="skip MLFlow logging")
    p.add_argument("--artifact-dir", default=None,
                   help="also write artifact PNGs to this directory")
    p.add_argument("--device", default="cpu",
                   help="device for query/gallery encoding: auto|cpu|cuda|mps "
                        "(default cpu = previous behavior; 'auto' picks cuda/mps when available)")
    p.add_argument("--ema", action="store_true",
                   help="evaluate the EMA shadow weights stored in the checkpoint "
                        "(requires training with trainer.ema_decay>0)")
    p.add_argument("overrides", nargs="*", help="dotlist overrides, e.g. eval.top_k=20")
    # parse_intermixed_args allows overrides before/after flags (plain parse_args
    # silently rejects positionals that follow an optional with nargs="*")
    return p.parse_intermixed_args()


def main():
    args = parse_args()
    config_paths = [str(REPO_ROOT / "configs" / "default.yaml")] + [
        str(REPO_ROOT / c) if not Path(c).is_absolute() else c for c in args.config]
    cfg = load_config(config_paths, args.overrides)

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = REPO_ROOT / ckpt_path
    print(f"checkpoint: {ckpt_path}")

    datamodule = PairDataModule(cfg)
    datamodule.setup()

    model = CrossViewTripletModule(cfg)
    device = resolve_device(args.device)
    state = load_model_from_checkpoint(model, ckpt_path, device=device, use_ema=args.ema)
    print(f"loaded epoch {state.get('epoch', '?')} "
          f"(trainer global_step {state.get('global_step', '?')})"
          f"{' [EMA shadow weights]' if args.ema else ''} on device {device}")

    logger = None
    if not args.no_mlflow:
        tracking_uri = resolve_tracking_uri(cfg.mlflow.get("tracking_uri") or None)
        run_name = f"eval-{ckpt_path.parent.name}-{ckpt_path.stem}"
        logger = MLFlowLogger(
            experiment_name=str(cfg.mlflow.experiment),
            run_name=run_name,
            tracking_uri=tracking_uri,
            artifact_location=resolve_artifact_location(
                cfg.mlflow.get("artifact_location") or None),
            tags={"stage": "localization-eval", "source_checkpoint": str(ckpt_path)},
        )
        _ = logger.experiment
        params = flatten_config(cfg)
        params["eval.checkpoint"] = str(ckpt_path)
        logger.log_hyperparams(params)
        print(f"MLFlow run: {run_name} (id {logger.run_id})")

    run_evaluation(model, datamodule, cfg, logger=logger,
                   include_pair_metrics=True, artifact_dir=args.artifact_dir)

    if logger is not None:
        # no trainer here to finalize the run — mark it FINISHED explicitly
        try:
            logger.experiment.set_terminated(logger.run_id, status="FINISHED")
        except Exception as e:
            print(f"[warn] could not mark MLFlow run FINISHED: {e}")
        print(f"\nInspect: mlflow ui --backend-store-uri {resolve_tracking_uri(cfg.mlflow.get('tracking_uri') or None)}")


if __name__ == "__main__":
    main()
