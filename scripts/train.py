#!/usr/bin/env python3
"""
End-to-end training entry point (PyTorch Lightning + MLFlow).

Usage:
    python scripts/train.py                          # configs/default.yaml
    python scripts/train.py --config configs/smoke.yaml
    python scripts/train.py --config configs/smoke.yaml optimizer.lr=3e-4 model.embed_dim=64

``configs/default.yaml`` is always the base; each ``--config`` layers a YAML
on top (merged left-to-right); trailing ``key=value`` args (OmegaConf
dotlist) override everything. Every run logs params, metrics and
embedding-health artifacts to MLFlow (local sqlite store at ./mlruns/mlflow.db
by default; inspect with ``mlflow ui --backend-store-uri sqlite:///<repo>/mlruns/mlflow.db``).
"""

import argparse
import sys
import tempfile
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import lightning.pytorch as pl
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger
from omegaconf import OmegaConf

from config import (flatten_config, load_config, resolve_artifact_location,
                    resolve_tracking_uri)
from lit_data import PairDataModule
from triplet_module import CrossViewTripletModule


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", action="append", default=[],
                   help="YAML config layered on top of configs/default.yaml; repeatable")
    p.add_argument("--resume", nargs="?", const="auto", default=None,
                   help="resume from a checkpoint: '--resume auto' continues from "
                        "checkpoints/<run.name>/last.ckpt, or pass a path")
    p.add_argument("overrides", nargs="*",
                   help="dotlist overrides, e.g. optimizer.lr=3e-4 trainer.max_epochs=5")
    # parse_intermixed_args allows overrides before/after flags (plain parse_args
    # silently rejects positionals that follow an optional with nargs="*")
    return p.parse_intermixed_args()


def main():
    args = parse_args()
    config_paths = [str(REPO_ROOT / "configs" / "default.yaml")] + [
        str(REPO_ROOT / c) if not Path(c).is_absolute() else c for c in args.config]
    cfg = load_config(config_paths, args.overrides)

    pl.seed_everything(int(cfg.seed), workers=True)

    run_name = str(cfg.run.get("name") or "") or datetime.now().strftime("run-%Y%m%d-%H%M%S")
    tracking_uri = resolve_tracking_uri(cfg.mlflow.get("tracking_uri") or None)
    tags = {str(k): str(v) for k, v in (cfg.run.get("tags") or {}).items()}

    mlf_logger = MLFlowLogger(
        experiment_name=str(cfg.mlflow.experiment),
        run_name=run_name,
        tracking_uri=tracking_uri,
        artifact_location=resolve_artifact_location(
            cfg.mlflow.get("artifact_location") or None),
        tags=tags,
    )
    _ = mlf_logger.experiment  # create the run eagerly so run_id is available

    model = CrossViewTripletModule(cfg)
    datamodule = PairDataModule(cfg)

    # Two callbacks: Lightning 2.6 only writes last.ckpt when a monitored
    # top-k checkpoint is saved (i.e. on metric improvement), which leaves
    # last.ckpt stale on non-improving epochs. An unmonitored callback saves
    # every epoch, keeping last.ckpt fresh; the monitored one keeps the best.
    checkpoint_best = ModelCheckpoint(
        dirpath=str(REPO_ROOT / "checkpoints" / run_name),
        monitor=str(cfg.trainer.get("checkpoint_monitor") or "") or None,
        mode=str(cfg.trainer.get("checkpoint_mode") or "min"),
        save_top_k=1,
        save_last=False,
        filename="best-{epoch:02d}",
    )
    checkpoint_last = ModelCheckpoint(
        dirpath=str(REPO_ROOT / "checkpoints" / run_name),
        monitor=None,
        save_top_k=1,
        save_last=True,
        filename="epoch-{epoch:02d}",
    )
    lr_monitor = LearningRateMonitor(logging_interval="epoch")

    trainer = pl.Trainer(
        accelerator=str(cfg.trainer.accelerator),
        devices=1,
        max_epochs=int(cfg.trainer.max_epochs),
        logger=mlf_logger,
        callbacks=[checkpoint_best, checkpoint_last, lr_monitor],
        log_every_n_steps=int(cfg.trainer.log_every_n_steps),
        precision=str(cfg.trainer.precision),
        num_sanity_val_steps=0,  # val metrics/artifacts are epoch-end; skip the sanity pass
    )

    # full resolved config: flattened as MLFlow params + raw YAML artifact
    mlf_logger.log_hyperparams(flatten_config(cfg))
    with tempfile.TemporaryDirectory() as tmp:
        config_path = Path(tmp) / "resolved_config.yaml"
        config_path.write_text(OmegaConf.to_yaml(cfg))
        mlf_logger.experiment.log_artifact(
            mlf_logger.run_id, str(config_path), artifact_path="config")

    print(f"MLFlow tracking URI : {tracking_uri}")
    print(f"MLFlow experiment   : {cfg.mlflow.experiment}")
    print(f"Run name            : {run_name}")
    print(f"Run ID              : {mlf_logger.run_id}")
    print(f"Inspect with        : mlflow ui --backend-store-uri {tracking_uri}")

    # optional resume (utils on memory-constrained machines: an OOM-killed run
    # can continue from its last epoch; metrics keep their global steps, the
    # resumed segment appears as a new MLFlow run with the same name)
    resume = args.resume if args.resume is not None else (str(cfg.trainer.get("resume") or "") or None)
    ckpt_path = None
    if resume:
        if resume == "auto":
            cand = REPO_ROOT / "checkpoints" / run_name / "last.ckpt"
            if cand.exists():
                ckpt_path = str(cand)
            else:
                print("--resume auto: no existing last.ckpt found, starting fresh")
        else:
            ckpt_path = resume
    if ckpt_path:
        print(f"Resuming from       : {ckpt_path}")

    trainer.fit(model, datamodule=datamodule, ckpt_path=ckpt_path)

    # optional post-training localization validation (part 2 of the eval;
    # part 1 metrics were already logged every epoch during training)
    if bool(cfg.eval.get("run_after_training", False)):
        print("\n[train] running post-training localization evaluation...")
        try:
            from evaluate import run_evaluation
            run_evaluation(model, datamodule, cfg, logger=mlf_logger,
                           step=trainer.global_step, include_pair_metrics=False)
        except Exception as e:
            print(f"[train] WARNING: post-training evaluation failed: {e}")

    print(f"\nDone. MLFlow run ID: {mlf_logger.run_id}")
    print(f"Open the UI: mlflow ui --backend-store-uri {tracking_uri}")


if __name__ == "__main__":
    main()
