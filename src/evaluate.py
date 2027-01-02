"""
Two-part validation / evaluation, shared by scripts/evaluate.py and the
optional post-training hook in scripts/train.py.

Part 1 — the same metrics computed during training validation: pair retrieval
(recall@k, geographic top-1 error) + embedding health, via the shared
``retrieval_metrics`` / ``health_metrics`` from ``triplet_module.py``.

Part 2 — the actual position-finding workflow on the aerial map
(``src/localization.py``): precompute a gallery of map-patch embeddings over
a grid of positions (subset configurable for speed), kNN-localize every
validation panorama with a soft top-k centroid read-out, and score the
estimates in meters with the official challenge penalty.

Metrics are returned as a flat dict and logged to MLFlow when an
MLFlowLogger is passed (metric names: ``val/...`` for part 1 — identical to
training validation — and ``loc/...`` for part 2). Artifacts (localization
map, error histogram) go to the ``localization/`` artifact folder.
"""

import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from localization import MapGallery, knn_localize, localization_metrics
from triplet_module import health_metrics, retrieval_metrics
from ema import load_shadow_into_model


def resolve_device(flag="cpu"):
    """Map a device flag (``auto|cpu|cuda|mps``) to a validated torch.device.

    ``auto`` picks CUDA when available, else MPS, else CPU. Requesting a
    device that is not available raises a clear error instead of silently
    falling back.
    """
    flag = str(flag or "cpu").lower()
    if flag == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if flag == "cpu":
        return torch.device("cpu")
    if flag == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("device 'cuda' requested but CUDA is not available")
        return torch.device("cuda")
    if flag == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise RuntimeError("device 'mps' requested but MPS is not available")
        return torch.device("mps")
    raise ValueError(f"unknown device {flag!r}; expected auto|cpu|cuda|mps")


def load_model_from_checkpoint(model, ckpt_path, device="cpu", use_ema=False):
    """Load a training checkpoint into ``model`` and move it to ``device``.

    With ``use_ema=True`` the EMA shadow weights (``checkpoint["ema"]``, written
    by ``EMACallback`` when training used ``trainer.ema_decay > 0``) are loaded
    instead of the online ``state_dict`` — exactly the weights the validation
    metrics and best-checkpoint selection saw. Returns the raw checkpoint dict.
    """
    device = torch.device(device)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if use_ema:
        if not isinstance(state, dict) or "ema" not in state or "shadow" not in state["ema"]:
            raise KeyError(
                f"EMA weights requested but {ckpt_path} contains no EMA shadow; "
                "train with trainer.ema_decay>0 or drop --ema")
        # The shadow also tracks non-persistent buffers (encoder input_mean/
        # input_std), which a plain strict load rejects as unexpected keys.
        load_shadow_into_model(model, state["ema"]["shadow"])
    else:
        model.load_state_dict(state["state_dict"], strict=True)
    model.to(device)
    model.eval()
    return state


@torch.no_grad()
def encode_queries(model, dataset, batch_size=64, max_samples=0, device="cpu"):
    """Encode a pair dataset's panoramas (+ their patches) for evaluation.

    Returns dict of CPU tensors/arrays: z_pano, z_patch (normalized),
    z_pano_raw, z_patch_raw, xy (numpy, meters), pano_ids (list of str).
    """
    model.eval()
    dl = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                    num_workers=0)
    out = {"z_pano": [], "z_patch": [], "z_pano_raw": [], "z_patch_raw": [],
           "xy": [], "pano_ids": []}
    n = 0
    for batch in dl:
        pano = batch["pano"].to(device)
        patch = batch["patch"].to(device)
        z_pano_raw, z_pano = model.encode_pano(pano)
        z_patch_raw, z_patch = model.encode_patch(patch)
        out["z_pano"].append(z_pano.cpu())
        out["z_patch"].append(z_patch.cpu())
        out["z_pano_raw"].append(z_pano_raw.cpu())
        out["z_patch_raw"].append(z_patch_raw.cpu())
        out["xy"].append(batch["xy"].numpy())
        out["pano_ids"].extend(list(batch["pano_id"]))
        n += pano.shape[0]
        if max_samples and n >= max_samples:
            break
    result = {
        "z_pano": torch.cat(out["z_pano"]),
        "z_patch": torch.cat(out["z_patch"]),
        "z_pano_raw": torch.cat(out["z_pano_raw"]),
        "z_patch_raw": torch.cat(out["z_patch_raw"]),
        "xy": np.concatenate(out["xy"]),
        "pano_ids": out["pano_ids"],
    }
    if max_samples:
        for k in ("z_pano", "z_patch", "z_pano_raw", "z_patch_raw"):
            result[k] = result[k][:max_samples]
        result["xy"] = result["xy"][:max_samples]
        result["pano_ids"] = result["pano_ids"][:max_samples]
    return result


def _log_metrics(logger, metrics, step):
    """Log a flat metric dict to MLFlow (no-op without an MLFlowLogger)."""
    if logger is None:
        return
    try:
        from lightning.pytorch.loggers import MLFlowLogger
        if not isinstance(logger, MLFlowLogger):
            return
        for k, v in metrics.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                logger.experiment.log_metric(logger.run_id, k, float(v), step=step)
    except Exception as e:
        print(f"  [warn] failed to log some metrics to MLFlow: {e}")


def _log_artifacts(logger, paths, artifact_path="localization"):
    if logger is None:
        return
    try:
        from lightning.pytorch.loggers import MLFlowLogger
        if not isinstance(logger, MLFlowLogger):
            return
        for p in paths:
            logger.experiment.log_artifact(logger.run_id, str(p),
                                           artifact_path=artifact_path)
    except Exception as e:
        print(f"  [warn] failed to log artifacts to MLFlow: {e}")


def run_evaluation(model, datamodule, cfg, logger=None, step=0,
                   include_pair_metrics=True, artifact_dir=None):
    """Run the two-part validation. Returns (metrics dict, report string).

    Args:
        model: CrossViewTripletModule (any device; work happens on its device)
        datamodule: PairDataModule after setup() (provides val_ds + lmap)
        cfg: full experiment config (uses cfg.eval + cfg.data.patch_size)
        logger: optional lightning MLFlowLogger for metric/artifact logging
        step: MLFlow step for logged metrics
        include_pair_metrics: part 1 (skip when training already logged it
            every epoch and only the localization workflow is wanted)
        artifact_dir: if given, artifact PNGs are also written there
    """
    ev = cfg.eval
    device = next(model.parameters()).device
    patch_size = int(ev.get("gallery_patch_size") or cfg.data.patch_size)
    max_q = int(ev.get("subset_val", 0))

    print(f"[eval] encoding validation queries (cap={max_q or 'none'})...")
    q = encode_queries(model, datamodule.val_ds, batch_size=int(ev.batch_size),
                      max_samples=max_q, device=device)
    xy = q["xy"]
    print(f"[eval] {len(q['pano_ids'])} query panoramas")

    metrics = {}
    if include_pair_metrics:
        print("[eval] part 1: pair retrieval + embedding health metrics...")
        m1 = retrieval_metrics(q["z_pano"], q["z_patch"], xy)
        h1 = health_metrics(q["z_pano"], q["z_patch"], q["z_pano_raw"], q["z_patch_raw"])
        metrics.update({f"val/{k}": v for k, v in {**m1, **h1}.items()})

    # ----- part 2: the localization workflow -----
    region = list(ev.get("gallery_region_px") or []) or None
    print(f"[eval] part 2: building map gallery (patch={patch_size}px, "
          f"stride={int(ev.gallery_stride_px)}px, region={region}, "
          f"cap={int(ev.get('gallery_max_positions', 0)) or 'none'})...")
    gallery = MapGallery(
        datamodule.lmap, model, patch_size=patch_size,
        stride_px=int(ev.gallery_stride_px), region_px=region,
        max_positions=int(ev.get("gallery_max_positions", 0)),
        batch_size=int(ev.batch_size), seed=int(cfg.seed)).build(device=device)
    print(f"[eval] gallery: {gallery.embeddings.shape[0]} positions "
          f"over {datamodule.lmap.width_m:.0f} x {datamodule.lmap.height_m:.0f} m")

    print(f"[eval] kNN localization (top_k={int(ev.top_k)}, "
          f"temperature={float(ev.temperature)})...")
    loc = knn_localize(q["z_pano"], gallery, top_k=int(ev.top_k),
                       temperature=float(ev.temperature))
    est_xy = loc["est_xy"].numpy()
    top1_xy = loc["top1_xy"].numpy()

    m_soft = localization_metrics(est_xy, xy)
    m_top1 = localization_metrics(top1_xy, xy)
    errors_soft = m_soft.pop("errors_m")
    errors_top1 = m_top1.pop("errors_m")
    metrics.update({f"loc/soft_{k}": v for k, v in m_soft.items()})
    metrics.update({f"loc/top1_{k}": v for k, v in m_top1.items()})
    metrics["loc/top1_sim_mean"] = float(loc["top1_sim"].mean())
    metrics["loc/gallery_positions"] = int(gallery.embeddings.shape[0])
    metrics["loc/query_panoramas"] = int(len(q["pano_ids"]))

    # ----- artifacts -----
    artifact_paths = []
    tmp = None
    if artifact_dir:
        out_dir = Path(artifact_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        tmp = tempfile.TemporaryDirectory()
        out_dir = Path(tmp.name)
    try:
        from embedding_viz import plot_error_histogram, plot_localization_map
        title = f"kNN localization (top_k={int(ev.top_k)}, {len(q['pano_ids'])} queries, " \
                f"{gallery.embeddings.shape[0]} gallery positions)"
        map_path = out_dir / "localization_map.png"
        plot_localization_map(datamodule.lmap, xy, est_xy, gallery.positions_m,
                             errors_soft, map_path, title)
        hist_path = out_dir / "error_histogram.png"
        plot_error_histogram(errors_soft, hist_path,
                            f"Localization errors — median {np.median(errors_soft):.1f} m, "
                            f"mean penalty {m_soft['official_score_mean']:.3f}")
        artifact_paths = [map_path, hist_path]
    except Exception as e:
        print(f"  [warn] failed to create localization plots: {e}")

    _log_metrics(logger, metrics, step)
    _log_artifacts(logger, artifact_paths)

    # ----- console report -----
    lines = [
        "",
        "================ EVALUATION REPORT ================",
        f"queries               : {len(q['pano_ids'])} panoramas",
        f"gallery               : {gallery.embeddings.shape[0]} map positions "
        f"(stride {int(ev.gallery_stride_px)} px = {int(ev.gallery_stride_px) * 5} m)",
    ]
    if include_pair_metrics:
        lines += [
            "--- part 1: pair retrieval (val split) ---",
            f"  recall@1 / @5 / @10 : {metrics.get('val/recall_top1', float('nan')):.3f} / "
            f"{metrics.get('val/recall_top5', float('nan')):.3f} / "
            f"{metrics.get('val/recall_top10', float('nan')):.3f}",
            f"  pos sim vs hardest neg: {metrics.get('val/pos_sim', float('nan')):.3f} vs "
            f"{metrics.get('val/hardest_neg_sim', float('nan')):.3f}",
            f"  participation ratio  : pano {metrics.get('val/pano_participation_ratio', float('nan')):.1f} "
            f"/ patch {metrics.get('val/patch_participation_ratio', float('nan')):.1f}",
        ]
    lines += [
        "--- part 2: map localization workflow (kNN over gallery) ---",
        f"  soft centroid : median {m_soft['median_error_m']:.1f} m | mean {m_soft['mean_error_m']:.1f} m | "
        f"p90 {m_soft['p90_error_m']:.1f} m | <=5m {m_soft['frac_within_5m']:.3f} | "
        f"<=100m {m_soft['frac_within_100m']:.3f} | official mean penalty {m_soft['official_score_mean']:.4f}",
        f"  top-1 argmax  : median {m_top1['median_error_m']:.1f} m | mean {m_top1['mean_error_m']:.1f} m | "
        f"<=5m {m_top1['frac_within_5m']:.3f} | <=100m {m_top1['frac_within_100m']:.3f} | "
        f"official mean penalty {m_top1['official_score_mean']:.4f}",
        f"  mean top-1 gallery similarity: {metrics['loc/top1_sim_mean']:.3f}",
    ]
    worst = np.argsort(errors_soft)[-5:][::-1]
    lines.append("  worst 5 estimates:")
    for i in worst:
        lines.append(f"    {q['pano_ids'][i]}: error {errors_soft[i]:.1f} m "
                     f"(true {xy[i][0]:.0f},{xy[i][1]:.0f} -> est {est_xy[i][0]:.0f},{est_xy[i][1]:.0f})")
    lines.append("=============================================")
    report = "\n".join(lines)
    print(report)

    if tmp is not None:
        tmp.cleanup()
    return metrics, report
