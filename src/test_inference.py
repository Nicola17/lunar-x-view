"""
Model-agnostic test-region inference for the Lunar X-view challenge.

Pipeline (mirrors the verified train/val localization workflow in
src/evaluate.py + src/localization.py, but on the UNLABELED test region):

1. Load a trained CrossViewTripletModule from a Lightning checkpoint + the
   same YAML config used for training (architecture must match).
2. Load the TEST map (LunarMap from test_extracted/test/map/) — read-only.
3. Build a MapGallery of patch embeddings over the test map grid.
4. Encode test panoramas (from a prebuilt cache dir) in deterministic
   batches (no augmentation, num_workers=0, batch <= 64 for smoke).
5. kNN-localize each panorama with the soft top-k centroid read-out.
6. Write RAW predictions (JSON) + a validation report into this workspace's
   gitignored cache/ directory. Nothing is submitted anywhere.

Model-agnosticism: the model is constructed from the same config system as
training (configs/default.yaml + experiment config). Any backbone the config
supports (conv, resnet18, resnet34 today) works unchanged. Backbones that
need different input geometry (e.g. DINOv3 at 224x224) require an adapter —
see docs/test-inference-pipeline.md section "Checkpoint adapter notes".

The inference contract is the pair of methods every model must expose:
    model.encode_pano(bchw_float_tensor_in_[0,1])  -> (raw, l2_normalized)
    model.encode_patch(bchw_float_tensor_in_[0,1]) -> (raw, l2_normalized)
which is exactly what CrossViewTripletModule provides and what MapGallery /
knn_localize consume.

TRUE TEST INFERENCE vs PROXY METRICS: test panoramas have NO labels, so no
error/penalty metrics can be computed on them. Any median-error or
official-penalty number comes from train/val proxy evaluation (scripts/
evaluate.py) and does NOT measure test performance. This module therefore
reports only prediction statistics (coordinate ranges, similarity
distributions, gallery coverage) — never accuracy claims.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from data_loading import LunarMap
from localization import MapGallery, knn_localize

# Smoke defaults: small batches, in-process loading, CPU-friendly.
SMOKE_BATCH_SIZE = 8
MAX_BATCH_SIZE = 64
SMOKE_MAX_PANOS = 8


class TestPanoDataset(Dataset):
    """Deterministic dataset over prebuilt test-panorama cache PNGs.

    No labels exist for test panos; items are (image_tensor, pano_id) only.
    Preprocessing is deterministic: grayscale -> float32 [0,1] -> (1,H,W).
    No augmentation, no randomness. num_workers=0 is used by the caller.
    """

    def __init__(self, pano_dir: Path, pano_ids: Optional[List[str]] = None):
        self.pano_dir = Path(pano_dir)
        if pano_ids is not None:
            self.pano_ids = list(pano_ids)
        else:
            self.pano_ids = sorted(p.name for p in self.pano_dir.glob("*.png"))
        if not self.pano_ids:
            raise FileNotFoundError(f"no PNGs found in {self.pano_dir}")

    def __len__(self) -> int:
        return len(self.pano_ids)

    def __getitem__(self, idx: int) -> dict:
        pano_id = self.pano_ids[idx]
        img = Image.open(self.pano_dir / pano_id).convert("L")
        arr = np.asarray(img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0)  # (1,H,W)
        return {"pano": tensor, "pano_id": pano_id}


def load_model_from_checkpoint(
    checkpoint_path: Path,
    config_paths: List[Path],
    overrides: Optional[List[str]] = None,
    device: str = "cpu",
):
    """Build a CrossViewTripletModule from config and load a Lightning checkpoint.

    Same pattern as scripts/evaluate.py: the config determines the architecture
    (backbone, embed_dim, bn_neck, ...), the checkpoint provides the weights.
    The checkpoint's state_dict keys are ``pano_encoder.*`` / ``patch_encoder.*``.
    """
    import sys

    from config import load_config
    from triplet_module import CrossViewTripletModule

    cfg = load_config([str(p) for p in config_paths], overrides or [])
    model = CrossViewTripletModule(cfg)
    state = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    model.load_state_dict(state["state_dict"])
    model.to(device)
    model.eval()
    epoch = state.get("epoch", "?")
    return model, cfg, epoch


@torch.no_grad()
def encode_test_panoramas(
    model,
    dataset: TestPanoDataset,
    batch_size: int = SMOKE_BATCH_SIZE,
    device: str = "cpu",
    max_samples: int = 0,
) -> Dict[str, object]:
    """Encode test panoramas in deterministic batches.

    Returns dict with z_pano (N,D) normalized CPU tensor, pano_ids list,
    and raw embeddings. batch_size is clamped to <= MAX_BATCH_SIZE;
    num_workers is always 0 (deterministic, smoke-safe).
    """
    batch_size = max(1, min(int(batch_size), MAX_BATCH_SIZE))
    model.eval()
    dl = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    z_list, raw_list, ids = [], [], []
    n = 0
    for batch in dl:
        pano = batch["pano"].to(device)
        raw, z = model.encode_pano(pano)
        z_list.append(z.cpu())
        raw_list.append(raw.cpu())
        ids.extend(list(batch["pano_id"]))
        n += pano.shape[0]
        if max_samples and n >= max_samples:
            break
    z = torch.cat(z_list)
    raw = torch.cat(raw_list)
    if max_samples:
        z, raw, ids = z[:max_samples], raw[:max_samples], ids[:max_samples]
    return {"z_pano": z, "z_pano_raw": raw, "pano_ids": ids}


def run_test_inference(
    checkpoint_path: Path,
    config_paths: List[Path],
    test_map_dir: Path,
    pano_cache_dir: Path,
    output_dir: Path,
    overrides: Optional[List[str]] = None,
    device: str = "cpu",
    batch_size: int = SMOKE_BATCH_SIZE,
    max_panoramas: int = SMOKE_MAX_PANOS,
    gallery_stride_px: int = 32,
    gallery_patch_size: int = 64,
    gallery_max_positions: int = 0,
    top_k: int = 10,
    temperature: float = 0.05,
    seed: int = 42,
) -> Dict[str, object]:
    """Run the full test-inference pipeline and write raw predictions + report.

    All outputs go to ``output_dir`` (must be inside the gitignored cache/).
    Returns a dict with predictions, paths, and summary statistics.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print("=" * 70)
    print("TEST-REGION INFERENCE" + (" (SMOKE)" if max_panoramas <= SMOKE_MAX_PANOS else ""))
    print("=" * 70)

    # 1. Model
    print(f"[1/5] Loading model from {checkpoint_path} ...")
    model, cfg, epoch = load_model_from_checkpoint(
        checkpoint_path, config_paths, overrides, device)
    print(f"      checkpoint epoch: {epoch}; device: {device}")

    # 2. Test map (read-only)
    print(f"[2/5] Loading TEST map from {test_map_dir} (read-only) ...")
    lmap = LunarMap(Path(test_map_dir))
    print(f"      map: {lmap.shape[1]}x{lmap.shape[0]} px "
          f"({lmap.width_m:.0f} x {lmap.height_m:.0f} m)")
    print(f"      bounds: x=[{lmap.xmin}, {lmap.xmax}], y=[{lmap.ymin}, {lmap.ymax}]")

    # 3. Test panoramas
    print(f"[3/5] Loading test panoramas from {pano_cache_dir} ...")
    dataset = TestPanoDataset(Path(pano_cache_dir))
    n_total = len(dataset)
    n = min(int(max_panoramas), n_total) if max_panoramas > 0 else n_total
    if n < n_total:
        dataset.pano_ids = dataset.pano_ids[:n]
    print(f"      {n} of {n_total} panoramas selected")

    # 4. Gallery + encoding + localization
    print(f"[4/5] Building gallery (patch={gallery_patch_size}px, "
          f"stride={gallery_stride_px}px, cap={gallery_max_positions or 'none'}) ...")
    t_gal = time.time()
    gallery = MapGallery(
        lmap, model, patch_size=gallery_patch_size, stride_px=gallery_stride_px,
        max_positions=gallery_max_positions, batch_size=min(batch_size, MAX_BATCH_SIZE),
        seed=seed).build(device=device)
    print(f"      gallery: {gallery.embeddings.shape[0]} positions "
          f"({time.time() - t_gal:.1f}s)")

    print(f"      encoding {n} test panoramas (batch={min(batch_size, MAX_BATCH_SIZE)}, "
          f"num_workers=0) ...")
    t_enc = time.time()
    enc = encode_test_panoramas(model, dataset, batch_size=batch_size,
                                device=device, max_samples=n)
    print(f"      encoded {len(enc['pano_ids'])} panos ({time.time() - t_enc:.1f}s)")

    print(f"      kNN localization (top_k={top_k}, temperature={temperature}) ...")
    loc = knn_localize(enc["z_pano"], gallery, top_k=top_k, temperature=temperature)
    est_xy = loc["est_xy"].numpy()
    top1_xy = loc["top1_xy"].numpy()
    top1_sim = loc["top1_sim"].numpy()

    # 5. Write raw predictions + report
    print(f"[5/5] Writing outputs to {output_dir} ...")
    predictions = {
        pid: {
            "x": float(est_xy[i, 0]),
            "y": float(est_xy[i, 1]),
            "top1_x": float(top1_xy[i, 0]),
            "top1_y": float(top1_xy[i, 1]),
            "top1_similarity": float(top1_sim[i]),
        }
        for i, pid in enumerate(enc["pano_ids"])
    }

    pred_path = output_dir / "test_predictions_raw.json"
    pred_path.write_text(json.dumps({
        "format": "raw test inference predictions (NOT an official submission)",
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": epoch,
        "test_map_dir": str(test_map_dir),
        "pano_cache_dir": str(pano_cache_dir),
        "gallery": {
            "patch_size_px": gallery_patch_size,
            "stride_px": gallery_stride_px,
            "positions": int(gallery.embeddings.shape[0]),
        },
        "readout": {"top_k": top_k, "temperature": temperature,
                    "method": "soft top-k centroid"},
        "n_panoramas": len(predictions),
        "predictions": predictions,
    }, indent=2) + "\n", encoding="utf-8")

    # Summary statistics (NO accuracy claims — test has no labels)
    xs = est_xy[:, 0]
    ys = est_xy[:, 1]
    b = lmap.bounds
    in_bounds = int(((xs >= b["xmin"]) & (xs <= b["xmax"])
                     & (ys >= b["ymin"]) & (ys <= b["ymax"])).sum())
    summary = {
        "n_predictions": len(predictions),
        "x_range_m": [float(xs.min()), float(xs.max())],
        "y_range_m": [float(ys.min()), float(ys.max())],
        "map_bounds_m": b,
        "within_map_bounds": in_bounds,
        "top1_similarity": {
            "mean": float(top1_sim.mean()),
            "min": float(top1_sim.min()),
            "max": float(top1_sim.max()),
        },
        "gallery_positions": int(gallery.embeddings.shape[0]),
        "elapsed_seconds": time.time() - t0,
        "device": device,
        "note": ("Test panoramas have NO labels. These are prediction "
                 "statistics only — no accuracy/penalty metrics can be "
                 "computed on the test region. Train/val proxy metrics "
                 "come from scripts/evaluate.py and do not measure test "
                 "performance."),
    }

    report_lines = [
        "=" * 70,
        "TEST INFERENCE VALIDATION REPORT",
        "=" * 70,
        f"checkpoint          : {checkpoint_path} (epoch {epoch})",
        f"test map            : {test_map_dir}",
        f"pano cache          : {pano_cache_dir}",
        f"device              : {device}",
        f"panoramas encoded   : {len(predictions)}",
        f"gallery positions   : {gallery.embeddings.shape[0]}",
        f"readout             : soft top-{top_k} centroid (temperature={temperature})",
        "-" * 70,
        "PREDICTION STATISTICS (no labels exist — not accuracy metrics)",
        f"  x range           : [{xs.min():.1f}, {xs.max():.1f}] m "
        f"(map x: [{b['xmin']}, {b['xmax']}])",
        f"  y range           : [{ys.min():.1f}, {ys.max():.1f}] m "
        f"(map y: [{b['ymin']}, {b['ymax']}])",
        f"  within map bounds : {in_bounds}/{len(predictions)}",
        f"  top-1 similarity  : mean={top1_sim.mean():.4f} "
        f"min={top1_sim.min():.4f} max={top1_sim.max():.4f}",
        f"  elapsed           : {time.time() - t0:.1f}s",
        "-" * 70,
        "INTERPRETATION",
        "  - 'within map bounds' should be n/n; otherwise the model is",
        "    predicting outside the search region (a bug or a bad checkpoint).",
        "  - top-1 similarity near 1.0 with low variance can indicate embedding",
        "    collapse; compare against train/val health metrics.",
        "  - NO error/penalty numbers appear here because test has no labels.",
        "    Train/val proxy metrics (scripts/evaluate.py) do NOT measure",
        "    test performance.",
        "-" * 70,
        "NEXT STEPS (human only)",
        "  1. Review raw predictions in test_predictions_raw.json.",
        "  2. Build the official submission JSON with src/submission.py",
        "     (scripts/make_submission.py) and validate it.",
        "  3. A HUMAN reviews, discloses AI usage on Discussion #121, and",
        "     makes the submission on Kelvins. AI agents may not submit.",
        "=" * 70,
    ]
    report = "\n".join(report_lines)
    report_path = output_dir / "test_inference_report.txt"
    report_path.write_text(report + "\n", encoding="utf-8")
    print(report)

    return {
        "predictions": predictions,
        "summary": summary,
        "predictions_path": str(pred_path),
        "report_path": str(report_path),
    }
