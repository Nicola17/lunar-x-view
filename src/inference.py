"""
Lunar X-view: Inference and submission generation.

Given a trained CrossViewMatcher and the test dataset:
1. Load the test map and panoramas
2. For each panorama, localize it on the map using coarse-to-fine search
3. Generate a submission CSV with predicted (x, y) coordinates

Submission format (check Kelvins rules for exact format):
    pano_id, x, y
    pano_0001, 12345.6, 67890.1
    ...
"""

import argparse
import csv
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from tqdm import tqdm

from data_loading import load_test_data
from models import CrossViewMatcher, CoarseToFineLocalizer
from scoring import score_submission


def load_model(checkpoint_path: Path, device: str = "cpu") -> CrossViewMatcher:
    """Load a trained model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    embed_dim = checkpoint.get("embed_dim", 512)

    model = CrossViewMatcher(embed_dim=embed_dim)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def generate_submission(
    checkpoint_path: Path,
    data_root: Path,
    output_path: Path,
    coarse_cell_size: int = 256,
    fine_window_size: int = 64,
    top_k: int = 10,
    pano_downscale: int = 4,
    device: str = "cpu",
    max_panoramas: Optional[int] = None,
):
    """
    Generate a submission file for the test set.

    Args:
        checkpoint_path: Path to trained model checkpoint
        data_root: Path to data root (contains test/)
        output_path: Where to save the submission CSV
        coarse_cell_size: Size of coarse grid cells in pixels
        fine_window_size: Size of fine search window in pixels
        top_k: Number of coarse cells to refine
        pano_downscale: Downscale factor for panoramas
        device: Compute device
        max_panoramas: Limit number of panoramas (for testing)
    """
    data_root = Path(data_root)
    output_path = Path(output_path)

    print(f"Loading model from {checkpoint_path}...")
    model = load_model(checkpoint_path, device)

    print(f"Loading test data from {data_root}...")
    lunar_map, pano_dataset = load_test_data(data_root)
    print(f"  Map: {lunar_map.shape} ({lunar_map.width_m:.0f}m x {lunar_map.height_m:.0f}m)")
    print(f"  Test panoramas: {len(pano_dataset)}")

    # Build localizer
    print("Building coarse index...")
    localizer = CoarseToFineLocalizer(
        matcher=model,
        map_image=lunar_map.image,
        coarse_cell_size=coarse_cell_size,
        fine_window_size=fine_window_size,
        top_k=top_k,
        device=device,
    )

    # Localize each panorama
    n = len(pano_dataset) if max_panoramas is None else min(max_panoramas, len(pano_dataset))
    results = []

    print(f"\nLocalizing {n} panoramas...")
    for i in tqdm(range(n)):
        item = pano_dataset[i]
        pano = item["image"]
        pano_id = item["pano_id"]

        # Downscale panorama to match training
        if pano_downscale > 1:
            from PIL import Image
            h, w = pano.shape
            new_h, new_w = h // pano_downscale, w // pano_downscale
            pano = np.array(Image.fromarray(pano).resize((new_w, new_h), Image.BILINEAR))

        # localize() returns PIXEL coordinates (models.py CoarseToFineLocalizer);
        # the submission must be in meters (PANGU Cartesian, like labels.csv)
        x_px, y_px, confidence = localizer.localize(pano)
        x_m, y_m = lunar_map.pixel_to_meters(x_px, y_px)
        results.append({
            "pano_id": pano_id,
            "x": x_m,
            "y": y_m,
            "confidence": confidence,
        })

    # Write submission CSV
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["pano_id", "x", "y", "confidence"])
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSubmission saved to {output_path}")
    print(f"  Total panoramas: {len(results)}")

    # Print confidence stats
    confidences = [r["confidence"] for r in results]
    print(f"  Confidence: mean={np.mean(confidences):.4f}, "
          f"min={np.min(confidences):.4f}, max={np.max(confidences):.4f}")

    return results


def evaluate_on_train(
    checkpoint_path: Path,
    data_root: Path,
    device: str = "cpu",
    max_panoramas: int = 100,
):
    """
    Evaluate a trained model on the training set (where labels are available).
    This gives an estimate of expected test performance.
    """
    from data_loading import load_train_data

    data_root = Path(data_root)

    print(f"Loading model from {checkpoint_path}...")
    model = load_model(checkpoint_path, device)

    print(f"Loading train data from {data_root}...")
    lunar_map, pano_dataset = load_train_data(data_root)

    localizer = CoarseToFineLocalizer(
        matcher=model,
        map_image=lunar_map.image,
        device=device,
    )

    n = min(max_panoramas, len(pano_dataset))
    pred_x, pred_y, true_x, true_y = [], [], [], []

    print(f"\nEvaluating on {n} training panoramas...")
    for i in tqdm(range(n)):
        item = pano_dataset[i]
        if "x_m" not in item:  # PanoramaDataset label keys are "x_m"/"y_m" (meters)
            continue

        pano = item["image"]
        # Downscale
        from PIL import Image
        h, w = pano.shape
        pano = np.array(Image.fromarray(pano).resize((w // 4, h // 4), Image.BILINEAR))

        px, py, _ = localizer.localize(pano)  # pixel coordinates

        # localize returns pixels -> convert with the map's origin offset;
        # labels are ALREADY in meters -> use them directly (no re-scaling)
        pred_x_m, pred_y_m = lunar_map.pixel_to_meters(px, py)
        pred_x.append(pred_x_m)
        pred_y.append(pred_y_m)
        true_x.append(item["x_m"])
        true_y.append(item["y_m"])

    # Score
    result = score_submission(
        np.array(pred_x), np.array(pred_y),
        np.array(true_x), np.array(true_y),
    )

    print("\n=== Evaluation Results ===")
    print(f"  Score: {result['score']:.2f} / {result['total']}")
    print(f"  Mean error: {result['mean_error_m']:.1f}m")
    print(f"  Median error: {result['median_error_m']:.1f}m")
    print(f"  Within 5m: {result['within_5m']}/{result['total']} "
          f"({100 * result['within_5m'] / result['total']:.1f}%)")
    print(f"  Within 100m: {result['within_100m']}/{result['total']} "
          f"({100 * result['within_100m'] / result['total']:.1f}%)")

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lunar X-view inference")
    parser.add_argument("--checkpoint", type=str, required=True, help="Model checkpoint path")
    parser.add_argument("--data-root", type=str, default="..", help="Data root directory")
    parser.add_argument("--output", type=str, default="submissions/submission.csv")
    parser.add_argument("--mode", type=str, choices=["test", "eval"], default="test")
    parser.add_argument("--max-panoramas", type=int, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    if args.mode == "test":
        generate_submission(
            checkpoint_path=Path(args.checkpoint),
            data_root=Path(args.data_root),
            output_path=Path(args.output),
            device=args.device,
            max_panoramas=args.max_panoramas,
        )
    else:
        evaluate_on_train(
            checkpoint_path=Path(args.checkpoint),
            data_root=Path(args.data_root),
            device=args.device,
            max_panoramas=args.max_panoramas or 100,
        )
