"""
Lunar X-view: Scoring metric implementation.

Implements the official competition scoring function:
    - Gated exponential penalty per panorama
    - 0 penalty if error <= 5m
    - 1 penalty if error >= 100m
    - Exponential curve between (beta = log(100)/160)

Lower score is better. "Absolute zero" = all panoramas within 5m.
"""

import numpy as np

# Scoring constants
PENALTY_FREE_RADIUS_M = 5.0    # No penalty within this distance
PENALTY_MAX_RADIUS_M = 100.0   # Max penalty beyond this distance
BETA = np.log(100) / 160       # Exponential scaling parameter


def localization_error(pred_x: float, pred_y: float, true_x: float, true_y: float) -> float:
    """Euclidean distance between predicted and true positions (in meters)."""
    return float(np.sqrt((pred_x - true_x) ** 2 + (pred_y - true_y) ** 2))


def penalty(error_m: float) -> float:
    """
    Compute penalty for a single localization error.

    Args:
        error_m: Localization error in meters

    Returns:
        Penalty value in [0, 1]
    """
    if error_m <= PENALTY_FREE_RADIUS_M:
        return 0.0
    elif error_m >= PENALTY_MAX_RADIUS_M:
        return 1.0
    else:
        numerator = 1.0 - np.exp(-BETA * (error_m - PENALTY_FREE_RADIUS_M))
        denominator = 1.0 - np.exp(-BETA * (PENALTY_MAX_RADIUS_M - PENALTY_FREE_RADIUS_M))
        return float(numerator / denominator)


def score_submission(
    pred_x: np.ndarray,
    pred_y: np.ndarray,
    true_x: np.ndarray,
    true_y: np.ndarray,
) -> dict:
    """
    Compute competition score for a set of predictions.

    Args:
        pred_x, pred_y: Predicted coordinates (in meters)
        true_x, true_y: Ground truth coordinates (in meters)

    Returns:
        Dictionary with score and statistics
    """
    pred_x = np.asarray(pred_x, dtype=np.float64)
    pred_y = np.asarray(pred_y, dtype=np.float64)
    true_x = np.asarray(true_x, dtype=np.float64)
    true_y = np.asarray(true_y, dtype=np.float64)

    errors = np.sqrt((pred_x - true_x) ** 2 + (pred_y - true_y) ** 2)
    penalties = np.array([penalty(e) for e in errors])

    return {
        "score": float(np.sum(penalties)),
        "mean_error_m": float(np.mean(errors)),
        "median_error_m": float(np.median(errors)),
        "max_error_m": float(np.max(errors)),
        "within_5m": int(np.sum(errors <= PENALTY_FREE_RADIUS_M)),
        "within_100m": int(np.sum(errors < PENALTY_MAX_RADIUS_M)),
        "total": len(errors),
        "errors": errors,
        "penalties": penalties,
    }


def score_from_pixel_coords(
    pred_px: np.ndarray,
    pred_py: np.ndarray,
    true_px: np.ndarray,
    true_py: np.ndarray,
    resolution_m_per_px: float = 5.0,
) -> dict:
    """
    Compute score from pixel coordinates (converts to meters internally).

    Args:
        pred_px, pred_py: Predicted pixel coordinates
        true_px, true_py: Ground truth pixel coordinates
        resolution_m_per_px: Map resolution (default 5.0 m/px)

    Returns:
        Dictionary with score and statistics
    """
    return score_submission(
        pred_px * resolution_m_per_px,
        pred_py * resolution_m_per_px,
        true_px * resolution_m_per_px,
        true_py * resolution_m_per_px,
    )


if __name__ == "__main__":
    # Demo: show penalty curve
    print("Lunar X-view Scoring Metric")
    print(f"Beta: {BETA:.6f}")
    print(f"Free radius: {PENALTY_FREE_RADIUS_M}m")
    print(f"Max radius: {PENALTY_MAX_RADIUS_M}m")
    print()
    print("Error (m) -> Penalty")
    print("-" * 30)
    for err in [0, 1, 5, 10, 20, 30, 50, 75, 100, 150]:
        p = penalty(err)
        bar = "█" * int(p * 20)
        print(f"  {err:6.1f}m -> {p:.4f}  {bar}")
