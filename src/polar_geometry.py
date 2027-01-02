"""
Polar-bearing geometry prototype for Lunar X-view localization.

Flat-terrain prototype (NO SfS-DEM). Exploits the exact bearing correspondence
between panorama columns and map directions to localize via 1D profile
correlation along each bearing.

Coordinate conventions (verified from official challenge docs + map metadata):
------------------------------------------------------------------------------
- Panorama: 360° cylindrical projection, 6965×706 px (full) or 800×81 (cache).
  Camera at h=2.5m, zero pitch/roll. Center column = North (0° bearing).
  Bearing θ (deg, compass: 0=N, 90=E) maps to column:
      c = W * (0.5 - θ/360) mod W
  (pano angles increase counterclockwise / leftward from center)

- Map: orthographic, 5 m/px, north-up. +X = image-right, +Y = image-up.
  Bearing θ corresponds to map direction vector:
      d(θ) = (-sin θ, cos θ)  in (X, Y)
  (so 0°=up/North, 90°=left/West in image coords -- matches pano convention)

- Map pixel ↔ meters (from train_map_metadata.json):
      col = (x - xmin) / 5 - 0.5
      row = (ymax - y) / 5 - 0.5
      x = xmin + (col + 0.5) * 5
      y = ymax - (row + 0.5) * 5

- Map sun: FIXED az=90°, el=20° (both train and test maps).
- Pano sun: VARIES per pano (local time varies).

Key geometric insight:
----------------------
The bearing (column) axis is EXACT and height-invariant: a terrain feature at
bearing θ appears at the same pano column regardless of its height. Only the
radial/distance (row) axis has height-induced errors. For flat terrain, the
depression angle α below horizon maps to ground distance:
      d = h / tan(α)
where h = 2.5m camera height.

Three separate questions (do NOT conflate):
  (a) Does polar/bearing correlation contain signal?  -> ORACLE-LOCAL mode
  (b) Does SfS-DEM improve it?                        -> later gated experiment
  (c) Does it work end-to-end without oracle region?   -> END-TO-END mode

References:
  - SAFA (NeurIPS 2019): polar transform for cross-view localization
  - Censible (JPL ICRA 2024): Census-based registration, 0.36m Mars localization
  - First-principles review 2027-01-02 (Architecture 1)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Verified constants (from official docs + map metadata)
# ---------------------------------------------------------------------------

PANO_WIDTH_FULL = 6965
PANO_HEIGHT_FULL = 706
PANO_WIDTH_CACHE = 800
PANO_HEIGHT_CACHE = 81

CAMERA_HEIGHT_M = 2.5
MAP_RESOLUTION_M_PER_PX = 5.0

MAP_SUN_AZIMUTH_DEG = 90.0   # fixed for all maps [official]
MAP_SUN_ELEVATION_DEG = 20.0  # fixed for all maps [official]

# Scoring (official)
PENALTY_FREE_RADIUS_M = 5.0
PENALTY_MAX_RADIUS_M = 100.0
BETA = math.log(100) / 160

# ---------------------------------------------------------------------------
# Bearing <-> column (official convention, from augmentations.py)
# ---------------------------------------------------------------------------


def bearing_to_column(bearing_deg: float, width: int) -> float:
    """Map a bearing (deg, 0=North, 90=East) to a pano column (float, mod width).

    Official: c = W * (0.5 - θ/360) mod W. Center column = 0° (North),
    left quarter = 90°, edges = 180°, right three-quarter = 270°.
    """
    return ((0.5 - (bearing_deg % 360.0) / 360.0) * width) % width


def column_to_bearing(col: float, width: int) -> float:
    """Map a pano column index to a bearing (deg, mod 360)."""
    return ((0.5 - col / width) * 360.0) % 360.0


def bearing_to_map_dir(bearing_deg: float) -> Tuple[float, float]:
    """Map direction vector (dx, dy) for a bearing in (X, Y) model coords.

    Official: d(θ) = (-sin θ, cos θ). +X=right, +Y=up.
    0°=North=(0,1)=up, 90°=East=(-1,0)=left in image coords.
    """
    rad = math.radians(bearing_deg)
    return (-math.sin(rad), math.cos(rad))


# ---------------------------------------------------------------------------
# Depression angle <-> distance (flat terrain hypothesis)
# ---------------------------------------------------------------------------


def depression_to_distance(depression_deg: float, camera_height_m: float = CAMERA_HEIGHT_M) -> float:
    """Ground distance for a depression angle below horizon (flat terrain).

    d = h / tan(α). Returns inf for α <= 0 (at or above horizon).
    """
    if depression_deg <= 0:
        return float("inf")
    return camera_height_m / math.tan(math.radians(depression_deg))


def distance_to_depression(distance_m: float, camera_height_m: float = CAMERA_HEIGHT_M) -> float:
    """Depression angle (deg below horizon) for a ground distance (flat terrain).

    α = atan(h / d). Returns 0 for d = inf.
    """
    if distance_m <= 0:
        return 90.0
    return math.degrees(math.atan(camera_height_m / distance_m))


# ---------------------------------------------------------------------------
# Vertical FOV / row mapping -- HYPOTHESIS to calibrate, not established fact
# ---------------------------------------------------------------------------
# The vFOV and horizon-row mapping below are DERIVED FROM ASPECT RATIO ONLY.
# They must be calibrated on training labels before being trusted.
# See docs/polar-geometry-prototype.md section "Coordinate derivations".


def estimate_vfov_from_aspect(pano_width: int, pano_height: int) -> float:
    """HYPOTHESIS: vFOV assuming cylindrical projection with square pixels.

    vFOV = 360 * (H / W). For 6965×706: ~36.5°.
    WARNING: This assumes the PANGU renderer uses a simple cylindrical
    projection where vertical angle scales linearly with row. The actual
    projection may differ. Calibrate on training labels.
    """
    return 360.0 * pano_height / pano_width


def row_to_depression_hypothesis(row: float, pano_height: int, pano_width: int,
                                  horizon_row: Optional[float] = None) -> float:
    """HYPOTHESIS: map pano row to depression angle (deg below horizon).

    Assumes linear row↔angle mapping with horizon at horizon_row (default: center).
    Positive = below horizon (ground), negative = above (sky).
    """
    vfov = estimate_vfov_from_aspect(pano_width, pano_height)
    if horizon_row is None:
        horizon_row = pano_height / 2.0
    deg_per_row = vfov / pano_height
    return (row - horizon_row) * deg_per_row


def depression_to_row_hypothesis(depression_deg: float, pano_height: int, pano_width: int,
                                  horizon_row: Optional[float] = None) -> float:
    """HYPOTHESIS: inverse of row_to_depression_hypothesis."""
    vfov = estimate_vfov_from_aspect(pano_width, pano_height)
    if horizon_row is None:
        horizon_row = pano_height / 2.0
    deg_per_row = vfov / pano_height
    return horizon_row + depression_deg / deg_per_row


# ---------------------------------------------------------------------------
# Polar map sampling
# ---------------------------------------------------------------------------


@dataclass
class PolarSamplingConfig:
    """Configuration for polar map sampling around a candidate position."""
    n_bearings: int = 360          # angular samples (1° resolution)
    n_distances: int = 64          # radial samples
    min_distance_m: float = 7.5    # nearest ground sample (matches pano bottom row)
    max_distance_m: float = 320.0  # farthest ground sample (64px patch half-width)
    log_spacing: bool = True       # log-spaced distances (more near-field samples)
    camera_height_m: float = CAMERA_HEIGHT_M
    map_resolution_m_per_px: float = MAP_RESOLUTION_M_PER_PX

    def distance_bins_m(self) -> np.ndarray:
        """Return the distance value for each radial bin."""
        if self.log_spacing:
            return np.geomspace(self.min_distance_m, self.max_distance_m, self.n_distances)
        return np.linspace(self.min_distance_m, self.max_distance_m, self.n_distances)

    def bearing_bins_deg(self) -> np.ndarray:
        """Return the bearing value for each angular bin."""
        return np.linspace(0, 360, self.n_bearings, endpoint=False)


def sample_polar_map(
    map_image: np.ndarray,
    center_col: float,
    center_row: float,
    config: PolarSamplingConfig,
    xmin: float,
    ymax: float,
    resolution: float = MAP_RESOLUTION_M_PER_PX,
) -> np.ndarray:
    """Sample the map in polar coordinates around a center position.

    Args:
        map_image: (H, W) grayscale map array
        center_col, center_row: center position in fractional pixel indices
        config: sampling configuration
        xmin, ymax: map bounds in meters (for pixel↔meter conversion)
        resolution: map resolution in m/px

    Returns:
        (n_bearings, n_distances) array where entry [b, r] is the map
        brightness at bearing b, distance r from the center.
        Out-of-bounds samples are 0.
    """
    H, W = map_image.shape
    bearings = config.bearing_bins_deg()
    distances = config.distance_bins_m()

    result = np.zeros((config.n_bearings, config.n_distances), dtype=np.float32)

    # Center in meters
    cx_m = xmin + (center_col + 0.5) * resolution
    cy_m = ymax - (center_row + 0.5) * resolution

    for b_idx, bearing in enumerate(bearings):
        dx, dy = bearing_to_map_dir(bearing)
        for r_idx, dist in enumerate(distances):
            # Sample point in meters
            px_m = cx_m + dist * dx
            py_m = cy_m + dist * dy
            # Convert to pixel indices
            col = (px_m - xmin) / resolution - 0.5
            row = (ymax - py_m) / resolution - 0.5
            # Nearest-neighbor sampling with bounds check
            c = int(round(col))
            r = int(round(row))
            if 0 <= c < W and 0 <= r < H:
                result[b_idx, r_idx] = map_image[r, c]

    return result


def sample_polar_map_bilinear(
    map_image: np.ndarray,
    center_col: float,
    center_row: float,
    config: PolarSamplingConfig,
    xmin: float,
    ymax: float,
    resolution: float = MAP_RESOLUTION_M_PER_PX,
) -> np.ndarray:
    """Bilinear-interpolated variant of sample_polar_map."""
    H, W = map_image.shape
    bearings = config.bearing_bins_deg()
    distances = config.distance_bins_m()

    result = np.zeros((config.n_bearings, config.n_distances), dtype=np.float32)

    cx_m = xmin + (center_col + 0.5) * resolution
    cy_m = ymax - (center_row + 0.5) * resolution

    img = map_image.astype(np.float32)

    for b_idx, bearing in enumerate(bearings):
        dx, dy = bearing_to_map_dir(bearing)
        for r_idx, dist in enumerate(distances):
            px_m = cx_m + dist * dx
            py_m = cy_m + dist * dy
            col = (px_m - xmin) / resolution - 0.5
            row = (ymax - py_m) / resolution - 0.5

            c0 = int(math.floor(col))
            r0 = int(math.floor(row))
            c1 = c0 + 1
            r1 = r0 + 1
            fc = col - c0
            fr = row - r0

            val = 0.0
            for cc, rr, w in [(c0, r0, (1 - fc) * (1 - fr)),
                               (c1, r0, fc * (1 - fr)),
                               (c0, r1, (1 - fc) * fr),
                               (c1, r1, fc * fr)]:
                if 0 <= cc < W and 0 <= rr < H:
                    val += w * img[rr, cc]
            result[b_idx, r_idx] = val

    return result


# ---------------------------------------------------------------------------
# Pano bearing-profile extraction
# ---------------------------------------------------------------------------


def extract_pano_bearing_profiles(
    pano: np.ndarray,
    config: PolarSamplingConfig,
    pano_width: int,
    pano_height: int,
    horizon_row: Optional[float] = None,
) -> np.ndarray:
    """Extract vertical brightness profiles from a panorama, binned by bearing/distance.

    For each bearing bin, samples the pano column and extracts a vertical profile,
    then resamples it to match the polar map's distance bins (via the flat-terrain
    depression↔distance mapping).

    Args:
        pano: (H, W) grayscale panorama array
        config: polar sampling config (defines bearing and distance bins)
        pano_width, pano_height: pano dimensions in pixels
        horizon_row: row index of the horizon (default: center). HYPOTHESIS.

    Returns:
        (n_bearings, n_distances) array aligned with sample_polar_map output.
    """
    H, W = pano.shape
    bearings = config.bearing_bins_deg()
    distances = config.distance_bins_m()

    if horizon_row is None:
        horizon_row = pano_height / 2.0

    result = np.zeros((config.n_bearings, config.n_distances), dtype=np.float32)
    pano_f = pano.astype(np.float32)

    for b_idx, bearing in enumerate(bearings):
        col = bearing_to_column(bearing, pano_width)
        c = int(round(col)) % pano_width
        # Clamp to actual image width
        c = min(c, W - 1)

        # Extract vertical profile at this column
        column_profile = pano_f[:, c]  # (H,)

        # For each distance bin, find the corresponding pano row
        for r_idx, dist in enumerate(distances):
            dep_deg = distance_to_depression(dist, config.camera_height_m)
            row = depression_to_row_hypothesis(dep_deg, pano_height, pano_width, horizon_row)
            r = int(round(row))
            if 0 <= r < H:
                result[b_idx, r_idx] = column_profile[r]

    return result


def extract_pano_profiles_direct(
    pano: np.ndarray,
    n_bearings: int,
    pano_width: int,
) -> np.ndarray:
    """Extract raw vertical profiles at each bearing column (no distance remapping).

    Returns (n_bearings, pano_height) array -- the raw column profiles.
    Useful for Census transform and direct 1D correlation.
    """
    H, W = pano.shape
    bearings = np.linspace(0, 360, n_bearings, endpoint=False)
    result = np.zeros((n_bearings, H), dtype=np.float32)
    pano_f = pano.astype(np.float32)

    for b_idx, bearing in enumerate(bearings):
        col = bearing_to_column(bearing, pano_width)
        c = int(round(col)) % pano_width
        c = min(c, W - 1)
        result[b_idx, :] = pano_f[:, c]

    return result


# ---------------------------------------------------------------------------
# Census transform (illumination-invariant)
# ---------------------------------------------------------------------------


def census_transform_1d(profile: np.ndarray, window: int = 5) -> np.ndarray:
    """1D Census transform along a profile.

    For each position i, compares profile[i] with neighbors in [i-window//2, i+window//2]
    and encodes the comparison as a bit string. Robust to monotonic brightness changes.

    Args:
        profile: (N,) 1D signal
        window: odd window size (default 5)

    Returns:
        (N,) uint64 array of census bit patterns
    """
    N = len(profile)
    half = window // 2
    result = np.zeros(N, dtype=np.uint64)

    for i in range(N):
        center = profile[i]
        bits = 0
        bit_idx = 0
        for j in range(i - half, i + half + 1):
            if j == i:
                continue
            if 0 <= j < N:
                if profile[j] < center:
                    bits |= (1 << bit_idx)
            bit_idx += 1
        result[i] = bits

    return result


def census_transform_2d(image: np.ndarray, window: int = 3) -> np.ndarray:
    """2D Census transform (window×window neighborhood).

    Returns (H, W) uint64 array. For window=3, 8-bit patterns; for window=5, 24-bit.
    """
    H, W = image.shape
    half = window // 2
    n_bits = window * window - 1
    result = np.zeros((H, W), dtype=np.uint64)
    img = image.astype(np.float32)

    for i in range(H):
        for j in range(W):
            center = img[i, j]
            bits = 0
            bit_idx = 0
            for di in range(-half, half + 1):
                for dj in range(-half, half + 1):
                    if di == 0 and dj == 0:
                        continue
                    ni, nj = i + di, j + dj
                    if 0 <= ni < H and 0 <= nj < W:
                        if img[ni, nj] < center:
                            bits |= (1 << bit_idx)
                    bit_idx += 1
            result[i, j] = bits

    return result


def census_distance_1d(c1: np.ndarray, c2: np.ndarray) -> np.ndarray:
    """Hamming distance between two 1D census signals."""
    xor = np.bitwise_xor(c1, c2)
    # Count set bits (popcount)
    count = np.zeros(len(xor), dtype=np.float32)
    for i in range(len(xor)):
        count[i] = bin(int(xor[i])).count("1")
    return count


# ---------------------------------------------------------------------------
# Normalized cross-correlation (1D)
# ---------------------------------------------------------------------------


def ncc_1d(a: np.ndarray, b: np.ndarray) -> float:
    """Normalized cross-correlation between two 1D signals.

    Returns value in [-1, 1]. 1.0 = perfect positive correlation.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a_mean = a - a.mean()
    b_mean = b - b.mean()
    denom = np.sqrt(np.sum(a_mean ** 2) * np.sum(b_mean ** 2))
    if denom < 1e-10:
        return 0.0
    return float(np.sum(a_mean * b_mean) / denom)


def ncc_1d_shifted(a: np.ndarray, b: np.ndarray, max_shift: int) -> Tuple[np.ndarray, np.ndarray]:
    """NCC between signal a and shifted versions of signal b.

    Args:
        a: (N,) reference signal
        b: (M,) signal to shift (M >= N)
        max_shift: maximum shift in either direction

    Returns:
        (shifts, scores): arrays of shift values and corresponding NCC scores.
        Positive shift means b is shifted right relative to a.
    """
    N = len(a)
    shifts = np.arange(-max_shift, max_shift + 1)
    scores = np.zeros(len(shifts))

    for i, s in enumerate(shifts):
        if s >= 0:
            b_segment = b[s:s + N]
            if len(b_segment) < N:
                scores[i] = -1.0
                continue
        else:
            b_segment = b[:N + s]
            a_segment = a[-s:]
            if len(b_segment) < len(a_segment):
                scores[i] = -1.0
                continue
            scores[i] = ncc_1d(a_segment, b_segment)
            continue
        scores[i] = ncc_1d(a, b_segment)

    return shifts, scores


# ---------------------------------------------------------------------------
# Bearing-profile matching
# ---------------------------------------------------------------------------


@dataclass
class MatchResult:
    """Result of matching a pano against a candidate map position."""
    score: float                    # aggregate match score (higher = better)
    per_bearing_scores: np.ndarray  # (n_bearings,) individual bearing scores
    method: str                     # "ncc" or "census"


def match_bearing_profiles(
    pano_profiles: np.ndarray,
    map_polar: np.ndarray,
    method: str = "ncc",
) -> MatchResult:
    """Match pano bearing profiles against polar map samples.

    Args:
        pano_profiles: (n_bearings, n_distances) pano profiles (distance-binned)
        map_polar: (n_bearings, n_distances) polar map samples
        method: "ncc" (normalized cross-correlation) or "census" (Census hamming)

    Returns:
        MatchResult with aggregate score and per-bearing scores.
    """
    n_bearings = pano_profiles.shape[0]
    per_bearing = np.zeros(n_bearings, dtype=np.float32)

    for b in range(n_bearings):
        p_prof = pano_profiles[b]
        m_prof = map_polar[b]

        if method == "ncc":
            per_bearing[b] = ncc_1d(p_prof, m_prof)
        elif method == "census":
            c_p = census_transform_1d(p_prof)
            c_m = census_transform_1d(m_prof)
            dist = census_distance_1d(c_p, c_m)
            # Convert distance to similarity: lower distance = higher score
            max_bits = 4  # window=5 -> 4 bits
            per_bearing[b] = 1.0 - dist.mean() / max_bits
        else:
            raise ValueError(f"Unknown method: {method}")

    # Aggregate: mean of per-bearing scores
    # Could also use median or trimmed mean for robustness
    aggregate = float(np.mean(per_bearing))

    return MatchResult(
        score=aggregate,
        per_bearing_scores=per_bearing,
        method=method,
    )


def match_bearing_profiles_raw(
    pano_raw_profiles: np.ndarray,
    map_polar: np.ndarray,
    config: PolarSamplingConfig,
    pano_height: int,
    pano_width: int,
    horizon_row: Optional[float] = None,
    method: str = "ncc",
) -> MatchResult:
    """Match raw pano column profiles against polar map samples.

    This version takes raw (n_bearings, pano_height) pano profiles and
    resamples them to the map's distance bins internally, then correlates.

    Args:
        pano_raw_profiles: (n_bearings, pano_height) raw column profiles
        map_polar: (n_bearings, n_distances) polar map samples
        config: polar sampling config
        pano_height, pano_width: pano dimensions
        horizon_row: horizon row hypothesis
        method: "ncc" or "census"

    Returns:
        MatchResult
    """
    n_bearings = pano_raw_profiles.shape[0]
    distances = config.distance_bins_m()
    per_bearing = np.zeros(n_bearings, dtype=np.float32)

    if horizon_row is None:
        horizon_row = pano_height / 2.0

    for b in range(n_bearings):
        raw_prof = pano_raw_profiles[b]  # (pano_height,)
        m_prof = map_polar[b]             # (n_distances,)

        # Resample pano profile to distance bins
        p_resampled = np.zeros(len(distances), dtype=np.float32)
        for r_idx, dist in enumerate(distances):
            dep_deg = distance_to_depression(dist, config.camera_height_m)
            row = depression_to_row_hypothesis(dep_deg, pano_height, pano_width, horizon_row)
            r = int(round(row))
            if 0 <= r < pano_height:
                p_resampled[r_idx] = raw_prof[r]

        if method == "ncc":
            per_bearing[b] = ncc_1d(p_resampled, m_prof)
        elif method == "census":
            c_p = census_transform_1d(p_resampled)
            c_m = census_transform_1d(m_prof)
            dist = census_distance_1d(c_p, c_m)
            max_bits = 4
            per_bearing[b] = 1.0 - dist.mean() / max_bits

    aggregate = float(np.mean(per_bearing))
    return MatchResult(
        score=aggregate,
        per_bearing_scores=per_bearing,
        method=method,
    )


# ---------------------------------------------------------------------------
# Coarse candidate scoring + local refinement
# ---------------------------------------------------------------------------


@dataclass
class CandidateScore:
    """A scored candidate position."""
    x_m: float
    y_m: float
    col: float
    row: float
    score: float


def score_candidates(
    map_image: np.ndarray,
    pano_raw_profiles: np.ndarray,
    candidate_cols: np.ndarray,
    candidate_rows: np.ndarray,
    config: PolarSamplingConfig,
    xmin: float,
    ymax: float,
    resolution: float,
    pano_height: int,
    pano_width: int,
    horizon_row: Optional[float] = None,
    method: str = "ncc",
    bilinear: bool = True,
) -> list[CandidateScore]:
    """Score a list of candidate positions against a pano.

    Args:
        map_image: (H, W) map array
        pano_raw_profiles: (n_bearings, pano_height) raw pano column profiles
        candidate_cols, candidate_rows: arrays of candidate pixel positions
        config: polar sampling config
        xmin, ymax: map bounds in meters
        resolution: map resolution m/px
        pano_height, pano_width: pano dimensions
        horizon_row: horizon row hypothesis
        method: "ncc" or "census"
        bilinear: use bilinear sampling for map

    Returns:
        List of CandidateScore, sorted by score descending.
    """
    results = []
    sample_fn = sample_polar_map_bilinear if bilinear else sample_polar_map

    for col, row in zip(candidate_cols, candidate_rows):
        map_polar = sample_fn(map_image, col, row, config, xmin, ymax, resolution)
        match = match_bearing_profiles_raw(
            pano_raw_profiles, map_polar, config,
            pano_height, pano_width, horizon_row, method,
        )
        x_m = xmin + (col + 0.5) * resolution
        y_m = ymax - (row + 0.5) * resolution
        results.append(CandidateScore(
            x_m=x_m, y_m=y_m, col=float(col), row=float(row), score=match.score,
        ))

    results.sort(key=lambda c: c.score, reverse=True)
    return results


def refine_local(
    map_image: np.ndarray,
    pano_raw_profiles: np.ndarray,
    center_col: float,
    center_row: float,
    config: PolarSamplingConfig,
    xmin: float,
    ymax: float,
    resolution: float,
    pano_height: int,
    pano_width: int,
    horizon_row: Optional[float] = None,
    method: str = "ncc",
    search_radius_px: int = 4,
    step_px: float = 1.0,
) -> CandidateScore:
    """Local grid refinement around a candidate position.

    Searches a (2*search_radius_px+1)² grid around (center_col, center_row)
    at step_px spacing and returns the best-scoring position.
    """
    offsets = np.arange(-search_radius_px, search_radius_px + 1e-6, step_px)
    best_score = -float("inf")
    best_col, best_row = center_col, center_row

    sample_fn = sample_polar_map_bilinear

    for dc in offsets:
        for dr in offsets:
            col = center_col + dc
            row = center_row + dr
            map_polar = sample_fn(map_image, col, row, config, xmin, ymax, resolution)
            match = match_bearing_profiles_raw(
                pano_raw_profiles, map_polar, config,
                pano_height, pano_width, horizon_row, method,
            )
            if match.score > best_score:
                best_score = match.score
                best_col, best_row = col, row

    x_m = xmin + (best_col + 0.5) * resolution
    y_m = ymax - (best_row + 0.5) * resolution
    return CandidateScore(
        x_m=x_m, y_m=y_m, col=best_col, row=best_row, score=best_score,
    )


# ---------------------------------------------------------------------------
# Official penalty (re-exported from scoring.py for convenience)
# ---------------------------------------------------------------------------


def penalty(error_m: float) -> float:
    """Official challenge penalty: 0 within 5m, 1 beyond 100m, exponential between."""
    if error_m <= PENALTY_FREE_RADIUS_M:
        return 0.0
    elif error_m >= PENALTY_MAX_RADIUS_M:
        return 1.0
    numerator = 1.0 - math.exp(-BETA * (error_m - PENALTY_FREE_RADIUS_M))
    denominator = 1.0 - math.exp(-BETA * (PENALTY_MAX_RADIUS_M - PENALTY_FREE_RADIUS_M))
    return numerator / denominator


# ---------------------------------------------------------------------------
# Evaluation modes
# ---------------------------------------------------------------------------


@dataclass
class EvalResult:
    """Result of evaluating one pano."""
    pano_id: str
    true_x_m: float
    true_y_m: float
    pred_x_m: float
    pred_y_m: float
    error_m: float
    penalty: float
    mode: str  # "oracle-local" or "end-to-end"
    match_score: float
    rank_of_true: Optional[int] = None  # rank of true position in candidate list (end-to-end)


def evaluate_oracle_local(
    map_image: np.ndarray,
    pano: np.ndarray,
    true_x_m: float,
    true_y_m: float,
    config: PolarSamplingConfig,
    xmin: float,
    ymax: float,
    resolution: float,
    pano_width: int,
    pano_height: int,
    oracle_radius_m: float = 200.0,
    coarse_stride_px: int = 4,
    method: str = "ncc",
    horizon_row: Optional[float] = None,
) -> EvalResult:
    """ORACLE-LOCAL diagnostic: search only within oracle_radius_m of true position.

    This isolates matcher quality from the coarse search problem.
    NOT representative of end-to-end challenge performance.
    """
    # Convert true position to pixel
    true_col = (true_x_m - xmin) / resolution - 0.5
    true_row = (ymax - true_y_m) / resolution - 0.5

    # Build candidate grid within oracle radius
    radius_px = int(math.ceil(oracle_radius_m / resolution))
    offsets = np.arange(-radius_px, radius_px + 1, coarse_stride_px)
    candidate_cols = true_col + offsets
    candidate_rows = true_row + offsets
    cc, rr = np.meshgrid(candidate_cols, candidate_rows)
    cand_cols = cc.ravel()
    cand_rows = rr.ravel()

    # Extract pano profiles
    pano_raw = extract_pano_profiles_direct(pano, config.n_bearings, pano_width)

    # Score candidates
    scores = score_candidates(
        map_image, pano_raw, cand_cols, cand_rows, config,
        xmin, ymax, resolution, pano_height, pano_width,
        horizon_row, method,
    )

    # Refine best candidate
    best = scores[0]
    refined = refine_local(
        map_image, pano_raw, best.col, best.row, config,
        xmin, ymax, resolution, pano_height, pano_width,
        horizon_row, method,
        search_radius_px=coarse_stride_px,
        step_px=1.0,
    )

    error = math.sqrt((refined.x_m - true_x_m) ** 2 + (refined.y_m - true_y_m) ** 2)

    return EvalResult(
        pano_id="",
        true_x_m=true_x_m,
        true_y_m=true_y_m,
        pred_x_m=refined.x_m,
        pred_y_m=refined.y_m,
        error_m=error,
        penalty=penalty(error),
        mode="oracle-local",
        match_score=refined.score,
    )


def evaluate_end_to_end(
    map_image: np.ndarray,
    pano: np.ndarray,
    true_x_m: float,
    true_y_m: float,
    config: PolarSamplingConfig,
    xmin: float,
    ymax: float,
    resolution: float,
    pano_width: int,
    pano_height: int,
    map_width_px: int,
    map_height_px: int,
    coarse_stride_px: int = 32,
    top_k: int = 10,
    method: str = "ncc",
    horizon_row: Optional[float] = None,
    max_candidates: int = 0,
) -> EvalResult:
    """END-TO-END evaluation: coarse grid over full map, no oracle region.

    This is the realistic challenge scenario. Uses a coarse grid over the
    entire map, takes top-K candidates, and refines each locally.
    """
    # Build coarse grid over full map
    half_patch = int(config.max_distance_m / resolution)
    cols = np.arange(half_patch, map_width_px - half_patch, coarse_stride_px)
    rows = np.arange(half_patch, map_height_px - half_patch, coarse_stride_px)
    cc, rr = np.meshgrid(cols, rows)
    cand_cols = cc.ravel().astype(np.float64)
    cand_rows = rr.ravel().astype(np.float64)

    if max_candidates > 0 and len(cand_cols) > max_candidates:
        rng = np.random.default_rng(0)
        keep = np.sort(rng.choice(len(cand_cols), size=max_candidates, replace=False))
        cand_cols = cand_cols[keep]
        cand_rows = cand_rows[keep]

    # Extract pano profiles
    pano_raw = extract_pano_profiles_direct(pano, config.n_bearings, pano_width)

    # Score all candidates
    scores = score_candidates(
        map_image, pano_raw, cand_cols, cand_rows, config,
        xmin, ymax, resolution, pano_height, pano_width,
        horizon_row, method,
    )

    # Find rank of true position
    true_col = (true_x_m - xmin) / resolution - 0.5
    true_row = (ymax - true_y_m) / resolution - 0.5
    true_rank = None
    for rank, cs in enumerate(scores):
        d = math.sqrt((cs.col - true_col) ** 2 + (cs.row - true_row) ** 2) * resolution
        if d <= coarse_stride_px * resolution / 2:
            true_rank = rank + 1
            break

    # Refine top-K candidates
    best_refined = None
    best_score = -float("inf")
    for cs in scores[:top_k]:
        refined = refine_local(
            map_image, pano_raw, cs.col, cs.row, config,
            xmin, ymax, resolution, pano_height, pano_width,
            horizon_row, method,
            search_radius_px=coarse_stride_px // 2,
            step_px=2.0,
        )
        if refined.score > best_score:
            best_score = refined.score
            best_refined = refined

    if best_refined is None:
        best_refined = scores[0]

    error = math.sqrt((best_refined.x_m - true_x_m) ** 2 + (best_refined.y_m - true_y_m) ** 2)

    return EvalResult(
        pano_id="",
        true_x_m=true_x_m,
        true_y_m=true_y_m,
        pred_x_m=best_refined.x_m,
        pred_y_m=best_refined.y_m,
        error_m=error,
        penalty=penalty(error),
        mode="end-to-end",
        match_score=best_refined.score,
        rank_of_true=true_rank,
    )


def summarize_eval_results(results: list[EvalResult]) -> dict:
    """Aggregate evaluation results into summary metrics."""
    if not results:
        return {}

    errors = np.array([r.error_m for r in results])
    penalties = np.array([r.penalty for r in results])

    return {
        "n": len(results),
        "mode": results[0].mode,
        "median_error_m": float(np.median(errors)),
        "mean_error_m": float(np.mean(errors)),
        "p90_error_m": float(np.percentile(errors, 90)) if len(errors) > 1 else float(errors[0]),
        "max_error_m": float(np.max(errors)),
        "min_error_m": float(np.min(errors)),
        "frac_within_5m": float(np.mean(errors <= PENALTY_FREE_RADIUS_M)),
        "frac_within_100m": float(np.mean(errors <= PENALTY_MAX_RADIUS_M)),
        "official_score_mean": float(np.mean(penalties)),
        "official_score_sum": float(np.sum(penalties)),
        "mean_match_score": float(np.mean([r.match_score for r in results])),
    }
