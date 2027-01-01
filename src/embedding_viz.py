"""
Matplotlib figures for embedding-health inspection (logged to MLFlow as artifacts).

Uses the Agg backend so it works headless from training scripts (no display).
All functions take numpy arrays and a target path; they save and close the
figure themselves.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def _pca_2d(z: np.ndarray) -> np.ndarray:
    """Project (N, D) embeddings to 2D via SVD-based PCA (no sklearn needed)."""
    zc = z - z.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(zc, full_matrices=False)
    return zc @ vt[:2].T


def plot_embedding_pca(z_pano, z_patch, xy, path, epoch):
    """PCA scatter of both embedding spaces, colored by ground-truth position.

    Interpretation: a geography-aware embedding varies smoothly with position,
    so the colored scatter shows coherent spatial structure (nearby map
    positions -> nearby embedding points). A collapsed embedding is a tight
    clump where color varies randomly; a random embedding is a uniform blob.
    """
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for row, (z, name) in enumerate([(z_pano, "panorama"), (z_patch, "map patch")]):
        coords = _pca_2d(z)
        for col, (values, label) in enumerate([(xy[:, 0], "x (m)"), (xy[:, 1], "y (m)")]):
            ax = axes[row, col]
            sc = ax.scatter(coords[:, 0], coords[:, 1], c=values, s=8, cmap="viridis")
            ax.set_title(f"{name} embeddings, colored by {label}")
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
            fig.colorbar(sc, ax=ax, label=label)
    fig.suptitle(f"Embedding PCA (epoch {epoch})")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_similarity_heatmap(sim, path, epoch):
    """Pano-vs-patch cosine similarity matrix (subset). Diagonal = true pairs.

    Interpretation: healthy = diagonal clearly brighter than off-diagonal.
    Collapsed = uniform matrix. Blocky off-diagonal structure = the model
    confuses whole regions (useful signal for hard-negative mining).
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(sim, cmap="magma", vmin=-1, vmax=1)
    ax.set_title(f"Pano x patch cosine similarity (epoch {epoch}, n={sim.shape[0]})")
    ax.set_xlabel("patch index")
    ax.set_ylabel("pano index")
    fig.colorbar(im, ax=ax, label="cosine sim")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_sim_histograms(z_pano, z_patch, path, epoch):
    """Positive vs hardest-negative cosine similarity histograms.

    Interpretation: healthy training shifts positives right while negatives
    stay left; the gap between the two distributions is the triplet margin
    actually achieved. Fully overlapping distributions = the model cannot yet
    separate matching from non-matching pairs.
    """
    sim = z_pano @ z_patch.T
    pos = np.diag(sim)
    off = sim.copy()
    np.fill_diagonal(off, -1.0)
    hardest_neg = off.max(axis=1)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(pos, bins=40, alpha=0.6, label=f"positive (mean {pos.mean():.3f})")
    ax.hist(hardest_neg, bins=40, alpha=0.6,
            label=f"hardest negative (mean {hardest_neg.mean():.3f})")
    ax.set_xlabel("cosine similarity")
    ax.set_ylabel("count")
    ax.set_title(f"Positive vs hardest-negative similarity (epoch {epoch})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _meters_to_px(lmap, xy_m):
    """Vectorized meters -> (col, row) pixel indices for a LunarMap."""
    b = lmap.bounds
    res = lmap.resolution
    col = (xy_m[:, 0] - b["xmin"]) / res - 0.5
    row = (b["ymax"] - xy_m[:, 1]) / res - 0.5
    return col, row


def plot_localization_map(lmap, true_xy, est_xy, gallery_xy, errors_m, path, title):
    """Map view of the localization workflow: gallery grid, true vs estimated positions.

    Interpretation: green = ground-truth pano positions, red = kNN estimates,
    lines connect each estimate to its truth (color = error in meters, clipped
    at 100 m = max penalty). Gray dots = gallery grid positions. Healthy
    localization: short lines, estimates on top of truths. Systematic offsets
    or long lines reveal bias / failure modes (e.g. edge effects, repeated
    terrain confusing whole regions).
    """
    img = lmap.image
    disp = img[::4, ::4]  # downsample for display
    fig, ax = plt.subplots(figsize=(9, 13))
    ax.imshow(disp, cmap="gray", extent=[0, img.shape[1], img.shape[0], 0])

    if gallery_xy is not None and len(gallery_xy):
        gc, gr = _meters_to_px(lmap, np.asarray(gallery_xy))
        ax.scatter(gc, gr, s=1, c="gray", alpha=0.25, label=f"gallery ({len(gallery_xy)} positions)")

    tc, tr = _meters_to_px(lmap, np.asarray(true_xy))
    ec, er = _meters_to_px(lmap, np.asarray(est_xy))
    errors_m = np.asarray(errors_m)
    norm = plt.Normalize(vmin=0, vmax=100)
    cmap = plt.get_cmap("autumn_r")
    for i in range(len(tc)):
        ax.plot([tc[i], ec[i]], [tr[i], er[i]], color=cmap(norm(min(errors_m[i], 100))),
                linewidth=0.7, alpha=0.8, zorder=3)
    ax.scatter(tc, tr, s=14, c="lime", edgecolors="black", linewidths=0.4,
               label="true position", zorder=4)
    ax.scatter(ec, er, s=14, c="red", edgecolors="black", linewidths=0.4,
               label="kNN estimate", zorder=5)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    fig.colorbar(sm, ax=ax, label="error (m, clipped at 100)", shrink=0.5)
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlabel("map column (px)")
    ax.set_ylabel("map row (px)")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_error_histogram(errors_m, path, title):
    """Histogram of localization errors with the challenge's 5 m / 100 m gates.

    Interpretation: the mass left of 5 m is free (zero penalty); everything
    right of 100 m costs the maximum. The official score is the mean penalty
    over this distribution — shifting mass left across the 5 m line is what
    improves the competition score.
    """
    errors_m = np.asarray(errors_m, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(8, 5))
    positive = errors_m[errors_m > 0]
    bins = np.logspace(np.log10(max(positive.min(), 0.1)) if len(positive) else -1,
                       np.log10(max(errors_m.max(), 10)), 40)
    ax.hist(np.clip(errors_m, 1e-1, None), bins=bins)
    ax.set_xscale("log")
    ax.axvline(5, color="green", linestyle="--", label="5 m (free)")
    ax.axvline(100, color="red", linestyle="--", label="100 m (max penalty)")
    ax.set_xlabel("localization error (m, log scale)")
    ax.set_ylabel("count")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
