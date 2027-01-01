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
