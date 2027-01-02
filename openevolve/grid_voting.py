#!/usr/bin/env python3
"""Grid-based voting and final creative read-out variants."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from experiment_harness import compute_metrics


def readout_grid_voting(query_emb, gallery_emb, gallery_pos, top_k=100,
                         temperature=0.05, grid_size=320.0, **kw):
    """Grid-based voting: bin gallery into spatial cells, vote with similarities.

    Instead of point-based read-out, aggregate similarity scores into spatial
    grid cells and pick the cell with the highest total vote.
    """
    sims = query_emb @ gallery_emb.T
    Q, N = sims.shape

    # Compute grid cell indices for gallery positions
    min_x, min_y = gallery_pos.min(axis=0)
    cell_i = ((gallery_pos[:, 0] - min_x) / grid_size).astype(int)
    cell_j = ((gallery_pos[:, 1] - min_y) / grid_size).astype(int)

    # Unique cells
    cells = {}
    for idx in range(N):
        key = (cell_i[idx], cell_j[idx])
        if key not in cells:
            cells[key] = []
        cells[key].append(idx)

    cell_keys = list(cells.keys())
    cell_centers = np.array([
        [min_x + (ci + 0.5) * grid_size, min_y + (cj + 0.5) * grid_size]
        for ci, cj in cell_keys
    ])

    result = np.zeros((Q, 2))
    for qi in range(Q):
        # Vote for each cell: sum of exp(sim/temp) for gallery items in cell
        votes = np.zeros(len(cell_keys))
        for ci, key in enumerate(cell_keys):
            indices = cells[key]
            votes[ci] = np.exp(sims[qi, indices] / temperature).sum()

        # Pick top cells and compute weighted centroid
        top_cells = np.argsort(-votes)[:5]
        top_votes = votes[top_cells]
        top_votes /= top_votes.sum()
        result[qi] = (top_votes[:, None] * cell_centers[top_cells]).sum(axis=0)

    return result


def readout_grid_voting_fast(query_emb, gallery_emb, gallery_pos, top_k=100,
                              temperature=0.05, grid_size=320.0, **kw):
    """Vectorized grid-based voting."""
    sims = query_emb @ gallery_emb.T
    Q, N = sims.shape

    min_x, min_y = gallery_pos.min(axis=0)
    cell_i = ((gallery_pos[:, 0] - min_x) / grid_size).astype(int)
    cell_j = ((gallery_pos[:, 1] - min_y) / grid_size).astype(int)

    # Create cell id array
    max_i = cell_i.max() + 1
    cell_id = cell_i * 1000 + cell_j
    unique_cells, cell_inverse = np.unique(cell_id, return_inverse=True)
    n_cells = len(unique_cells)

    # Cell centers
    cell_centers = np.zeros((n_cells, 2))
    for c in range(n_cells):
        mask = cell_inverse == c
        cell_centers[c] = gallery_pos[mask].mean(axis=0)

    # Compute votes: (Q, N) -> (Q, n_cells) via scatter-add
    exp_sims = np.exp(sims / temperature)  # (Q, N)
    votes = np.zeros((Q, n_cells))
    for c in range(n_cells):
        mask = cell_inverse == c
        votes[:, c] = exp_sims[:, mask].sum(axis=1)

    # Top-5 cells per query
    top_k_cells = min(5, n_cells)
    top_cell_idx = np.argsort(-votes, axis=1)[:, :top_k_cells]  # (Q, top_k_cells)
    top_votes = np.take_along_axis(votes, top_cell_idx, axis=1)
    top_votes /= top_votes.sum(axis=1, keepdims=True)

    result = (top_votes[:, :, None] * cell_centers[top_cell_idx]).sum(axis=1)
    return result


def readout_similarity_histogram(query_emb, gallery_emb, gallery_pos,
                                  temperature=0.05, n_bins=20, **kw):
    """Similarity histogram read-out: bin similarities and use bin centers.

    Instead of raw similarities, discretize into bins and use the bin
    structure for a more robust read-out.
    """
    sims = query_emb @ gallery_emb.T
    Q, N = sims.shape

    result = np.zeros((Q, 2))
    for qi in range(Q):
        row = sims[qi]
        # Create histogram
        hist, bin_edges = np.histogram(row, bins=n_bins, range=(-1, 1))
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

        # Weight gallery positions by their bin's height
        bin_idx = np.digitize(row, bin_edges) - 1
        bin_idx = np.clip(bin_idx, 0, n_bins - 1)
        weights = hist[bin_idx].astype(np.float64)
        weights /= weights.sum() + 1e-8

        result[qi] = (weights[:, None] * gallery_pos).sum(axis=0)

    return result


def readout_mutual_knn(query_emb, gallery_emb, gallery_pos, top_k=10, **kw):
    """Mutual kNN: only use gallery positions that also rank the query highly.

    A match is only trusted if it's mutual — the gallery position must also
    have the query in its own top-k nearest neighbors (in embedding space).
    """
    # Query-to-gallery similarities
    q2g = query_emb @ gallery_emb.T  # (Q, N)
    # Gallery-to-gallery similarities (for finding mutual neighbors)
    g2g = gallery_emb @ gallery_emb.T  # (N, N)

    Q, N = q2g.shape
    result = np.zeros((Q, 2))

    # Precompute gallery's top-k nearest gallery neighbors
    g_topk = np.argsort(-g2g, axis=1)[:, :top_k]  # (N, top_k)

    for qi in range(Q):
        # Query's top-k gallery matches
        q_topk_idx = np.argsort(-q2g[qi])[:top_k * 5]  # look at more candidates
        q_topk_sims = q2g[qi][q_topk_idx]

        # Check mutuality: is this query in the gallery item's top-k?
        # (approximated by: is the query embedding similar to the gallery item's neighbors?)
        mutual_mask = np.zeros(len(q_topk_idx), dtype=bool)
        for j, gidx in enumerate(q_topk_idx):
            # Check if any of this gallery item's top-k neighbors also match the query well
            neighbor_sims = q2g[qi][g_topk[gidx]]
            if neighbor_sims.max() > q2g[qi][gidx] * 0.8:
                mutual_mask[j] = True

        if mutual_mask.sum() == 0:
            # Fallback to top-1
            result[qi] = gallery_pos[q_topk_idx[0]]
        else:
            mutual_idx = q_topk_idx[mutual_mask]
            mutual_sims = q_topk_sims[mutual_mask]
            w = np.exp(mutual_sims / 0.05)
            w /= w.sum()
            result[qi] = (w[:, None] * gallery_pos[mutual_idx]).sum(axis=0)

    return result


def main():
    print("=" * 80)
    print("GRID VOTING AND FINAL CREATIVE VARIANTS")
    print("=" * 80)
    print()

    for split_name in ["frozen_val", "frozen_confirmation"]:
        data = np.load(f"cache/{split_name}.npz")
        q = data["query_emb"].astype(np.float64)
        g = data["gallery_emb"].astype(np.float64)
        gp = data["gallery_pos"]
        txy = data["true_xy"]

        print(f"--- {split_name} (Q={len(q)}) ---")

        variants = [
            ("grid_voting_160", readout_grid_voting_fast, {"grid_size": 160.0, "temperature": 0.05}),
            ("grid_voting_320", readout_grid_voting_fast, {"grid_size": 320.0, "temperature": 0.05}),
            ("grid_voting_640", readout_grid_voting_fast, {"grid_size": 640.0, "temperature": 0.05}),
            ("grid_voting_1280", readout_grid_voting_fast, {"grid_size": 1280.0, "temperature": 0.05}),
        ]

        for name, fn, params in variants:
            try:
                est = fn(q, g, gp, **params)
                m = compute_metrics(est, txy)
                print(f"  {name:25s} penalty={m['official_score_mean']:.6f} "
                      f"median={m['median_error_m']:.1f}m <100m={m['frac_within_100m']:.4f}")
            except Exception as e:
                print(f"  {name:25s} ERROR: {e}")

        print()


if __name__ == "__main__":
    main()
