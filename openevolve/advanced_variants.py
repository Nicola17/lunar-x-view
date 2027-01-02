#!/usr/bin/env python3
"""Advanced read-out variants: spatial smoothing, graph-based, consensus."""

import numpy as np


def readout_spatial_smooth(query_emb, gallery_emb, gallery_pos, top_k=10,
                            temperature=0.05, smooth_sigma=1.0, **kw):
    """Smooth similarity scores over the gallery grid before read-out.

    If the embedding is locally smooth (nearby map patches have similar
    embeddings), then the true match's neighbors should also have elevated
    similarity. Smoothing the similarity matrix over the spatial grid
    amplifies this signal.
    """
    sims = query_emb @ gallery_emb.T  # (Q, N)

    # Build grid structure
    unique_x = np.unique(gallery_pos[:, 0])
    unique_y = np.unique(gallery_pos[:, 1])
    nx, ny = len(unique_x), len(unique_y)
    x_to_idx = {x: i for i, x in enumerate(unique_x)}
    y_to_idx = {y: i for i, y in enumerate(unique_y)}

    # Map gallery positions to grid
    grid_i = np.array([x_to_idx[x] for x in gallery_pos[:, 0]])
    grid_j = np.array([y_to_idx[y] for y in gallery_pos[:, 1]])

    # Build spatial smoothing kernel
    from scipy.ndimage import gaussian_filter

    result = np.zeros((query_emb.shape[0], 2))
    for qi in range(query_emb.shape[0]):
        # Reshape similarities to grid
        sim_grid = np.zeros((nx, ny))
        sim_grid[grid_i, grid_j] = sims[qi]

        # Smooth
        sim_smooth = gaussian_filter(sim_grid, sigma=smooth_sigma, mode='nearest')

        # Flatten back
        sims_smooth = sim_smooth[grid_i, grid_j]

        # Top-k read-out on smoothed similarities
        k = min(int(top_k), len(sims_smooth))
        topk_idx = np.argsort(-sims_smooth)[:k]
        topk_sims = sims_smooth[topk_idx]
        w = np.exp(topk_sims / float(temperature))
        w /= w.sum()
        result[qi] = (w[:, None] * gallery_pos[topk_idx]).sum(axis=0)

    return result


def readout_spatial_consensus(query_emb, gallery_emb, gallery_pos, top_k=50,
                               temperature=0.05, consensus_radius=320.0, **kw):
    """Spatial consensus: find the densest cluster of high-similarity matches.

    Among the top-k matches, find the position that has the most other
    high-similarity matches within consensus_radius. This exploits the
    assumption that correct matches should be spatially consistent.
    """
    sims = query_emb @ gallery_emb.T
    result = np.zeros((query_emb.shape[0], 2))

    for qi in range(query_emb.shape[0]):
        k = min(int(top_k), sims.shape[1])
        topk_idx = np.argsort(-sims[qi])[:k]
        topk_sims = sims[qi][topk_idx]
        topk_pos = gallery_pos[topk_idx]

        # For each top-k position, count neighbors within consensus_radius
        # weighted by similarity
        weights = np.exp(topk_sims / float(temperature))
        best_score = -1
        best_pos = topk_pos[0]

        for i in range(k):
            dists = np.linalg.norm(topk_pos - topk_pos[i], axis=1)
            neighbor_mask = dists <= consensus_radius
            score = weights[neighbor_mask].sum()
            if score > best_score:
                best_score = score
                # Weighted centroid of the consensus cluster
                cluster_w = weights[neighbor_mask]
                cluster_w /= cluster_w.sum()
                best_pos = (cluster_w[:, None] * topk_pos[neighbor_mask]).sum(axis=0)

        result[qi] = best_pos

    return result


def readout_graph_propagation(query_emb, gallery_emb, gallery_pos, top_k=10,
                               temperature=0.05, num_iters=5, alpha=0.5, **kw):
    """Graph-based label propagation on the gallery grid.

    Treat the gallery as a graph where edges connect spatial neighbors.
    Propagate the query similarity scores through the graph to amplify
    spatially-consistent signals.
    """
    sims = query_emb @ gallery_emb.T  # (Q, N)
    N = gallery_emb.shape[0]

    # Build spatial adjacency (k-nearest neighbors in space)
    from scipy.spatial import cKDTree
    tree = cKDTree(gallery_pos)
    _, spatial_nn = tree.query(gallery_pos, k=9)  # 8 neighbors + self

    # Build adjacency matrix (symmetric)
    adj = np.zeros((N, N))
    for i in range(N):
        for j in spatial_nn[i][1:]:  # skip self
            adj[i, j] = 1.0
            adj[j, i] = 1.0
    # Normalize
    adj = adj / (adj.sum(axis=1, keepdims=True) + 1e-8)

    result = np.zeros((query_emb.shape[0], 2))
    for qi in range(query_emb.shape[0]):
        # Initialize scores from similarities
        scores = sims[qi].copy()
        scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)

        # Propagate
        for _ in range(num_iters):
            scores = alpha * scores + (1 - alpha) * (adj @ scores)

        # Top-k read-out on propagated scores
        k = min(int(top_k), N)
        topk_idx = np.argsort(-scores)[:k]
        topk_sims = sims[qi][topk_idx]  # use original sims for weighting
        w = np.exp(topk_sims / float(temperature))
        w /= w.sum()
        result[qi] = (w[:, None] * gallery_pos[topk_idx]).sum(axis=0)

    return result


def readout_density_peak(query_emb, gallery_emb, gallery_pos, top_k=100,
                          temperature=0.05, bandwidth=160.0, **kw):
    """Density peak clustering: find the similarity-weighted density peak.

    Compute a kernel density estimate over gallery positions weighted by
    similarity, then find the peak of the density.
    """
    sims = query_emb @ gallery_emb.T
    result = np.zeros((query_emb.shape[0], 2))

    for qi in range(query_emb.shape[0]):
        k = min(int(top_k), sims.shape[1])
        topk_idx = np.argsort(-sims[qi])[:k]
        topk_sims = sims[qi][topk_idx]
        topk_pos = gallery_pos[topk_idx]

        # Similarity weights
        sim_w = np.exp(topk_sims / float(temperature))
        sim_w /= sim_w.sum()

        # For each candidate position, compute weighted density
        best_density = -1
        best_pos = topk_pos[0]
        for i in range(k):
            dists = np.linalg.norm(topk_pos - topk_pos[i], axis=1)
            kernel_w = np.exp(-0.5 * (dists / bandwidth) ** 2)
            density = (sim_w * kernel_w).sum()
            if density > best_density:
                best_density = density
                # Refine: weighted centroid around this peak
                combined_w = sim_w * kernel_w
                combined_w /= combined_w.sum()
                best_pos = (combined_w[:, None] * topk_pos).sum(axis=0)

        result[qi] = best_pos

    return result


def readout_bayesian(query_emb, gallery_emb, gallery_pos, top_k=50,
                      temperature=0.05, prior_sigma=500.0, **kw):
    """Bayesian read-out with spatial prior.

    Combines the similarity likelihood with a spatial prior centered on
    the top-1 match. The prior regularizes the prediction toward the
    most likely region.
    """
    sims = query_emb @ gallery_emb.T
    result = np.zeros((query_emb.shape[0], 2))

    for qi in range(query_emb.shape[0]):
        top1_idx = np.argmax(sims[qi])
        top1_pos = gallery_pos[top1_idx]

        k = min(int(top_k), sims.shape[1])
        topk_idx = np.argsort(-sims[qi])[:k]
        topk_sims = sims[qi][topk_idx]
        topk_pos = gallery_pos[topk_idx]

        # Likelihood: softmax over similarities
        likelihood = np.exp(topk_sims / float(temperature))
        likelihood /= likelihood.sum()

        # Prior: Gaussian centered on top-1 position
        dists = np.linalg.norm(topk_pos - top1_pos, axis=1)
        prior = np.exp(-0.5 * (dists / prior_sigma) ** 2)
        prior /= prior.sum()

        # Posterior
        posterior = likelihood * prior
        posterior /= posterior.sum()

        result[qi] = (posterior[:, None] * topk_pos).sum(axis=0)

    return result


def readout_reciprocal_rank(query_emb, gallery_emb, gallery_pos, top_k=50,
                             **kw):
    """Reciprocal rank fusion: weight by 1/rank instead of similarity.

    This is more robust to similarity scale differences across queries.
    """
    sims = query_emb @ gallery_emb.T
    k = min(int(top_k), sims.shape[1])
    result = np.zeros((query_emb.shape[0], 2))

    for qi in range(query_emb.shape[0]):
        order = np.argsort(-sims[qi])[:k]
        # Reciprocal rank weights
        ranks = np.arange(1, k + 1)
        w = 1.0 / ranks
        w /= w.sum()
        result[qi] = (w[:, None] * gallery_pos[order]).sum(axis=0)

    return result


ADVANCED_VARIANTS = {
    "spatial_smooth": readout_spatial_smooth,
    "spatial_consensus": readout_spatial_consensus,
    "graph_propagation": readout_graph_propagation,
    "density_peak": readout_density_peak,
    "bayesian": readout_bayesian,
    "reciprocal_rank": readout_reciprocal_rank,
}
