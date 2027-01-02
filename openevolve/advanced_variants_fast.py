#!/usr/bin/env python3
"""Vectorized advanced read-out variants — fast evaluation."""

import numpy as np


def readout_spatial_smooth_fast(query_emb, gallery_emb, gallery_pos, top_k=10,
                                 temperature=0.05, smooth_sigma=1.0, **kw):
    """Vectorized spatial smoothing of similarity scores over the gallery grid."""
    from scipy.ndimage import gaussian_filter

    sims = query_emb @ gallery_emb.T  # (Q, N)
    Q, N = sims.shape

    # Build grid structure
    unique_x = np.unique(gallery_pos[:, 0])
    unique_y = np.unique(gallery_pos[:, 1])
    nx, ny = len(unique_x), len(unique_y)
    x_to_idx = {x: i for i, x in enumerate(unique_x)}
    y_to_idx = {y: i for i, y in enumerate(unique_y)}
    grid_i = np.array([x_to_idx[x] for x in gallery_pos[:, 0]])
    grid_j = np.array([y_to_idx[y] for y in gallery_pos[:, 1]])

    # Reshape all queries to grid at once: (Q, nx, ny)
    sim_grids = np.zeros((Q, nx, ny))
    sim_grids[:, grid_i, grid_j] = sims

    # Smooth all at once
    sim_smooth = gaussian_filter(sim_grids, sigma=(0, smooth_sigma, smooth_sigma),
                                  mode='nearest')

    # Flatten back: (Q, N)
    sims_smooth = sim_smooth[:, grid_i, grid_j]

    # Vectorized top-k read-out
    k = min(int(top_k), N)
    topk_idx = np.argsort(-sims_smooth, axis=1)[:, :k]
    topk_sims = np.take_along_axis(sims_smooth, topk_idx, axis=1)
    w = np.exp(topk_sims / float(temperature))
    w /= w.sum(axis=1, keepdims=True)
    pos = gallery_pos[topk_idx]
    return (w[:, :, None] * pos).sum(axis=1)


def readout_reciprocal_rank_fast(query_emb, gallery_emb, gallery_pos, top_k=50, **kw):
    """Vectorized reciprocal rank fusion."""
    sims = query_emb @ gallery_emb.T
    Q, N = sims.shape
    k = min(int(top_k), N)
    order = np.argsort(-sims, axis=1)[:, :k]  # (Q, k)
    ranks = np.arange(1, k + 1, dtype=np.float64)
    w = 1.0 / ranks  # (k,)
    w /= w.sum()
    pos = gallery_pos[order]  # (Q, k, 2)
    return (w[None, :, None] * pos).sum(axis=1)


def readout_bayesian_fast(query_emb, gallery_emb, gallery_pos, top_k=50,
                           temperature=0.05, prior_sigma=500.0, **kw):
    """Vectorized Bayesian read-out with spatial prior."""
    sims = query_emb @ gallery_emb.T
    Q, N = sims.shape
    k = min(int(top_k), N)

    topk_idx = np.argsort(-sims, axis=1)[:, :k]  # (Q, k)
    topk_sims = np.take_along_axis(sims, topk_idx, axis=1)  # (Q, k)
    topk_pos = gallery_pos[topk_idx]  # (Q, k, 2)

    # Top-1 position per query
    top1_pos = topk_pos[:, 0, :]  # (Q, 2)

    # Likelihood: softmax over similarities
    likelihood = np.exp(topk_sims / float(temperature))
    likelihood /= likelihood.sum(axis=1, keepdims=True)

    # Prior: Gaussian centered on top-1 position
    dists = np.linalg.norm(topk_pos - top1_pos[:, None, :], axis=2)  # (Q, k)
    prior = np.exp(-0.5 * (dists / prior_sigma) ** 2)
    prior /= prior.sum(axis=1, keepdims=True)

    # Posterior
    posterior = likelihood * prior
    posterior /= posterior.sum(axis=1, keepdims=True)

    return (posterior[:, :, None] * topk_pos).sum(axis=1)


def readout_spatial_consensus_fast(query_emb, gallery_emb, gallery_pos, top_k=50,
                                    temperature=0.05, consensus_radius=320.0, **kw):
    """Vectorized spatial consensus via density-based clustering."""
    sims = query_emb @ gallery_emb.T
    Q, N = sims.shape
    k = min(int(top_k), N)

    topk_idx = np.argsort(-sims, axis=1)[:, :k]  # (Q, k)
    topk_sims = np.take_along_axis(sims, topk_idx, axis=1)  # (Q, k)
    topk_pos = gallery_pos[topk_idx]  # (Q, k, 2)

    weights = np.exp(topk_sims / float(temperature))  # (Q, k)

    # For each query, compute pairwise distances within top-k: (Q, k, k)
    # This is memory-heavy for large Q*k, so chunk it
    result = np.zeros((Q, 2))
    chunk_size = 256
    for start in range(0, Q, chunk_size):
        end = min(start + chunk_size, Q)
        pos_chunk = topk_pos[start:end]  # (q, k, 2)
        w_chunk = weights[start:end]  # (q, k)
        q = end - start

        # Pairwise distances: (q, k, k)
        diff = pos_chunk[:, :, None, :] - pos_chunk[:, None, :, :]
        dists = np.linalg.norm(diff, axis=3)  # (q, k, k)

        # Consensus mask: (q, k, k)
        mask = dists <= consensus_radius

        # Score for each candidate: sum of weights of neighbors
        # (q, k, k) * (q, 1, k) -> (q, k, k) -> sum over axis 2 -> (q, k)
        scores = (mask * w_chunk[:, None, :]).sum(axis=2)  # (q, k)

        # Pick best candidate per query
        best_idx = np.argmax(scores, axis=1)  # (q,)

        # Compute weighted centroid of consensus cluster for each query
        for i in range(q):
            bi = best_idx[i]
            cluster_mask = mask[i, bi]  # (k,)
            cluster_w = w_chunk[i] * cluster_mask
            cluster_w /= cluster_w.sum()
            result[start + i] = (cluster_w[:, None] * pos_chunk[i]).sum(axis=0)

    return result


def readout_density_peak_fast(query_emb, gallery_emb, gallery_pos, top_k=100,
                               temperature=0.05, bandwidth=160.0, **kw):
    """Vectorized density peak via kernel density estimation."""
    sims = query_emb @ gallery_emb.T
    Q, N = sims.shape
    k = min(int(top_k), N)

    topk_idx = np.argsort(-sims, axis=1)[:, :k]
    topk_sims = np.take_along_axis(sims, topk_idx, axis=1)
    topk_pos = gallery_pos[topk_idx]  # (Q, k, 2)

    sim_w = np.exp(topk_sims / float(temperature))
    sim_w /= sim_w.sum(axis=1, keepdims=True)  # (Q, k)

    result = np.zeros((Q, 2))
    chunk_size = 256
    for start in range(0, Q, chunk_size):
        end = min(start + chunk_size, Q)
        pos_chunk = topk_pos[start:end]  # (q, k, 2)
        w_chunk = sim_w[start:end]  # (q, k)
        q = end - start

        # Pairwise distances: (q, k, k)
        diff = pos_chunk[:, :, None, :] - pos_chunk[:, None, :, :]
        dists = np.linalg.norm(diff, axis=3)

        # Kernel weights: (q, k, k)
        kernel_w = np.exp(-0.5 * (dists / bandwidth) ** 2)

        # Density at each candidate: (q, k)
        density = (kernel_w * w_chunk[:, None, :]).sum(axis=2)

        # Pick peak
        best_idx = np.argmax(density, axis=1)  # (q,)

        # Refine: weighted centroid around peak
        for i in range(q):
            bi = best_idx[i]
            combined_w = w_chunk[i] * kernel_w[i, bi]
            combined_w /= combined_w.sum()
            result[start + i] = (combined_w[:, None] * pos_chunk[i]).sum(axis=0)

    return result


def readout_graph_propagation_fast(query_emb, gallery_emb, gallery_pos, top_k=10,
                                    temperature=0.05, num_iters=5, alpha=0.5, **kw):
    """Vectorized graph propagation using sparse matrix operations."""
    from scipy.spatial import cKDTree
    from scipy.sparse import csr_matrix

    sims = query_emb @ gallery_emb.T  # (Q, N)
    Q, N = sims.shape

    # Build spatial adjacency
    tree = cKDTree(gallery_pos)
    _, spatial_nn = tree.query(gallery_pos, k=9)

    # Build sparse adjacency matrix
    rows = np.repeat(np.arange(N), 8)
    cols = spatial_nn[:, 1:].ravel()
    data = np.ones(len(rows))
    adj = csr_matrix((data, (rows, cols)), shape=(N, N))
    # Symmetrize and normalize
    adj = adj + adj.T
    row_sums = np.array(adj.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1
    adj = adj.multiply(1.0 / row_sums[:, None]).tocsr()

    # Normalize similarities to [0, 1] per query
    sims_min = sims.min(axis=1, keepdims=True)
    sims_max = sims.max(axis=1, keepdims=True)
    scores = (sims - sims_min) / (sims_max - sims_min + 1e-8)

    # Propagate all queries at once: (Q, N) @ (N, N) -> (Q, N)
    for _ in range(num_iters):
        scores = alpha * scores + (1 - alpha) * (scores @ adj.T)

    # Top-k read-out on propagated scores, weighted by original sims
    k = min(int(top_k), N)
    topk_idx = np.argsort(-scores, axis=1)[:, :k]
    topk_sims = np.take_along_axis(sims, topk_idx, axis=1)
    w = np.exp(topk_sims / float(temperature))
    w /= w.sum(axis=1, keepdims=True)
    pos = gallery_pos[topk_idx]
    return (w[:, :, None] * pos).sum(axis=1)


ADVANCED_FAST_VARIANTS = {
    "spatial_smooth_fast": readout_spatial_smooth_fast,
    "reciprocal_rank_fast": readout_reciprocal_rank_fast,
    "bayesian_fast": readout_bayesian_fast,
    "spatial_consensus_fast": readout_spatial_consensus_fast,
    "density_peak_fast": readout_density_peak_fast,
    "graph_propagation_fast": readout_graph_propagation_fast,
}
