"""Initial program for the lunar-x-view OpenEvolve read-out evolution.

See docs/openevolve-integration.md for the full proposal. Only the code
between the EVOLVE-BLOCK-START / EVOLVE-BLOCK-END markers is shown to the
LLM for mutation; everything else stays fixed (set
``enforce_evolve_blocks: true`` in openevolve/config.yaml).

The evolved function mirrors the soft top-k centroid read-out of
``src/localization.py: knn_localize``, re-implemented in pure NumPy so the
program is self-contained and cheap to evaluate on CPU against frozen
embeddings (no torch, no challenge data needed for the smoke demo below).

Run the synthetic smoke demo (no data required):

    python openevolve/initial_program.py
"""

import numpy as np


# EVOLVE-BLOCK-START
def localize(query_emb, gallery_emb, gallery_pos, top_k=10, temperature=0.05):
    """Estimate query positions (meters) from embeddings.

    Args:
        query_emb: (Q, D) L2-normalized panorama embeddings.
        gallery_emb: (N, D) L2-normalized map-patch embeddings.
        gallery_pos: (N, 2) gallery patch centers in meters.
        top_k: neighbors used for the read-out.
        temperature: softmax temperature over top-k cosine similarities.

    Returns:
        (Q, 2) estimated positions in meters.
    """
    query_emb = np.asarray(query_emb, dtype=np.float64)
    gallery_emb = np.asarray(gallery_emb, dtype=np.float64)
    gallery_pos = np.asarray(gallery_pos, dtype=np.float64)

    sims = query_emb @ gallery_emb.T                    # (Q, N) cosine sim
    k = min(int(top_k), sims.shape[1])
    topk_idx = np.argsort(-sims, axis=1)[:, :k]         # (Q, k), descending
    topk_sims = np.take_along_axis(sims, topk_idx, axis=1)

    w = np.exp(topk_sims / float(temperature))          # softmax weights
    w /= w.sum(axis=1, keepdims=True)
    pos = gallery_pos[topk_idx]                         # (Q, k, 2)
    return (w[:, :, None] * pos).sum(axis=1)            # (Q, 2) soft centroid
# EVOLVE-BLOCK-END


if __name__ == "__main__":
    # Synthetic smoke demo: queries are slightly noised copies of gallery
    # embeddings, so a working read-out lands near the true gallery
    # positions. Interpretation: a median error far below the mean gallery
    # spacing = success (the soft centroid averages the top-k positions, so
    # a small residual offset is expected); errors on the order of the
    # spacing or NaNs = the read-out is broken.
    rng = np.random.default_rng(0)
    n_gallery, dim, n_query = 400, 16, 50
    gallery_emb = rng.normal(size=(n_gallery, dim))
    gallery_emb /= np.linalg.norm(gallery_emb, axis=1, keepdims=True)
    gallery_pos = rng.uniform(0, 10000, size=(n_gallery, 2))
    true_idx = rng.integers(0, n_gallery, n_query)
    query_emb = gallery_emb[true_idx] + 0.05 * rng.normal(size=(n_query, dim))
    query_emb /= np.linalg.norm(query_emb, axis=1, keepdims=True)

    est = localize(query_emb, gallery_emb, gallery_pos)
    err = np.linalg.norm(est - gallery_pos[true_idx], axis=1)
    print(f"synthetic smoke: median error {np.median(err):.2f} m over "
          f"{n_query} queries (mean gallery spacing ~"
          f"{10000 / np.sqrt(n_gallery):.0f} m)")
