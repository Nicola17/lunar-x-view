"""
Map-gallery localization: the actual position-finding workflow on the aerial map.

This is what the challenge requires at test time:

1. **Precompute the gallery**: encode map patches on a grid of positions
   covering the aerial map, once, and reuse it for every query panorama.
   A subset of positions can be used for speed (stride / region / cap) —
   see ``MapGallery``.
2. **Localize each query panorama**: encode it, kNN over the gallery by
   cosine similarity, and read out the position with a *soft top-k centroid*
   (softmax-weighted average of the top-k gallery positions) for sub-grid
   precision — argmax over cells is too coarse (notes §3.3: 5 m = 1 px).
   The plain top-1 argmax position is also returned for comparison.
3. **Score** the estimated positions against ground truth in meters with the
   official challenge penalty (``src/scoring.py``): 0 within 5 m, 1 beyond
   100 m, gated exponential in between.
"""

import numpy as np
import torch

from scoring import penalty


class MapGallery:
    """Precomputed map-patch embeddings over a grid of map positions.

    Args:
        lmap: LunarMap of the region being searched
        model: module with ``encode_patch(x) -> (raw, normalized)``
        patch_size: patch side in px (default: the training patch size)
        stride_px: grid stride in px (32 px = 160 m at 5 m/px)
        region_px: optional (x0, y0, x1, y1) pixel bbox restricting the grid
            (subset of the map, for fast evaluations)
        max_positions: >0 caps the number of grid positions (seeded random
            subsample, for fast evaluations)
        batch_size: encoding batch size
        seed: RNG seed for the subsample

    Grid centers stay >= patch_size/2 from the map edges, so gallery patches
    are never zero-padded. Positions are stored in METERS.
    """

    def __init__(self, lmap, model, patch_size=64, stride_px=32, region_px=None,
                 max_positions=0, batch_size=64, seed=0):
        self.lmap = lmap
        self.model = model
        self.patch_size = int(patch_size)
        self.stride_px = int(stride_px)
        self.batch_size = int(batch_size)
        self.seed = int(seed)

        h, w = lmap.shape  # (rows, cols)
        half = self.patch_size // 2
        x0, y0, x1, y1 = region_px if region_px else (0, 0, w, h)
        cols = np.arange(max(x0 + half, half), min(x1 - half, w - half) + 1, self.stride_px)
        rows = np.arange(max(y0 + half, half), min(y1 - half, h - half) + 1, self.stride_px)
        cc, rr = np.meshgrid(cols, rows)
        centers_px = np.stack([cc.ravel(), rr.ravel()], axis=1)  # (N, 2) col,row

        if max_positions and max_positions < len(centers_px):
            rng = np.random.default_rng(self.seed)
            keep = np.sort(rng.choice(len(centers_px), size=int(max_positions), replace=False))
            centers_px = centers_px[keep]

        # pixel centers -> meters (exact round-trip through get_patch)
        if len(centers_px):
            self.positions_m = np.array(
                [lmap.pixel_to_meters(float(c), float(r)) for c, r in centers_px],
                dtype=np.float64)
        else:
            self.positions_m = np.zeros((0, 2))
        self.embeddings = None  # (N, D) normalized, filled by build()

    def build(self, device="cpu"):
        """Encode all gallery patches; stores normalized embeddings (N, D) on CPU."""
        self.model.eval()
        embs = []
        with torch.no_grad():
            for i in range(0, len(self.positions_m), self.batch_size):
                xy = self.positions_m[i:i + self.batch_size]
                arr = np.stack([self.lmap.get_patch(float(x), float(y), self.patch_size)
                                for x, y in xy]).astype(np.float32) / 255.0
                t = torch.from_numpy(arr).unsqueeze(1).to(device)  # (B, 1, S, S)
                _, z = self.model.encode_patch(t)
                embs.append(z.detach().cpu())
        self.embeddings = (torch.cat(embs) if embs
                           else torch.zeros(0, getattr(self.model.patch_encoder, "embed_dim", 0)))
        return self

    @property
    def positions_t(self):
        return torch.from_numpy(self.positions_m).float()


@torch.no_grad()
def knn_localize(query_emb, gallery, top_k=10, temperature=0.05, chunk=256):
    """kNN localization of query embeddings against a built MapGallery.

    Args:
        query_emb: (Q, D) L2-normalized panorama embeddings (CPU tensor)
        gallery: built MapGallery
        top_k: neighbors for the soft centroid read-out
        temperature: softmax temperature over top-k cosine similarities
        chunk: query chunk size (bounds the Q x N similarity matrix)

    Returns dict of CPU tensors:
        est_xy:   (Q, 2) soft top-k centroid position (meters) — the read-out
        top1_xy:  (Q, 2) plain argmax position (meters), for comparison
        top1_sim: (Q,)   cosine similarity of the best gallery match
    """
    device = query_emb.device
    gal_emb = gallery.embeddings.to(device)
    gal_pos = gallery.positions_t.to(device)
    est_all, top1_all, sim_all = [], [], []
    for i in range(0, query_emb.shape[0], chunk):
        q = query_emb[i:i + chunk]
        sims = q @ gal_emb.T                            # (q, N)
        k = min(int(top_k), sims.shape[1])
        topk_sims, topk_idx = sims.topk(k, dim=1)       # (q, k)
        w = torch.softmax(topk_sims / float(temperature), dim=1)
        pos = gal_pos[topk_idx]                         # (q, k, 2)
        est_all.append((w.unsqueeze(2) * pos).sum(1))
        top1_all.append(pos[:, 0])
        sim_all.append(topk_sims[:, 0])
    return {
        "est_xy": torch.cat(est_all).cpu(),
        "top1_xy": torch.cat(top1_all).cpu(),
        "top1_sim": torch.cat(sim_all).cpu(),
    }


def localization_metrics(est_xy, true_xy):
    """Error statistics + official challenge penalty for estimated positions.

    Args:
        est_xy, true_xy: (Q, 2) arrays in meters
    """
    est_xy = np.asarray(est_xy, dtype=np.float64)
    true_xy = np.asarray(true_xy, dtype=np.float64)
    err = np.linalg.norm(est_xy - true_xy, axis=1)
    penalties = np.array([penalty(float(e)) for e in err])
    return {
        "median_error_m": float(np.median(err)),
        "mean_error_m": float(err.mean()),
        "p90_error_m": float(np.percentile(err, 90)),
        "max_error_m": float(err.max()),
        "frac_within_5m": float((err <= 5.0).mean()),
        "frac_within_100m": float((err <= 100.0).mean()),
        "official_score_mean": float(penalties.mean()),  # lower is better
        "official_score_sum": float(penalties.sum()),
        "errors_m": err,                                 # returned for plots/reports
    }
