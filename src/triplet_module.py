"""
LightningModule for the first end-to-end cross-view baseline.

Task: encode a panorama and a map patch into a shared D-dim embedding space so
that matching pairs (pano taken at (x, y), patch centered at (x, y)) are close
and non-matching pairs are far apart.

Loss: batch-hard triplet margin loss on cosine similarity. Embeddings are
L2-normalized, which structurally prevents the all-zeros collapse; the triplet
margin prevents the constant-vector collapse:

    L_i = relu( sim(anchor_i, hardest_negative_i) - sim(anchor_i, positive_i) + margin )

- anchor = panorama, positive = its map patch; negatives = all other patches
  in the batch PLUS the dataset's explicit hard negatives (patches sampled
  100-1000 m away from the true position, see configs/default.yaml)
- ``symmetric=True`` also anchors patches against in-batch panoramas, so both
  encoders get gradients from both directions (explicit hard negatives are
  patches, so they only apply in the pano-anchor direction)
- batch-hard mining (hardest negative) is the standard strong baseline;
  semi-hard mining is a possible later refinement

Everything is logged to MLFlow (full metric list in docs/project-notes.md §12):
- loss components: positive sim, hardest-negative sim, active-triplet fraction
- retrieval quality on the spatially-blocked val split: recall@k and — more
  informative for this challenge — the geographic error of the top-1 retrieval
  in meters (median / mean / p90 / fraction within 5 m / 100 m)
- embedding health: participation ratio (effective dimensionality; collapses
  toward 1 when the embedding collapses), mean off-diagonal cosine, raw
  pre-normalization embedding norms, per-dimension std, gradient norm
- every ``logging.artifact_every_n_epochs`` epochs: PNG artifacts with a PCA
  scatter of the embeddings colored by ground-truth x/y, a pano-vs-patch
  similarity heatmap, and positive/negative similarity histograms
"""

import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import lightning.pytorch as pl
from lightning.pytorch.utilities.rank_zero import rank_zero_warn

from encoders import ConvEncoder


def _participation_ratio(z: torch.Tensor) -> float:
    """Effective dimensionality of the embedding cloud.

    PR = (sum λ)^2 / sum λ^2 over eigenvalues λ of the centered covariance.
    PR ~ min(N, D) for a healthy spread-out embedding; PR -> 1 when all
    embeddings collapse onto a line or point.
    """
    z = z - z.mean(dim=0, keepdim=True)
    cov = (z.T @ z) / max(z.shape[0] - 1, 1)
    eigvals = torch.linalg.eigvalsh(cov).clamp_min(0)
    s = eigvals.sum()
    if s <= 0:
        return 0.0
    return float((s * s) / eigvals.pow(2).sum())


class CrossViewTripletModule(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        m = cfg.model
        bn_neck = bool(m.get("bn_neck", True))
        self.pano_encoder = ConvEncoder(
            channels=list(m.pano.channels), embed_dim=int(m.embed_dim),
            pool_hw=list(m.pano.pool_hw), bn_neck=bn_neck)
        self.patch_encoder = ConvEncoder(
            channels=list(m.patch.channels), embed_dim=int(m.embed_dim),
            pool_hw=list(m.patch.pool_hw), bn_neck=bn_neck)
        self.margin = float(cfg.loss.margin)
        self.symmetric = bool(cfg.loss.symmetric)
        self.artifact_every = int(cfg.logging.artifact_every_n_epochs)
        self.heatmap_max = int(cfg.logging.heatmap_max)
        self._val_outputs = []

    # ----- encoding helpers (raw + L2-normalized) -----

    def encode_pano(self, pano):
        raw = self.pano_encoder(pano)
        return raw, F.normalize(raw, p=2, dim=1)

    def encode_patch(self, patch):
        raw = self.patch_encoder(patch)
        return raw, F.normalize(raw, p=2, dim=1)

    # ----- loss -----

    def _triplet_loss(self, z_anchor, z_pos, z_extra_negs=None):
        """Batch-hard triplet loss.

        Returns (loss, mean positive sim, mean hardest-negative sim, active fraction).
        """
        sim_pos = (z_anchor * z_pos).sum(dim=1)           # (B,) positive sims
        sim_matrix = z_anchor @ z_pos.T                   # (B, B) in-batch candidates
        sim_matrix.fill_diagonal_(-1.0)                   # exclude self (cos range is [-1, 1])
        hardest = sim_matrix.max(dim=1).values            # (B,)
        if z_extra_negs is not None:                      # (B, N, D) explicit hard negatives
            extra = torch.bmm(z_extra_negs, z_anchor.unsqueeze(2)).squeeze(2)  # (B, N)
            hardest = torch.maximum(hardest, extra.max(dim=1).values)
        losses = F.relu(hardest - sim_pos + self.margin)
        active = (losses > 0).float().mean()
        return losses.mean(), sim_pos.mean(), hardest.mean(), active

    def training_step(self, batch, batch_idx):
        z_pano_raw, z_pano = self.encode_pano(batch["pano"])
        z_pos_raw, z_pos = self.encode_patch(batch["patch"])

        z_negs = None
        if batch.get("neg_patches") is not None:
            B, N, C, H, W = batch["neg_patches"].shape
            neg_flat = batch["neg_patches"].reshape(B * N, C, H, W)
            _, z_neg_flat = self.encode_patch(neg_flat)
            z_negs = z_neg_flat.reshape(B, N, -1)

        loss_a, pos_a, neg_a, act_a = self._triplet_loss(z_pano, z_pos, z_negs)
        loss, pos_sim, neg_sim, active = loss_a, pos_a, neg_a, act_a
        if self.symmetric:
            # patch-anchored direction: in-batch panos only (explicit negs are patches)
            loss_b, pos_b, neg_b, act_b = self._triplet_loss(z_pos, z_pano)
            loss = 0.5 * (loss_a + loss_b)
            pos_sim = 0.5 * (pos_a + pos_b)
            neg_sim = 0.5 * (neg_a + neg_b)
            active = 0.5 * (act_a + act_b)

        B = batch["pano"].shape[0]
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=B)
        self.log("train/pos_sim", pos_sim, on_step=False, on_epoch=True, batch_size=B)
        self.log("train/hardest_neg_sim", neg_sim, on_step=False, on_epoch=True, batch_size=B)
        self.log("train/active_triplets", active, on_step=False, on_epoch=True, batch_size=B)
        self.log("train/pano_raw_norm", z_pano_raw.norm(dim=1).mean(), on_step=False, on_epoch=True, batch_size=B)
        self.log("train/patch_raw_norm", z_pos_raw.norm(dim=1).mean(), on_step=False, on_epoch=True, batch_size=B)
        return loss

    def on_train_batch_end(self, outputs, batch, batch_idx):
        # gradient health: total grad norm (spikes / vanishing show up here)
        total = 0.0
        for p in self.parameters():
            if p.grad is not None:
                total += float(p.grad.data.norm(2)) ** 2
        self.log("train/grad_norm", total ** 0.5, on_step=False, on_epoch=True,
                 batch_size=batch["pano"].shape[0])

    def configure_optimizers(self):
        opt_cfg = self.cfg.optimizer
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=float(opt_cfg.lr),
            weight_decay=float(opt_cfg.weight_decay))
        if str(opt_cfg.scheduler) == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=int(self.cfg.trainer.max_epochs))
            return {"optimizer": optimizer,
                    "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}
        return optimizer

    # ----- validation: retrieval quality + embedding health -----

    def on_validation_epoch_start(self):
        self._val_outputs = []

    def validation_step(self, batch, batch_idx):
        z_pano_raw, z_pano = self.encode_pano(batch["pano"])
        z_patch_raw, z_patch = self.encode_patch(batch["patch"])
        out = {
            "z_pano": z_pano.detach().cpu(),
            "z_patch": z_patch.detach().cpu(),
            "z_pano_raw": z_pano_raw.detach().cpu(),
            "z_patch_raw": z_patch_raw.detach().cpu(),
            "xy": batch["xy"].detach().cpu(),
        }
        self._val_outputs.append(out)
        return out

    def on_validation_epoch_end(self):
        if self.trainer.sanity_checking or not self._val_outputs:
            self._val_outputs = []
            return
        z_pano = torch.cat([o["z_pano"] for o in self._val_outputs])
        z_patch = torch.cat([o["z_patch"] for o in self._val_outputs])
        z_pano_raw = torch.cat([o["z_pano_raw"] for o in self._val_outputs])
        z_patch_raw = torch.cat([o["z_patch_raw"] for o in self._val_outputs])
        xy = torch.cat([o["xy"] for o in self._val_outputs]).numpy()
        self._val_outputs = []

        metrics = self._retrieval_metrics(z_pano, z_patch, xy)
        health = self._health_metrics(z_pano, z_patch, z_pano_raw, z_patch_raw)
        n_val = z_pano.shape[0]
        for k, v in {**metrics, **health}.items():
            self.log(f"val/{k}", v, on_epoch=True, batch_size=n_val,
                     prog_bar=(k in ("median_error_m", "recall_top1")))

        epoch = self.current_epoch
        if self.artifact_every > 0 and (epoch + 1) % self.artifact_every == 0:
            self._log_embedding_artifacts(z_pano, z_patch, xy, epoch)

    @torch.no_grad()
    def _retrieval_metrics(self, z_pano, z_patch, xy):
        """Pano -> patch retrieval over the whole val set.

        recall@k: fraction of panos whose true patch ranks in the top-k by
        cosine similarity. Several panos can sit close together (NN median
        ~131 m) while a patch covers 320 m, so recall underestimates
        geographic quality — we also report the top-1 geographic error: the
        distance between the retrieved patch's center and the pano's true
        position, in meters (the challenge's own currency: 5 m free, 100 m max).
        """
        sim = z_pano @ z_patch.T                          # (N, N)
        diag = sim.diagonal()
        ranks = (sim > diag.unsqueeze(1)).sum(dim=1) + 1  # rank of true patch (1 = best)
        top1_idx = sim.argmax(dim=1).numpy()
        err = np.linalg.norm(xy[top1_idx] - xy, axis=1)   # meters
        sim_off = sim.clone()
        sim_off.fill_diagonal_(-1.0)
        return {
            "recall_top1": float((ranks <= 1).float().mean()),
            "recall_top5": float((ranks <= 5).float().mean()),
            "recall_top10": float((ranks <= 10).float().mean()),
            "median_rank": float(ranks.float().median()),
            "median_error_m": float(np.median(err)),
            "mean_error_m": float(err.mean()),
            "p90_error_m": float(np.percentile(err, 90)),
            "frac_within_5m": float((err <= 5.0).mean()),
            "frac_within_100m": float((err <= 100.0).mean()),
            "pos_sim": float(diag.mean()),
            "pos_sim_std": float(diag.std()),
            "hardest_neg_sim": float(sim_off.max(dim=1).values.mean()),
        }

    @torch.no_grad()
    def _health_metrics(self, z_pano, z_patch, z_pano_raw, z_patch_raw):
        """Embedding-health metrics: collapse shows up here before it shows in the loss."""
        def off_diag_mean(z):
            sim = z @ z.T
            sim.fill_diagonal_(0.0)
            n = z.shape[0]
            return float(sim.sum() / max(n * (n - 1), 1))

        return {
            "pano_participation_ratio": _participation_ratio(z_pano),
            "patch_participation_ratio": _participation_ratio(z_patch),
            "pano_offdiag_cos": off_diag_mean(z_pano),
            "patch_offdiag_cos": off_diag_mean(z_patch),
            "pano_raw_norm_mean": float(z_pano_raw.norm(dim=1).mean()),
            "pano_raw_norm_std": float(z_pano_raw.norm(dim=1).std()),
            "patch_raw_norm_mean": float(z_patch_raw.norm(dim=1).mean()),
            "pano_dim_std_mean": float(z_pano.std(dim=0).mean()),
            "patch_dim_std_mean": float(z_patch.std(dim=0).mean()),
        }

    def _log_embedding_artifacts(self, z_pano, z_patch, xy, epoch):
        """Log embedding-health PNGs to MLFlow (never crash training on a plot failure)."""
        logger = self.logger
        if logger is None:
            return
        try:
            from lightning.pytorch.loggers import MLFlowLogger
            if not isinstance(logger, MLFlowLogger):
                return
            from embedding_viz import (plot_embedding_pca, plot_sim_histograms,
                                       plot_similarity_heatmap)
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                tag = f"e{epoch:03d}"
                pca_path = tmp / f"embedding_pca_{tag}.png"
                plot_embedding_pca(z_pano.numpy(), z_patch.numpy(), xy, pca_path, epoch)
                k = min(self.heatmap_max, z_pano.shape[0])
                sim = (z_pano[:k] @ z_patch[:k].T).numpy()
                heat_path = tmp / f"similarity_heatmap_{tag}.png"
                plot_similarity_heatmap(sim, heat_path, epoch)
                hist_path = tmp / f"sim_histograms_{tag}.png"
                plot_sim_histograms(z_pano.numpy(), z_patch.numpy(), hist_path, epoch)
                for p in (pca_path, heat_path, hist_path):
                    logger.experiment.log_artifact(
                        logger.run_id, str(p), artifact_path="embedding_health")
        except Exception as e:
            rank_zero_warn(f"Failed to log embedding artifacts: {e}")
