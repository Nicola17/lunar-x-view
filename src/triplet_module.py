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

from dinov3_encoder import DinoV3Encoder
from encoders import ConvEncoder, ResNetEncoder, VAEEncoder


def _build_view_encoder(model_cfg, view_cfg, bn_neck: bool, in_ch: int):
    """Build one tower from the shared model config and its view-specific config."""
    backbone = str(model_cfg.get("backbone", "conv")).lower()
    if backbone == "conv":
        return ConvEncoder(
            in_ch=in_ch, channels=list(view_cfg.channels),
            embed_dim=int(model_cfg.embed_dim), pool_hw=list(view_cfg.pool_hw),
            bn_neck=bn_neck)
    if backbone in ResNetEncoder.ARCHITECTURES:
        return ResNetEncoder(
            arch=backbone, in_ch=in_ch, embed_dim=int(model_cfg.embed_dim),
            pretrained=bool(model_cfg.get("pretrained", False)), bn_neck=bn_neck,
            imagenet_norm=bool(model_cfg.get("imagenet_norm", True)))
    if backbone in DinoV3Encoder.ARCHITECTURES:
        # DINOv3 foundation backbones (docs/dinov3-exp6.md). Shared settings
        # live under model.dinov3; the per-view input geometry under
        # model.pano.geometry / model.patch.geometry is applied INSIDE the
        # encoder so training, validation and gallery encoding all match.
        d = model_cfg.get("dinov3", {}) or {}
        return DinoV3Encoder(
            arch=backbone, in_ch=in_ch, embed_dim=int(model_cfg.embed_dim),
            pretrained=bool(model_cfg.get("pretrained", False)),
            weights_path=str(d.get("weights_path", "") or ""),
            frozen=bool(d.get("frozen", False)),
            bn_neck=bn_neck,
            imagenet_norm=bool(model_cfg.get("imagenet_norm", True)),
            geometry=view_cfg.get("geometry", None),
            hub_repo=str(d.get("hub_repo", "") or "") or None)
    raise ValueError(
        f"unknown model.backbone {backbone!r}; expected conv|resnet18|resnet34|"
        f"{'|'.join(DinoV3Encoder.ARCHITECTURES)}")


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


@torch.no_grad()
def retrieval_metrics(z_pano, z_patch, xy):
    """Pano -> patch retrieval over a set of (pano, patch, xy) triples.

    recall@k: fraction of panos whose true patch ranks in the top-k by
    cosine similarity. Several panos can sit close together (NN median
    ~131 m) while a patch covers 320 m, so recall underestimates
    geographic quality — we also report the top-1 geographic error: the
    distance between the retrieved patch's center and the pano's true
    position, in meters (the challenge's own currency: 5 m free, 100 m max).

    Shared by training validation and scripts/evaluate.py.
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
def health_metrics(z_pano, z_patch, z_pano_raw, z_patch_raw):
    """Embedding-health metrics: collapse shows up here before it shows in the loss.

    Shared by training validation and scripts/evaluate.py.
    """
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


def _kl_per_sample(mu, logvar):
    """KL(q(z|x) || N(0,I)) per sample, summed over latent dims."""
    return -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1)


def _kl_collapsed_frac(mu, logvar):
    """Fraction of latent dims with ~zero KL (posterior-collapse indicator)."""
    per_dim = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())  # (B, D)
    per_dim = per_dim.mean(dim=0)                                # (D,)
    return float((per_dim < 0.01).float().mean())


class CrossViewTripletModule(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        m = cfg.model
        self.loss_type = str(cfg.loss.get("type", "triplet"))
        if self.loss_type not in ("triplet", "infonce", "vae", "vae_pure"):
            raise ValueError(
                f"unknown loss.type {self.loss_type!r}; expected triplet|infonce|vae|vae_pure")
        self.is_vae = self.loss_type in ("vae", "vae_pure")
        bn_neck = bool(m.get("bn_neck", True))
        in_ch = int(m.get("in_ch", 1))
        backbone = str(m.get("backbone", "conv")).lower()
        if self.is_vae:
            if backbone != "conv":
                raise ValueError("VAE losses currently require model.backbone=conv")
            dec_ch = list(m.get("decoder_channels", [128, 64, 32]))
            self.pano_encoder = VAEEncoder(
                in_ch=in_ch, channels=list(m.pano.channels), embed_dim=int(m.embed_dim),
                pool_hw=list(m.pano.pool_hw), out_hw=list(m.pano.input_hw),
                decoder_channels=dec_ch)
            self.patch_encoder = VAEEncoder(
                in_ch=in_ch, channels=list(m.patch.channels), embed_dim=int(m.embed_dim),
                pool_hw=list(m.patch.pool_hw), out_hw=list(m.patch.input_hw),
                decoder_channels=dec_ch)
        else:
            self.pano_encoder = _build_view_encoder(m, m.pano, bn_neck, in_ch)
            self.patch_encoder = _build_view_encoder(m, m.patch, bn_neck, in_ch)
        self.margin = float(cfg.loss.margin)
        self.symmetric = bool(cfg.loss.symmetric)
        self.temperature = float(cfg.loss.get("temperature", 0.07))
        self.kl_weight = float(cfg.loss.get("kl_weight", 0.1))
        self.kl_warmup = int(cfg.loss.get("kl_warmup_epochs", 5))
        self.recon_weight = float(cfg.loss.get("recon_weight", 1.0))
        self.artifact_every = int(cfg.logging.artifact_every_n_epochs)
        self.heatmap_max = int(cfg.logging.heatmap_max)
        self._val_outputs = []

    # ----- encoding helpers (raw + L2-normalized) -----
    # For VAE types the "raw" embedding is μ (deterministic), so evaluation,
    # the gallery and scripts/evaluate.py work unchanged on μ.

    def encode_pano(self, pano):
        raw = self.pano_encoder.encode(pano)[0] if self.is_vae else self.pano_encoder(pano)
        return raw, F.normalize(raw, p=2, dim=1)

    def encode_patch(self, patch):
        raw = self.patch_encoder.encode(patch)[0] if self.is_vae else self.patch_encoder(patch)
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

    def _encode_negs(self, batch):
        """Explicit hard-negative patches -> (B, N, D) normalized embeddings (None if absent)."""
        if batch.get("neg_patches") is None:
            return None
        B, N, C, H, W = batch["neg_patches"].shape
        neg_flat = batch["neg_patches"].reshape(B * N, C, H, W)
        _, z_neg_flat = self.encode_patch(neg_flat)
        return z_neg_flat.reshape(B, N, -1)

    @torch.no_grad()
    def _sim_stats(self, z_anchor, z_pos, z_extra_negs=None):
        """(mean positive sim, mean hardest-negative sim) — logged for all loss types."""
        sim_pos = (z_anchor * z_pos).sum(dim=1)
        sim_matrix = z_anchor @ z_pos.T
        sim_matrix.fill_diagonal_(-1.0)
        hardest = sim_matrix.max(dim=1).values
        if z_extra_negs is not None:
            extra = torch.bmm(z_extra_negs, z_anchor.unsqueeze(2)).squeeze(2)
            hardest = torch.maximum(hardest, extra.max(dim=1).values)
        return sim_pos.mean(), hardest.mean()

    def _infonce_loss(self, z_anchor, z_pos, z_extra_negs=None):
        """InfoNCE: cross-entropy of picking the positive among all candidates.

        logits (B, B+N): column j < B is in-batch candidate j (column i is the
        positive for row i); columns B.. are the explicit hard negatives.
        Loss ≈ log(B+N) at random chance — an absolute reference in the curves.
        """
        B = z_anchor.shape[0]
        parts = [(z_anchor @ z_pos.T) / self.temperature]
        if z_extra_negs is not None:
            extra = torch.bmm(z_extra_negs, z_anchor.unsqueeze(2)).squeeze(2) / self.temperature
            parts.append(extra)
        logits = torch.cat(parts, dim=1)
        targets = torch.arange(B, device=z_anchor.device)
        return F.cross_entropy(logits, targets)

    def training_step(self, batch, batch_idx):
        if self.is_vae:
            return self._vae_training_step(batch)

        z_pano_raw, z_pano = self.encode_pano(batch["pano"])
        z_pos_raw, z_pos = self.encode_patch(batch["patch"])
        z_negs = self._encode_negs(batch)
        B = batch["pano"].shape[0]

        if self.loss_type == "infonce":
            loss = self._infonce_loss(z_pano, z_pos, z_negs)
            if self.symmetric:
                # patch-anchored direction: in-batch panos only (explicit negs are patches)
                loss = 0.5 * (loss + self._infonce_loss(z_pos, z_pano))
            pos_sim, neg_sim = self._sim_stats(z_pano, z_pos, z_negs)
            self.log("train/pos_sim", pos_sim, on_step=False, on_epoch=True, batch_size=B)
            self.log("train/hardest_neg_sim", neg_sim, on_step=False, on_epoch=True, batch_size=B)
        else:  # triplet (default) — unchanged
            loss_a, pos_a, neg_a, act_a = self._triplet_loss(z_pano, z_pos, z_negs)
            loss, pos_sim, neg_sim, active = loss_a, pos_a, neg_a, act_a
            if self.symmetric:
                # patch-anchored direction: in-batch panos only (explicit negs are patches)
                loss_b, pos_b, neg_b, act_b = self._triplet_loss(z_pos, z_pano)
                loss = 0.5 * (loss_a + loss_b)
                pos_sim = 0.5 * (pos_a + pos_b)
                neg_sim = 0.5 * (neg_a + neg_b)
                active = 0.5 * (act_a + act_b)
            self.log("train/pos_sim", pos_sim, on_step=False, on_epoch=True, batch_size=B)
            self.log("train/hardest_neg_sim", neg_sim, on_step=False, on_epoch=True, batch_size=B)
            self.log("train/active_triplets", active, on_step=False, on_epoch=True, batch_size=B)

        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=B)
        self.log("train/pano_raw_norm", z_pano_raw.norm(dim=1).mean(), on_step=False, on_epoch=True, batch_size=B)
        self.log("train/patch_raw_norm", z_pos_raw.norm(dim=1).mean(), on_step=False, on_epoch=True, batch_size=B)
        return loss

    def _vae_training_step(self, batch):
        """VAE variants: hybrid (InfoNCE on μ + KL + recon) or pure (KL + recon only)."""
        B = batch["pano"].shape[0]
        mu_p, lv_p, _, recon_p = self.pano_encoder.forward_full(batch["pano"], sample=True)
        mu_m, lv_m, _, recon_m = self.patch_encoder.forward_full(batch["patch"], sample=True)

        recon = F.mse_loss(recon_p, batch["pano"]) + F.mse_loss(recon_m, batch["patch"])
        kl = 0.5 * (_kl_per_sample(mu_p, lv_p).mean() + _kl_per_sample(mu_m, lv_m).mean())
        collapsed = 0.5 * (_kl_collapsed_frac(mu_p, lv_p) + _kl_collapsed_frac(mu_m, lv_m))
        beta = self.kl_weight * min(1.0, float(self.current_epoch + 1) / max(1, self.kl_warmup))

        # matching statistics on μ (normalized) — logged for all VAE variants
        zn_p = F.normalize(mu_p, p=2, dim=1)
        zn_m = F.normalize(mu_m, p=2, dim=1)
        z_negs = self._encode_negs(batch)
        pos_sim, neg_sim = self._sim_stats(zn_p, zn_m, z_negs)

        if self.loss_type == "vae":  # hybrid: InfoNCE matching on μ + generative terms
            loss_match = self._infonce_loss(zn_p, zn_m, z_negs)
            if self.symmetric:
                loss_match = 0.5 * (loss_match + self._infonce_loss(zn_m, zn_p))
            loss = loss_match + beta * kl + self.recon_weight * recon
            self.log("train/match_loss", loss_match, on_step=False, on_epoch=True, batch_size=B)
        else:  # vae_pure: generative baseline, no matching term
            loss = beta * kl + self.recon_weight * recon

        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=B)
        self.log("train/pos_sim", pos_sim, on_step=False, on_epoch=True, batch_size=B)
        self.log("train/hardest_neg_sim", neg_sim, on_step=False, on_epoch=True, batch_size=B)
        self.log("train/kl", kl, on_step=False, on_epoch=True, batch_size=B)
        self.log("train/recon_mse", recon, on_step=False, on_epoch=True, batch_size=B)
        self.log("train/kl_collapsed_frac", collapsed, on_step=False, on_epoch=True, batch_size=B)
        self.log("train/beta", beta, on_step=False, on_epoch=True, batch_size=B)
        self.log("train/pano_raw_norm", mu_p.norm(dim=1).mean(), on_step=False, on_epoch=True, batch_size=B)
        self.log("train/patch_raw_norm", mu_m.norm(dim=1).mean(), on_step=False, on_epoch=True, batch_size=B)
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
        if self.is_vae:
            mu_p, lv_p = self.pano_encoder.encode(batch["pano"])
            mu_m, lv_m = self.patch_encoder.encode(batch["patch"])
            z_pano_raw, z_patch_raw = mu_p, mu_m
            z_pano = F.normalize(mu_p, p=2, dim=1)
            z_patch = F.normalize(mu_m, p=2, dim=1)
            B = batch["pano"].shape[0]
            recon = (F.mse_loss(self.pano_encoder.decode(mu_p), batch["pano"])
                     + F.mse_loss(self.patch_encoder.decode(mu_m), batch["patch"]))
            kl = 0.5 * (_kl_per_sample(mu_p, lv_p).mean() + _kl_per_sample(mu_m, lv_m).mean())
            collapsed = 0.5 * (_kl_collapsed_frac(mu_p, lv_p) + _kl_collapsed_frac(mu_m, lv_m))
            self.log("val/kl", kl, on_epoch=True, batch_size=B)
            self.log("val/recon_mse", recon, on_epoch=True, batch_size=B)
            self.log("val/kl_collapsed_frac", collapsed, on_epoch=True, batch_size=B)
        else:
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

        metrics = retrieval_metrics(z_pano, z_patch, xy)
        health = health_metrics(z_pano, z_patch, z_pano_raw, z_patch_raw)
        n_val = z_pano.shape[0]
        for k, v in {**metrics, **health}.items():
            self.log(f"val/{k}", v, on_epoch=True, batch_size=n_val,
                     prog_bar=(k in ("median_error_m", "recall_top1")))

        epoch = self.current_epoch
        if self.artifact_every > 0 and (epoch + 1) % self.artifact_every == 0:
            self._log_embedding_artifacts(z_pano, z_patch, xy, epoch)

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
