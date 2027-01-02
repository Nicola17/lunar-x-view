"""
Lightning DataModule for (panorama, map patch) pair training.

Reuses ``PanoMapPairDataset`` and ``spatial_block_split`` from
``pair_dataset.py``:

- train split: augmentation per config (photometric pano jitter, optional
  joint yaw, optional position jitter, explicit hard-negative patches)
- val split: spatially blocked (held-out grid cells — mimics the train->test
  region shift), no augmentation, patches at exact label positions; used for
  the retrieval and embedding-health metrics in ``triplet_module.py``
- optional ``subset_train`` / ``subset_val`` caps (seeded random subsample)
  for CPU smoke tests
- ``edge_margin_m`` drops labels too close to a map edge (their patches would
  be zero-padded)

Panoramas come from the on-disk 200x81 cache (``data.pano_dirname``, see
docs/project-notes.md §7) by default, so a CPU epoch is cheap.
"""

from functools import partial

import numpy as np
import pandas as pd
import torch
import lightning.pytorch as pl
from torch.utils.data import DataLoader

from config import find_train_dir, resolve_data_root
from data_loading import LunarMap
from pair_dataset import PanoMapPairDataset, spatial_block_split


def _seed_worker(worker_id, base_seed):
    """Give each dataloader worker a different augmentation RNG stream."""
    info = torch.utils.data.get_worker_info()
    ds = info.dataset
    if hasattr(ds, "rng"):
        ds.rng = np.random.default_rng(base_seed + 7919 * (info.id + 1))


class PairDataModule(pl.LightningDataModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def setup(self, stage=None):
        cfg = self.cfg
        d = cfg.data
        data_root = resolve_data_root(d.get("root") or None)
        train_dir = find_train_dir(data_root)
        self.lmap = LunarMap(train_dir / "map")
        labels = pd.read_csv(train_dir / "labels.csv")
        tr_idx, val_idx = spatial_block_split(
            labels, self.lmap.bounds, float(d.val_fraction), int(d.grid), int(cfg.seed))

        rng = np.random.default_rng(int(cfg.seed))
        if int(d.subset_train) > 0:
            tr_idx = np.sort(rng.choice(tr_idx, size=min(int(d.subset_train), len(tr_idx)),
                                         replace=False))
        if int(d.subset_val) > 0:
            val_idx = np.sort(rng.choice(val_idx, size=min(int(d.subset_val), len(val_idx)),
                                         replace=False))

        pano_dir = train_dir / str(d.pano_dirname)
        common = dict(
            pano_dir=pano_dir,
            labels_csv=train_dir / "labels.csv",
            lunar_map=self.lmap,
            patch_size=int(d.patch_size),
            downscale=int(d.pano_downscale),
        )
        self.train_ds = PanoMapPairDataset(
            **common, indices=tr_idx,
            yaw_augment=bool(cfg.augmentation.joint_yaw),
            yaw_range=float(cfg.augmentation.yaw_range_deg),
            photometric=bool(cfg.augmentation.photometric_pano),
            jitter_m=float(cfg.augmentation.jitter_m),
            hard_negatives=int(d.hard_negatives),
            hard_negative_range=tuple(float(v) for v in d.hard_negative_range_m),
            seed=int(cfg.seed),
            edge_margin_m=float(d.edge_margin_m),
            negative_mining_strategy=str(d.get("negative_mining_strategy", "uniform")),
            ring_ranges_m=(d.get("ring_ranges_m") or None),
            min_negative_distance_m=float(d.get("min_negative_distance_m", 0.0)),
        )
        self.val_ds = PanoMapPairDataset(
            **common, indices=val_idx,
            yaw_augment=False, photometric=False, jitter_m=0.0,
            hard_negatives=0, seed=int(cfg.seed) + 1,
            edge_margin_m=float(d.edge_margin_m),
        )
        print(f"Data root : {data_root}")
        print(f"Panoramas : {pano_dir}")
        print(f"Train     : {len(self.train_ds)} samples")
        print(f"Val       : {len(self.val_ds)} samples (spatially blocked, "
              f"val_fraction={float(d.val_fraction)})")

    def train_dataloader(self):
        d = self.cfg.data
        nw = int(d.num_workers)
        return DataLoader(
            self.train_ds, batch_size=int(d.batch_size), shuffle=True,
            num_workers=nw, drop_last=True, persistent_workers=nw > 0,
            worker_init_fn=partial(_seed_worker, base_seed=int(self.cfg.seed)) if nw > 0 else None)

    def val_dataloader(self):
        d = self.cfg.data
        nw = int(d.num_workers)
        return DataLoader(
            self.val_ds, batch_size=int(d.batch_size), shuffle=False,
            num_workers=nw, persistent_workers=nw > 0,
            worker_init_fn=partial(_seed_worker, base_seed=int(self.cfg.seed)) if nw > 0 else None)
