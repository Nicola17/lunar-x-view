"""
Lightning DataModule for Lunar X-view.

Requires ``pip install lightning``. The module imports cleanly without
lightning installed; instantiating the DataModule then raises a clear
ImportError. Validation uses a spatially-blocked split (held-out regions)
to mimic the train/test region shift.
"""

from pathlib import Path

import pandas as pd
from torch.utils.data import DataLoader

from data_loading import DEFAULT_DATA_ROOT, LunarMap, _find_data_dir
from pair_dataset import PanoMapPairDataset, spatial_block_split

try:
    import lightning.pytorch as pl
    _HAS_LIGHTNING = True
except ImportError:
    pl = None
    _HAS_LIGHTNING = False


if _HAS_LIGHTNING:

    class LunarXViewDataModule(pl.LightningDataModule):
        """DataModule yielding (panorama, map patch) batches.

        Train split gets augmentation; validation is augmentation-free and
        spatially blocked (held-out grid cells).
        """

        def __init__(self, data_root=DEFAULT_DATA_ROOT, batch_size: int = 8,
                     patch_size: int = 256, downscale: int = 4,
                     val_fraction: float = 0.15, grid: int = 8,
                     num_workers: int = 4, seed: int = 42,
                     yaw_augment: bool = True, yaw_range: float = 180.0,
                     photometric: bool = True, jitter_m: float = 0.0,
                     hard_negatives: int = 0,
                     hard_negative_range=(100.0, 1000.0),
                     edge_margin_m: float = 0.0):
            super().__init__()
            self.save_hyperparameters()

        def setup(self, stage: str | None = None):
            hp = self.hparams
            train_dir = _find_data_dir(Path(hp.data_root), "train")
            self.lmap = LunarMap(train_dir / "map")
            labels = pd.read_csv(train_dir / "labels.csv")
            tr_idx, val_idx = spatial_block_split(
                labels, self.lmap.bounds, hp.val_fraction, hp.grid, hp.seed)

            common = dict(
                pano_dir=train_dir / "panoramas",
                labels_csv=train_dir / "labels.csv",
                lunar_map=self.lmap,
                patch_size=hp.patch_size,
                downscale=hp.downscale,
            )
            self.train_ds = PanoMapPairDataset(
                **common, indices=tr_idx, yaw_augment=hp.yaw_augment,
                yaw_range=hp.yaw_range, photometric=hp.photometric,
                jitter_m=hp.jitter_m, hard_negatives=hp.hard_negatives,
                hard_negative_range=hp.hard_negative_range, seed=hp.seed,
                edge_margin_m=hp.edge_margin_m)
            self.val_ds = PanoMapPairDataset(
                **common, indices=val_idx, yaw_augment=False, photometric=False,
                jitter_m=0.0, hard_negatives=0, seed=hp.seed + 1)
            print(f"train: {len(self.train_ds)}  val: {len(self.val_ds)} "
                  f"(spatially blocked, val_fraction={hp.val_fraction})")

        def train_dataloader(self):
            hp = self.hparams
            return DataLoader(self.train_ds, batch_size=hp.batch_size, shuffle=True,
                              num_workers=hp.num_workers, pin_memory=True,
                              persistent_workers=hp.num_workers > 0)

        def val_dataloader(self):
            hp = self.hparams
            return DataLoader(self.val_ds, batch_size=hp.batch_size, shuffle=False,
                              num_workers=hp.num_workers, pin_memory=True,
                              persistent_workers=hp.num_workers > 0)

else:

    class LunarXViewDataModule:  # pragma: no cover - placeholder
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "LunarXViewDataModule requires lightning: "
                "pip install lightning"
            )
