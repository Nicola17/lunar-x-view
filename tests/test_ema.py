"""Tests for src/ema.py (ModelEMA + EMACallback).

Unit tests cover the EMA math, buffer handling, checkpoint round-trip and the
callback's validation swap/restore logic with a plain nn.Module. The
integration test runs a real (tiny, CPU) Lightning Trainer and checks the
full wiring against HAND-COMPUTED values (independent of the implementation):
with decay=0.5, lr=0.1, w0=1.0 and per-epoch targets [0.0, 2.0]:

    epoch 1: w: 1.0 -> 0.8 -> 1.04 ; shadow: 1.0 -> 0.9 -> 0.97
    epoch 2: w: 1.04 -> 0.832 -> 1.0656 ; shadow: 0.97 -> 0.901 -> 0.9833

So validation must see 0.97 / 0.9833 (EMA weights), the best checkpoint
(min val/metric) is epoch 1 with online w=1.04 and shadow w=0.97 stored
under "ema", and after fit the module holds the ONLINE final w=1.0656.

Run with the project venv:
    .venv/Scripts/python.exe -m unittest tests.test_ema -v
"""

import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from ema import EMACallback, ModelEMA, load_shadow_into_model  # noqa: E402


class ModelEMATest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4), nn.Linear(4, 2))

    def test_decay_validation(self):
        for bad in (-0.1, 1.0, 1.5):
            with self.assertRaises(ValueError):
                ModelEMA(self.model, bad)
            with self.assertRaises(ValueError):
                EMACallback(bad)

    def test_decay_zero_copies_online_exactly(self):
        ema = ModelEMA(self.model, decay=0.0)
        with torch.no_grad():
            for p in self.model.parameters():
                p.add_(torch.randn_like(p))
        ema.update(self.model)
        for name, p in self.model.named_parameters():
            self.assertTrue(torch.equal(ema._params[name], p.detach()), name)

    def test_update_math(self):
        ema = ModelEMA(self.model, decay=0.9)
        name, p = next(iter(self.model.named_parameters()))
        before = ema._params[name].clone()
        with torch.no_grad():
            p.add_(1.0)
        ema.update(self.model)
        expected = 0.9 * before + 0.1 * p.detach()
        self.assertTrue(torch.allclose(ema._params[name], expected))

    def test_buffers_are_copied_not_averaged(self):
        ema = ModelEMA(self.model, decay=0.999)
        bn = self.model[1]
        with torch.no_grad():
            bn.running_mean.add_(5.0)
        ema.update(self.model)
        self.assertTrue(torch.equal(ema._buffers["1.running_mean"],
                                    bn.running_mean.detach()))

    def test_copy_to_loads_shadow(self):
        ema = ModelEMA(self.model, decay=0.5)
        with torch.no_grad():
            for p in self.model.parameters():
                p.mul_(3.0)
        ema.update(self.model)
        with torch.no_grad():
            for p in self.model.parameters():
                p.zero_()
        ema.copy_to(self.model)
        for name, p in self.model.named_parameters():
            self.assertTrue(torch.allclose(p, ema._params[name]), name)

    def test_state_dict_roundtrip(self):
        ema = ModelEMA(self.model, decay=0.75)
        with torch.no_grad():
            for p in self.model.parameters():
                p.add_(torch.randn_like(p))
        ema.update(self.model)
        state = ema.state_dict()
        self.assertAlmostEqual(state["decay"], 0.75)
        self.assertTrue(all(v.device.type == "cpu" for v in state["shadow"].values()))

        other = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4), nn.Linear(4, 2))
        restored = ModelEMA.from_state_dict(other, state)
        self.assertAlmostEqual(restored.decay, 0.75)
        for key, value in state["shadow"].items():
            mine = restored._params.get(key, restored._buffers.get(key))
            self.assertTrue(torch.allclose(mine, value), key)
        # and the restored shadow can be swapped into a live model
        restored.copy_to(other)
        for name, p in other.named_parameters():
            self.assertTrue(torch.allclose(p, state["shadow"][name]), name)

    def test_load_state_dict_unknown_key_raises(self):
        ema = ModelEMA(self.model, decay=0.5)
        state = ema.state_dict()
        state["shadow"]["bogus.key"] = torch.zeros(1)
        with self.assertRaises(KeyError):
            ema.load_state_dict(state)


class EMACallbackHookTest(unittest.TestCase):
    """Hook-level swap/restore/checkpoint logic without a Trainer."""

    def setUp(self):
        torch.manual_seed(0)
        self.model = nn.Linear(3, 1)
        self.cb = EMACallback(decay=0.5)
        self.cb.on_fit_start(None, self.model)

    def test_validation_swap_and_restore(self):
        online_before = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        with torch.no_grad():
            self.model.weight.add_(2.0)
        self.cb.on_train_batch_end(None, self.model, None, None, 0)
        shadow_w = self.cb.ema._params["weight"].clone()
        self.assertFalse(torch.allclose(shadow_w, self.model.weight.detach()))

        self.cb.on_validation_epoch_start(None, self.model)
        # swapped: module now carries the EMA shadow
        self.assertTrue(torch.allclose(self.model.weight.detach(), shadow_w))
        self.cb.on_validation_epoch_end(None, self.model)
        # restored: module carries the online weights again
        for k, v in self.model.state_dict().items():
            expected = online_before[k]
            if k == "weight":
                expected = expected + 2.0
            self.assertTrue(torch.allclose(v, expected), k)
        self.assertIsNone(self.cb._online_backup)

    def test_save_checkpoint_adds_ema_key(self):
        self.cb.on_train_batch_end(None, self.model, None, None, 0)
        ckpt = {"state_dict": self.model.state_dict()}
        self.cb.on_save_checkpoint(None, self.model, ckpt)
        self.assertIn("ema", ckpt)
        self.assertAlmostEqual(ckpt["ema"]["decay"], 0.5)
        self.assertIn("weight", ckpt["ema"]["shadow"])

    def test_resume_defers_shadow_to_fit_start(self):
        cb = EMACallback(decay=0.5)
        state = self.cb.ema.state_dict()
        cb.on_load_checkpoint(None, self.model, {"ema": state})
        self.assertIsNone(cb.ema)  # not built yet
        cb.on_fit_start(None, self.model)
        for key, value in state["shadow"].items():
            mine = cb.ema._params.get(key, cb.ema._buffers.get(key))
            self.assertTrue(torch.allclose(mine, value), key)

    def test_hooks_are_noops_before_fit_start(self):
        cb = EMACallback(decay=0.5)
        cb.on_train_batch_end(None, self.model, None, None, 0)
        cb.on_validation_epoch_start(None, self.model)
        cb.on_validation_epoch_end(None, self.model)
        ckpt = {}
        cb.on_save_checkpoint(None, self.model, ckpt)
        self.assertNotIn("ema", ckpt)


class EMALightningIntegrationTest(unittest.TestCase):
    """Real Trainer run checked against hand-computed EMA trajectory."""

    def test_full_fit_with_checkpoint(self):
        import lightning.pytorch as pl
        from lightning.pytorch.callbacks import ModelCheckpoint
        from torch.utils.data import DataLoader, TensorDataset

        class TinyModule(pl.LightningModule):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.tensor([1.0]))
                self.seen_val_weights = []

            def training_step(self, batch, batch_idx):
                target = batch[0]
                return (self.w - target).pow(2).sum()

            def validation_step(self, batch, batch_idx):
                self.seen_val_weights.append(float(self.w.detach()))
                self.log("val/metric", self.w.detach().squeeze())

            def configure_optimizers(self):
                return torch.optim.SGD(self.parameters(), lr=0.1)

        pl.seed_everything(42, workers=True)
        module = TinyModule()
        train_dl = DataLoader(TensorDataset(torch.tensor([[0.0], [2.0]])),
                              batch_size=1, shuffle=False)
        val_dl = DataLoader(TensorDataset(torch.tensor([[0.0]])), batch_size=1)

        with tempfile.TemporaryDirectory() as tmp:
            ema_cb = EMACallback(decay=0.5)
            ckpt_cb = ModelCheckpoint(dirpath=tmp, monitor="val/metric", mode="min",
                                      save_top_k=1, filename="best")
            trainer = pl.Trainer(
                accelerator="cpu", devices=1, max_epochs=2, logger=False,
                enable_progress_bar=False, num_sanity_val_steps=0,
                callbacks=[ema_cb, ckpt_cb],  # EMA first: restore before save
            )
            trainer.fit(module, train_dl, val_dl)

            # validation ran on EMA weights (hand-computed: 0.97, 0.9833)
            self.assertEqual(len(module.seen_val_weights), 2)
            self.assertAlmostEqual(module.seen_val_weights[0], 0.97, places=5)
            self.assertAlmostEqual(module.seen_val_weights[1], 0.9833, places=4)
            # after fit the module holds the ONLINE final weights (1.0656)
            self.assertAlmostEqual(float(module.w.detach()), 1.0656, places=4)

            best = Path(ckpt_cb.best_model_path)
            self.assertTrue(best.exists())
            ckpt = torch.load(best, map_location="cpu", weights_only=False)
            self.assertIn("ema", ckpt)
            self.assertAlmostEqual(ckpt["ema"]["decay"], 0.5)
            # best epoch = 1 (val/metric 0.97 < 0.9833): online w=1.04, shadow 0.97
            self.assertAlmostEqual(float(ckpt["state_dict"]["w"]), 1.04, places=4)
            self.assertAlmostEqual(float(ckpt["ema"]["shadow"]["w"]), 0.97, places=5)


class NonPersistentBufferTest(unittest.TestCase):
    """Regression: the real encoders register input_mean/input_std with
    persistent=False (ImageNet normalization constants). ModelEMA tracks them
    via named_buffers(), so the shadow contains keys ABSENT from
    model.state_dict() and a plain load_state_dict(strict=True) crashes with
    "Unexpected key(s)" — this broke the first EMA training run at the
    epoch-0 validation swap. load_shadow_into_model must strict-load the
    persistent keys and direct-copy the non-persistent buffers."""

    def _make_model(self):
        class ToyEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(4, 2)
                self.register_buffer("input_mean", torch.zeros(1, 3, 1, 1),
                                     persistent=False)
                self.register_buffer("input_std", torch.ones(1, 3, 1, 1),
                                     persistent=False)

            def forward(self, x):
                return self.fc(x)

        return ToyEncoder()

    def test_shadow_contains_nonpersistent_keys(self):
        model = self._make_model()
        ema = ModelEMA(model, decay=0.9)
        shadow = ema._shadow_state_dict()
        self.assertIn("input_mean", shadow)
        self.assertNotIn("input_mean", model.state_dict())

    def test_copy_to_with_nonpersistent_buffers(self):
        model = self._make_model()
        ema = ModelEMA(model, decay=0.5)
        with torch.no_grad():
            model.fc.weight.add_(1.0)
            model.input_mean.fill_(7.0)  # non-persistent buffer changed online
        ema.update(model)
        with torch.no_grad():  # perturb online weights, then swap shadow in
            model.fc.weight.zero_()
            model.input_mean.zero_()
        ema.copy_to(model)
        self.assertTrue(torch.allclose(model.fc.weight, ema._params["fc.weight"]))
        self.assertTrue(torch.allclose(model.input_mean, ema._buffers["input_mean"]))
        self.assertEqual(float(model.input_mean.flatten()[0]), 7.0)

    def test_load_shadow_missing_persistent_key_raises(self):
        model = self._make_model()
        ema = ModelEMA(model, decay=0.9)
        shadow = ema._shadow_state_dict()
        del shadow["fc.weight"]
        with self.assertRaises(RuntimeError):
            load_shadow_into_model(model, shadow)

    def test_load_model_from_checkpoint_use_ema_with_nonpersistent(self):
        from evaluate import load_model_from_checkpoint
        model = self._make_model()
        ema = ModelEMA(model, decay=0.9)
        with torch.no_grad():
            model.fc.weight.add_(3.0)
        ema.update(model)
        state = {"state_dict": model.state_dict(), "ema": ema.state_dict()}
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "toy.ckpt"
            torch.save(state, path)
            fresh = self._make_model()
            load_model_from_checkpoint(fresh, str(path), device="cpu", use_ema=True)
            self.assertTrue(torch.allclose(fresh.fc.weight,
                                           ema._params["fc.weight"]))

    def test_real_crossview_module_ema_swap(self):
        """Integration guard on the REAL model: CrossViewTripletModule has
        non-persistent input_mean/input_std buffers in both encoders."""
        from config import load_config
        from triplet_module import CrossViewTripletModule
        cfg = load_config([str(REPO_ROOT / "configs" / "default.yaml"),
                           str(REPO_ROOT / "configs" /
                              "newmodel_resnet18_infonce_800x81_lr5e4.yaml")],
                          ["model.pretrained=false"])
        model = CrossViewTripletModule(cfg)
        ema = ModelEMA(model, decay=0.999)
        ema.update(model)
        ema.copy_to(model)  # must not raise
        for name, p in model.named_parameters():
            self.assertTrue(torch.allclose(p, ema._params[name]), name)


if __name__ == "__main__":
    unittest.main()
