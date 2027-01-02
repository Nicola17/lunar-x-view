"""Optional weight EMA (exponential moving average) for training + evaluation.

Two pieces:

- ``ModelEMA`` — pure-PyTorch shadow-weights tracker (no Lightning). Parameters
  follow ``shadow = decay * shadow + (1 - decay) * param`` after every optimizer
  step; buffers (e.g. BatchNorm running stats) are copied from the online model
  at each update (the standard timm-style choice: BN statistics should reflect
  the current data, not a long average). Fully unit-testable on CPU.

- ``EMACallback`` — Lightning callback wiring ``ModelEMA`` into training:
  EMA weights are swapped INTO the module for the whole validation phase (so
  monitored metrics such as ``val/median_error_m`` — and therefore best-checkpoint
  selection — are computed on EMA weights) and the online weights are restored
  afterwards. The EMA shadow is stored inside every checkpoint under the
  ``"ema"`` key, so ``scripts/evaluate.py --ema`` can evaluate exactly the
  weights validation saw.

Callback-order contract (enforced in scripts/train.py): the EMA callback must
come BEFORE the ModelCheckpoint callbacks in the trainer's callback list, so
its ``on_validation_epoch_end`` (restore online weights) runs before the
checkpoint save. Checkpoints therefore contain online weights in
``state_dict`` plus the EMA shadow in ``checkpoint["ema"]``.

Enabled per run with ``trainer.ema_decay`` (0.0 = disabled, the default).
"""

import torch
import lightning.pytorch as pl


@torch.no_grad()
def load_shadow_into_model(model, shadow):
    """Load an EMA shadow state dict into ``model`` in-place.

    The shadow tracks every named buffer, including NON-persistent ones
    (e.g. the encoders' ``input_mean``/``input_std`` normalization constants,
    registered with ``persistent=False``), which are absent from
    ``model.state_dict()``; a plain ``load_state_dict(strict=True)`` rejects
    them as unexpected keys. Persistent keys (parameters + persistent
    buffers) are loaded with ``strict=True`` — a shadow missing any of them
    still raises — and non-persistent buffers are copied directly by name
    when present in the shadow.
    """
    own_keys = set(model.state_dict().keys())
    persistent = {k: v for k, v in shadow.items() if k in own_keys}
    missing = own_keys - set(persistent)
    if missing:
        raise RuntimeError(f"EMA shadow is missing model keys: {sorted(missing)}")
    model.load_state_dict(persistent, strict=True)
    for name, buf in model.named_buffers():
        if name not in own_keys and name in shadow:
            buf.copy_(shadow[name].to(buf.device))


class ModelEMA:
    """Shadow copy of a module's parameters (EMA) and buffers (direct copy)."""

    def __init__(self, model, decay):
        decay = float(decay)
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"EMA decay must be in [0, 1), got {decay}")
        self.decay = decay
        self._params = {n: p.detach().clone() for n, p in model.named_parameters()}
        self._buffers = {n: b.detach().clone() for n, b in model.named_buffers()}

    def _shadow_state_dict(self):
        return {**self._params, **self._buffers}

    @torch.no_grad()
    def update(self, model):
        """One EMA step from the online model (call after each optimizer step)."""
        for name, p in model.named_parameters():
            self._params[name].mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)
        for name, b in model.named_buffers():
            self._buffers[name].copy_(b.detach())

    @torch.no_grad()
    def copy_to(self, model):
        """Load the shadow weights into ``model`` (in-place, device-safe)."""
        load_shadow_into_model(model, self._shadow_state_dict())

    def state_dict(self):
        """Checkpointable state: decay + CPU shadow tensors."""
        return {
            "decay": self.decay,
            "shadow": {k: v.detach().cpu().clone()
                       for k, v in self._shadow_state_dict().items()},
        }

    def load_state_dict(self, state):
        """Restore shadow values (copied onto this instance's devices)."""
        self.decay = float(state["decay"])
        for key, value in state["shadow"].items():
            if key in self._params:
                target = self._params[key]
            elif key in self._buffers:
                target = self._buffers[key]
            else:
                raise KeyError(f"EMA shadow key {key!r} not present in the model")
            target.copy_(value.to(target.device))

    @classmethod
    def from_state_dict(cls, model, state):
        """Build an EMA tracker on ``model``'s devices, then restore ``state``."""
        ema = cls(model, float(state["decay"]))
        ema.load_state_dict(state)
        return ema


class EMACallback(pl.Callback):
    """Swap EMA weights in for validation; store the shadow in checkpoints.

    Must be listed BEFORE ModelCheckpoint callbacks (see module docstring).
    """

    def __init__(self, decay):
        self.decay = float(decay)
        if not 0.0 <= self.decay < 1.0:
            raise ValueError(f"EMA decay must be in [0, 1), got {self.decay}")
        self.ema = None
        self._online_backup = None
        self._pending_shadow = None

    # ----- setup / resume -----

    def on_fit_start(self, trainer, pl_module):
        if self.ema is None:
            self.ema = ModelEMA(pl_module, self.decay)
        if self._pending_shadow is not None:
            self.ema.load_state_dict(self._pending_shadow)
            self._pending_shadow = None

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        # Deferred to on_fit_start: hook order vs. model-weight loading is a
        # Lightning internal, so keep the raw shadow and apply it once the
        # tracker exists on the right devices.
        if isinstance(checkpoint, dict) and "ema" in checkpoint:
            self._pending_shadow = checkpoint["ema"]

    # ----- tracking -----

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self.ema is not None:
            self.ema.update(pl_module)

    # ----- validation swap -----

    def on_validation_epoch_start(self, trainer, pl_module):
        if self.ema is None:
            return
        # Guards against Lightning running val hooks under inference_mode:
        # backups must stay normal tensors usable outside that context.
        with torch.inference_mode(mode=False):
            self._online_backup = {
                k: v.detach().cpu().clone() for k, v in pl_module.state_dict().items()}
            self.ema.copy_to(pl_module)

    def on_validation_epoch_end(self, trainer, pl_module):
        if self._online_backup is None:
            return
        with torch.inference_mode(mode=False):
            pl_module.load_state_dict(self._online_backup, strict=True)
        self._online_backup = None

    # ----- checkpointing -----

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        if self.ema is not None:
            checkpoint["ema"] = self.ema.state_dict()
