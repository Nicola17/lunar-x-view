"""Check exp3 checkpoint compatibility WITHOUT starting a training run.

Builds the exact model the queue's exp3 resume would build (default.yaml +
exp3 dotlist overrides) and strict-loads checkpoints/exp3-vae-pure/last.ckpt.
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch
from config import load_config
from triplet_module import CrossViewTripletModule

cfg = load_config(
    [str(REPO_ROOT / "configs" / "default.yaml")],
    ["loss.type=vae_pure", "run.name=exp3-vae-pure",
     "eval.run_after_training=true", "data.num_workers=2"],
)
model = CrossViewTripletModule(cfg)
ckpt_path = REPO_ROOT / "checkpoints" / "exp3-vae-pure" / "last.ckpt"
state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
missing, unexpected = model.load_state_dict(state["state_dict"], strict=True)
print(f"checkpoint : {ckpt_path}")
print(f"epoch      : {state.get('epoch')}  global_step: {state.get('global_step')}")
print(f"strict load: OK (missing={list(missing)}, unexpected={list(unexpected)})")
print(f"params     : {sum(p.numel() for p in model.parameters()):,}")
