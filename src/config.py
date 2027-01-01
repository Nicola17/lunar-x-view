"""
Experiment configuration: YAML loading, CLI overrides, path resolution.

Configs are OmegaConf YAMLs merged in order (later wins), then dotlist
overrides from the command line (``key.subkey=value``), e.g.::

    python scripts/train.py --config configs/smoke.yaml optimizer.lr=3e-4 model.embed_dim=64

``configs/default.yaml`` is always the base (scripts/train.py prepends it);
``--config`` layers extra files on top; trailing ``key=value`` args win last.

Data-root resolution order (first hit wins):

1. ``LUNAR_XVIEW_DATA_ROOT`` env var
2. ``data.root`` config value (if non-empty)
3. repo parent directory (default layout: data one level above the repo)
4. repo ``data`` symlink
5. the main git checkout, derived from a linked worktree's ``.git`` pointer
   (lets Orca/worktree checkouts find the data without extra setup)
"""

import json
import os
from pathlib import Path

from omegaconf import DictConfig, ListConfig, OmegaConf

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_paths, overrides=None) -> DictConfig:
    """Merge YAML configs left-to-right, then apply dotlist overrides."""
    cfg = OmegaConf.create()
    for p in config_paths:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(Path(p)))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    return cfg


def _git_main_checkout():
    """Main checkout dir when this repo is a linked worktree (else None).

    A worktree's ``.git`` file points at ``<main>/.git/worktrees/<id>``, so
    the main checkout is three levels up from that gitdir.
    """
    git_file = REPO_ROOT / ".git"
    if not git_file.is_file():
        return None
    try:
        text = git_file.read_text().strip()
        if not text.startswith("gitdir:"):
            return None
        gitdir = Path(text.split(":", 1)[1].strip())
        return gitdir.parents[2]
    except Exception:
        return None


def resolve_data_root(config_root=None) -> Path:
    """Locate the directory containing ``train_extracted/train`` (or ``train/``)."""
    candidates = []
    env = os.environ.get("LUNAR_XVIEW_DATA_ROOT")
    if env:
        candidates.append(Path(env).expanduser())
    if config_root:
        candidates.append(Path(config_root).expanduser())
    candidates += [REPO_ROOT.parent, REPO_ROOT / "data"]
    main = _git_main_checkout()
    if main is not None:
        candidates.append(main.parent)
    for cand in candidates:
        if (cand / "train_extracted" / "train").is_dir() or (cand / "train").is_dir():
            return cand.resolve()
    raise FileNotFoundError(
        "Training data not found. Searched:\n"
        + "\n".join(f"  {c}" for c in candidates)
        + "\nSet LUNAR_XVIEW_DATA_ROOT or data.root to the directory containing train_extracted/."
    )


def find_train_dir(data_root) -> Path:
    """Return the train split dir (``train_extracted/train`` or ``train``)."""
    data_root = Path(data_root)
    for cand in (data_root / "train_extracted" / "train", data_root / "train"):
        if cand.is_dir():
            return cand
    raise FileNotFoundError(f"No train split found under {data_root}")


def resolve_tracking_uri(tracking_uri=None) -> str:
    """MLFlow tracking URI; defaults to a local sqlite store at <repo>/mlruns/mlflow.db.

    MLFlow 3.x deprecated the plain filesystem backend, so the default is a
    sqlite database (also safer for parallel sweep runs). Run artifacts go to
    <repo>/mlruns/artifacts (see ``resolve_artifact_location``).
    """
    if tracking_uri:
        return str(tracking_uri)
    return "sqlite:///" + str((REPO_ROOT / "mlruns" / "mlflow.db").resolve())


def resolve_artifact_location(artifact_location=None) -> str:
    """Where MLFlow puts run artifacts; defaults to <repo>/mlruns/artifacts."""
    if artifact_location:
        return str(artifact_location)
    return (REPO_ROOT / "mlruns" / "artifacts").resolve().as_uri()


def flatten_config(cfg) -> dict:
    """Flatten a config to ``{"a.b.c": "value"}`` string params for MLFlow.

    None and empty-string values are skipped (MLFlow rejects empty params).
    Lists are JSON-encoded so they round-trip cleanly.
    """
    flat = {}

    def _rec(node, prefix):
        if isinstance(node, (DictConfig, dict)):
            for k, v in node.items():
                _rec(v, f"{prefix}.{k}" if prefix else str(k))
        elif isinstance(node, (ListConfig, list, tuple)):
            value = OmegaConf.to_container(node) if isinstance(node, ListConfig) else list(node)
            flat[prefix] = json.dumps(value)
        else:
            if node is None or node == "":
                return
            flat[prefix] = str(node)

    _rec(cfg, "")
    return flat
