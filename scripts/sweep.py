#!/usr/bin/env python3
"""
Hyperparameter sweep launcher (grid or random search) on top of scripts/train.py.

The sweep is defined in a YAML file, e.g. configs/sweeps/lr_margin_grid.yaml:

    sweep_id: "lr-margin-v1"                  # optional; default: <file-stem>-<timestamp>
    base_configs: ["configs/smoke.yaml"]     # layered on top of configs/default.yaml
    method: "grid"                            # "grid" | "random"
    n_runs: 6                                 # random search only
    random_seed: 0
    parameters:                               # swept: dotlist key -> list of values
      optimizer.lr: [1.0e-4, 3.0e-4, 1.0e-3]
      loss.margin: [0.1, 0.3]
    fixed:                                    # constant overrides for all runs
      trainer.max_epochs: 5
    run:
      name_prefix: "sweep-lr-margin"
      max_parallel: 1                         # CPU laptop: keep at 1

Usage:
    python scripts/sweep.py --sweep configs/sweeps/lr_margin_grid.yaml [--dry-run]

Every run is a normal training run tagged ``sweep_id=<sweep_id>`` in MLFlow.
After all runs finish, a summary table sorted by ``val/median_error_m`` is
printed and saved to ``sweep_results/<sweep_id>/summary.csv``; per-run console
output goes to ``sweep_results/<sweep_id>/run_XXX.log``. Compare runs in the
MLFlow UI (``mlflow ui --backend-store-uri sqlite:///<repo>/mlruns/mlflow.db``).
"""

import argparse
import csv
import itertools
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
from omegaconf import OmegaConf

from config import load_config, resolve_tracking_uri

SUMMARY_METRICS = [
    "val/median_error_m",
    "val/mean_error_m",
    "val/recall_top1",
    "val/frac_within_100m",
    "val/pano_participation_ratio",
    "train/loss_epoch",
]


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sweep", required=True, help="sweep YAML definition")
    p.add_argument("--max-parallel", type=int, default=None,
                   help="override run.max_parallel from the sweep file")
    p.add_argument("--dry-run", action="store_true", help="print the run matrix and exit")
    return p.parse_args()


def fmt_value(v):
    """Format a Python value as an OmegaConf dotlist value."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(fmt_value(x) for x in v) + "]"
    return str(v)


def build_combos(sweep_cfg):
    """Return the list of parameter dicts to run (grid or random search)."""
    params = {str(k): list(v) for k, v in sweep_cfg.parameters.items()}
    keys = sorted(params)
    grid = [dict(zip(keys, values))
            for values in itertools.product(*(params[k] for k in keys))]
    method = str(sweep_cfg.get("method", "grid"))
    if method == "grid":
        return grid
    if method == "random":
        n = int(sweep_cfg.get("n_runs", 6))
        rng = np.random.default_rng(int(sweep_cfg.get("random_seed", 0)))
        replace = n > len(grid)
        idx = rng.choice(len(grid), size=n, replace=replace)
        return [grid[i] for i in idx]
    raise ValueError(f"Unknown sweep method: {method!r} (expected 'grid' or 'random')")


def run_one(i, combo, sweep_cfg, base_configs, sweep_id, log_dir):
    """Launch one training run as a subprocess; return (i, combo, returncode, log_path)."""
    overrides = []
    for k, v in (sweep_cfg.get("fixed") or {}).items():
        overrides.append(f"{k}={fmt_value(v)}")
    for k, v in combo.items():
        overrides.append(f"{k}={fmt_value(v)}")
    prefix = str(sweep_cfg.run.get("name_prefix", "sweep"))
    overrides.append(f"run.name={prefix}-{i:03d}")
    overrides.append(f"run.tags.sweep_id={sweep_id}")

    cmd = [sys.executable, str(REPO_ROOT / "scripts" / "train.py")]
    for c in base_configs:
        cmd += ["--config", str(c)]
    cmd += overrides

    log_path = log_dir / f"run_{i:03d}.log"
    with open(log_path, "w") as lf:
        lf.write("CMD: " + " ".join(cmd) + "\n\n")
        lf.flush()
        proc = subprocess.run(cmd, cwd=REPO_ROOT, stdout=lf, stderr=subprocess.STDOUT)
    return i, combo, proc.returncode, log_path


def summarize(base_configs, sweep_id, swept_keys, out_csv):
    """Pull the sweep's runs from MLFlow and write a sorted summary CSV."""
    cfg = load_config([str(REPO_ROOT / "configs" / "default.yaml")] + base_configs, [])
    tracking_uri = resolve_tracking_uri(cfg.mlflow.get("tracking_uri") or None)
    experiment = str(cfg.mlflow.experiment)

    from mlflow import MlflowClient
    client = MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        print(f"Could not find MLFlow experiment {experiment!r}; see run logs.")
        return
    runs = client.search_runs([exp.experiment_id],
                              filter_string=f"tags.sweep_id = '{sweep_id}'")
    rows = []
    for r in runs:
        row = {"run_name": r.info.run_name, "status": r.info.status,
               "run_id": r.info.run_id}
        for k in swept_keys:
            row[k] = r.data.params.get(k, "")
        for m in SUMMARY_METRICS:
            row[m] = r.data.metrics.get(m, "")
        rows.append(row)

    def sort_key(row):
        v = row["val/median_error_m"]
        return (v == "", float(v) if v != "" else 0.0)

    rows.sort(key=sort_key)
    cols = ["run_name", "status"] + swept_keys + SUMMARY_METRICS + ["run_id"]
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== Sweep summary (sorted by val/median_error_m) ===")
    header = f"{'run':<28} {'status':<10}" + "".join(f"{k:>14}" for k in swept_keys) \
        + f"{'med_err_m':>12}{'recall@1':>10}{'within100m':>12}"
    print(header)
    for row in rows:
        line = f"{row['run_name']:<28} {row['status']:<10}"
        line += "".join(f"{str(row[k]):>14}" for k in swept_keys)
        med = row["val/median_error_m"]
        r1 = row["val/recall_top1"]
        w100 = row["val/frac_within_100m"]
        line += f"{float(med):>12.1f}" if med != "" else f"{'':>12}"
        line += f"{float(r1):>10.3f}" if r1 != "" else f"{'':>10}"
        line += f"{float(w100):>12.3f}" if w100 != "" else f"{'':>12}"
        print(line)


def main():
    args = parse_args()
    sweep_path = Path(args.sweep)
    if not sweep_path.is_absolute():
        sweep_path = REPO_ROOT / sweep_path
    sweep_cfg = OmegaConf.load(sweep_path)
    sweep_id = str(sweep_cfg.get("sweep_id") or
                   f"{sweep_path.stem}-{datetime.now():%Y%m%d-%H%M%S}")
    base_configs = [str(c if Path(c).is_absolute() else REPO_ROOT / c)
                    for c in sweep_cfg.get("base_configs", [])]
    combos = build_combos(sweep_cfg)
    swept_keys = sorted(combos[0].keys()) if combos else []
    max_parallel = args.max_parallel or int(sweep_cfg.run.get("max_parallel", 1))

    print(f"Sweep ID     : {sweep_id}")
    print(f"Runs         : {len(combos)} ({sweep_cfg.get('method', 'grid')} search)")
    print(f"Max parallel : {max_parallel}")
    for i, c in enumerate(combos):
        print(f"  [{i:03d}] " + ", ".join(f"{k}={fmt_value(v)}" for k, v in c.items()))
    if args.dry_run:
        return

    log_dir = REPO_ROOT / "sweep_results" / sweep_id
    log_dir.mkdir(parents=True, exist_ok=True)

    results = []
    with ThreadPoolExecutor(max_workers=max_parallel) as pool:
        futures = [pool.submit(run_one, i, combo, sweep_cfg, base_configs, sweep_id, log_dir)
                   for i, combo in enumerate(combos)]
        for fut in futures:
            i, combo, rc, log_path = fut.result()
            status = "OK" if rc == 0 else f"FAILED (rc={rc})"
            print(f"[{i:03d}] {status}  log: {log_path.relative_to(REPO_ROOT)}")
            if rc != 0:
                tail = log_path.read_text().strip().splitlines()[-15:]
                print("\n".join("    " + line for line in tail))
            results.append((i, rc))

    n_fail = sum(1 for _, rc in results if rc != 0)
    print(f"\nSweep finished: {len(results) - n_fail}/{len(results)} runs OK")
    out_csv = log_dir / "summary.csv"
    summarize(base_configs, sweep_id, swept_keys, out_csv)
    print(f"Summary CSV  : {out_csv.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
