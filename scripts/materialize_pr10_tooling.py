#!/usr/bin/env python3
"""
Materialize the PR #10 confirmation tooling into gitignored cache/pr10/.

The seed-123 spatial-holdout confirmation protocol (docs/newmodel-1600x162-execution.md
§6 Gate 4) depends on tooling from origin/Nicola17/alternative-approaches (PR #10):
  - prototypes/extract_frozen.py     — CPU frozen-embedding extraction with --confirmation-seed
  - prototypes/readout_optimizer.py  — chunked top-K + read-out families + official penalty

These files are NOT on this branch. They are materialized reproducibly via
`git show` into the gitignored cache/pr10/ directory — the same approach used
for the executed 800x81 confirmation (docs/newmodel-ema-confirmation-results.md
Part A). No branch operation is performed; the live checkout is not touched.

Additionally, this branch's scripts/readout_baselines.py (the baseline-only
read-out wrapper validated against the exp5 re-baseline) is copied alongside.

Usage (from the workspace root):
    python scripts/materialize_pr10_tooling.py              # materialize into cache/pr10/
    python scripts/materialize_pr10_tooling.py --check      # verify already materialized
    python scripts/materialize_pr10_tooling.py --print-commands  # print the raw git-show commands

After materialization, the Gate-4 confirmation protocol is:
    cache/pr10/extract_frozen.py --checkpoint <best.ckpt> --confirmation-seed 123 ...
    cache/pr10/readout_baselines.py --npz <confirmation.npz> --split <label> --out <json>
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PR10_REF = "origin/Nicola17/alternative-approaches"
PR10_FILES = {
    "prototypes/extract_frozen.py": "extract_frozen.py",
    "prototypes/readout_optimizer.py": "readout_optimizer.py",
}
# This branch's own baseline read-out wrapper (committed at scripts/readout_baselines.py)
LOCAL_FILES = {
    "scripts/readout_baselines.py": "readout_baselines.py",
}
OUTPUT_DIR = REPO_ROOT / "cache" / "pr10"


def git_show(ref: str, path: str) -> bytes:
    """Read a file from a git ref without checking out the branch."""
    result = subprocess.run(
        ["git", "show", f"{ref}:{path}"],
        capture_output=True, cwd=REPO_ROOT, timeout=30)
    if result.returncode != 0:
        raise RuntimeError(
            f"git show {ref}:{path} failed: {result.stderr.decode(errors='replace')}")
    return result.stdout


def materialize(output_dir: Path = OUTPUT_DIR, check_only: bool = False) -> tuple[bool, list[str]]:
    """Materialize (or verify) the PR #10 tooling. Returns (ok, messages)."""
    msgs = []
    ok = True

    if not check_only:
        output_dir.mkdir(parents=True, exist_ok=True)

    all_files = {**PR10_FILES, **LOCAL_FILES}
    for src_path, dst_name in all_files.items():
        dst = output_dir / dst_name
        if src_path in PR10_FILES:
            # From a remote ref via git show
            try:
                content = git_show(PR10_REF, src_path)
            except RuntimeError as e:
                msgs.append(f"FAIL: {e}")
                ok = False
                continue
            if check_only:
                if not dst.exists():
                    msgs.append(f"FAIL: {dst} not materialized (run without --check)")
                    ok = False
                elif dst.read_bytes() != content:
                    msgs.append(f"FAIL: {dst} differs from {PR10_REF}:{src_path}")
                    ok = False
                else:
                    msgs.append(f"OK: {dst} matches {PR10_REF}:{src_path}")
            else:
                dst.write_bytes(content)
                msgs.append(f"OK: materialized {dst} from {PR10_REF}:{src_path} "
                            f"({len(content)} bytes)")
        else:
            # Local file from this branch
            src = REPO_ROOT / src_path
            if not src.exists():
                msgs.append(f"FAIL: local file missing: {src}")
                ok = False
                continue
            if check_only:
                if not dst.exists():
                    msgs.append(f"FAIL: {dst} not materialized")
                    ok = False
                elif dst.read_bytes() != src.read_bytes():
                    msgs.append(f"FAIL: {dst} differs from {src}")
                    ok = False
                else:
                    msgs.append(f"OK: {dst} matches {src}")
            else:
                shutil.copy2(src, dst)
                msgs.append(f"OK: copied {dst} from {src}")

    return ok, msgs


def print_commands():
    """Print the equivalent raw git-show / copy commands for documentation."""
    print("# PR #10 tooling materialization (from workspace root):")
    print(f"mkdir -p cache/pr10")
    for src_path, dst_name in PR10_FILES.items():
        print(f"git show {PR10_REF}:{src_path} > cache/pr10/{dst_name}")
    for src_path, dst_name in LOCAL_FILES.items():
        print(f"copy {src_path} cache/pr10/{dst_name}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true",
                    help="verify already-materialized files match their sources")
    ap.add_argument("--print-commands", action="store_true",
                    help="print the raw git-show commands instead of executing")
    args = ap.parse_args()

    if args.print_commands:
        print_commands()
        return

    ok, msgs = materialize(check_only=args.check)
    for m in msgs:
        print(f"  {m}", flush=True)
    if ok:
        print(f"\n{'VERIFY OK' if args.check else 'MATERIALIZE OK'} — PR #10 tooling ready at {OUTPUT_DIR}",
              flush=True)
        sys.exit(0)
    else:
        print("\nFAILED — see messages above.", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
