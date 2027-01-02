#!/usr/bin/env python3
"""
Preflight for the 1600x162 controlled ablation: workspace-local data-root overlay.

Creates and verifies a gitignored data-root overlay under cache/data-root/ so
that:
  - READ inputs (map/, labels.csv, panoramas_200x81/, panoramas_800x81/) resolve
    via Windows junctions to the live read-only data root
    (C:/Users/nicol/lunar-x-view/train_extracted/train/)
  - the NEW panoramas_1600x162/ output directory is a REAL directory inside
    this workspace (never under C:/Users/nicol/lunar-x-view)

Usage:
    python scripts/preflight_1600x162.py            # create + verify overlay
    python scripts/preflight_1600x162.py --check    # verify only (no creation)
    python scripts/preflight_1600x162.py --print-env # print the env var to set

The overlay is entirely under cache/ (gitignored). Nothing is written to the
live data root. Set LUNAR_XVIEW_DATA_ROOT=<workspace>/cache/data-root (or
data.root in config) to use the overlay for training/eval.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

LIVE_DATA_ROOT = Path("C:/Users/nicol/lunar-x-view")
LIVE_TRAIN_DIR = LIVE_DATA_ROOT / "train_extracted" / "train"
OVERLAY_ROOT = REPO_ROOT / "cache" / "data-root"
OVERLAY_TRAIN_DIR = OVERLAY_ROOT / "train_extracted" / "train"

# Read-only inputs: junctioned from the live root into the overlay.
JUNCTION_INPUTS = ["labels.csv", "map", "panoramas_200x81", "panoramas_800x81"]
# Workspace-local outputs: real directories created inside the overlay.
LOCAL_OUTPUTS = ["panoramas_1600x162"]

# Paths that must NEVER appear as write targets.
FORBIDDEN_WRITE_ROOTS = [LIVE_DATA_ROOT, Path("C:/Users/nicol/Synology")]


def _is_junction(path: Path) -> bool:
    """True if path is a Windows junction or symlink."""
    if not path.exists():
        return False
    try:
        # dir /s shows <JUNCTION> or <SYMLINK> for reparse points
        out = subprocess.run(
            ["cmd", "/c", "dir", "/a:l", str(path.parent)],
            capture_output=True, text=True, timeout=10)
        return path.name in out.stdout and ("<JUNCTION>" in out.stdout or "<SYMLINK>" in out.stdout)
    except Exception:
        return path.is_symlink()


def _create_junction(link: Path, target: Path) -> bool:
    """Create a Windows junction (directory) or symlink (file) at link -> target.

    Falls back to copying small files (< 1 MB) when symlink creation fails
    (e.g. without SeCreateSymbolicLinkPrivilege).
    """
    if link.exists():
        return True
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        if target.is_dir():
            subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)],
                           check=True, capture_output=True, timeout=10)
        else:
            # Try symlink first; fall back to copy for small files
            result = subprocess.run(["cmd", "/c", "mklink", str(link), str(target)],
                                    capture_output=True, timeout=10)
            if result.returncode != 0:
                if target.stat().st_size < 1_000_000:
                    import shutil
                    shutil.copy2(target, link)
                    print(f"  NOTE: symlink failed, copied small file: {link}", flush=True)
                else:
                    raise subprocess.CalledProcessError(result.returncode, result.args)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"  WARNING: could not create link {link} -> {target}: {e}", flush=True)
        return False


def _resolve(path: Path) -> Path:
    """Resolve a path, following junctions/symlinks."""
    try:
        return path.resolve()
    except Exception:
        return path.absolute()


def _is_under(path: Path, root: Path) -> bool:
    """True if path is under root (after resolution)."""
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def create_overlay() -> list[str]:
    """Create the overlay directory structure. Returns list of warnings."""
    warnings = []
    OVERLAY_TRAIN_DIR.mkdir(parents=True, exist_ok=True)

    for name in JUNCTION_INPUTS:
        src = LIVE_TRAIN_DIR / name
        dst = OVERLAY_TRAIN_DIR / name
        if not src.exists():
            warnings.append(f"live input missing: {src}")
            continue
        if dst.exists():
            continue
        if not _create_junction(dst, src):
            warnings.append(f"failed to create junction: {dst} -> {src}")

    for name in LOCAL_OUTPUTS:
        d = OVERLAY_TRAIN_DIR / name
        d.mkdir(parents=True, exist_ok=True)

    return warnings


def verify_overlay() -> tuple[bool, list[str]]:
    """Verify the overlay. Returns (ok, messages)."""
    msgs = []
    ok = True

    # 1. Overlay root exists and is inside the workspace
    if not OVERLAY_ROOT.is_dir():
        msgs.append(f"FAIL: overlay root missing: {OVERLAY_ROOT}")
        return False, msgs
    if not _is_under(OVERLAY_ROOT, REPO_ROOT):
        msgs.append(f"FAIL: overlay root not under workspace: {OVERLAY_ROOT}")
        ok = False
    else:
        msgs.append(f"OK: overlay root workspace-local: {OVERLAY_ROOT}")

    # 2. Every read input exists in the overlay and is accessible.
    #    (May be a junction, symlink, hard link, or copy — all are read-only
    #    from the training perspective. The critical isolation property is
    #    checked in step 3 for OUTPUT directories.)
    for name in JUNCTION_INPUTS:
        link = OVERLAY_TRAIN_DIR / name
        live = LIVE_TRAIN_DIR / name
        if not link.exists():
            msgs.append(f"FAIL: overlay input missing: {link}")
            ok = False
            continue
        if not live.exists():
            msgs.append(f"FAIL: live input missing: {live}")
            ok = False
            continue
        resolved = _resolve(link)
        if _is_under(resolved, LIVE_DATA_ROOT):
            msgs.append(f"OK: {name} -> {resolved} (junction/symlink to live root)")
        elif link.is_file() and live.is_file() and \
                link.stat().st_size == live.stat().st_size:
            msgs.append(f"OK: {name} accessible (hard link or copy, size matches live)")
        elif link.is_dir() and live.is_dir():
            msgs.append(f"OK: {name} accessible (directory, same name)")
        else:
            msgs.append(f"FAIL: {name} accessible but does not match live: {resolved}")
            ok = False

    # 3. Every output dir is a REAL directory inside the workspace (not a link)
    for name in LOCAL_OUTPUTS:
        d = OVERLAY_TRAIN_DIR / name
        if not d.is_dir():
            msgs.append(f"FAIL: output dir missing: {d}")
            ok = False
            continue
        resolved = _resolve(d)
        if not _is_under(resolved, REPO_ROOT):
            msgs.append(f"FAIL: output dir escapes workspace: {resolved}")
            ok = False
            continue
        for forbidden in FORBIDDEN_WRITE_ROOTS:
            if _is_under(resolved, forbidden):
                msgs.append(f"FAIL: output dir under forbidden root {forbidden}: {resolved}")
                ok = False
                break
        else:
            is_link = _is_junction(d)
            if is_link:
                msgs.append(f"FAIL: output dir is a junction/symlink (must be real): {d}")
                ok = False
            else:
                msgs.append(f"OK: {name} is workspace-local real dir: {resolved}")

    # 4. resolve_data_root with the overlay set resolves to the overlay
    os.environ["LUNAR_XVIEW_DATA_ROOT"] = str(OVERLAY_ROOT)
    try:
        from config import find_train_dir, resolve_data_root
        root = resolve_data_root(None)
        train_dir = find_train_dir(root)
        if _is_under(train_dir, REPO_ROOT):
            msgs.append(f"OK: resolve_data_root -> {root} (workspace-local)")
        else:
            msgs.append(f"FAIL: resolve_data_root escaped workspace: {root}")
            ok = False
        # Verify the pano dirs resolve correctly through the overlay
        for name in JUNCTION_INPUTS + LOCAL_OUTPUTS:
            p = train_dir / name
            if not p.exists():
                msgs.append(f"FAIL: {name} not accessible via overlay train_dir")
                ok = False
    except Exception as e:
        msgs.append(f"FAIL: resolve_data_root error: {e}")
        ok = False
    finally:
        os.environ.pop("LUNAR_XVIEW_DATA_ROOT", None)

    return ok, msgs


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true",
                    help="verify only; do not create anything")
    ap.add_argument("--print-env", action="store_true",
                    help="print the LUNAR_XVIEW_DATA_ROOT value to use")
    args = ap.parse_args()

    if args.print_env:
        print(f"set LUNAR_XVIEW_DATA_ROOT={OVERLAY_ROOT}")
        print(f"or:  data.root={OVERLAY_ROOT}")
        return

    if not args.check:
        print(f"Creating overlay at {OVERLAY_ROOT} ...", flush=True)
        warnings = create_overlay()
        for w in warnings:
            print(f"  {w}", flush=True)

    print(f"\nVerifying overlay at {OVERLAY_ROOT} ...", flush=True)
    ok, msgs = verify_overlay()
    for m in msgs:
        print(f"  {m}", flush=True)

    if ok:
        print("\nPREFLIGHT OK — overlay is workspace-local and all inputs resolve.", flush=True)
        print(f"To use: set LUNAR_XVIEW_DATA_ROOT={OVERLAY_ROOT}", flush=True)
        sys.exit(0)
    else:
        print("\nPREFLIGHT FAILED — see messages above.", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
