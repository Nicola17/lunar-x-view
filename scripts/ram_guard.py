#!/usr/bin/env python3
"""
Enforceable free-RAM guard wrapper for memory-constrained training/cache runs.

Wraps any child command with a hard free-RAM gate:
  - LAUNCH gate:  refuses to start the child unless free RAM >= --min-launch-gb (default 6 GiB)
  - STOP  guard:  polls free RAM while the child runs; terminates the child
                  (and its process tree) if free RAM drops below --min-stop-gb (default 3 GiB)

This replaces manual PowerShell comments with an enforceable, testable guard.
Every later full-training and cache-build command MUST be launched through
this wrapper (see docs/newmodel-1600x162-execution.md §6/§7).

Usage:
    python scripts/ram_guard.py -- <child command...>
    python scripts/ram_guard.py --min-launch-gb 6 --min-stop-gb 3 --poll-interval-s 5 -- \
        python scripts/train.py --config configs/newmodel_resnet18_infonce_1600x162.yaml \
        data.num_workers=0

Free RAM is read from the OS:
  - Windows: Get-CimInstance Win32_OperatingSystem .FreePhysicalMemory (KiB)
  - Linux:   /proc/meminfo MemAvailable (kB)
  - macOS:   vm_stat + sysctl (approximation)

Process isolation:
  - POSIX: child launched with start_new_session=True (leads its own process
    group, PGID == child PID). Termination signals ONLY that group via
    os.killpg(proc.pid, ...) — never the parent's group.
  - Windows: taskkill /F /T /PID <child_pid> kills only the child's tree.

The guard itself is tiny (<50 MB RSS). Exit codes:
  0  = child completed successfully
  2  = launch gate failed (insufficient free RAM at launch)
  3  = stop guard tripped (free RAM dropped below threshold; child terminated)
  <n> = child's own exit code (propagated)
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Free-RAM reading (platform-specific)
# ---------------------------------------------------------------------------

def read_free_ram_bytes() -> int:
    """Return free/available RAM in bytes across platforms."""
    if sys.platform == "win32":
        return _read_free_ram_windows()
    elif sys.platform == "darwin":
        return _read_free_ram_macos()
    else:
        return _read_free_ram_linux()


def _read_free_ram_windows() -> int:
    """Free physical memory on Windows via CIM (returns bytes)."""
    import json
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"],
        capture_output=True, text=True, timeout=15)
    if out.returncode != 0:
        raise RuntimeError(f"Failed to read free RAM: {out.stderr}")
    kib = int(out.stdout.strip())
    return kib * 1024


def _read_free_ram_linux() -> int:
    """Available memory on Linux from /proc/meminfo (returns bytes)."""
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return kb * 1024
    raise RuntimeError("MemAvailable not found in /proc/meminfo")


def _read_free_ram_macos() -> int:
    """Approximate free memory on macOS (returns bytes)."""
    out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10)
    free_pages = 0
    for line in out.stdout.splitlines():
        if line.startswith("Pages free:"):
            free_pages += int(line.split(":")[1].strip().rstrip("."))
        elif line.startswith("Pages inactive:"):
            free_pages += int(line.split(":")[1].strip().rstrip("."))
        elif line.startswith("Pages speculative:"):
            free_pages += int(line.split(":")[1].strip().rstrip("."))
    page_size = int(subprocess.run(
        ["sysctl", "-n", "hw.pagesize"],
        capture_output=True, text=True, timeout=5).stdout.strip())
    return free_pages * page_size


# ---------------------------------------------------------------------------
# Child process management with tree termination
# ---------------------------------------------------------------------------

def _terminate_tree(proc: subprocess.Popen) -> None:
    """Terminate a process and its children, safely on every platform.

    POSIX: the child was launched with start_new_session=True, so it leads its
    own process group (PGID == child PID). We signal ONLY that group via
    os.killpg(proc.pid, ...) — never the parent's group. This prevents the
    guard (and the invoking shell / Orca coordinator) from being killed.

    Windows: taskkill /F /T /PID <child_pid> kills only the tree rooted at the
    child PID; the parent is untouched.
    """
    if sys.platform == "win32":
        # taskkill /T kills the tree; /F forces. Targets only the child's tree.
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       capture_output=True, timeout=10)
    else:
        # POSIX: child leads its own process group (start_new_session=True at
        # launch), so PGID == proc.pid. Signal ONLY that group.
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


# ---------------------------------------------------------------------------
# Guard logic (pure functions — directly unit-testable)
# ---------------------------------------------------------------------------

def check_launch_gate(free_bytes: int, min_launch_bytes: int) -> tuple[bool, str]:
    """Return (ok, message) for the launch gate."""
    free_gb = free_bytes / (1024 ** 3)
    min_gb = min_launch_bytes / (1024 ** 3)
    if free_bytes >= min_launch_bytes:
        return True, f"LAUNCH OK: free RAM {free_gb:.2f} GiB >= {min_gb:.2f} GiB required"
    return False, (f"LAUNCH BLOCKED: free RAM {free_gb:.2f} GiB < {min_gb:.2f} GiB "
                   f"required. Free RAM or amend the gate before launching.")


def check_stop_guard(free_bytes: int, min_stop_bytes: int) -> tuple[bool, str]:
    """Return (ok, message) for the stop guard. ok=False means 'terminate child'."""
    free_gb = free_bytes / (1024 ** 3)
    min_gb = min_stop_bytes / (1024 ** 3)
    if free_bytes >= min_stop_bytes:
        return True, f"free RAM {free_gb:.2f} GiB >= {min_gb:.2f} GiB stop line"
    return False, (f"STOP GUARD TRIPPED: free RAM {free_gb:.2f} GiB < {min_gb:.2f} GiB "
                   f"stop line. Terminating child.")


def resolve_thresholds(min_launch_gb: float, min_stop_gb: float) -> tuple[int, int]:
    """Convert GiB floats to bytes; validate ordering."""
    launch_b = int(min_launch_gb * (1024 ** 3))
    stop_b = int(min_stop_gb * (1024 ** 3))
    if stop_b >= launch_b:
        raise ValueError(
            f"min-stop-gb ({min_stop_gb}) must be < min-launch-gb ({min_launch_gb})")
    if min_stop_gb <= 0:
        raise ValueError("min-stop-gb must be > 0")
    return launch_b, stop_b


# ---------------------------------------------------------------------------
# Main guard loop
# ---------------------------------------------------------------------------

def run_guarded(child_argv: list[str], min_launch_bytes: int, min_stop_bytes: int,
                poll_interval_s: float, free_ram_fn=read_free_ram_bytes) -> int:
    """
    Launch child under the RAM guard. Returns the exit code.

    free_ram_fn is injectable for testing (simulated memory pressure).
    """
    # --- Launch gate ---
    free = free_ram_fn()
    ok, msg = check_launch_gate(free, min_launch_bytes)
    print(f"[ram_guard] {msg}", flush=True)
    if not ok:
        return 2

    print(f"[ram_guard] launching: {' '.join(child_argv)}", flush=True)
    # POSIX: start_new_session=True makes the child a process-group leader
    # (PGID == child PID), so _terminate_tree can safely signal ONLY the
    # child's group via os.killpg(proc.pid, ...) without touching the
    # parent's group (which would kill ram_guard itself and the invoking
    # shell / Orca coordinator).
    # Windows: no creation flags needed; taskkill /F /T /PID targets only
    # the child's tree.
    popen_kwargs = {}
    if sys.platform != "win32":
        popen_kwargs["start_new_session"] = True
    proc = subprocess.Popen(child_argv, **popen_kwargs)

    # --- Stop guard polling loop ---
    tripped = False
    while proc.poll() is None:
        time.sleep(poll_interval_s)
        if proc.poll() is not None:
            break
        try:
            free = free_ram_fn()
        except Exception as e:
            print(f"[ram_guard] WARNING: failed to read free RAM: {e}", flush=True)
            continue
        ok, msg = check_stop_guard(free, min_stop_bytes)
        if not ok:
            print(f"[ram_guard] {msg}", flush=True)
            tripped = True
            _terminate_tree(proc)
            break

    rc = proc.wait()
    if tripped:
        print(f"[ram_guard] child terminated by stop guard (was rc={rc})", flush=True)
        return 3
    print(f"[ram_guard] child exited with code {rc}", flush=True)
    return rc


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--min-launch-gb", type=float, default=6.0,
                   help="minimum free RAM (GiB) required to launch the child (default: 6)")
    p.add_argument("--min-stop-gb", type=float, default=3.0,
                   help="free RAM (GiB) below which the child is terminated (default: 3)")
    p.add_argument("--poll-interval-s", type=float, default=5.0,
                   help="seconds between free-RAM polls while child runs (default: 5)")
    p.add_argument("child", nargs=argparse.REMAINDER,
                   help="child command after '--'")
    args = p.parse_args(argv)
    # Strip leading '--' from REMAINDER
    if args.child and args.child[0] == "--":
        args.child = args.child[1:]
    if not args.child:
        p.error("no child command given (use -- <command...>)")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        launch_b, stop_b = resolve_thresholds(args.min_launch_gb, args.min_stop_gb)
    except ValueError as e:
        print(f"[ram_guard] ERROR: {e}", flush=True)
        return 2
    return run_guarded(args.child, launch_b, stop_b, args.poll_interval_s)


if __name__ == "__main__":
    sys.exit(main())
