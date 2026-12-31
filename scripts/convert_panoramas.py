#!/usr/bin/env python3
"""
Convert Lunar X-view panoramas to the max200-aniso resolution (200x81).

The pick from notebooks/04_resolution_previews.ipynb: cap the longest side
at 200 px while preserving the 20:5 (4:1) x:y anisotropy, which maps
6965x706 -> 200x81, using BOX (area-average) resampling.

Filenames are preserved, so labels.csv keeps mapping 1:1 to the converted
images. Writes are atomic (temp file + rename), so an interrupted run never
leaves partial PNGs; existing outputs are validated before skipping, so a
re-run self-heals any corrupt files (use --force to reconvert everything).

Example (training data one level above the repo):

    python scripts/convert_panoramas.py \
        --input  ../train_extracted/train/panoramas \
        --output ../train_extracted/train/panoramas_200x81 \
        --workers 8
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

from PIL import Image

RESAMPLING = {
    'box': Image.Resampling.BOX,
    'bilinear': Image.Resampling.BILINEAR,
    'lanczos': Image.Resampling.LANCZOS,
}


def target_size(width, height, max_dim, aniso):
    """Longest side capped at max_dim; x:y reduction ratio = aniso (4 = 20:5).

    6965x706 with max_dim=200, aniso=4 -> fx=34.825, fy=8.706 -> 200x81.
    The epsilon guards against float floor (6965/(6965/200) == 199.999...).
    """
    fx = max(width, height) / max_dim
    fy = fx / aniso
    return (max(1, int(width / fx + 1e-6)), max(1, int(height / fy + 1e-6)))


def is_valid(dst, size):
    """True if dst exists and is a readable PNG of the expected size/mode."""
    try:
        with Image.open(dst) as im:
            im.verify()
        with Image.open(dst) as im:
            return im.size == size and im.mode == 'L'
    except Exception:  # noqa: BLE001 - any failure means "not valid"
        return False


def convert_one(job):
    src, dst, size, resample_name, force = job
    dst = Path(dst)
    if not force and is_valid(dst, size):
        return ('skip', src)
    try:
        with Image.open(src) as img:
            out = img.convert('L').resize(size, RESAMPLING[resample_name])
        tmp = dst.with_name(dst.name + '.tmp')   # not matched by *.png globs
        out.save(tmp, format='PNG')
        os.replace(tmp, dst)                     # atomic: no partial PNGs on kill
        return ('ok', src)
    except Exception as e:  # noqa: BLE001 - report and continue
        return ('error', f'{src}: {e}')


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', type=Path, required=True, help='dir with full-res panorama PNGs')
    ap.add_argument('--output', type=Path, required=True, help='dir for converted PNGs')
    ap.add_argument('--max-dim', type=int, default=200, help='cap on the longest side (default 200)')
    ap.add_argument('--aniso', type=float, default=4.0,
                    help='x:y reduction ratio; 4 preserves the 20:5 pick (default 4)')
    ap.add_argument('--resample', choices=sorted(RESAMPLING), default='box')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--force', action='store_true', help='overwrite existing outputs')
    args = ap.parse_args()

    files = sorted(args.input.glob('*.png'))
    if not files:
        sys.exit(f'no PNGs found in {args.input}')
    args.output.mkdir(parents=True, exist_ok=True)

    with Image.open(files[0]) as im:
        size = target_size(im.width, im.height, args.max_dim, args.aniso)
    print(f'{len(files)} files: {args.input} -> {args.output}', flush=True)
    print(f'target {size[0]}x{size[1]} (max-dim {args.max_dim}, aniso {args.aniso}:1), '
          f'resample={args.resample}, workers={args.workers}', flush=True)

    jobs = [(str(f), str(args.output / f.name), size, args.resample, args.force) for f in files]
    t0 = time.time()
    counts = {'ok': 0, 'skip': 0, 'error': 0}
    errors = []
    with Pool(args.workers) as pool:
        for i, (status, name) in enumerate(pool.imap_unordered(convert_one, jobs, chunksize=16), 1):
            counts[status] += 1
            if status == 'error':
                errors.append(name)
            if i % 1000 == 0 or i == len(jobs):
                print(f'  {i}/{len(jobs)}  {time.time() - t0:.0f}s elapsed  '
                      f'(ok={counts["ok"]} skip={counts["skip"]} err={counts["error"]})', flush=True)
    print(f'done in {time.time() - t0:.0f}s: {counts}', flush=True)
    if errors:
        print('first errors:', *errors[:10], sep='\n  ')
        sys.exit(1)


if __name__ == '__main__':
    main()
