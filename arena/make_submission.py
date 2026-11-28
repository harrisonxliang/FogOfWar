#!/usr/bin/env python3
"""Build the arena submission ZIP (P2: arena build).

Copies only what the bot imports — run.sh at the ZIP root, the referee rules
module, the starter's ObservationTracker, and the bot/boardeval/boardgen/
tracker packages (Python sources only; no data, checkpoints, venv or tests) —
then verifies the staged tree imports and answers the protocol handshake with
the local interpreter.

    .venv/Scripts/python arena/make_submission.py            # -> dist/fow_submission.zip
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent.parent
TOP_FILES = ['referee.py', 'uniform_random.py']
PACKAGES = ['bot', 'boardeval', 'boardgen', 'tracker']
SKIP_PREFIXES = ('test_', 'check_')  # tests/harnesses don't ship


def stage(dest: Path) -> list[Path]:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    shutil.copy(ROOT / 'arena' / 'run.sh', dest / 'run.sh')
    for name in TOP_FILES:
        shutil.copy(ROOT / name, dest / name)
    for package in PACKAGES:
        (dest / package).mkdir()
        for src in sorted((ROOT / package).glob('*.py')):
            if src.name.startswith(SKIP_PREFIXES):
                continue
            shutil.copy(src, dest / package / src.name)
        init = dest / package / '__init__.py'
        if not init.exists():
            init.write_text('')
    # Unix line endings for the shell script (the arena runs it with bash).
    run = dest / 'run.sh'
    run.write_bytes(run.read_bytes().replace(b'\r\n', b'\n'))
    return sorted(p for p in dest.rglob('*') if p.is_file())


def handshake(dest: Path) -> None:
    """Start the staged bot, send the header, expect 'ready' within 15 s."""
    proc = subprocess.Popen([sys.executable, '-u', 'bot/entry.py', '--method', 'A'],
                            cwd=dest, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    try:
        out, err = proc.communicate('fow\nw 180 2\n', timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        raise SystemExit('staged bot did not answer ready within 15 s')
    if out.strip().splitlines()[:1] != ['ready']:
        raise SystemExit(f'staged bot handshake failed: stdout={out!r} stderr={err[-2000:]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'dist' / 'fow_submission.zip')
    args = parser.parse_args()
    staging = args.out.parent / 'staging'
    files = stage(staging)
    handshake(staging)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.out, 'w', zipfile.ZIP_DEFLATED) as zf:
        for path in files:
            info = zipfile.ZipInfo.from_file(path, path.relative_to(staging).as_posix())
            if path.name == 'run.sh':
                info.external_attr = 0o755 << 16
            with open(path, 'rb') as fh:
                zf.writestr(info, fh.read(), zipfile.ZIP_DEFLATED)
    size = args.out.stat().st_size
    print(f'{args.out} — {len(files)} files, {size / 1024:.0f} KiB; handshake ok')


if __name__ == '__main__':
    main()
