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
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent.parent
TOP_FILES = ['referee.py', 'uniform_random.py']
PACKAGES = ['bot', 'boardeval', 'boardgen', 'tracker', 'belief']
SKIP_PREFIXES = ('test_', 'check_')  # tests/harnesses don't ship
# Corpus tooling that is not imported by the bot and carries the arena's private base URL
# (Dec 7 packaging audit): never ship it.
SKIP_FILES = {'download.py', 'filter_strong.py'}


SCRIPTS = ('run.sh', 'build.sh')


def stage(dest: Path, checkpoint: Path) -> list[Path]:
    dest.mkdir(parents=True)
    for script in SCRIPTS:
        shutil.copy(ROOT / 'arena' / script, dest / script)
    # Compiled tracker: ship the SOURCE only; build.sh compiles it on the arena
    # (a Windows .dll would be useless on Linux).
    (dest / 'tracker' / 'cpp').mkdir(parents=True)
    shutil.copy(ROOT / 'tracker' / 'cpp' / 'fowtrack.cpp', dest / 'tracker' / 'cpp' / 'fowtrack.cpp')
    # Belief model: likelihood weighting needs the ONNX file (ONNX Runtime is
    # in the arena image). Staged at its REPO-relative path and ALWAYS at the
    # v1 default path too, so entry.py's default --belief resolves no matter
    # which checkpoint ships (packaging audit Dec 3: a path mismatch would
    # fail open to uniform weighting and the old handshake couldn't tell).
    source = ROOT / checkpoint
    if not source.exists():
        raise SystemExit(f'checkpoint not found: {source}')
    default_path = dest / 'checkpoints' / 'v1' / 'belief.onnx'
    default_path.parent.mkdir(parents=True)
    shutil.copy(source, default_path)
    for name in TOP_FILES:
        shutil.copy(ROOT / name, dest / name)
    # Opening position-frequency prior (Dec 3, bot/opening_prior.py): data file
    # built by belief/build_opening_prior.py. Missing -> the bot fails open.
    prior = ROOT / 'belief' / 'opening_prior.npz'
    if prior.exists():
        (dest / 'belief').mkdir(parents=True, exist_ok=True)
        shutil.copy(prior, dest / 'belief' / 'opening_prior.npz')
    else:
        print('WARNING: belief/opening_prior.npz missing - opening prior will be OFF', file=sys.stderr)
    # Dec 8: observation-keyed opening book (bot/opening_book.py; fails open to the one-move book if absent)
    book = ROOT / 'belief' / 'opening_book.json'
    if book.exists():
        shutil.copy(book, dest / 'belief' / 'opening_book.json')
    else:
        print('WARNING: belief/opening_book.json missing - deep book falls back to one-move', file=sys.stderr)
    # Stockfish (Dec 3): the official Linux x86-64 universal binary (runtime
    # CPU dispatch) ships at stockfish/stockfish; bot/sf_search.py finds it
    # there first. Missing locally -> we still build, loudly: the bot fails
    # open to the C++ kernel, but that is a much weaker bot.
    engine = ROOT / 'third_party' / 'stockfish' / 'linux' / 'stockfish'
    if engine.exists():
        (dest / 'stockfish').mkdir()
        shutil.copy(engine, dest / 'stockfish' / 'stockfish')
    else:
        print('WARNING: third_party/stockfish/linux/stockfish missing — '
              'shipping WITHOUT Stockfish', file=sys.stderr)
    for package in PACKAGES:
        (dest / package).mkdir(exist_ok=True)
        for src in sorted((ROOT / package).glob('*.py')):
            if src.name.startswith(SKIP_PREFIXES) or src.name in SKIP_FILES:
                continue
            shutil.copy(src, dest / package / src.name)
        init = dest / package / '__init__.py'
        if not init.exists():
            init.write_text('')
    # Unix line endings for the shell scripts (the arena runs them with bash).
    for script in SCRIPTS:
        path = dest / script
        path.write_bytes(path.read_bytes().replace(b'\r\n', b'\n'))
    return sorted(p for p in dest.rglob('*') if p.is_file())


def handshake(dest: Path, checkpoint: Path) -> None:
    """Start the staged bot, send the header, expect 'ready' within 15 s."""
    # The staged tree carries the LINUX engine; for the local handshake point
    # the bot at the dev-tree binary for this OS so the engine path is proven.
    local = ROOT / 'third_party' / 'stockfish' / ('win/stockfish.exe' if os.name == 'nt'
                                                  else 'linux/stockfish')
    sf_arg = ['--stockfish', str(local)] if local.exists() else []
    proc = subprocess.Popen([sys.executable, '-u', 'bot/entry.py', '--method', 'A'] + sf_arg,
                            cwd=dest, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    try:
        out, err = proc.communicate('fow\nw 180 2\n', timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        raise SystemExit('staged bot did not answer ready within 15 s')
    if out.strip().splitlines()[:1] != ['ready']:
        raise SystemExit(f'staged bot handshake failed: stdout={out!r} stderr={err[-2000:]}')
    # Fail-open subsystems MUST prove they are live — a mis-pathed model or
    # broken import still answers 'ready' (packaging audit Dec 3).
    if '[bot] belief weighting: ON' not in err:
        raise SystemExit(f'staged bot booted WITHOUT belief weighting: {err[-2000:]}')
    # Dec 9: the backend must match the checkpoint we staged. v15-v18 were built
    # with the default checkpoint (checkpoints/v1/belief.onnx = the Nov 23 planes
    # model) and shipped it in place of capmark; 'ON' alone could not tell.
    want = 'CapmarkWeighter' if 'capmark' in checkpoint.name.lower() else 'BeliefWeighter'
    if f'belief weighting: ON ({want},' not in err:
        raise SystemExit(f'staged bot loaded the wrong belief backend (want {want}): {err[-2000:]}')
    if '[bot] tracker:' not in err:
        raise SystemExit(f'staged bot booted WITHOUT a tracker banner: {err[-2000:]}')
    if (dest / 'stockfish').exists() and '[bot] eval: stockfish' not in err:
        raise SystemExit(f'staged bot booted WITHOUT Stockfish: {err[-2000:]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'dist' / 'fow_submission.zip')
    parser.add_argument('--checkpoint', type=Path,
                        default=Path('belief/B_capmark_int8.onnx'),
                        help='ONNX belief model to ship (staged at the v1 '
                             'default path regardless, so entry.py finds it)')
    args = parser.parse_args()
    # Stage outside the repo: OneDrive can lock files in a synced staging dir.
    with tempfile.TemporaryDirectory(prefix='fow_stage_') as tmp:
        staging = Path(tmp) / 'submission'
        files = stage(staging, args.checkpoint)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.out, 'w', zipfile.ZIP_DEFLATED) as zf:
            for path in files:
                info = zipfile.ZipInfo.from_file(path, path.relative_to(staging).as_posix())
                if path.name in SCRIPTS or path.parent.name == 'stockfish':
                    info.external_attr = 0o755 << 16
                with open(path, 'rb') as fh:
                    zf.writestr(info, fh.read(), zipfile.ZIP_DEFLATED)
        handshake(staging, args.checkpoint)  # after zipping, so its __pycache__ isn't shipped
    import hashlib
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    size = args.out.stat().st_size
    if size > 128 * 1024 * 1024:
        raise SystemExit(f'ZIP is {size / 2**20:.1f} MiB > the arena 128 MiB limit')
    print(f'{args.out} — {len(files)} files, {size / 2**20:.1f} MiB; handshake ok')
    print(f'SHA-256 {digest}')
    print('  ^ this must match the arena submit page after upload, or the '
          'wrong ZIP is live')


if __name__ == '__main__':
    main()
