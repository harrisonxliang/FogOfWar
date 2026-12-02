#!/usr/bin/env python3
"""A/B a candidate bot (current working tree) against a FROZEN reference commit,
both with the capmark model, by game result over both colors. The honest
strength instrument: baseline saturates (we always win), self-play of identical
bots reads 0.5, so we measure the candidate vs a fixed reference binary.

    .venv/Scripts/python bot/ab.py --ref HEAD --games 12 [--cfg lam=0.3 ...]

The reference's C++ kernel is built from `--ref` and loaded via FOW_DLL in a
wrapper process; the reference's Python is the committed version is NOT restored
(only the C++ kernel differs between most experiments). For pure-eval/C++
experiments that is exactly the A/B. For Python-planner experiments, pass
--ref-worktree to check out the ref into a temp worktree (heavier).
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
PY = sys.executable
BELIEF = 'belief/B_capmark_int8.onnx'


def gxx():
    found = shutil.which('g++')
    if found:
        return found
    return glob.glob(os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Microsoft',
                     'WinGet', 'Packages', 'BrechtSanders.WinLibs*', 'mingw64',
                     'bin', 'g++.exe'))[0]


def build_ref_dll(ref):
    src = subprocess.run(['git', 'show', f'{ref}:tracker/cpp/fowtrack.cpp'],
                         capture_output=True, text=True, cwd=ROOT).stdout
    cpp = ROOT / 'tracker' / 'cpp' / '_ref.cpp'
    cpp.write_text(src, encoding='utf-8')
    dll = ROOT / 'tracker' / 'cpp' / '_ref.dll'
    subprocess.run([gxx(), '-O3', '-funroll-loops', '-std=c++17', '-static',
                    '-static-libgcc', '-static-libstdc++', '-shared', '-o',
                    str(dll), str(cpp)], check=True)
    return cpp, dll


def ref_wrapper(dll, method):
    w = ROOT / 'tracker' / 'cpp' / '_refbot.py'
    w.write_text(
        "import os, sys, runpy\n"
        f"os.environ['FOW_DLL'] = r'{dll}'\n"
        f"sys.argv = ['bot/entry.py', '--method', '{method}', '--belief', '{BELIEF}']\n"
        "runpy.run_path('bot/entry.py', run_name='__main__')\n", encoding='utf-8')
    return [PY, str(w)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ref', default='HEAD', help='git ref for the reference bot')
    p.add_argument('--games', type=int, default=12, help='per color')
    p.add_argument('--method', default='A')
    p.add_argument('--cfg', action='append', default=[], help='candidate --cfg overrides')
    p.add_argument('--base-time', type=float, default=45.0)
    p.add_argument('--increment', type=float, default=1.0)
    args = p.parse_args()

    from bot.local_match import run_local_match
    cpp, dll = build_ref_dll(args.ref)
    ref = ref_wrapper(dll, args.method)
    cand = [PY, 'bot/entry.py', '--method', args.method, '--belief', BELIEF]
    for c in args.cfg:
        cand += ['--cfg', c]
    print(f'candidate {args.cfg or "(tree)"} vs ref {args.ref}, '
          f'{args.games}x2 games...', flush=True)
    cw = cl = cd = 0
    try:
        for white, black, cand_white in ((cand, ref, True), (ref, cand, False)):
            for g in range(args.games):
                r = run_local_match(white, black, base=args.base_time,
                                    increment=args.increment, arena_timing=True)
                res = r['result']
                won = (res == '1-0') == cand_white
                lost = (res == '0-1') == cand_white
                if res == '1/2-1/2':
                    cd += 1
                elif won:
                    cw += 1
                else:
                    cl += 1
    finally:
        for f in (cpp, dll, ROOT / 'tracker' / 'cpp' / '_refbot.py'):
            try:
                f.unlink()
            except Exception:
                pass
    tot = cw + cl + cd
    print(f'candidate: W{cw} L{cl} D{cd}  score={ (cw + 0.5 * cd) / tot:.3f}  '
          f'(>0.5 = stronger than {args.ref})', flush=True)


if __name__ == '__main__':
    main()
