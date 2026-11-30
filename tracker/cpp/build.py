#!/usr/bin/env python3
"""Compile fowtrack.cpp into a shared library next to this file.

    python tracker/cpp/build.py            # -> fowtrack.dll (Windows) / libfowtrack.so

Finds g++ on PATH, or the WinLibs MinGW-w64 install winget puts under
%LOCALAPPDATA%\\Microsoft\\WinGet\\Packages. The arena build runs the same
command through arena/build.sh with its g++ 12 (C++17).
"""
from __future__ import annotations

import glob
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'fowtrack.cpp'
LIB = HERE / ('fowtrack.dll' if os.name == 'nt' else 'libfowtrack.so')


def find_gxx() -> str:
    found = shutil.which('g++')
    if found:
        return found
    pattern = os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Microsoft', 'WinGet', 'Packages',
                           'BrechtSanders.WinLibs*', 'mingw64', 'bin', 'g++.exe')
    matches = glob.glob(pattern)
    if matches:
        return matches[0]
    raise SystemExit('g++ not found (install: winget install BrechtSanders.WinLibs.POSIX.UCRT)')


def build() -> Path:
    gxx = find_gxx()
    cmd = [gxx, '-O2', '-std=c++17', '-shared', '-o', str(LIB), str(SOURCE)]
    if os.name == 'nt':
        # Self-contained DLL: no dependency on MinGW runtime DLLs being on PATH.
        cmd += ['-static', '-static-libgcc', '-static-libstdc++']
    else:
        cmd.insert(1, '-fPIC')
    env = dict(os.environ)
    env['PATH'] = str(Path(gxx).parent) + os.pathsep + env.get('PATH', '')
    subprocess.run(cmd, check=True, env=env)
    return LIB


if __name__ == '__main__':
    print(build())
