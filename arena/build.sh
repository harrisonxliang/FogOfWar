#!/bin/bash
# Arena build step (copied to the ZIP root): compile the tracker core with the
# arena's g++ 12. If this fails the bot still runs — bot/entry.py falls back
# to the pure-Python tracker when tracker/cpp/libfowtrack.so is missing.
set -eu
cd "$(dirname "$0")"
# Stockfish (Dec 3): the ZIP ships the official Linux universal binary at
# stockfish/stockfish; zip transport can drop the exec bit, so restore it.
# If the engine is missing or will not start, bot/sf_search.py fails open
# to the C++ kernel - this line can never break the bot.
chmod +x stockfish/stockfish run.sh build.sh 2>/dev/null || true
# -O3 -funroll-loops: ~10-25% faster search = deeper in the same budget, no
# behaviour change (differential tests unchanged). NO -march=native here: the
# arena build and run machines may differ, and an illegal-instruction trap
# would be worse than a slower bot. -mpopcnt is safe on any x86-64-v2 host and
# the kernel is popcount-heavy; if even that is rejected the || keeps us safe.
g++ -O3 -funroll-loops -mpopcnt -std=c++17 -fPIC -shared \
  -o tracker/cpp/libfowtrack.so tracker/cpp/fowtrack.cpp \
  || g++ -O2 -std=c++17 -fPIC -shared \
       -o tracker/cpp/libfowtrack.so tracker/cpp/fowtrack.cpp \
  || echo "fowtrack build failed; Python tracker will be used" >&2
