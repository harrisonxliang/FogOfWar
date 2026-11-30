#!/bin/bash
# Arena build step (copied to the ZIP root): compile the tracker core with the
# arena's g++ 12. If this fails the bot still runs — bot/entry.py falls back
# to the pure-Python tracker when tracker/cpp/libfowtrack.so is missing.
set -eu
cd "$(dirname "$0")"
g++ -O2 -std=c++17 -fPIC -shared -o tracker/cpp/libfowtrack.so tracker/cpp/fowtrack.cpp \
  || echo "fowtrack build failed; Python tracker will be used" >&2
