#!/bin/bash
# Arena entry point (copied to the ZIP root by arena/make_submission.py).
# Method A + exact tracker. stdout is protocol-only; diagnostics go to stderr.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python3 -u bot/entry.py --method A --tracker exact
