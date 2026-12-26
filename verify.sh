#!/usr/bin/env bash
set -euo pipefail

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMPD="$(mktemp -d)"
trap 'rm -rf "$TMPD"' EXIT

g++ -O3 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
    -o "$TMPD/solve_fixed_strict" "$ROOT/src/solve_fixed.cpp"
echo "CPP_STRICT_ISO17=PASS"

PC13894_SOLVE_BIN="$TMPD/solve_fixed_strict" python3 -B "$ROOT/scripts/verify_all.py"
python3 -B "$ROOT/scripts/verify_all.py" --tamper
