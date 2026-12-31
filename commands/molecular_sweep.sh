#!/usr/bin/env bash
# Preview only unless --execute is supplied.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export GRAPHER_EIGH_BACKEND=cpu
export PYTHONHASHSEED=0
exec "${PYTHON_BIN:-python}" scripts/run_molecular_sweep.py "$@"
