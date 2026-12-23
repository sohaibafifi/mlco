#!/usr/bin/env bash
# Keep the paper environment separate from every workspace package except XCO.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export UV_PROJECT_ENVIRONMENT="$PWD/outputs/xco-paper/venv"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
uv sync --frozen --package xco --extra cma --no-dev --python 3.12 --inexact
python="$UV_PROJECT_ENVIRONMENT/bin/python"
uv pip install --no-deps --python "$python" ./packages/xco/native
if [[ "${1:-}" == tsp-impact ]]; then
    shift
    exec "$python" -m packages.xco.paper.tsp_impact "$@"
fi
exec "$python" -m packages.xco.paper "$@"
