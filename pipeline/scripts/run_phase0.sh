#!/usr/bin/env bash
# Local dry-run of the python parts of Phase 0. Does NOT train.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

python3 "${REPO_ROOT}/infra/preflight.py"

echo ""
echo "Now upload notebooks/kaggle_phase0_smoke.ipynb to Kaggle and run."
