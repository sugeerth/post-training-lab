#!/usr/bin/env bash
# Reference script for launching post-training on Vast.ai.
# NOT executed automatically. Fill in $VAST_API_KEY and $INSTANCE_ID.
#
# Prereqs:
#   pip install vastai
#   vastai set api-key "$VAST_API_KEY"

set -euo pipefail

: "${VAST_API_KEY:?Set VAST_API_KEY before running}"
: "${INSTANCE_ID:?Set INSTANCE_ID after launching an offer}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BOOTSTRAP="${REPO_ROOT}/infra/vastai_bootstrap.sh"

# 1. Search for offers.
#    Tune filters: A100 PCIe, reliability > 0.9, dollars-per-hour < 1.2.
vastai search offers 'gpu_name=A100_PCIE reliability>0.9 dph<1.2' -o 'dph'

# 2. Launch an instance (manual step — pick an offer ID from above).
#    Example:
#      vastai create instance <OFFER_ID> \
#        --image pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime \
#        --disk 80 \
#        --ssh \
#        --label post-training
#
#    Then export INSTANCE_ID=<the new instance id>.

# 3. Copy bootstrap to the instance and run it.
vastai copy "${BOOTSTRAP}" "${INSTANCE_ID}:/root/vastai_bootstrap.sh"
vastai execute "${INSTANCE_ID}" "bash /root/vastai_bootstrap.sh 2>&1 | tee /workspace/logs/bootstrap.log"

# 4. Tail logs.
vastai logs "${INSTANCE_ID}" --tail 200
# Or stream:
# vastai execute "${INSTANCE_ID}" "tail -f /workspace/logs/bootstrap.log"

# 5. Tear down when done.
# vastai destroy instance "${INSTANCE_ID}"
