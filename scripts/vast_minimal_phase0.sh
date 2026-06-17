#!/usr/bin/env bash
# vast_minimal_phase0.sh — cheapest possible Phase 0 smoke test on Vast.ai.
#
# Flow:
#   1) Find cheapest single-GPU offer with ≥16GB VRAM + CUDA 12 + ≥95% reliability
#   2) Confirm cost is under MAX_BUDGET (default $1.00 for the whole run)
#   3) Launch with a PyTorch image
#   4) Tar+scp the repo over (no git needed)
#   5) Run `python -m src.train.sft --config configs/sft.yaml --out /workspace/phase0 --max-steps 50`
#   6) Tail logs
#   7) scp results back to ./artifacts/phase0_vast/
#   8) Destroy instance (always — trap-protected)

set -euo pipefail

: "${VAST_API_KEY:?Set VAST_API_KEY before running}"
MAX_BUDGET="${MAX_BUDGET:-1.00}"     # hard $$ cap for this run (USD)
MAX_HOURS="${MAX_HOURS:-1.0}"        # hard time cap (hours) before forced teardown
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"

cleanup() {
  if [[ -n "${INSTANCE_ID:-}" ]]; then
    echo "[vast] tearing down instance $INSTANCE_ID..."
    vastai destroy instance "$INSTANCE_ID" || true
  fi
}
trap cleanup EXIT INT TERM

# vastai CLI auth (it picks up VAST_API_KEY automatically when --api-key passed, or via ~/.vastai_api_key)
echo "$VAST_API_KEY" > ~/.vastai_api_key
chmod 600 ~/.vastai_api_key

echo "[vast] searching for cheapest viable offer..."
OFFER_JSON=$(vastai search offers \
  'reliability>0.95 gpu_ram>=16 inet_down>300 cuda_vers>=12.0 num_gpus=1 rentable=True' \
  -o 'dph' --raw | head -c 100000)

OFFER_ID=$(echo "$OFFER_JSON" | python3 -c "import json,sys; o=json.load(sys.stdin)[0]; print(o['id'])")
OFFER_DPH=$(echo "$OFFER_JSON" | python3 -c "import json,sys; o=json.load(sys.stdin)[0]; print(o['dph_total'])")
OFFER_GPU=$(echo "$OFFER_JSON" | python3 -c "import json,sys; o=json.load(sys.stdin)[0]; print(o['gpu_name'])")

EST_COST=$(python3 -c "print(round($OFFER_DPH * $MAX_HOURS * 1.3, 2))")
echo "[vast] cheapest: $OFFER_GPU at \$$OFFER_DPH/hr; est cost (×1.3 safety) for ${MAX_HOURS}h: \$$EST_COST"

if python3 -c "import sys; sys.exit(0 if $EST_COST <= $MAX_BUDGET else 1)"; then
  echo "[vast] under budget cap (\$$MAX_BUDGET). proceeding."
else
  echo "[vast] estimated cost \$$EST_COST exceeds MAX_BUDGET=\$$MAX_BUDGET. aborting."
  exit 2
fi

echo "[vast] launching instance..."
LAUNCH_JSON=$(vastai create instance "$OFFER_ID" \
  --image pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime \
  --disk 30 \
  --raw)
INSTANCE_ID=$(echo "$LAUNCH_JSON" | python3 -c "import json,sys; print(json.load(sys.stdin)['new_contract'])")
echo "[vast] instance id: $INSTANCE_ID"

echo "[vast] waiting for instance to come up (timeout 300s)..."
for i in $(seq 1 60); do
  STATE=$(vastai show instance "$INSTANCE_ID" --raw | python3 -c "import json,sys; print(json.load(sys.stdin).get('actual_status','unknown'))" || echo "unknown")
  if [[ "$STATE" == "running" ]]; then
    echo "[vast] instance running."
    break
  fi
  echo "  ...state=$STATE ($((i*5))s)"
  sleep 5
done

# Get SSH connection info
SSH_INFO=$(vastai show instance "$INSTANCE_ID" --raw)
SSH_HOST=$(echo "$SSH_INFO" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['ssh_host'])")
SSH_PORT=$(echo "$SSH_INFO" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['ssh_port'])")
SSH_USER="root"
SSH="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p $SSH_PORT $SSH_USER@$SSH_HOST"

echo "[vast] packaging repo (excluding artifacts/, .venv/, __pycache__)..."
TARBALL=$(mktemp -t post-training.XXXXXX).tar.gz
tar --exclude='artifacts' --exclude='.venv' --exclude='__pycache__' --exclude='.pytest_cache' \
    --exclude='wandb' --exclude='.ipynb_checkpoints' \
    -czf "$TARBALL" -C "$REPO_DIR" .

echo "[vast] scp repo to instance..."
scp -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -P "$SSH_PORT" \
    "$TARBALL" "$SSH_USER@$SSH_HOST:/workspace/repo.tar.gz"

echo "[vast] installing deps + running Phase 0 smoke..."
$SSH bash <<'REMOTE'
set -euo pipefail
cd /workspace
mkdir -p repo && tar -xzf repo.tar.gz -C repo
cd repo
pip install -q -U pip
pip install -q torch==2.5.1 transformers==4.46.3 trl==0.12.1 datasets==3.1.0 \
                accelerate==1.1.1 peft==0.13.2 bitsandbytes==0.44.1 \
                sentencepiece protobuf pyyaml matplotlib
python3 infra/preflight.py --require-cuda
# Use config knob to keep it tiny: 50 max-steps via --set
python3 -m src.train.sft --config configs/sft.yaml --out /workspace/phase0 \
  --set optim.max_steps=50 \
  --set dataset.sample_size=1000 \
  --set optim.logging_steps=5
echo "PHASE0_DONE"
REMOTE

echo "[vast] copying results back..."
mkdir -p "$REPO_DIR/artifacts/phase0_vast"
scp -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -P "$SSH_PORT" \
    -r "$SSH_USER@$SSH_HOST:/workspace/phase0/" "$REPO_DIR/artifacts/phase0_vast/" || true

echo "[vast] done. Results in $REPO_DIR/artifacts/phase0_vast/"
echo "[vast] instance will be destroyed by trap on exit."
