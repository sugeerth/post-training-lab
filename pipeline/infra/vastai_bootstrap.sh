#!/usr/bin/env bash
set -euo pipefail

MODEL_NAME="Qwen/Qwen2.5-1.5B-Instruct"

if [ "$(id -u)" -eq 0 ]; then
  apt-get -y update
  apt-get -y install git tmux htop nvtop
fi

pip install -U pip

pip install \
  torch==2.5.1 \
  transformers==4.46.3 \
  trl==0.12.1 \
  datasets==3.1.0 \
  accelerate==1.1.1 \
  peft==0.13.2 \
  bitsandbytes==0.44.1 \
  unsloth==2024.11.7 \
  wandb \
  sentencepiece \
  protobuf \
  ninja \
  packaging

mkdir -p /workspace/ckpt /workspace/hf_cache /workspace/logs
export HF_HOME=/workspace/hf_cache
export TRANSFORMERS_CACHE=/workspace/hf_cache

if ! grep -q "HF_HOME=/workspace/hf_cache" ~/.bashrc 2>/dev/null; then
  echo 'export HF_HOME=/workspace/hf_cache' >> ~/.bashrc
fi
if ! grep -q "TRANSFORMERS_CACHE=/workspace/hf_cache" ~/.bashrc 2>/dev/null; then
  echo 'export TRANSFORMERS_CACHE=/workspace/hf_cache' >> ~/.bashrc
fi

echo "===== nvidia-smi ====="
nvidia-smi || echo "nvidia-smi not available"

echo "===== free disk ====="
df -h /

echo "===== HF cache location ====="
echo "HF_HOME=${HF_HOME}"
echo "TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE}"

echo "====================="
echo "READY"
echo "Model to pull: ${MODEL_NAME}"
echo "Workspace: /workspace (ckpt, hf_cache, logs)"
echo "====================="
