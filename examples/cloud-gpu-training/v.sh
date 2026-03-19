#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────
# v.sh — vast.ai interruptible GLiNER mmBERT full finetune
#
# Fully idempotent: run after every boot / interruption.
#   First run:  bootstraps uv, venv, CUDA PyTorch, downloads data, trains
#   Re-run:     detects latest checkpoint and resumes training
#
# Required env vars:
#   WANDB_API_KEY   — Weights & Biases API key
#   HF_TOKEN        — HuggingFace access token
#
# Optional env vars:
#   WORKSPACE       — persistent volume mount (default: /mnt/workspace)
#   BATCH_SIZE      — override train batch size (default: 88, for A100 80GB)
#
# Usage:
#   export WANDB_API_KEY=... HF_TOKEN=...
#   bash v.sh
# ─────────────────────────────────────────────────────────────────────
set -euo pipefail

# ── Configuration ──
MODEL_NAME="gliner-pii-mmbert-v2"
HUB_REPO="arthrod/${MODEL_NAME}"
HF_DATASET="arthrod/gliner1-merged-pii-european"
WORKSPACE="${WORKSPACE:-/mnt/workspace}"
BASE="${WORKSPACE}/${MODEL_NAME}"
DATA_DIR="${BASE}/data"
MODEL_DIR="${BASE}/models"
CODE_DIR="${BASE}/code"
CONFIG="${CODE_DIR}/configs/config_mmbert_full.yaml"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── Environment variables for GLiNER ──
export USE_FLASHDEBERTA=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false

echo "═══════════════════════════════════════════════════════"
echo "  v.sh — GLiNER mmBERT-base full finetune (vast.ai)"
echo "═══════════════════════════════════════════════════════"
echo ""
echo "  Model:     ${MODEL_NAME}"
echo "  Hub repo:  ${HUB_REPO}"
echo "  Workspace: ${BASE}"
echo ""

# ── Step 0: Validate environment ──
echo "[v.sh] Checking environment..."

if [ -z "${WANDB_API_KEY:-}" ]; then
    echo "ERROR: WANDB_API_KEY not set"
    echo "  export WANDB_API_KEY=your-key"
    exit 1
fi

if [ -z "${HF_TOKEN:-}" ]; then
    echo "ERROR: HF_TOKEN not set"
    echo "  export HF_TOKEN=your-token"
    exit 1
fi

if [ ! -d "${WORKSPACE}" ]; then
    echo "ERROR: ${WORKSPACE} not found"
    echo "  Make sure your vast.ai volume is mounted."
    echo "  Or set WORKSPACE=/your/persistent/path"
    exit 1
fi

if command -v nvidia-smi &>/dev/null; then
    echo "[v.sh] GPU detected:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sed 's/^/  /'
else
    echo "WARNING: nvidia-smi not found — training will be very slow without GPU"
fi
echo ""

# ── Step 1: SIGTERM handler ──
# HF Trainer has a built-in SIGTERM handler that saves a checkpoint.
# We just wait for the training process to exit cleanly.
TRAIN_PID=""
cleanup() {
    echo ""
    echo "[v.sh] Shutdown signal received. Waiting for checkpoint save..."
    if [ -n "$TRAIN_PID" ]; then
        wait "$TRAIN_PID" 2>/dev/null || true
    fi
    echo "[v.sh] Shutdown complete."
}
trap cleanup SIGTERM SIGINT

# ── Step 2: Install uv if missing ──
if ! command -v uv &>/dev/null; then
    echo "[v.sh] Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
echo "[v.sh] uv: $(uv --version)"

# ── Step 3: Create workspace directories ──
mkdir -p "$DATA_DIR" "$MODEL_DIR" "$CODE_DIR/configs"

# ── Step 4: Copy code files ──
echo "[v.sh] Syncing code to ${CODE_DIR}..."
for f in train.py inference.py pyproject.toml; do
    cp -u "${SCRIPT_DIR}/${f}" "${CODE_DIR}/${f}"
done
cp -u "${SCRIPT_DIR}/configs/config_mmbert_full.yaml" "${CODE_DIR}/configs/config_mmbert_full.yaml"

# If BATCH_SIZE override is set, patch the config
if [ -n "${BATCH_SIZE:-}" ]; then
    echo "[v.sh] Overriding train_batch_size to ${BATCH_SIZE}"
    sed -i "s/train_batch_size: 88/train_batch_size: ${BATCH_SIZE}/" "$CONFIG"
fi

# ── Step 5: Create venv and install deps with CUDA ──
cd "$CODE_DIR"

if [ ! -f ".venv/bin/python" ]; then
    echo "[v.sh] Creating venv..."
    uv venv .venv
fi
PYTHON="${CODE_DIR}/.venv/bin/python"

echo "[v.sh] Syncing dependencies (CUDA auto-detect)..."
uv sync --torch-backend auto --quiet
echo "[v.sh] Dependencies ready."

# Verify torch+CUDA
$PYTHON -c "
import torch
print(f'  PyTorch {torch.__version__}')
print(f'  CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU: {torch.cuda.get_device_name(0)}')
    print(f'  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')
"
echo ""

# ── Step 6: Download training data ──
if [ -f "$DATA_DIR/train.json" ] && [ -f "$DATA_DIR/val.json" ]; then
    echo "[v.sh] Training data already present, skipping download."
else
    echo "[v.sh] Downloading training data from ${HF_DATASET}..."
    $PYTHON -c "
import shutil, os
from huggingface_hub import hf_hub_download

token = os.environ['HF_TOKEN']
repo = '${HF_DATASET}'
data_dir = '${DATA_DIR}'

for fname in ['train.json', 'val.json']:
    print(f'  Downloading {fname}...')
    path = hf_hub_download(repo, fname, repo_type='dataset', token=token)
    shutil.copy(path, os.path.join(data_dir, fname))
    # Get file size
    size_mb = os.path.getsize(os.path.join(data_dir, fname)) / 1024 / 1024
    print(f'  {fname}: {size_mb:.1f} MB')

print('  Download complete.')
"
fi

# Show data stats
$PYTHON -c "
import json, os
data_dir = '${DATA_DIR}'
for fname in ['train.json', 'val.json']:
    path = os.path.join(data_dir, fname)
    with open(path) as f:
        data = json.load(f)
    labels = set()
    for rec in data:
        for span in rec['ner']:
            labels.add(span[2])
    print(f'  {fname}: {len(data):,} samples, {len(labels):,} entity types')
"
echo ""

# ── Step 7: Create HF model repo ──
echo "[v.sh] Ensuring HF repo ${HUB_REPO} exists..."
$PYTHON -c "
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ['HF_TOKEN'])
api.create_repo('${HUB_REPO}', repo_type='model', private=True, exist_ok=True)
print('  Repo ready: ${HUB_REPO}')
"
echo ""

# ── Step 8: Train with auto-resume ──
RESUME_FLAG=""
LATEST_CKPT=$(find "$MODEL_DIR" -maxdepth 1 -name 'checkpoint-*' -type d 2>/dev/null | sort -t- -k2 -n | tail -1 || true)

if [ -n "$LATEST_CKPT" ]; then
    STEP=$(basename "$LATEST_CKPT" | sed 's/checkpoint-//')
    echo "[v.sh] Found checkpoint: ${LATEST_CKPT} (step ${STEP}) — RESUMING"
    RESUME_FLAG="--resume"
else
    echo "[v.sh] No checkpoint found — starting fresh"
fi

# wandb resume: fixed run ID so metrics continue across interruptions
export WANDB_PROJECT="${MODEL_NAME}"
export WANDB_RUN_ID="${MODEL_NAME}-run1"
export WANDB_RESUME="allow"

echo ""
echo "═══════════════════════════════════════════════════════"
echo "  Starting training..."
echo "═══════════════════════════════════════════════════════"
echo ""

$PYTHON "${CODE_DIR}/train.py" \
    --config "$CONFIG" \
    --hub_repo_id "$HUB_REPO" \
    $RESUME_FLAG &

TRAIN_PID=$!
wait $TRAIN_PID
EXIT_CODE=$?
TRAIN_PID=""

echo ""
if [ $EXIT_CODE -eq 0 ]; then
    echo "[v.sh] Training completed successfully!"
else
    echo "[v.sh] Training exited with code ${EXIT_CODE}"
    echo "  Re-run 'bash v.sh' to resume from latest checkpoint."
fi
