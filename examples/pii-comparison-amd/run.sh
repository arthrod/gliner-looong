#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────
# Bootstrap and run the PII comparison harness.
#
# Handles the annoying PyTorch + AMD ROCm / NVIDIA CUDA setup via uv.
#
# Usage:
#   bash run.sh prepare   --config configs/instance1_gliner1_short.yaml
#   bash run.sh train-v1  --config configs/instance1_gliner1_short.yaml
#   bash run.sh train-v2  --config configs/instance4_gliner2_lora_multitask.yaml
#   bash run.sh evaluate  --config configs/instance3_gliner2_full.yaml --checkpoint runs/my_model/model
#   bash run.sh baseline  --config configs/instance1_gliner1_short.yaml
#
# First run installs uv, creates a venv, and syncs deps with the right
# PyTorch backend for your GPU. Re-runs skip what's already done.
#
# To force a specific backend:
#   TORCH_BACKEND=rocm6.2 bash run.sh ...   # AMD MI200/MI300
#   TORCH_BACKEND=cu124   bash run.sh ...   # NVIDIA CUDA 12.4
#   TORCH_BACKEND=cpu     bash run.sh ...   # no GPU
# ─────────────────────────────────────────────────────────────────────
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"

cd "$SCRIPT_DIR"

# ── 1. Ensure uv is available ──
if ! command -v uv &>/dev/null; then
    echo "[setup] uv not found — installing..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
echo "[setup] uv: $(uv --version)"

# ── 2. Create venv if needed ──
if [ -d "$VENV_DIR" ] && [ -f "$VENV_DIR/bin/python" ]; then
    echo "[setup] venv exists at $VENV_DIR — reusing"
else
    echo "[setup] creating venv..."
    uv venv "$VENV_DIR"
fi
PYTHON="$VENV_DIR/bin/python"

# ── 3. Sync deps with torch-backend auto-detection ──
# This is the key trick: uv reads [tool.uv] torch-backend from
# pyproject.toml and picks the right torch wheel for your GPU.
# Override with TORCH_BACKEND env var if auto-detect gets it wrong.
BACKEND="${TORCH_BACKEND:-auto}"
echo "[setup] syncing dependencies (torch-backend=$BACKEND)..."
uv sync --torch-backend "$BACKEND" --quiet

# ── 4. Environment variables for GLiNER ──
# FlashDeBERTa: ~3x inference speedup for DeBERTa-based GLiNER models.
# Requires: flashdeberta + transformers>=4.51.3 (both in pyproject.toml).
# GLiNER checks this env var at model load time (gliner/modeling/encoder.py).
# Note: ANY non-empty value enables it (even "0" or "false"). Unset to disable.
export USE_FLASHDEBERTA=1

# PyTorch memory: use expandable segments to reduce OOM fragmentation on big models.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# FlashDeBERTa triton kernel tuning (CRITICAL on AMD).
#
# FlashDeBERTa's auto-tuner uses torch.cuda.get_device_capability() which
# returns NVIDIA compute capabilities. On AMD ROCm, this returns different
# values (e.g. (9, 4) for MI300X) so the auto-tuner picks wrong defaults.
# You MUST set all 4 forward AND all 4 backward vars together — partial
# sets are ignored and auto-tuning runs instead.
#
# Valid ranges: BLOCK_M/N: {32, 64, 128}, stages: {1, 2, 3, 4}, warps: {4, 8}
#
# MI300X tested values (from arthrod/attempt_vanilla training logs):
export FLASHDEBERTA_FWD_BLOCK_M="${FLASHDEBERTA_FWD_BLOCK_M:-128}"
export FLASHDEBERTA_FWD_BLOCK_N="${FLASHDEBERTA_FWD_BLOCK_N:-64}"
export FLASHDEBERTA_FWD_NUM_STAGES="${FLASHDEBERTA_FWD_NUM_STAGES:-1}"
export FLASHDEBERTA_FWD_NUM_WARPS="${FLASHDEBERTA_FWD_NUM_WARPS:-8}"
export FLASHDEBERTA_BWD_BLOCK_M="${FLASHDEBERTA_BWD_BLOCK_M:-64}"
export FLASHDEBERTA_BWD_BLOCK_N="${FLASHDEBERTA_BWD_BLOCK_N:-32}"
export FLASHDEBERTA_BWD_NUM_STAGES="${FLASHDEBERTA_BWD_NUM_STAGES:-1}"
export FLASHDEBERTA_BWD_NUM_WARPS="${FLASHDEBERTA_BWD_NUM_WARPS:-4}"

# onnxruntime GPU discovery workaround.
# On ROCm, onnxruntime's device_discovery.cc fails to read
# /sys/class/drm/cardN/device/vendor for AMD GPUs and aborts GPU scanning.
# This causes noisy warnings and may interfere with GPU detection.
# The real fix: don't install onnxruntime-gpu (CUDA-only) on AMD —
# use onnxruntime-rocm instead, or just skip onnxruntime entirely
# since GLiNER training doesn't need it (it's only for ONNX inference).
# See: https://github.com/microsoft/onnxruntime/issues/26763
export ORT_LOG_LEVEL="${ORT_LOG_LEVEL:-3}"  # suppress onnxruntime warnings

# IMPORTANT: Do NOT install gliner[gpu] on AMD — it pulls onnxruntime-gpu
# (CUDA-only) which conflicts with ROCm. Install gliner base instead.
# If you need ONNX inference, install onnxruntime-rocm separately.

# HuggingFace: enable hf-transfer for faster model/dataset downloads.
export HF_HUB_ENABLE_HF_TRANSFER=1

# Tokenizers: disable parallelism to avoid fork() warnings with accelerate/multiprocessing.
export TOKENIZERS_PARALLELISM=false

# ── 5. Verify PyTorch + GPU ──
$PYTHON -c "
import torch
print(f'  PyTorch {torch.__version__}')
print(f'  CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU: {torch.cuda.get_device_name(0)}')
    print(f'  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')
    if hasattr(torch.version, \"hip\"):
        print(f'  ROCm: {torch.version.hip}')
else:
    print('  No GPU detected — will run on CPU (slow)')
"
echo "[setup] ready."
echo ""

# ── 6. Dispatch command ──
ACTION="${1:-help}"
shift || true

case "$ACTION" in
    prepare)
        echo "═══════════════════════════════════════════"
        echo "  PREPARE DATA"
        echo "═══════════════════════════════════════════"
        $PYTHON scripts/prepare_data.py "$@"
        ;;
    train-v1)
        echo "═══════════════════════════════════════════"
        echo "  TRAIN GLiNER v1"
        echo "═══════════════════════════════════════════"
        $VENV_DIR/bin/accelerate launch scripts/train_gliner1.py "$@"
        ;;
    train-v2)
        echo "═══════════════════════════════════════════"
        echo "  TRAIN GLiNER v2"
        echo "═══════════════════════════════════════════"
        $VENV_DIR/bin/accelerate launch scripts/train_gliner2.py "$@"
        ;;
    evaluate)
        echo "═══════════════════════════════════════════"
        echo "  EVALUATE"
        echo "═══════════════════════════════════════════"
        $PYTHON scripts/evaluate.py "$@"
        ;;
    baseline)
        echo "═══════════════════════════════════════════"
        echo "  BASELINE"
        echo "═══════════════════════════════════════════"
        $PYTHON scripts/baseline.py "$@"
        ;;
    help|*)
        echo "Usage: bash run.sh <command> [args]"
        echo ""
        echo "Commands:"
        echo "  prepare    Prepare datasets from HuggingFace"
        echo "  train-v1   Train GLiNER v1 (via accelerate)"
        echo "  train-v2   Train GLiNER v2 (via accelerate)"
        echo "  evaluate   Evaluate a model checkpoint"
        echo "  baseline   Run zero-shot baseline experiments"
        echo ""
        echo "Examples:"
        echo "  bash run.sh prepare   --config configs/instance1_gliner1_short.yaml"
        echo "  bash run.sh train-v2  --config configs/instance4_gliner2_lora_multitask.yaml"
        echo "  bash run.sh evaluate  --preset nvidia-pii --test-data test.jsonl"
        echo ""
        echo "Environment:"
        echo "  TORCH_BACKEND=rocm6.2  Force AMD ROCm 6.2"
        echo "  TORCH_BACKEND=cu124    Force NVIDIA CUDA 12.4"
        echo "  TORCH_BACKEND=cpu      No GPU"
        echo "  TORCH_BACKEND=auto     Auto-detect (default)"
        ;;
esac
