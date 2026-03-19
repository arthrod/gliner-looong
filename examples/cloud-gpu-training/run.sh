#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────
# GLiNER self-contained runner
#
# Just run it:
#   bash run.sh                  # full finetune: train + inference
#   bash run.sh train            # full finetune: train only
#   bash run.sh inference        # inference only (local or hub)
#   bash run.sh lora             # LoRA: train + inference
#   bash run.sh lora-train       # LoRA: train only
#
# First run bootstraps everything (uv, venv, deps). Subsequent runs
# skip what already exists. Always operates from $HOME-anchored paths.
# ─────────────────────────────────────────────────────────────────────
set -euo pipefail

# ── Resolve this script's directory (works from anywhere) ──
DEPLOY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$DEPLOY_DIR/.venv"
TRAIN_SCRIPT="$DEPLOY_DIR/train.py"
INFERENCE_SCRIPT="$DEPLOY_DIR/inference.py"

# Full finetune config
CONFIG_FULL="$DEPLOY_DIR/configs/config_token_tiny.yaml"
OUTPUT_DIR_FULL="$DEPLOY_DIR/gliner_logs_token_tiny"
HUB_REPO_FULL="arthrod/gliner-token-tiny-test"

# LoRA config
CONFIG_LORA="$DEPLOY_DIR/configs/config_token_tiny_lora.yaml"
OUTPUT_DIR_LORA="$DEPLOY_DIR/gliner_logs_token_tiny_lora"
HUB_REPO_LORA="arthrod/gliner-token-tiny-lora-test"

# wandb offline
export WANDB_MODE=offline
export WANDB_PROJECT=gliner-token-tiny

cd "$DEPLOY_DIR"

# ── Environment variables for GLiNER ──
# FlashDeBERTa: ~3x inference speedup for DeBERTa-based models.
# Requires: flashdeberta + transformers>=4.51.3 (both in pyproject.toml).
export USE_FLASHDEBERTA=1
# PyTorch memory: expandable segments reduces OOM fragmentation.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# HuggingFace: fast model/dataset downloads.
export HF_HUB_ENABLE_HF_TRANSFER=1
# Tokenizers: avoid fork() warnings with multiprocessing.
export TOKENIZERS_PARALLELISM=false

# ── 1. Ensure uv is available ──
if ! command -v uv &>/dev/null; then
    echo "[setup] uv not found — installing via pip..."
    pip install --user uv 2>/dev/null || pip3 install --user uv
    export PATH="$HOME/.local/bin:$PATH"
fi
echo "[setup] uv: $(uv --version)"

# ── 2. Ensure venv exists ──
if [ -d "$VENV_DIR" ] && [ -f "$VENV_DIR/bin/python" ]; then
    echo "[setup] venv already exists at $VENV_DIR — reusing"
else
    echo "[setup] creating venv at $VENV_DIR..."
    uv venv "$VENV_DIR"
fi
PYTHON="$VENV_DIR/bin/python"

# ── 3. Sync dependencies with torch-backend auto-detection ──
# uv auto-detects CUDA vs ROCm vs CPU and picks the right torch wheel.
# Override: TORCH_BACKEND=rocm6.2 bash run.sh (or cu124, cpu)
BACKEND="${TORCH_BACKEND:-auto}"
echo "[setup] syncing dependencies (torch-backend=$BACKEND)..."
uv sync --torch-backend "$BACKEND" --quiet

echo "[setup] ready."
echo ""

# ── Determine action ──
ACTION="${1:-all}"

run_train() {
    local config="$1"
    local output_dir="$2"
    local hub_repo="$3"
    local label="$4"

    echo "═══════════════════════════════════════════"
    echo "  TRAINING ($label)"
    echo "═══════════════════════════════════════════"

    LATEST_CKPT=$(find "$output_dir" -maxdepth 1 -name 'checkpoint-*' -type d 2>/dev/null | sort -t- -k2 -n | tail -1 || true)

    if [ -n "$LATEST_CKPT" ]; then
        echo "[train] Found checkpoint: $LATEST_CKPT — resuming..."
        $PYTHON "$TRAIN_SCRIPT" --config "$config" --resume --hub_repo_id "$hub_repo"
    else
        echo "[train] No checkpoint found — starting fresh..."
        $PYTHON "$TRAIN_SCRIPT" --config "$config" --hub_repo_id "$hub_repo"
    fi

    echo "[train] Done."
    echo ""
}

run_inference() {
    local output_dir="$1"
    local hub_repo="$2"

    echo "═══════════════════════════════════════════"
    echo "  INFERENCE"
    echo "═══════════════════════════════════════════"

    $PYTHON "$INFERENCE_SCRIPT" \
        --hub_repo "$hub_repo" \
        --local_dir "$output_dir" \
        --text "Elon Musk founded SpaceX in Hawthorne, California in 2002." \
        --labels person organization location date \
        --threshold 0.3

    echo ""
}

case "$ACTION" in
    train)
        run_train "$CONFIG_FULL" "$OUTPUT_DIR_FULL" "$HUB_REPO_FULL" "full finetune"
        ;;
    inference)
        run_inference "$OUTPUT_DIR_FULL" "$HUB_REPO_FULL"
        ;;
    all)
        run_train "$CONFIG_FULL" "$OUTPUT_DIR_FULL" "$HUB_REPO_FULL" "full finetune"
        run_inference "$OUTPUT_DIR_FULL" "$HUB_REPO_FULL"
        ;;
    lora)
        run_train "$CONFIG_LORA" "$OUTPUT_DIR_LORA" "$HUB_REPO_LORA" "LoRA"
        run_inference "$OUTPUT_DIR_LORA" "$HUB_REPO_LORA"
        ;;
    lora-train)
        run_train "$CONFIG_LORA" "$OUTPUT_DIR_LORA" "$HUB_REPO_LORA" "LoRA"
        ;;
    *)
        echo "Usage: bash run.sh [train|inference|all|lora|lora-train]"
        exit 1
        ;;
esac

echo "[run] All done."
