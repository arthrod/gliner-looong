#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────
# Deploy GLiNER training to a remote server via SCP
#
# Usage:
#   bash deploy_to_server.sh user@host                    # deploy to ~/gliner_deploy
#   bash deploy_to_server.sh user@host /opt/gliner        # deploy to custom path
#   bash deploy_to_server.sh user@host /opt/gliner 2222   # custom port
#
# What it does:
#   1. Copies all needed files (train.py, inference.py, configs, data, run.sh)
#   2. Does NOT copy .venv, checkpoints, wandb logs (those are rebuilt on target)
#   3. SSH into the server and runs: bash run.sh
#
# The target server needs: python3, pip (uv will be auto-installed by run.sh)
# ─────────────────────────────────────────────────────────────────────
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ $# -lt 1 ]; then
    echo "Usage: bash deploy_to_server.sh user@host [remote_dir] [ssh_port]"
    echo ""
    echo "Examples:"
    echo "  bash deploy_to_server.sh root@gpu-box.example.com"
    echo "  bash deploy_to_server.sh arthrod@192.168.1.50 /home/arthrod/gliner 22"
    exit 1
fi

TARGET="$1"
REMOTE_DIR="${2:-~/gliner_deploy}"
SSH_PORT="${3:-22}"
SSH_OPTS="-o StrictHostKeyChecking=no -o ConnectTimeout=10 -p $SSH_PORT"
SCP_OPTS="-o StrictHostKeyChecking=no -o ConnectTimeout=10 -P $SSH_PORT"

echo "[deploy] Target: $TARGET:$REMOTE_DIR (port $SSH_PORT)"

# ── 1. Create remote directory ──
echo "[deploy] Creating remote directory..."
ssh $SSH_OPTS "$TARGET" "mkdir -p $REMOTE_DIR/configs $REMOTE_DIR/data"

# ── 2. Copy files (exclude .venv, checkpoints, wandb, __pycache__) ──
echo "[deploy] Copying files..."
scp $SCP_OPTS \
    "$SCRIPT_DIR/run.sh" \
    "$SCRIPT_DIR/train.py" \
    "$SCRIPT_DIR/inference.py" \
    "$SCRIPT_DIR/pyproject.toml" \
    "$TARGET:$REMOTE_DIR/"

scp $SCP_OPTS \
    "$SCRIPT_DIR/configs/config_token_tiny.yaml" \
    "$SCRIPT_DIR/configs/config_token_tiny_lora.yaml" \
    "$TARGET:$REMOTE_DIR/configs/"

scp $SCP_OPTS \
    "$SCRIPT_DIR/data/sample_data.json" \
    "$TARGET:$REMOTE_DIR/data/"

echo "[deploy] Files copied."

# ── 3. Show what's on the server ──
echo "[deploy] Remote listing:"
ssh $SSH_OPTS "$TARGET" "ls -la $REMOTE_DIR/ && echo '---' && ls $REMOTE_DIR/configs/ && echo '---' && ls $REMOTE_DIR/data/"

echo ""
echo "[deploy] Done! To train on the remote server:"
echo "  ssh -p $SSH_PORT $TARGET 'cd $REMOTE_DIR && bash run.sh'"
echo ""
echo "Or to run interactively:"
echo "  ssh -p $SSH_PORT $TARGET"
echo "  cd $REMOTE_DIR"
echo "  bash run.sh"
