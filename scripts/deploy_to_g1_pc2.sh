#!/usr/bin/env bash
# Deploy & launch Burn The Chat G1 Drawing on Unitree G1 EDU U8 PC2 (192.168.123.164).
# Usage ON PC2:
#   bash scripts/deploy_to_g1_pc2.sh dry-run whiteboard dry_erase card
#   bash scripts/deploy_to_g1_pc2.sh real    whiteboard dry_erase card
#   bash scripts/deploy_to_g1_pc2.sh real    paper_desk pen       flowchart
set -euo pipefail

MODE=${1:-dry-run}
SURFACE=${2:-whiteboard}
TOOL=${3:-dry_erase}
TASK=${4:-card}
TEXT=${5:-OPENUI}

source ~/miniforge3/etc/profile.d/conda.sh && conda activate tv
export CYCLONEDDS_HOME=~/cyclonedds/install
export PATH=~/.local/v4l/usr/bin:$PATH
export LD_LIBRARY_PATH=~/.local/v4l/usr/lib/aarch64-linux-gnu:${LD_LIBRARY_PATH:-}

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"

if [ "$MODE" = "dry-run" ]; then
  echo "[PC2] Starting fake_g1.py on DDS domain 1 (loopback lo — ZERO real motion)..."
  python ~/g1-teleop/fake_g1.py --iface lo > ~/fake_g1_draw.log 2>&1 &
  FAKE_PID=$!
  trap 'kill $FAKE_PID 2>/dev/null || true' EXIT
  sleep 2
  python -m g1_draw.deploy.g1_real_runner \
    --mode dry-run --iface lo --surface "$SURFACE" --tool "$TOOL" --task "$TASK" --text "$TEXT" \
    --checkpoint "${REPO_DIR}/outputs/rl_sim2real/best.pt"
else
  echo "[PC2] Starting HHW002 head camera + BrainCo Revo 2 hand service..."
  ~/g1-teleop/cam.sh start
  ~/g1-teleop/hands.sh start
  python -m g1_draw.deploy.g1_real_runner \
    --mode real --iface eth0 --surface "$SURFACE" --tool "$TOOL" --task "$TASK" --text "$TEXT" \
    --checkpoint "${REPO_DIR}/outputs/rl_sim2real/best.pt"
fi
