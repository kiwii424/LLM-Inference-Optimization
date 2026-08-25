#!/usr/bin/env bash
# Copy result artifacts off a pod before it is terminated.
#
#   bash scripts/pull_artifacts.sh root@1.2.3.4:22 /workspace/LLM-Inference-Optimization
#
# A terminated pod takes its disk with it, so this runs at the end of every
# session, not only at the end of the project.
set -euo pipefail

if [[ $# -lt 1 ]]; then
    sed -n '2,8p' "$0"
    exit 2
fi

REMOTE="$1"
REMOTE_DIR="${2:-/workspace/LLM-Inference-Optimization}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

HOST="${REMOTE%%:*}"
PORT="${REMOTE##*:}"
[[ "$PORT" == "$HOST" ]] && PORT=22

echo "pulling results and lockfiles from $HOST:$PORT"
rsync -avz -e "ssh -p $PORT" "$HOST:$REMOTE_DIR/results/" "$REPO_DIR/results/"
rsync -avz -e "ssh -p $PORT" "$HOST:$REMOTE_DIR/env/lockfiles/" "$REPO_DIR/env/lockfiles/"

echo
echo "artifacts now under $REPO_DIR/results/"
find "$REPO_DIR/results" -name profile.yaml | wc -l | xargs echo "profile.yaml count:"
