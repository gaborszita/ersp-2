#!/usr/bin/env bash
# Sync local correct-n-contrast project to csc-pod cluster.
# Usage: ./sync_to_pod.sh

set -euo pipefail

LOCAL_DIR="$(cd "$(dirname "$0")" && pwd)/"
REMOTE="csc-pod:~/correct-n-contrast/"

rsync -avzL --progress \
  --exclude '__pycache__' \
  --exclude 'venv/' \
  --exclude '.venv/' \
  --exclude '*.pyc' \
  --exclude '.git/' \
  --exclude 'PGIB/.git/' \
  --exclude 'PGIB/venv/' \
  --exclude 'DIR-GNN/.git/' \
  --exclude 'logs/' \
  --exclude 'results/' \
  "$LOCAL_DIR" "$REMOTE"

echo "✅ Synced to $REMOTE"
