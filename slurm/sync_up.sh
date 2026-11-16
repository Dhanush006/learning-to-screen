#!/usr/bin/env bash
# Laptop -> Grace. Code plus the small data cache (no raw downloads needed on Grace).
set -euo pipefail
cd "$(dirname "$0")/.."
DEST=${DEST:-/scratch/user/dshekar/l2s}
ssh grace "mkdir -p $DEST/logs $DEST/data/cache $DEST/results"
rsync -av --partial --timeout=60 -e "ssh -o ServerAliveInterval=10 -o ServerAliveCountMax=3" --delete --exclude .git --exclude .venv --exclude data --exclude results --exclude logs \
      --exclude __pycache__ --exclude '*.egg-info' --exclude .pytest_cache ./ grace:$DEST/
rsync -av --partial --timeout=60 -e "ssh -o ServerAliveInterval=10 -o ServerAliveCountMax=3" data/cache/ grace:$DEST/data/cache/
