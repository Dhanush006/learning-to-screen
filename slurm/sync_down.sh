#!/usr/bin/env bash
# Grace -> laptop: only results (four small files per run, plus saved policies).
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=${SRC:-/scratch/user/dshekar/l2s}
mkdir -p results
rsync -av --partial --timeout=60 -e "ssh -o ServerAliveInterval=10 -o ServerAliveCountMax=3" grace:$SRC/results/ ./results/
