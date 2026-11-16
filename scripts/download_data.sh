#!/usr/bin/env bash
# Fetch raw inputs into data/raw. Never uses the genedisco package loaders.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
SRC="${SCREENS_DIR:-$HOME/.cache/uv/archive-v0/SbQvZJeT0vo2XL-Yw3XN0/genedisco/datasets/screens}"
for r in ifng il2; do for d in 1 2; do
  f="schmidt_${r}_d${d}.gene_summary.txt"
  [ -f "data/raw/$f" ] || cp "$SRC/$f" data/raw/
done; done
B=https://groups.csail.mit.edu/cb/mashup/vectors
for f in string_human_genes.txt string_human_mashup_vectors_d800.txt; do
  [ -f "data/raw/$f" ] || curl -fL --retry 3 -o "data/raw/$f" "$B/$f"
done
ls -la data/raw
