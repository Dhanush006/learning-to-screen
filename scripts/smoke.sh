#!/usr/bin/env bash
# Every implemented method for a handful of episodes/pools; asserts the four output files exist.
# Outputs go to a fresh temp dir (override with OUT=...). Extra methods: EXTRA_SMOKE="dqn tabq".
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
OUT=${OUT:-$(mktemp -d /tmp/l2s_smoke.XXXXXX)}
SMALL="--set eval.n_test_pools=5 --set eval.n_val_pools=3 --set train.episodes=10"
for spec in random rules most_uncertain kmeans bandit ${EXTRA_SMOKE:-}; do
  $PY -m l2s.run --config "configs/$spec.yaml" --seed 0 --readout ifng --out "$OUT/$spec" $SMALL
  for f in config.json train_log.csv eval_episodes.csv summary.json; do
    [ -f "$OUT/$spec/$f" ] || { echo "MISSING $f for $spec"; exit 1; }
  done
done
echo "smoke ok ($OUT)"
