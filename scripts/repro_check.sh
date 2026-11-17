#!/bin/bash
# Fresh-clone reproducibility check (Step 12). Run from a fresh clone after slurm/setup_env.sh and
# scripts/download_data.sh. Builds the caches, runs the tests and the smoke run, and reproduces two reference numbers.
#SBATCH --job-name=l2s_repro
#SBATCH --output=logs/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
set -eo pipefail
module load Anaconda3
eval "$(conda shell.bash hook)"
conda activate "${ENV:?set ENV to the conda env path}"
export PYTHONNOUSERSITE=1
python -m l2s.data build
python -m l2s.data build-common
L2S_SPEED_LIMIT=1.0 pytest -q
PY=python ./scripts/smoke.sh
# reference numbers on 200 test pools (IFN-γ, STRING+GenePT): random 0.1082, UCB beta=1 (rule-3) 0.1571
python -m l2s.run --config configs/rules.yaml --out results/repro/rule-0 --set agent.rule=0
python -m l2s.run --config configs/rules.yaml --out results/repro/rule-3 --set agent.rule=3
