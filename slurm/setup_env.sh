#!/bin/bash
# Run ONCE on a Grace login node, from the synced repo dir. Creates the conda env on scratch.
set -eo pipefail
ENV=${ENV:-/scratch/user/dshekar/.conda/envs/l2s}
REPO=${REPO:-/scratch/user/dshekar/l2s}
module load Anaconda3 WebProxy
eval "$(conda shell.bash hook)"
if [ ! -d "$ENV" ]; then conda create -p "$ENV" --override-channels -c conda-forge python=3.11 pip -y; fi
conda activate "$ENV"
export PYTHONNOUSERSITE=1  # ignore stale packages in ~/.local
cd "$REPO"
export PIP_CACHE_DIR=/scratch/user/dshekar/pip_cache
pip install --extra-index-url https://download.pytorch.org/whl/cpu torch
pip install -e .
mkdir -p logs results
python -c "import l2s, stable_baselines3, torch; print('imports ok', torch.__version__)"
python -c "import numpy; numpy.show_config()" | grep -iE "name|blas|mkl" | head -6
L2S_SPEED_LIMIT=0.6 pytest -q
