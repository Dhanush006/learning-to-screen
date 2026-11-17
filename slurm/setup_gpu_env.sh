#!/bin/bash
# GPU (CUDA) PyTorch env for the batched simulator. Run once on a Grace login node.
set -eo pipefail
ENV=${ENV:-/scratch/user/dshekar/.conda/envs/l2s_gpu}
module load Anaconda3 WebProxy
eval "$(conda shell.bash hook)"
[ -d "$ENV" ] || conda create -y -p "$ENV" --override-channels -c conda-forge python=3.11 pip
conda activate "$ENV"
export PYTHONNOUSERSITE=1 PIP_CACHE_DIR=/scratch/user/dshekar/pip_cache
pip install torch numpy pandas scipy scikit-learn gymnasium pyyaml matplotlib pytest tabulate
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
echo GPUENV_DONE
