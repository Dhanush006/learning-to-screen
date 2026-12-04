#!/bin/bash
# One A100 per array task; the task runs lines [start, start+PER) of $JOBLIST one after another (torchsim runs).
# Submit: sbatch --export=ALL,JOBLIST=configs/jobs/X.txt,PER=4 --array=0-$(( (N+PER-1)/PER - 1 )) slurm/gpu.slurm
#SBATCH --job-name=l2s_gpu
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
set -eo pipefail
cd "${REPO:-/scratch/user/dshekar/l2s}"
module load Anaconda3
eval "$(conda shell.bash hook)"
conda activate "${L2S_ENV:-/scratch/user/dshekar/.conda/envs/l2s_gpu}"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PER=${PER:-1}
start=$(( SLURM_ARRAY_TASK_ID * PER + 1 ))
for i in $(seq $start $(( start + PER - 1 ))); do
  LINE=$(sed -n "${i}p" "$JOBLIST")
  [ -z "$LINE" ] && break
  echo "line $i: $LINE"
  python -m l2s.run_torch $LINE --device cuda
done
