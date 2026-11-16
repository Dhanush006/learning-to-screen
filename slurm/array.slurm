#!/bin/bash
# Submit:  sbatch --export=ALL,JOBLIST=configs/jobs/X.txt --array=1-$(wc -l < configs/jobs/X.txt)%60 slurm/array.slurm
# Override walltime/partition on the command line, e.g. --time=01:30:00 --partition=short.
#SBATCH --job-name=l2s
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=03:00:00
set -eo pipefail
cd "${REPO:-/scratch/user/dshekar/l2s}"
module load Anaconda3
eval "$(conda shell.bash hook)"
conda activate /scratch/user/dshekar/.conda/envs/l2s
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONNOUSERSITE=1
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$JOBLIST")
echo "task ${SLURM_ARRAY_TASK_ID}: $LINE"
python -m l2s.run $LINE
