#!/bin/bash
# TC4 P1 (report/tc4/plan.md): ONE single-GPU job, ONE Python process per stage (simulator built once per stage).
# Stages: pilot (validation) -> frozen mechanical selection -> main (validation + IL-2 test) -> analysis tables.
# No compute cap (Dhanush, 2026-11-22). --time is only the scheduler backstop. Finished runs (DONE.json with a matching
# run identity) are skipped, so resubmitting the same script continues where it stopped.
# Submit from the repo on Grace:  sbatch slurm/tc4_p1.slurm
#SBATCH --job-name=l2s_tc4P1
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
set -u
cd "${REPO:-/scratch/user/dshekar/l2s}" || exit 1
module load Anaconda3
eval "$(conda shell.bash hook)"
conda activate "${L2S_ENV:-/scratch/user/dshekar/.conda/envs/l2s_gpu}"
PY="${L2S_ENV:-/scratch/user/dshekar/.conda/envs/l2s_gpu}/bin/python"   # explicit env interpreter (conda activate is not relied on)
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
echo "start $(date -u +%FT%TZ) host $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PY" -c "import cma, torch; print('cma', cma.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())" || exit 2
PY="$PY" bash slurm/tc4_p1_stages.sh          # stage block with failure propagation (R012); its status is the job's
exit $?
