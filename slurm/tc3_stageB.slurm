#!/bin/bash
# TC3 Stage B (plan section 10.5): ONE serial single-GPU job. Do not submit before reviewer acceptance.
# The first command records the job start; the launcher then reserves GPU time in the ledger BEFORE any environment
# setup, runs configs/jobs/tc3/stageB.txt serially, kills the running command before the allocation ends, and
# charges measured wall time + 30 s. --time is the scheduler backstop and must be >= --alloc_s.
# Submit (from the repo on Grace):  sbatch slurm/tc3_stageB.slurm
# Resume after an interruption: reconcile the dead session first, then submit with START_LINE=<first unfinished line>.
#SBATCH --job-name=l2s_tc3B
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
export TC3_T_START=$(date +%s)
cd "${REPO:-/scratch/user/dshekar/l2s}" || exit 1
PY="${L2S_ENV:-/scratch/user/dshekar/.conda/envs/l2s_gpu}/bin/python"      # direct interpreter: no module/conda setup before the reservation
exec "$PY" -I scripts/tc3_launch.py --config "${LAUNCH_CONFIG:-configs/tc3/hist.yaml}" \
    --joblist "${JOBLIST:-configs/jobs/tc3/stageB.txt}" --alloc_s "${ALLOC_S:-7200}" --start_line "${START_LINE:-1}" --setup "source slurm/tc3_env.sh"
