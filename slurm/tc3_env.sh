# Environment for TC3 Stage B commands; sourced by scripts/tc3_launch.py before each command (inside the session).
module load Anaconda3
eval "$(conda shell.bash hook)"
conda activate "${L2S_ENV:-/scratch/user/dshekar/.conda/envs/l2s_gpu}"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
