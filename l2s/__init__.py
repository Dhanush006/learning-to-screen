"""Learning to Screen.

Many small processes run in parallel (job arrays, local xargs). Default every BLAS library to one thread so they
do not oversubscribe the CPU; an explicit setting (e.g. OMP_NUM_THREADS=2 in slurm/array.slurm) still wins."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
