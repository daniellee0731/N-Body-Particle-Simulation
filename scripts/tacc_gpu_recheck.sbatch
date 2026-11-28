#!/bin/bash
#SBATCH -J nbody-recheck
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH -t 04:00:00
set -euo pipefail
run_dir="${1:?run directory required}"
stage="${2:?stage required}"
module load gcc/13.2.0 cuda/12.8 cmake/4.1.1 python/3.12.11
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1
cd "$run_dir/source"
# One serial process owns the allocation's GPU. No MPI launcher is needed.
python3 scripts/gpu_recheck_workflow.py --run "$run_dir" --stage "$stage" --session "${SLURM_ARRAY_TASK_ID:-0}"
