#!/bin/bash
#SBATCH --job-name=nbody-cpu
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=08:00:00

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Prevent inherited single-thread restrictions.
unset OMP_NUM_THREADS

echo "Job: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Available CPUs: $(taskset -pc $$)"
echo "Experiment: $1"

bash scripts/run_tacc_cpu.sh "$1"
