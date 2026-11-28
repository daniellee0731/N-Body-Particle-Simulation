#!/bin/bash
#SBATCH --job-name=nbody-cpu
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=08:00:00

set -euo pipefail

cd /work/11862/yl46633/Multithread/N-Body-Particle-Simulation

# Prevent inherited single-thread restrictions.
unset OMP_NUM_THREADS

echo "Job: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Available CPUs: $(taskset -pc $$)"
echo "Experiment: $1"

bash scripts/run_tacc_cpu.sh "$1"
