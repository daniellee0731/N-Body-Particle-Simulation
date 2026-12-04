#!/usr/bin/env bash
#SBATCH --job-name=nbody-gpu
#SBATCH --partition=gpu-a100-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail

module purge
module load gcc/13.2.0 cmake/4.1.1 cuda/12.8

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
bash scripts/run_tacc_gpu.sh
