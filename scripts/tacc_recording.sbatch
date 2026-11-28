#!/bin/bash
#SBATCH --job-name=nbody-recording
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail

module purge
module load gcc/13.2.0

ROOT="/work/11862/yl46633/Multithread/N-Body-Particle-Simulation"
cd "$ROOT"

SCENARIO="${1:?Specify a scenario}"

case "$SCENARIO" in
    two_body)
        PARTICLES=2
        BACKEND="sequential"
        THREADS=1
	STEPS=100000
        ;;
    collapse|plummer)
        PARTICLES=32768
        BACKEND="barnes-hut-openmp"
        THREADS=128
	STEPS=100000
        ;;
    disk)
	PARTICLES=32768
	BACKEND="barnes-hut-openmp"
	THREADS=128
	STEPS=100000
	;;
    encounter)
        PARTICLES=65536
        BACKEND="barnes-hut-openmp"
        THREADS=128
	STEPS=100000
        ;;
    milky_way)
        PARTICLES=131072
        BACKEND="barnes-hut-openmp"
        THREADS=128
	STEPS=100000
        ;;
    *)
        echo "Unknown scenario: $SCENARIO"
        exit 1
        ;;
esac

OUT="$ROOT/experiments/recordings"
LOG="$ROOT/experiments/recordings"

mkdir -p "$OUT" "$LOG"

NAME="${SCENARIO}-${PARTICLES}-${STEPS}"
OUTPUT="$OUT/${NAME}.nbody"
REPORT="$LOG/${NAME}.txt"

unset OMP_NUM_THREADS
export OMP_PLACES=cores
export OMP_PROC_BIND=spread
export OMP_DYNAMIC=FALSE

{
    echo "Scenario: $SCENARIO"
    echo "Particles: $PARTICLES"
    echo "Physics steps: $STEPS"
    echo "Backend: $BACKEND"
    echo "Threads: $THREADS"
    echo "Job ID: $SLURM_JOB_ID"
    echo "Node: $(hostname)"
    echo "Start: $(date -Is)"
    echo "Git commit: $(git rev-parse HEAD)"
    echo

    ./build/nbody_simulate \
        --config "experiments/configs/${SCENARIO}.json" \
        --backend "$BACKEND" \
        --particles "$PARTICLES" \
        --threads "$THREADS" \
        --theta 0.5 \
        --steps "$STEPS" \
        --output "$OUTPUT"

    echo
    echo "Completed: $(date -Is)"
    ls -lh "$OUTPUT"
} 2>&1 | tee "$REPORT"

