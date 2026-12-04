
#!/usr/bin/env bash
set -euo pipefail

# Usage: bash scripts/run_tacc_cpu.sh EXPERIMENT

EXP="${1:?Specify: direct, bh-crossover, bh-parallel, bh-accuracy, bh-scheduling}"

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Error: request an interactive compute node with idev first."
    exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT/build/nbody_benchmark"
OUT="$ROOT/experiments/results/cpu"
RUN_ID="${SLURM_JOB_ID}-$(date +%Y%m%d-%H%M%S)"

mkdir -p "$OUT"

if [[ ! -x "$BIN" ]]; then
    echo "Benchmark executable not found: $BIN"
    exit 1
fi

export OMP_PLACES=cores
export OMP_PROC_BIND=spread
export OMP_DYNAMIC=FALSE

COUNTS="1024,2048,4096,8192,16384,32768"
THREADS="1,2,4,8,16,32,64,128"
COMMON=(--scenario plummer --steps 100 --repetitions 5)

run_case() {
    local name="$1"
    shift

    local csv="$OUT/${name}-${RUN_ID}.csv"
    local log="$OUT/${name}-${RUN_ID}.txt"

    {
        echo "Experiment: $EXP / $name"
        echo "Date: $(date -Is)"
        echo "Host: $(hostname)"
        echo "Job ID: $SLURM_JOB_ID"
        echo "Git commit: $(git -C "$ROOT" rev-parse HEAD)"
        echo "Compiler: $(g++ --version | head -n 1)"
        echo "Available CPUs: $(nproc)"
        echo "OpenMP affinity: $OMP_PLACES / $OMP_PROC_BIND"
        echo "Steps: 100, Repetitions: 5"
        echo "Command: $BIN ${COMMON[*]} $* --output $csv"
        echo

        "$BIN" "${COMMON[@]}" "$@" --output "$csv"

        echo
        echo "Completed: $(date -Is)"
    } 2>&1 | tee "$log"
}

case "$EXP" in
    direct)
        run_case sequential \
            --backend sequential \
            --particle-counts "$COUNTS"

        run_case simd-soa \
            --backend simd-soa \
            --particle-counts "$COUNTS"

        run_case openmp \
            --backend openmp \
            --particle-counts "$COUNTS" \
            --thread-counts "$THREADS"
        ;;

    bh-crossover)
        run_case barnes-hut \
            --backend barnes-hut \
            --particle-counts "$COUNTS" \
            --theta-values 0.7
        ;;

    bh-parallel)
        run_case barnes-hut-openmp \
            --backend barnes-hut-openmp \
            --particle-counts "$COUNTS" \
            --thread-counts "$THREADS" \
            --theta-values 0.7 \
            --barnes-schedules static
        ;;

    bh-accuracy)
        run_case theta-sweep \
            --backend barnes-hut \
            --particle-counts "$COUNTS" \
            --theta-values 0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0
        ;;

    bh-scheduling)
        run_case scheduling \
            --backend barnes-hut-openmp \
            --particle-counts "$COUNTS" \
            --thread-counts "$THREADS" \
            --theta-values 0.7 \
            --barnes-schedules static,dynamic-1,dynamic-8,dynamic-16,guided
        ;;

    *)
        echo "Unknown experiment: $EXP"
        exit 1
        ;;
esac

echo "Finished: $EXP"

