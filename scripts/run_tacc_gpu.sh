#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Run this script inside a Slurm allocation (submit scripts/tacc_gpu.sbatch)." >&2
    exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/build-tacc-gpu"
RESULTS="$ROOT/experiments/results/gpu"
BIN="$BUILD/nbody_benchmark"

cmake -S "$ROOT" -B "$BUILD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DNBODY_ENABLE_CUDA=ON \
    -DNBODY_ENABLE_OPENGL=OFF \
    -DNBODY_BUILD_TESTS=OFF \
    -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build "$BUILD" --target nbody_benchmark -j "${SLURM_CPUS_PER_TASK:-4}"

mkdir -p "$RESULTS"
COMMON=(--scenario plummer --steps 5 --repetitions 3 --block-size 256)

"$BIN" --backend cuda-fused --particle-counts 1024,4096,8192 \
    "${COMMON[@]}" --output "$RESULTS/fused-${SLURM_JOB_ID}.csv"
"$BIN" --backend cuda-bh --particle-counts 4096,8192 --theta-values 0.5 \
    "${COMMON[@]}" --output "$RESULTS/barnes-hut-${SLURM_JOB_ID}.csv"
