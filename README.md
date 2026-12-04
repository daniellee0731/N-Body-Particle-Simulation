# N-Body Particle Simulation

A C++17 gravitational N-body simulator with sequential, OpenMP, SIMD/SoA, and Barnes–Hut CPU solvers; integrated CUDA direct-force and Barnes–Hut solvers; an OpenGL viewer; trajectory recording and playback; and benchmark tools.

## Requirements

- CMake 3.20 or newer and a C++17 compiler
- OpenMP for the OpenMP solvers
- CUDA Toolkit and an NVIDIA GPU for CUDA solvers
- OpenGL, GLFW, and GLEW for the interactive viewer

## Configure and build

CPU-only build:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DNBODY_ENABLE_CUDA=OFF -DNBODY_ENABLE_OPENGL=ON -DNBODY_BUILD_TESTS=ON
cmake --build build -j
```

CUDA build (set `CMAKE_CUDA_ARCHITECTURES` for your GPU; `80` targets A100):

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DNBODY_ENABLE_CUDA=ON -DNBODY_ENABLE_OPENGL=OFF -DNBODY_BUILD_TESTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build-cuda -j
```

The viewer is built when OpenGL, GLFW, and GLEW are installed; use `-DNBODY_ENABLE_OPENGL=OFF` for headless builds.

## Simulate

Scenario configurations are in `experiments/configs/`: `two_body`, `plummer`, `disk`, `encounter`, `collapse`, and `milky_way`.

```bash
./build/nbody_simulate --backend barnes-hut-openmp --threads 4 \
  --config experiments/configs/plummer.json
```

Available solver names are `sequential`, `openmp`, `simd-soa`, `barnes-hut`, `barnes-hut-openmp`, `cuda-naive`, `cuda-tiled`, `cuda-packed-naive`, `cuda-packed-tiled`, `cuda-fused`, and `cuda-bh`. CUDA stepping supports semi-implicit Euler; pass `--integrator semi-implicit-euler` when needed.

## View and record

Run the viewer using a scenario preset:

```bash
./build/nbody_viewer --scenario milky_way --backend barnes-hut-openmp --threads 4
```

Generate a recording with `nbody_simulate --output`, then play it in the viewer:

```bash
./build/nbody_simulate --backend sequential \
  --config experiments/configs/two_body.json --output experiments/recordings/two_body-example.nbody
./build/nbody_viewer --playback experiments/recordings/two_body-example.nbody
./build/nbody_viewer --playback experiments/recordings/two_body-2-100000.nbody
```

The committed two-body recording is `experiments/recordings/two_body-2-100000.nbody`. Recording files are not overwritten by the trajectory writer.

## Correctness tests

```bash
ctest --test-dir build --output-on-failure
ctest --test-dir build-cuda --output-on-failure
```

Run the CUDA test suite on a CUDA-capable node. A CPU-only build does not validate CUDA code.

## TACC benchmarks

From the repository root on Lonestar6, submit the CPU sweep:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DNBODY_ENABLE_CUDA=OFF -DNBODY_ENABLE_OPENGL=OFF -DNBODY_BUILD_TESTS=ON
cmake --build build --target nbody_benchmark -j 8
sbatch scripts/tacc_cpu.sbatch direct
```

Submit the representative A100 benchmark (CUDA build followed by a small direct and Barnes–Hut sweep):

```bash
sbatch scripts/tacc_gpu.sbatch
```

The CPU wrapper accepts `direct`, `bh-crossover`, `bh-parallel`, `bh-accuracy`, or `bh-scheduling`. The GPU wrapper runs `cuda-fused` at N=1,024, 4,096, and 8,192, then `cuda-bh` at N=4,096 and 8,192 with theta 0.5; both use block size 256, five measured steps, and three repetitions. It writes separate job-specific CSVs under `experiments/results/gpu/`.

The benchmark CSV reports force, integration, wall-step, transfer-inclusive step, allocation, preprocessing, and Barnes–Hut timing/error fields. CUDA state stays on-device during measured steps; initial allocation and host-to-device initialization are outside the measured wall step. The final readback is timed separately, then amortized only in `transfer_inclusive_step_seconds`. No per-step host/device transfer is included. New runs are not claimed to reproduce the preserved historical measurements.

## Repository layout

- `include/`, `src/`: interfaces, simulation, solvers, applications
- `tests/`: CPU and GPU correctness tests
- `scripts/`: local/TACC helpers and optional GPU analysis
- `experiments/configs/`, `experiments/recordings/`: scenarios and example recording
- `experiments/results/cpu/`, `experiments/results/gpu/`: measurements and provenance

CUDA-derived GPU engine portions retain their upstream attribution and MIT terms in [src/solvers/cuda/LICENSE.txt](src/solvers/cuda/LICENSE.txt).
