# N-Body Particle Simulation

A C++17 gravitational N-body simulator with sequential and OpenMP direct CPU solvers, experimental SIMD/SoA, sequential and OpenMP Barnes–Hut, and naive and tiled CUDA direct solvers. It includes scenario configuration, trajectory recording and playback, benchmark tools, and correctness tests.

## 1. Physics

All scenarios and backends use the same softened Newtonian acceleration law:

$$
\mathbf{a}_i = G \sum_{j \ne i} m_j\,\frac{\mathbf{r}_j-\mathbf{r}_i}{\left(\lVert\mathbf{r}_j-\mathbf{r}_i\rVert^2+\epsilon^2\right)^{3/2}}.
$$

The public `softening` setting is $\epsilon$ (length), and the solver squares it inside the force equation. All six scenario defaults are $G=1$, $\epsilon=0.05$, and $dt=0.001$. Scenario initial positions, masses, and velocity-generation methods remain scenario-specific. The two-body circular velocity accounts for the softened force law.

Direct CPU and CUDA solvers compute pairwise forces. SIMD/SoA is retained as an experimental direct solver; on the local i7 it was about 13–16% slower than sequential direct at N=4096, despite matching tested forces. Barnes–Hut uses a configurable opening angle `theta`; smaller angles generally improve force accuracy at higher traversal cost. OpenMP Barnes–Hut supports static, dynamic chunks of 1, 8, and 16 targets, and guided scheduling. CUDA currently provides direct-force solvers only and supports semi-implicit Euler.

## 2. Project structure

```text
include/                 Public C++ interfaces
src/                     Physics, CPU/CUDA backends, apps, viewer
experiments/configs/     Six scenario JSON configurations
experiments/recordings/  Preserved trajectory files and manifest
experiments/results/     Generated benchmark CSVs and README
tests/                   CPU and trajectory correctness tests
scripts/                 Experiment helper scripts
```

Build products stay under `build/` (or a separate build directory) and are not source files.

## 3. Scenarios and configuration defaults

Each JSON file in `experiments/configs/` requires `scenario`, `particle_count`, `seed`, `gravity`, `softening`, `timestep`, `integrator`, `simulation_duration`, and a nested `recording` object with `playback_fps` and `playback_duration_seconds`.

| Scenario | Particles | Integrator | Simulated time | Physics steps |
|---|---:|---|---:|---:|
| `two_body` | 2 | semi-implicit Euler | 15.0 | 15,000 |
| `plummer` | 2,048 | leapfrog | 20.0 | 20,000 |
| `disk` | 4,096 | leapfrog | 30.0 | 30,000 |
| `encounter` | 4,096 | leapfrog | 55.0 | 55,000 |
| `collapse` | 2,048 | leapfrog | 20.0 | 20,000 |
| `milky_way` | 16,384 | leapfrog | 25.0 | 25,000 |

All use seed 42, $G=1$, $\epsilon=0.05$, and $dt=0.001$. Physics steps are derived from `simulation_duration / timestep`. The implementation rounds a ratio that is within floating-point representation tolerance of an integer to that integer; otherwise it rounds upward with `ceil`, so the requested duration is covered and never truncated.

## 4. Clone from GitHub

```bash
git clone https://github.com/daniellee0731/N-Body-Particle-Simulation.git
cd N-Body-Particle-Simulation
```

## 5. Linux / WSL CPU build

Install CMake, a C++17 compiler, and OpenMP. The viewer is optional; disable it on headless machines.

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DNBODY_ENABLE_CUDA=OFF \
  -DNBODY_ENABLE_OPENGL=OFF \
  -DNBODY_BUILD_TESTS=ON
cmake --build build -j 4
ctest --test-dir build --output-on-failure
```

OpenMP is detected automatically. Confirm CMake reports OpenMP before relying on OpenMP results.

## 6. Windows build

From Visual Studio 2022 Developer PowerShell:

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 `
  -DNBODY_ENABLE_CUDA=OFF -DNBODY_ENABLE_OPENGL=OFF -DNBODY_BUILD_TESTS=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

The viewer can be enabled when OpenGL, GLFW, and GLEW are installed and discoverable by CMake.

## 7. CPU and CUDA builds on Lonestar6

Use separate build directories and the same verified compiler toolchain for comparable runs. On Lonestar6, check module availability with `module avail`/`module spider`; queue and allocation details are system-specific. CPU-only Release build:

```bash
cmake -S . -B build-ls6-cpu \
  -DCMAKE_BUILD_TYPE=Release \
  -DNBODY_ENABLE_CUDA=OFF \
  -DNBODY_ENABLE_OPENGL=OFF \
  -DNBODY_BUILD_TESTS=ON
cmake --build build-ls6-cpu -j 8
ctest --test-dir build-ls6-cpu --output-on-failure
```

CUDA Release build for NVIDIA A100 (compute capability 8.0):

```bash
cmake -S . -B build-ls6-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DNBODY_ENABLE_CUDA=ON \
  -DNBODY_ENABLE_OPENGL=OFF \
  -DNBODY_BUILD_TESTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build-ls6-cuda -j 8
ctest --test-dir build-ls6-cuda --output-on-failure
```

Run CUDA tests on a CUDA-capable node and confirm CMake found a CUDA compiler. If CUDA is unavailable, CMake warns and builds without CUDA; that is not GPU validation.

## 8. Run each backend

Run a configured scenario; physics steps are derived automatically. Recordings require a new output filename because existing trajectories are never overwritten.

```bash
./build/nbody_simulate --backend sequential --config experiments/configs/plummer.json
./build/nbody_simulate --backend openmp --threads 4 --config experiments/configs/plummer.json
./build/nbody_simulate --backend simd-soa --config experiments/configs/plummer.json
./build/nbody_simulate --backend barnes-hut --theta 0.5 --config experiments/configs/plummer.json
./build/nbody_simulate --backend barnes-hut-openmp --threads 4 --theta 0.5 --schedule static --config experiments/configs/plummer.json
./build/nbody_simulate --backend cuda-naive --config experiments/configs/plummer.json
./build/nbody_simulate --backend cuda-tiled --config experiments/configs/plummer.json
./build/nbody_simulate --backend openmp --threads 4 \
  --config experiments/configs/plummer.json --output experiments/recordings/plummer-new-openmp.nbody
```

The CPU and CUDA precision is float32. Scenario configurations choose the scientific simulation integrator. CUDA compilation/runtime depends on a CUDA-capable build and device.

## 9. Benchmarks

The benchmark is separate from scenario recording defaults. Supported backends are `sequential`, `openmp`, `simd-soa`, `barnes-hut`, `barnes-hut-openmp`, `cuda-naive`, and `cuda-tiled`. It uses float32, semi-implicit Euler, $G=1$, $\epsilon=0.05$, `dt=0.001`, seed 42, two warmup steps, five measured steps, and three repetitions by default. Every solver receives the same deterministic initial state for each scenario and particle count. `--steps` is measured work per repetition. Barnes–Hut rows include tree build, mass aggregation, traversal, tree-work counters, and direct-relative mean, P95, maximum, and normalized RMS acceleration errors. Absolute maximum and RMS errors are also reported.

The benchmark CLI accepts `--threads` or `--thread-counts` from 1 through 128. Keep local runs at 1, 2, and 4 threads; `scripts/run_benchmarks.py` enforces that local limit. Barnes–Hut angles use `--theta-values`; OpenMP Barnes–Hut schedules use `--barnes-schedules` with `static`, `dynamic-1`, `dynamic-8`, `dynamic-16`, and `guided`:

```bash
./build/nbody_benchmark --backend barnes-hut --scenario plummer \
  --particle-counts 128,256,512,1024,2048,4096 \
  --theta-values 0.2,0.3,0.5,0.7,1.0 --steps 5 --repetitions 3 \
  --output experiments/results/local-barnes-hut.csv
```

For OpenMP Barnes–Hut, select the backend and schedule explicitly:

```bash
./build/nbody_benchmark --backend barnes-hut-openmp \
  --particle-counts 1024,2048,4096,8192 \
  --theta-values 0.5,0.7 --thread-counts 1,2,4 \
  --barnes-schedules static --steps 20 --repetitions 3 \
  --output experiments/results/bh-openmp.csv
```

The wall-step measurement includes CPU force computation and integration; Barnes–Hut tree rebuilding is part of the force step. CUDA state remains device-resident across measured steps. CUDA events measure force and integration and synchronize at step completion. CUDA wall-step time excludes warmup allocation and initial upload; the final device-to-host readback is reported separately. `transfer_inclusive_step_seconds` adds that final readback amortized over measured steps, not a transfer on each step. Allocation and initial upload are not separately timed. CSV output files are truncated when opened, so choose a new output path for each run. Generated CSVs are ignored by Git.

## 10. Recordings and playback

The scenario's `simulation_duration` is physical time. Dividing by `timestep` gives physics steps. Playback settings are independent: 30 playback frames per second for 60 seconds produces exactly 1,800 frames. The initial state is frame 0 and the final physics state is frame 1,799. Integer step scheduling distributes frames approximately uniformly across all steps; v4 trajectories store each actual step index so timestamps remain accurate when intervals differ. Readers continue to support legacy v1-v3 files.

Create a new recording and play it:

```bash
./build/nbody_simulate --backend openmp --threads 4 \
  --config experiments/configs/encounter.json \
  --output experiments/recordings/encounter-new-openmp.nbody
./build/nbody_viewer --playback experiments/recordings/encounter-new-openmp.nbody
```

The interactive viewer also loads scenario defaults from these JSON files. Keys `1` through `6` switch among the six scenarios; explicit CLI values such as `--particles`, `--timestep`, and `--integrator` remain in effect when switching. The Milky Way starts as a face-on barred spiral with a compact bulge, two logarithmic arms, a sparse disk background, and a small halo. Its particles evolve under the same softened gravity and integrators as the other scenarios.

```bash
./build/nbody_viewer --scenario milky_way --backend barnes-hut-openmp --threads 4
```

The existing `.nbody` files are legacy recordings created with earlier configurations. They have been preserved unchanged and are not regenerated by builds or scripts. See `experiments/recordings/README.md` for the manifest.

## 11. Tests

CPU tests cover shared parameters, derived step counts, deterministic initialization, softened force evaluation, direct and Barnes–Hut solver agreement, OpenMP agreement, both integrators, trajectory schedules and legacy playback, invalid configuration rejection, encounter approach, and short stability/convergence checks. CUDA solver tests run only when built with CUDA and a CUDA device is present; a CPU-only test run does not establish CUDA correctness.

```bash
ctest --test-dir build --output-on-failure
```


## Integrated GPU backends and A100 evidence

The existing Simulation/viewer/recording interfaces support `cuda-naive`, `cuda-tiled`, `cuda-packed-naive`, `cuda-packed-tiled`, `cuda-fused`, and `cuda-bh` through a common resident GPU engine. GPU stepping supports semi-implicit Euler; select it explicitly when a scenario config defaults to leapfrog. CPU backends, `milky_way`, and the existing viewer controls are retained.

- [GPU integration and step-by-step testing (Chinese)](scripts/GPU_TESTING_zh.md)
- [Measured A100 results, limitations and provenance](experiments/results/gpu/README.md)
- Code stays under `include/`, `src/`, `scripts/`, `tests/`; settings/results stay under `experiments/`. No new top-level tool project is required.
- Start with `submit_gpu_recheck.py --check-only --submit` on LS6 to validate build, GPU correctness and recording without repeating the performance sweep. A new run freezes its source files/config/hashes; use an output directory outside the repo.

Existing A100 CSVs are historical measurements of the v2 source, not a new measurement of a binary rebuilt from this branch. Raw profiler binaries and large recordings remain offline.
