# N-Body Particle Simulation

A C++17 gravitational N-body simulator with four interchangeable compute backends: sequential CPU, OpenMP CPU, naive CUDA, and tiled CUDA. The project includes scenario configuration, trajectory recording and playback, benchmark tools, and correctness tests.

## 1. Physics

All scenarios and backends use the same softened Newtonian acceleration law:

$$
\mathbf{a}_i = G \sum_{j \ne i} m_j\,\frac{\mathbf{r}_j-\mathbf{r}_i}{\left(\lVert\mathbf{r}_j-\mathbf{r}_i\rVert^2+\epsilon^2\right)^{3/2}}.
$$

The public `softening` setting is $\epsilon$ (length), and the solver squares it inside the force equation. All five scenario defaults are $G=1$, $\epsilon=0.05$, and $dt=0.001$. Scenario initial positions, masses, and velocity-generation methods remain scenario-specific. The two-body circular velocity accounts for the softened force law.

## 2. Project structure

```text
include/                 Public C++ interfaces
src/                     Physics, CPU/CUDA backends, apps, viewer
experiments/configs/     Five scenario JSON configurations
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

All use seed 42, $G=1$, $\epsilon=0.05$, and $dt=0.001$. Physics steps are derived from `simulation_duration / timestep`. The implementation rounds a ratio that is within floating-point representation tolerance of an integer to that integer; otherwise it rounds upward with `ceil`, so the requested duration is covered and never truncated.

## 4. Clone from GitHub

```bash
git clone https://github.com/daniellee0731/N-Body-Particle-Simulation.git
cd N-Body-Particle-Simulation
```

## 5. Linux / WSL build

Install CMake, a C++17 compiler, OpenMP, and (optionally) OpenGL/GLFW/GLEW development packages. Configure and build CPU/OpenMP plus the viewer when its dependencies are available:

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DNBODY_ENABLE_CUDA=OFF \
  -DNBODY_ENABLE_OPENGL=ON \
  -DNBODY_BUILD_TESTS=ON
cmake --build build -j 4
ctest --test-dir build --output-on-failure
```

Use `-DNBODY_ENABLE_OPENGL=OFF` on headless machines.

## 6. Windows build

From Visual Studio 2022 Developer PowerShell:

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 `
  -DNBODY_ENABLE_CUDA=OFF -DNBODY_ENABLE_OPENGL=OFF -DNBODY_BUILD_TESTS=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

The viewer can be enabled when OpenGL, GLFW, and GLEW are installed and discoverable by CMake.

## 7. TACC Lonestar6 CUDA build

Build and benchmark on an allocated compute node, not a login node. Load compatible GCC, CUDA, and CMake modules, then:

```bash
cmake -S . -B build-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DNBODY_ENABLE_CUDA=ON \
  -DNBODY_ENABLE_OPENGL=OFF \
  -DNBODY_BUILD_TESTS=ON
cmake --build build-cuda -j 8
```

Within an allocated GPU session, run `nvidia-smi` and `ctest --test-dir build-cuda --output-on-failure`; confirm CUDA was compiled in and runtime tests ran on the device. Queue names and module versions depend on current TACC policy and allocation.

## 8. Run each backend

Run a configured scenario; physics steps are derived automatically. Recordings require a new output filename because existing trajectories are never overwritten.

```bash
./build/nbody_simulate --backend sequential --config experiments/configs/plummer.json
./build/nbody_simulate --backend openmp --threads 8 --config experiments/configs/plummer.json
./build/nbody_simulate --backend cuda-naive --config experiments/configs/plummer.json
./build/nbody_simulate --backend cuda-tiled --config experiments/configs/plummer.json
./build/nbody_simulate --backend openmp --threads 8 \
  --config experiments/configs/plummer.json --output experiments/recordings/plummer-new-openmp.nbody
```

The CPU and CUDA precision is float32 in these four implementations. Scenario configurations choose the scientific simulation integrator. CUDA compilation/runtime depends on a CUDA-capable build and device.

## 9. Benchmarks

The common four-backend benchmark is deliberately separate from scenario recording defaults. It always uses float32, semi-implicit Euler, $G=1$, $\epsilon=0.05$, `dt=0.001`, seed 42, two warmup steps, 30 measured steps, and five repetitions. Every backend receives the same deterministic initial particle state for each scenario and particle count. It does not load scenario integrators or silently use leapfrog.

Default particle counts are 1,024, 2,048, 4,096, 8,192, and 16,384. OpenMP defaults to 1, 2, 4, and 8 threads. On ECELRC, pass supported thread counts explicitly (including 16, 32, 64, or 128 where permitted and available):

```bash
./build/nbody_benchmark --backend all --scenario plummer \
  --particle-counts 1024,2048,4096,8192,16384 \
  --thread-counts 1,2,4,8,16,32,64,128 --steps 30 --repetitions 5 \
  --output experiments/results/ecelrc-openmp.csv
```

`--steps` is measured work per repetition, not scenario simulation duration. Performance benchmark duration is wall-clock measurement of the measured steps; warmups are excluded. The benchmark does not print progress inside timed loops. Local generated CSVs belong under `experiments/results/`; that directory keeps generated outputs out of source control.

## 10. Recordings and playback

The scenario's `simulation_duration` is physical time. Dividing by `timestep` gives physics steps. Playback settings are independent: 30 playback frames per second for 60 seconds produces exactly 1,800 frames. The initial state is frame 0 and the final physics state is frame 1,799. Integer step scheduling distributes frames approximately uniformly across all steps; v4 trajectories store each actual step index so timestamps remain accurate when intervals differ. Readers continue to support legacy v1-v3 files.

Create a new recording and play it:

```bash
./build/nbody_simulate --backend openmp --threads 4 \
  --config experiments/configs/encounter.json \
  --output experiments/recordings/encounter-new-openmp.nbody
./build/nbody_viewer --playback experiments/recordings/encounter-new-openmp.nbody
```

The existing `.nbody` files are legacy recordings created with earlier configurations. They have been preserved unchanged and are not regenerated by builds or scripts. See `experiments/recordings/README.md` for the manifest.

## 11. Tests

CPU tests cover shared parameters, derived step counts, deterministic initialization, softened force evaluation, both integrators, sequential/OpenMP agreement, frame schedules and timestamps, old trajectory playback, invalid configuration rejection, encounter approach, and short collapse stability/convergence checks. CUDA behavior must be checked on a CUDA build and GPU; a CPU-only test run does not establish CUDA correctness.

```bash
ctest --test-dir build --output-on-failure
```
