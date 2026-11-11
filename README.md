# N-Body Particle Simulation

A C++ gravitational N-body simulation framework comparing four implementations of the direct \(O(N^2)\) algorithm:

1. **Sequential CPU** — single-threaded reference.
2. **OpenMP CPU** — multithreaded implementation.
3. **Naive CUDA GPU** — one GPU thread per target particle.
4. **Tiled CUDA GPU** — shared-memory optimization that reduces redundant global-memory accesses.

The project supports numerical correctness tests, CPU/GPU benchmarking, interactive visualization, and 60-second trajectory recordings.

## 1. Physics

All four performance backends calculate softened Newtonian gravitational acceleration:

```math
\mathbf{a}_i =
G \sum_{j \ne i}
m_j
\frac{\mathbf{r}_j-\mathbf{r}_i}
{\left(\lVert\mathbf{r}_j-\mathbf{r}_i\rVert^2+\epsilon^2\right)^{3/2}}
```

where:

- $N$: total number of particles.
- $\mathbf{r}_i$: position of particle $i$.
- $m_j$: mass of particle $j$.
- $G$: gravitational constant (default $G=1$).
- $\epsilon$: gravitational softening parameter.

The four performance implementations use **FP32 (float)** and **semi-implicit Euler integration**. CPU scientific solvers also support FP64 (double) and leapfrog integration. CUDA currently supports Euler only.

## 2. Project Structure

```text
N-Body-Particle-Simulation/
├── CMakeLists.txt
├── README.md
├── .gitignore
├── build/                  # Generated executables (not committed)
├── include/                # Shared C++ interfaces
├── src/                    # Physics, CPU/CUDA solvers, apps, viewer
├── experiments/
│   ├── configs/            # Five simulation configurations
│   ├── recordings/         # Generated .nbody trajectory files
│   └── results/            # Benchmark CSVs and summaries
├── tests/                  # Numerical and correctness tests
└── scripts/                # Benchmark automation
```

Generated binaries, recordings, and benchmark CSVs are excluded from Git. The source code and configuration files are included.

## 3. Simulation Scenarios

Five deterministic initial-condition presets are available:

| Scenario | Default particles | Description |
|---|---:|---|
| `two_body` | 2 | Two equal-mass particles initialized in a circular binary orbit. Used mainly for correctness testing. |
| `plummer` | 2,048 | An approximately stable spherical stellar cluster with bound velocities. |
| `disk` | 4,096 | A rotating stellar disk, without an external potential or central point mass. |
| `encounter` | 4,096 | Two rotating galaxies initialized with inward bulk motion to produce an approaching encounter. |
| `collapse` | 2,048 | A spherical particle distribution initially at rest, undergoing gravitational collapse. |

Configuration files are located in:

```text
experiments/configs/
├── two_body.json
├── plummer.json
├── disk.json
├── encounter.json
└── collapse.json
```

Each configuration specifies its initial seed, particle count, gravitational constant, softening, timestep, integrator, and recommended recording settings.

For benchmarks, all backends use the same deterministic initial state and semi-implicit Euler integration.

## 4. Download from GitHub

On Linux, WSL2, Windows (Git), or TACC:

```bash
git clone https://github.com/YOUR_USERNAME/N-Body-Particle-Simulation.git
cd N-Body-Particle-Simulation
```

Replace `YOUR_USERNAME` with the repository owner's username.

For subsequent updates:

```bash
git pull --ff-only
```

Run the commands below from the project root.

## 5. Building the Project

### 5.1 Linux / Ubuntu / WSL2

Install dependencies:

```bash
sudo apt update
sudo apt install -y build-essential cmake git \
    libomp-dev libgl1-mesa-dev libglfw3-dev libglew-dev
```

Build CPU/OpenMP with OpenGL visualization:

```bash
cmake -S . -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DNBODY_ENABLE_CUDA=OFF \
    -DNBODY_ENABLE_OPENGL=ON \
    -DNBODY_BUILD_TESTS=ON

cmake --build build -j 4
ctest --test-dir build --output-on-failure
```

For a headless Linux machine, use `-DNBODY_ENABLE_OPENGL=OFF`.

Executables are located in `build/`.

### 5.2 Windows (Visual Studio 2022)

Requirements:

- Visual Studio 2022 with **Desktop development with C++**.
- CMake and Windows SDK.
- Optional GLFW/GLEW development libraries for the OpenGL viewer.
- Optional NVIDIA CUDA Toolkit for GPU builds.

From **Developer PowerShell**, build the CPU/OpenMP version:

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 `
    -DNBODY_ENABLE_CUDA=OFF `
    -DNBODY_ENABLE_OPENGL=OFF `
    -DNBODY_BUILD_TESTS=ON

cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Executables will be in:

```text
build\Release\
```

To build the Windows interactive viewer, install GLFW and GLEW (for example through vcpkg), configure CMake with the appropriate vcpkg toolchain, and enable `NBODY_ENABLE_OPENGL=ON`.

To build CUDA on Windows, use a compatible Visual Studio version, NVIDIA driver, and CUDA Toolkit, then enable `NBODY_ENABLE_CUDA=ON`.

**Note:** The default Windows commands above build headless CPU/OpenMP tools, not the graphical viewer.

### 5.3 TACC Lonestar6 (CUDA GPU)

Lonestar6 uses Linux, Slurm, and NVIDIA A100/H100 GPU nodes. Do not run benchmark workloads on login nodes.

Connect:

```bash
ssh YOUR_TACC_USERNAME@ls6.tacc.utexas.edu
```

After authentication, download the project into your working directory on `$SCRATCH`:

```bash
cd "$SCRATCH"
git clone https://github.com/YOUR_USERNAME/N-Body-Particle-Simulation.git
cd N-Body-Particle-Simulation
```

Inspect available compiler and CUDA modules:

```bash
module spider gcc
module spider cuda
module spider cmake
```

Load versions compatible with each other:

```bash
module load gcc
module load cuda
```

If CMake isn't available, load an appropriate CMake module.

Verify:

```bash
nvcc --version
```

Build the headless CUDA version:

```bash
cmake -S . -B build-cuda \
    -DCMAKE_BUILD_TYPE=Release \
    -DNBODY_ENABLE_CUDA=ON \
    -DNBODY_ENABLE_OPENGL=OFF \
    -DNBODY_BUILD_TESTS=ON

cmake --build build-cuda -j 8
```

Request an interactive A100 GPU session:

```bash
idev -p gpu-a100-small -N 1 -n 1 -t 00:30:00
```

Queue access depends on your allocation. If `gpu-a100-small` is unavailable, consult the current Lonestar6 queue guide.

Inside the allocated GPU compute session:

```bash
cd "$SCRATCH/N-Body-Particle-Simulation"

nvidia-smi

ctest --test-dir build-cuda --output-on-failure
```

Make sure CUDA is actually enabled and the GPU tests are not merely skipped.

For unattended or longer experiments, use a Slurm batch job instead of an interactive session.

Official Lonestar6 documentation:

https://docs.tacc.utexas.edu/hpc/lonestar6/

## 6. Running the Four Implementations

The supported backend names are:

| Implementation | Backend option |
|---|---|
| Sequential CPU | `sequential` |
| Multithreaded CPU | `openmp` |
| Naive CUDA GPU | `cuda-naive` |
| Tiled CUDA GPU | `cuda-tiled` |

### 6.1 Interactive Simulation

Requires a build with `NBODY_ENABLE_OPENGL=ON` and a graphical desktop.

**Sequential CPU:**

```bash
./build/nbody_viewer \
    --backend sequential \
    --scenario disk \
    --particles 1000
```

**OpenMP CPU (4 threads):**

```bash
./build/nbody_viewer \
    --backend openmp \
    --threads 4 \
    --scenario disk \
    --particles 1000
```

**Naive CUDA GPU:**

```bash
./build-cuda/nbody_viewer \
    --backend cuda-naive \
    --scenario disk \
    --particles 1000
```

**Tiled CUDA GPU:**

```bash
./build-cuda/nbody_viewer \
    --backend cuda-tiled \
    --scenario disk \
    --particles 1000
```

The CUDA viewer commands require a CUDA-enabled **and** OpenGL-enabled build on a supported graphical machine. The headless Lonestar6 build does not produce the viewer.

On WSL2, if hardware-accelerated OpenGL fails, try software rendering:

```bash
GALLIUM_DRIVER=llvmpipe ./build/nbody_viewer \
    --backend openmp --threads 4 \
    --scenario encounter --particles 1000
```

Software rendering can be slow and should not be used for physics performance measurements.

**Interactive controls:**

| Key / Input | Action |
|---|---|
| Space | Pause or resume |
| Left / Right arrow | Step frames |
| `+` / `-` | Adjust playback speed |
| `R` | Restart |
| Mouse drag | Orbit / pan camera |
| Scroll wheel | Zoom |
| `1`–`5` | Change scenario in live mode |
| Escape | Exit |

### 6.2 Run a Headless Simulation and Record It

Headless mode runs physics without rendering and can save positions to a `.nbody` file.

**Sequential CPU:**

```bash
./build/nbody_simulate \
    --backend sequential \
    --config experiments/configs/disk.json \
    --output experiments/recordings/disk-sequential.nbody
```

**OpenMP CPU (8 threads):**

```bash
./build/nbody_simulate \
    --backend openmp --threads 8 \
    --config experiments/configs/disk.json \
    --output experiments/recordings/disk-openmp.nbody
```

**Naive CUDA GPU (Lonestar6):**

```bash
./build-cuda/nbody_simulate \
    --backend cuda-naive \
    --integrator euler \
    --config experiments/configs/disk.json \
    --output experiments/recordings/disk-cuda-naive.nbody
```

**Tiled CUDA GPU (Lonestar6):**

```bash
./build-cuda/nbody_simulate \
    --backend cuda-tiled \
    --integrator euler \
    --config experiments/configs/disk.json \
    --output experiments/recordings/disk-cuda-tiled.nbody
```

CUDA requires the explicit `--integrator euler` override if the scenario configuration specifies leapfrog.

The default recording contains **1,800 frames played at 30 FPS**, giving 60 seconds of playback.

Recording generation is independent of playback speed. A simulation may take substantially longer than one minute to compute.

Available controls include:

```text
--steps
--record-interval
--fps
--duration-seconds
```

The recording writer refuses to overwrite existing files. Choose a new filename for each run.

### 6.3 Benchmarking

Benchmarks run without rendering or trajectory recording during timed measurements.

**Sequential CPU:**

```bash
./build/nbody_benchmark \
    --backend sequential \
    --scenario plummer \
    --particle-counts 1024,2048,4096,8192 \
    --steps 10 --repetitions 5 \
    --output experiments/results/sequential.csv
```

**OpenMP CPU (thread sweep):**

```bash
./build/nbody_benchmark \
    --backend openmp \
    --scenario plummer \
    --particle-counts 1024,2048,4096,8192 \
    --thread-counts 1,2,4,8 \
    --steps 10 --repetitions 5 \
    --output experiments/results/openmp.csv
```

**Naive CUDA GPU:**

```bash
./build-cuda/nbody_benchmark \
    --backend cuda-naive \
    --scenario plummer \
    --particle-counts 1024,2048,4096,8192 \
    --steps 10 --repetitions 5 \
    --output experiments/results/cuda-naive.csv
```

**Tiled CUDA GPU:**

```bash
./build-cuda/nbody_benchmark \
    --backend cuda-tiled \
    --scenario plummer \
    --particle-counts 1024,2048,4096,8192 \
    --steps 10 --repetitions 5 \
    --output experiments/results/cuda-tiled.csv
```

**Run every available backend in one benchmark:**

```bash
./build-cuda/nbody_benchmark \
    --backend all \
    --scenario plummer \
    --particle-counts 1024,2048,4096,8192,16384 \
    --thread-counts 1,2,4,8,16 \
    --steps 10 --repetitions 5 \
    --output experiments/results/all-backends.csv
```

On a CPU-only build, `--backend all` skips unavailable CUDA backends.

The CSV includes physics timing, speedup, OpenMP efficiency, and relevant CPU/GPU metadata.

For valid CPU/GPU performance comparisons, run all four implementations on the **same machine**.

### 6.4 OpenMP Scaling on a Many-Core CPU

For systems with more CPU cores, increase `--thread-counts`:

```bash
OMP_PLACES=cores OMP_PROC_BIND=spread \
./build/nbody_benchmark \
    --backend openmp \
    --scenario plummer \
    --particle-counts 4096,8192,16384 \
    --thread-counts 1,2,4,8,16,32,64,128 \
    --steps 10 --repetitions 5 \
    --output experiments/results/cpu-scaling.csv
```

Use 128 threads only if the machine and your allocated resources permit it. More threads do not necessarily mean better performance.

## 7. Playing Recorded Trajectories

Recordings are stored as `.nbody` files:

```text
experiments/recordings/
```

List available recordings:

```bash
ls -lh experiments/recordings/
```

Play a recording locally:

```bash
./build/nbody_viewer \
    --playback experiments/recordings/disk-openmp.nbody
```

On WSL2 with software rendering:

```bash
GALLIUM_DRIVER=llvmpipe ./build/nbody_viewer \
    --playback experiments/recordings/encounter-openmp.nbody
```

Substitute an actual filename if it differs.

**All four backends produce recordings readable by the same viewer.** CUDA-generated trajectories can be copied from TACC to a local machine and played without CUDA.

For example, from the local Linux terminal:

```bash
scp YOUR_TACC_USERNAME@ls6.tacc.utexas.edu:\
/FULL/REMOTE/PATH/disk-cuda-tiled.nbody \
    experiments/recordings/
```

Use the actual remote file path.

### Simulation speed versus playback speed

These are different concepts:

- **Compute speed:** how many N-body physics timesteps are calculated per second.
- **Physical timestep:** how much simulated time passes during each physics update.
- **Playback speed:** how quickly stored trajectory frames are displayed.

For a fixed experiment, a faster backend should reduce computation time without changing the intended physical time represented by the recording.

A 1,800-frame recording played at 30 FPS lasts 60 seconds regardless of how long its generation took.

## 8. Tests

Run numerical and correctness tests after building.

**Linux CPU build:**

```bash
ctest --test-dir build --output-on-failure
```

**Windows Release build:**

```powershell
ctest --test-dir build -C Release --output-on-failure
```

**CUDA build on an allocated GPU node:**

```bash
ctest --test-dir build-cuda --output-on-failure
```

Tests cover gravitational-force calculations, integrator behavior, deterministic initialization, conservation diagnostics, CPU/OpenMP agreement, approaching galaxy encounters, and trajectory round trips.

GPU correctness tests require an available NVIDIA GPU. Skipped tests are not equivalent to successful GPU verification.

## 9. Notes and Limitations

- All four performance backends use direct \(O(N^2)\) gravitational interactions.
- Barnes–Hut and OpenGL compute-shader solvers are not part of this project.
- The CUDA implementations currently support Euler, not leapfrog.
- FP32 CUDA results may differ slightly from CPU results because of floating-point rounding and GPU math instructions.
- Interactive viewer FPS is not a valid substitute for headless physics benchmarks.
- Large recordings and benchmark results are not committed to Git.
- CUDA compilation and performance must be verified on the target NVIDIA system.
- Source code adapted from reference implementations retains appropriate attribution and license notices.

## 10. References

- [TACC Lonestar6 User Guide](https://docs.tacc.utexas.edu/hpc/lonestar6/)
- [NVIDIA CUDA Documentation](https://docs.nvidia.com/cuda/)
- [OpenMP Documentation](https://www.openmp.org/specifications/)
