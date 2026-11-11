# N-Body Particle Simulation

A direct-gravity simulation and benchmark framework with sequential CPU, OpenMP CPU, naive CUDA, and tiled CUDA solvers. Build it on the machine where you intend to run it; binaries are specific to the operating system, CPU architecture, compiler, and CUDA environment.

## Project folder

```text
N-Body-Particle-Simulation/
├── build/                 local build output (generated, ignored by Git)
├── include/               public C++ interfaces
├── src/                   physics, solvers, apps, recording, viewer
├── experiments/
│   ├── configs/            five JSON experiment presets
│   ├── recordings/         generated .nbody files and manifest
│   └── results/            generated CSV files and manifest
├── tests/                 correctness and scientific tests
└── scripts/               benchmark helper
```

Run commands from this folder. `experiments/recordings/` contains six checked 1,800-frame files. `experiments/results/cpu-scaling-updated.csv` contains the recent CPU scaling sweep. Both folders have a README with their contents. Large generated files are excluded from Git; copy them separately when sharing a full working folder, or regenerate them with the commands below.

## Quick setup

Requirements: CMake 3.20+, C++17 compiler, and OpenMP. GLFW, GLEW, and OpenGL add the viewer. CUDA is optional and requires an NVIDIA GPU, driver, Toolkit, and compatible host compiler.

### Linux

Ubuntu/Debian example:

```bash
sudo apt update
sudo apt install build-essential cmake git libomp-dev libgl1-mesa-dev libglfw3-dev libglew-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNBODY_ENABLE_CUDA=OFF -DNBODY_ENABLE_OPENGL=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

For headless builds use `-DNBODY_ENABLE_OPENGL=OFF`. Other Linux distributions need equivalent development packages.

### macOS

Install Xcode command-line tools and Homebrew, then:

```bash
xcode-select --install
brew install cmake libomp glfw glew
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNBODY_ENABLE_CUDA=OFF \
  -DNBODY_ENABLE_OPENGL=ON -DOpenMP_ROOT="$(brew --prefix libomp)"
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Current Macs are CPU targets. CUDA 10.2 was NVIDIA's final macOS Toolkit release; use a supported Linux or Windows NVIDIA machine for CUDA ([NVIDIA release notes](https://docs.nvidia.com/cuda/archive/10.2/cuda-toolkit-release-notes/index.html)). If Homebrew OpenMP is not found, set `CMAKE_PREFIX_PATH` to `$(brew --prefix libomp)`.

### Windows

Install Visual Studio 2022 with **Desktop development with C++**, CMake tools, and the Windows SDK. In Developer PowerShell:

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 `
  -DNBODY_ENABLE_CUDA=OFF -DNBODY_ENABLE_OPENGL=OFF -DNBODY_BUILD_TESTS=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Executables are under `build\Release\`. For the viewer, install GLFW and GLEW (for example, with [vcpkg](https://learn.microsoft.com/vcpkg/get_started/get-started)) and configure a fresh build folder with the vcpkg toolchain and `-DNBODY_ENABLE_OPENGL=ON`. MSVC OpenMP is enabled through CMake's OpenMP discovery ([MSVC OpenMP option](https://learn.microsoft.com/cpp/build/reference/openmp-enable-openmp-2-0-support)). For a Windows CUDA build, install an NVIDIA driver and a Toolkit supporting your Visual Studio version, then configure a fresh folder with `-DNBODY_ENABLE_CUDA=ON` and `-DNBODY_ENABLE_OPENGL=OFF`. See the [NVIDIA Toolkit compatibility/download page](https://developer.nvidia.com/cuda-downloads).

### Linux/Windows CUDA build

On an NVIDIA machine with compatible `nvcc` and host compiler:

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DNBODY_ENABLE_CUDA=ON -DNBODY_ENABLE_OPENGL=OFF -DNBODY_BUILD_TESTS=ON
cmake --build build-cuda -j
ctest --test-dir build-cuda --output-on-failure
```

Check `nvcc --version` and `nvidia-smi` first. If CUDA is unavailable, CMake reports that CUDA was disabled and builds CPU targets.

## Scenarios and physics

All performance backends solve direct (O(N^2)) softened Newtonian gravity:

\[
\mathbf a_i=G\sum_{j\ne i}m_j\frac{\mathbf r_j-\mathbf r_i}{(\lVert\mathbf r_j-\mathbf r_i\rVert^2+\epsilon^2)^{3/2}}.
\]

`softening` means \(\epsilon\); the default dimensionless gravity constant is `G=1`. The shared performance path uses single precision and semi-implicit Euler. CPU scientific solvers use double precision and support leapfrog; CUDA currently supports Euler only. CUDA `rsqrtf()` can round differently from CPU square-root division. Unsafe fast math is off.

| Config | Default particles | Initial state and assumptions |
|---|---:|---|
| `two_body` | 2 | analytical equal-mass circular binary; correctness case |
| `plummer` | 2,048 | Plummer density with bound isotropic velocities |
| `disk` | 4,096 | flattened rotating disk; no central mass or external potential |
| `encounter` | 4,096 | two rotating disks with inward bulk motion and preserved memberships |
| `collapse` | 2,048 | spherical Plummer positions with zero initial velocity |

Each `experiments/configs/*.json` file also defines the seed, gravity, softening, timestep, integrator, recommended steps, and 60-second/30-FPS playback defaults. CUDA runs with the four leapfrog configs must explicitly select `--integrator euler`.

## Simulate and create recordings

`nbody_simulate` runs headlessly. A recording defaults to 1,800 frames: the initial state plus 1,799 steps, sampled every step. Playback duration is not wall-clock runtime or physical simulation time. The writer refuses to overwrite an existing file, so choose a fresh name when rerunning.

Run a selected preset:

```bash
./build/nbody_simulate --backend sequential --config experiments/configs/two_body.json --steps 12566
./build/nbody_simulate --backend openmp --threads 8 --config experiments/configs/disk.json \
  --output experiments/recordings/disk-openmp-run.nbody
```

Generate recordings for all five presets with OpenMP:

```bash
for scenario in two_body plummer disk encounter collapse; do
  ./build/nbody_simulate --backend openmp --threads 4 \
    --config "experiments/configs/${scenario}.json" \
    --output "experiments/recordings/${scenario}-openmp-run.nbody"
done
```

Windows PowerShell equivalent (executable path uses Visual Studio's Release folder):

```powershell
$sim = ".\build\Release\nbody_simulate.exe"
foreach ($scenario in @("two_body", "plummer", "disk", "encounter", "collapse")) {
  & $sim --backend openmp --threads 4 `
    --config ".\experiments\configs\$scenario.json" `
    --output ".\experiments\recordings\$scenario-openmp-run.nbody"
  if ($LASTEXITCODE -ne 0) { throw "recording failed: $scenario" }
}
```

Other backends use the same initial conditions and configs:

```bash
./build/nbody_simulate --backend sequential --scenario disk --particles 5000 --steps 1000
./build/nbody_simulate --backend openmp --threads 16 --scenario disk --particles 5000 --steps 1000
./build-cuda/nbody_simulate --backend cuda-naive --integrator euler \
  --config experiments/configs/encounter.json --output experiments/recordings/encounter-naive.nbody
./build-cuda/nbody_simulate --backend cuda-tiled --integrator euler \
  --config experiments/configs/encounter.json --output experiments/recordings/encounter-tiled.nbody
```

Use `--steps`, `--record-interval`, `--fps`, and `--duration-seconds` to change the recording. A 4,096-particle 1,800-frame trajectory is about 85 MiB.

## Interactive viewer and playback

The viewer needs OpenGL 4.1, GLFW, and GLEW. Live mode computes using a selected CPU backend or available CUDA backend. Playback computes no physics and accepts a trajectory from any backend.

```bash
./build/nbody_viewer --backend openmp --threads 8 --scenario encounter --particles 4096
./build/nbody_viewer --playback experiments/recordings/encounter-openmp.nbody
```

Windows executable: `build\Release\nbody_viewer.exe`. Controls: Escape quits, Space pauses, arrow keys step, `+`/`-` changes speed, `R` restarts, mouse drag orbits/pans, wheel zooms, and keys 1–5 change live scenario. TACC compute nodes are headless; play recordings on a desktop.

## Benchmarks, including more than 8 threads

The benchmark uses semi-implicit Euler, shared deterministic initial states, two warm-up steps, and repeated runs. It excludes initialization, allocation, recording, CSV output, and diagnostics. CSV columns include force/integration/step time, interactions per second, speedup, OpenMP efficiency, transfer time, compiler, and hardware metadata. Compare CPU/GPU timing only on the same host.

Default sweep uses 1, 2, 4, and 8 OpenMP threads:

```bash
./build/nbody_benchmark --backend all --scenario plummer \
  --particle-counts 1024,2048,4096,8192,16384 --steps 10 --repetitions 5 \
  --output experiments/results/cpu-scaling.csv
```

Set an extended thread sweep with `--thread-counts`. Use only counts supported by the allocated node; on TACC, request a single node for this OpenMP program and stay within the cores granted by that system/queue.

```bash
./build/nbody_benchmark --backend all --scenario plummer \
  --particle-counts 4096,8192,16384 --thread-counts 1,2,4,8,16,32,48 \
  --steps 10 --repetitions 5 --output experiments/results/tacc-thread-scaling.csv
```

`--threads N` remains available for one OpenMP thread count. The Python helper also accepts `--thread-counts 1,2,4,8,16,32`. For example:

```bash
python3 scripts/run_benchmarks.py --executable ./build/nbody_benchmark \
  --thread-counts 1,2,4,8,16,32 --output experiments/results/thread-scaling.csv
```

Use `--backend sequential` or `--backend openmp` for CPU-only sweeps. `--backend all` explicitly skips CUDA if unavailable; CUDA timings use CUDA events and report host/device transfers separately. A full CSV is written to `experiments/results/`.

## UT Austin ECE LRC and TACC

### ECE LRC

Copy/clone this folder to an ECE Linux or Windows workstation and use that OS's setup above. The available machines and remote access are managed by [ECE IT](https://cloud.wikis.utexas.edu/wiki/spaces/eceit/pages/37752870/ECE+Linux+Application+Servers). On Linux, check `nproc`, `cmake --version`, compiler version, and any available `module` commands. Check `nvidia-smi` and `nvcc --version` on the specific workstation before using CUDA; do not assume every LRC machine has an NVIDIA GPU. Benchmark thread counts up to the cores available on that machine.

### TACC

Use the current guide for the system your allocation permits: [Stampede3](https://docs.tacc.utexas.edu/hpc/stampede3/), [Vista](https://docs.tacc.utexas.edu/hpc/vista/), or [Horizon](https://docs.tacc.utexas.edu/hpc/horizon/). Queue names, modules, GPU request flags, and CPU architectures differ; Horizon is currently access-restricted. On a login node, inspect modules/queues with `module spider cuda`, `module spider gcc`, `module spider cmake`, and `module avail`, and `sinfo`/`qlimits`. Build with the system's compatible compiler/CUDA modules and run compute only through that system's scheduler. TACC recommends Scratch for working files and outputs. See its current [software/module guide](https://docs.tacc.utexas.edu/basics/software/).

Example build after entering your project copy in `$SCRATCH` and loading module versions supported on that system:

```bash
module reset
module spider gcc
module spider cuda
module load gcc
module load cuda
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DNBODY_ENABLE_CUDA=ON -DNBODY_ENABLE_OPENGL=OFF
cmake --build build-cuda -j 8
```

For an OpenMP thread sweep, run inside an allocated single-node job and match `--thread-counts` to the granted cores. On a TACC GPU node, run the CUDA variant in the same allocation as the sequential/OpenMP variants for fair comparisons. Follow that machine's GPU queue/resource syntax; do not copy Slurm flags across systems. Copy `.nbody` files back under `experiments/recordings/` on your desktop for playback.

Example CPU/OpenMP batch script (replace the queue and allocation placeholders using your system guide; submit with `sbatch nbody-benchmark.slurm`):

```bash
#!/bin/bash
#SBATCH -J nbody-scale
#SBATCH -o nbody-scale-%j.out
#SBATCH -p <CPU_QUEUE>
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:30:00
#SBATCH -A <ALLOCATION>

module reset
module load gcc
cd "$SCRATCH/N-Body-Particle-Simulation"
./build/nbody_benchmark --backend openmp --scenario plummer \
  --particle-counts 4096,8192,16384 --thread-counts 1,2,4,8,16,32,48 \
  --steps 10 --repetitions 5 \
  --output experiments/results/tacc-thread-scaling.csv
```

Remove thread counts that exceed the CPU cores granted on the selected node. The program does not cap the requested count to the scheduler allocation.

## Tests and limits

Run `ctest --test-dir build --output-on-failure` (Windows: add `-C Release`). Tests cover force and integrator behavior, deterministic presets, conservation, CPU/OpenMP agreement, invalid states, encounter approach, and trajectory round trips. CUDA runtime checks are explicitly skipped in CPU-only builds. CUDA compilation/runtime and graphical playback should be validated on each target host; they have not been tested on every OS/cluster listed above.

No Barnes–Hut or OpenGL compute-shader solver is included. CUDA uses `rsqrtf()` and may differ numerically from CPU. Reused CUDA kernel organization carries required MIT license terms and provenance in its source header.
