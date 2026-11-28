## Benchmark results

Generated CSVs are host-specific outputs ignored by Git. Keep each run under a unique filename; the benchmark opens `--output` in truncate mode. Preserve earlier results when repeating a run.

## Backends and methodology

The benchmark supports sequential and OpenMP direct CPU, experimental SIMD/SoA, sequential and OpenMP Barnes–Hut, and naive and tiled CUDA direct solvers. It uses float32, semi-implicit Euler, gravity 1, softening 0.05, timestep 0.001, seed 42, two warmup steps, five measured steps, and three repetitions by default. Particle counts and repetition lengths can be set with `--particle-counts`, `--steps`, and `--repetitions`.

Each backend receives the same deterministic initial state for a given scenario and particle count. The CSV has one row per repetition; `median_repetition_mean_step_seconds` is the median of repetition mean step times. CPU wall-step time includes force calculation and integration. Barnes–Hut rebuilds and aggregates its tree as part of each force evaluation. Its CSV rows report theta, schedule, tree timings and work counters, plus direct-relative mean, P95, maximum, normalized RMS, maximum absolute, and RMS absolute acceleration errors.

CUDA keeps simulation state resident on the device for measured steps. CUDA events time force and integration, and the step synchronizes before completing. Wall-step timing excludes warmup allocation and initial host-to-device upload. The final device-to-host state readback is timed separately; `transfer_inclusive_step_seconds` adds that one final readback amortized over measured steps. It does not represent per-step transfers. CUDA allocation and initial upload are not separately timed.

## OpenMP thread counts and schedules

The benchmark CLI accepts thread counts 1 through 128. Local development runs should use only 1, 2, and 4; `scripts/run_benchmarks.py` keeps that local limit. For Lonestar6 runs, select thread counts explicitly and capture the job's effective CPU affinity and NUMA layout separately.

OpenMP Barnes–Hut schedules are `static`, `dynamic-1`, `dynamic-8`, `dynamic-16`, and `guided`. A controlled schedule sweep can use:

```bash
./build/nbody_benchmark \
  --backend barnes-hut-openmp \
  --scenario plummer \
  --particle-counts 4096,8192 \
  --theta-values 0.5,0.7 \
  --thread-counts 4,8,16,32,64,128 \
  --barnes-schedules static,dynamic-1,dynamic-16,guided \
  --steps 20 \
  --repetitions 3 \
  --output experiments/results/bh-schedules-run-id.csv
```

The sequential Barnes–Hut accuracy sweep uses all requested opening angles:

```bash
./build/nbody_benchmark \
  --backend barnes-hut \
  --scenario plummer \
  --particle-counts 1024,2048,4096,8192 \
  --theta-values 0.2,0.3,0.5,0.7,1.0 \
  --steps 20 \
  --repetitions 3 \
  --output experiments/results/bh-accuracy-run-id.csv
```

## Result provenance

Earlier ECELRC and local-machine measurements are exploratory and must remain labeled with their original host and configuration. They are not final Lonestar6 results. Identify final Lonestar6 CSVs by job ID, source revision, compiler/toolkit, hardware, and run configuration in a separate manifest. Do not overwrite earlier outputs or treat generated CSVs as source files.

For context, the exploratory N=4096 local sweep reported:

| Theta | Step time (ms) | Normalized RMS error | P95 relative error |
|---:|---:|---:|---:|
| 0.2 | 73.70 | 0.008% | 0.021% |
| 0.3 | 63.35 | 0.039% | 0.066% |
| 0.5 | 41.27 | 0.230% | 0.397% |
| 0.7 | 25.93 | 0.647% | 1.203% |
| 1.0 | 14.01 | 1.956% | 3.526% |

These are exploratory local timings, not Lonestar6 measurements or universal accuracy guarantees. Distribution and initial state affect the error.

The benchmark records backend, theta, schedule, particle count, threads, block size, precision, integrator, timestep, softening, gravity, seed, steps, repetitions, timings, speedups, error metrics, compiler, and hardware description. Supplement it with a job manifest for the Git revision, hostname, Slurm job ID, CUDA toolkit and selected GPU, affinity settings, and NUMA topology.
