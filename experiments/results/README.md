# Benchmark results

Generated CSV outputs in this directory are disposable, host-specific benchmark artifacts and are ignored by Git. `local-final.csv` is regenerated after configuration changes using the common benchmark setup:

- float32 and semi-implicit Euler
- `gravity=1.0`, `softening=0.05`, `timestep=0.001`, `seed=42`
- two warmup steps, 30 measured steps, five repetitions
- default OpenMP thread counts 1, 2, 4, and 8

The official benchmark is independent of the scenario integrator in the JSON files. All backends receive the same deterministic initial conditions. For the local final CPU/OpenMP sweep, use:

```bash
./build/nbody_benchmark \
  --backend all \
  --scenario plummer \
  --particle-counts 1024,2048,4096,8192 \
  --thread-counts 1,2,4,8 \
  --steps 30 \
  --repetitions 5 \
  --output experiments/results/local-final.csv
```

The expected local result has 100 measurement records: four particle counts, sequential CPU plus four OpenMP thread settings, and five repetitions. When no CUDA device is available, CUDA rows are explicitly skipped. Keep ECELRC results in a separately named CSV and pass thread counts supported by the allocated machine and usage policy.
