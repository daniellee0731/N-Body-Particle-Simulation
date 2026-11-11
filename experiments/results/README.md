# Benchmark results

`cpu-scaling-updated.csv` contains the refreshed CPU sweep run from this project folder with GCC 13.3.0 on the available Linux host (8 logical threads). It used the Plummer initialization, counts 1,024–16,384, 3 measured steps per repetition, and 3 repetitions. The benchmark performs two warm-up steps. CUDA was not available and was explicitly skipped. Each speedup is sequential median step time divided by the matching OpenMP median step time.

| Particles | OpenMP 1 thread | 2 threads | 4 threads | 8 threads |
|---:|---:|---:|---:|---:|
| 1,024 | 0.91× | 1.72× | 1.71× | 3.22× |
| 2,048 | 1.03× | 1.91× | 1.94× | 3.32× |
| 4,096 | 0.94× | 1.53× | 1.98× | 3.06× |
| 8,192 | 0.95× | 1.54× | 2.35× | 3.11× |
| 16,384 | 0.90× | 1.41× | 2.33× | 2.58× |

Reproduce with:

```bash
./build/nbody_benchmark --backend all --scenario plummer \
  --particle-counts 1024,2048,4096,8192,16384 --steps 3 --repetitions 3 \
  --output experiments/results/cpu-scaling.csv
```

These timings are specific to this host and run and should not be presented as a CPU/GPU speedup or as a guarantee of linear thread scaling. Run CPU and GPU variants on the same allocated machine for a hardware comparison. CSV files are ignored by Git; this README and table are the small, tracked summary.
