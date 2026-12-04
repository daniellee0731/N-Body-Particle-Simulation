# Optional GPU result analysis

`analyze_gpu.py` validates and recomputes summary tables from the preserved A100 confirmation CSVs. It uses only the Python standard library, runs on the CPU, and does not build or execute the CUDA solver. The inputs are under `experiments/results/gpu/confirmation/`; output defaults to `build/gpu-analysis/`.

Run it from the repository root:

```bash
python3 scripts/gpu_analysis/analyze_gpu.py --output build/gpu-analysis
```
