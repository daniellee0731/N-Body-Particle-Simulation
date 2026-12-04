# GPU benchmark measurements

- `sweep/` contains the original exploratory A100 measurements.
- `confirmation/` contains the later A100 confirmation measurements, accuracy CSVs, hardware/environment metadata, prepared configuration, and derived summary tables.
- New TACC benchmark runs write job-specific CSVs in this directory using `scripts/tacc_gpu.sbatch`.

The historical measurements and their metadata are preserved as collected. They are not claimed as measurements of a binary rebuilt from the current branch. New runs are separate measurements and should be compared with the historical data only after accounting for their configurations and environment.

Run the CPU-only v2 analysis against the preserved confirmation data with:

```bash
python3 -m pip install -r scripts/gpu_analysis/requirements.txt
python3 scripts/gpu_analysis/analyze_gpu.py --output build/gpu-analysis
```

The analysis writes generated plots and reports to the ignored build directory; the original measurement CSVs are read-only inputs.
