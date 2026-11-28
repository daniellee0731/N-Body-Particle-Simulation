# GPU results and provenance

- `a100_sweep_20261121/`: first exploratory A100 sweep. 187 units, 14,492 timing samples, 315 initial force-accuracy settings, 60 trajectory settings, 336 profiler launches. L2 hit ratios outside 0–100% are flagged; do not clamp or silently use them. Includes strategies not repeated in v2.
- `a100_v2_20261124/raw/`: unmodified nine files downloaded from the successful v2 collector. 51 units, 5,790 timing samples, 51 sampled accuracy settings. Three allocations used two physical A100 GPUs. Every timing sample reached at least 1,000 actual timed milliseconds.
- `a100_v2_20261124/analysis/`: derived Chinese explanation, offline HTML, PNG/SVG charts and tables. Open `START_HERE.html` locally; Markdown also works on GitHub. Original workstation paths in the audit/report describe analysis provenance, not required executable paths.
- `a100_v2_20261124/provenance/`: configuration and **pre-run** source/local-validation records from the v2 preparation package. The pre-run JSON is historical and does not override the successful collector status.

The v2 measurements were produced before this layout integration, based on upstream `f64319430e7aa9f4f5e31abaf1bed79fc714fc9d`. This branch ports the same GPU kernel file onto upstream `f227e000d2939f6d943de4bd5ce3d810fac38a6b` while preserving new CPU/viewer/milky_way changes. Existing results are not claimed as a fresh performance measurement of this branch's newly compiled binary. Use the check-only Slurm flow first; a full sweep is optional.

## Key v2 observations

- Plummer N=8,192: observed packed-tiled B128 vs screened naive B64, median of session paired speedups 1.631x.
- Plummer N=1,048,576: observed fused B512 vs screened naive B512, 1.074x.
- Plummer N=1,048,576, BH B256 theta=.5 vs predeclared fused B512: 4.355x, initial sampled force NRMS .320%.
- Plummer theta=.5 first tested N faster in all sessions: 57,344, vs predeclared packed-tiled B128; this is a discrete observation, not a universal exact threshold.
- Original tiling helped small N but was slower at large N. Packing was consistently useful in the tested comparisons. Branch removal alone often slowed the kernel. Fusion's isolated benefit was smaller than the whole optimized version's benefit.

Timing includes synchronous physics updates and per-step BH rebuilding, excludes initialization/transfers/rendering. Accuracy uses 256 sampled initial targets against independent FP64 all-source reference. No all-particle/long-term error bound, CPU-vs-GPU speedup, or new v2 profiler data is implied.

Original raw NCU reports, full run logs, binaries and large recording archives remain offline. Only analysis files were downloaded for v2, so its remote binary/source hashes and telemetry were not independently re-audited locally. See the analysis audit and the retained status/environment records.

Reproduce v2 charts with `python scripts/analyze_a100_v2.py --output build/gpu-analysis` after installing the optional analysis requirements. Slurm collection uses only Python's standard library.

See [integration/test instructions](../../../scripts/GPU_TESTING_zh.md).
