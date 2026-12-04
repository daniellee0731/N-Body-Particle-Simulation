# TACC expanded sweep results

COMPLETE

{"complete": 187}

Completed benchmark samples: 14492. Sampled force-accuracy settings: 315. Trajectory settings: 60. Exported counter launches: 336.

L2 launches outside 0..100%: 131; missing L2 values: 0. Full and reduced-cache captures remain separate.

## Timing and comparisons

All benchmark batches request K=4 timed steps after identical initialization and two untimed steps. Calibration sets the batch repetition count, not K. Upload/reset/download/warmup/rendering are excluded; synchronous full physics steps and event segments are retained. Actual timed duration may differ from its calibration target. BH includes per-step tree construction. Fused force time includes integration.

EXACT_PAIRED_SPEEDUP compares candidates with orig-naive:256 within the same unit and round; 5,000 bootstrap resamples describe within-unit variation. Screening chose one block per family at the nearest log2(N) anchor before exact confirmation. Do not treat these intervals as hardware-independent guarantees.

BH and direct performance run in separate units; cross-unit ratios are descriptive and not paired causal comparisons. Match N, scene, GPU and timing scope, and report approximation error. Never compare BH disk with direct Plummer as if the input were identical.

## Data quality

Only complete benchmark/error units enter primary CSVs. Partial per-attempt CSVs and logs remain under shards/. SHARD_STATUS lists every planned unit. No timeout or missing result becomes zero milliseconds.

Counter values come from replay/instrumented launches, not normal benchmark timing. Full and reduced-cache collections are separate measurements. Out-of-range ratios are preserved and flagged. Cache hit rate alone does not measure traffic saved; occupancy alone is not a speed score. Stall values use cycles per issued instruction, not wall-time percentages. BH profiles only traversal; build costs remain in benchmark build_ms.

Sampled FP64 force accuracy is not an all-particle/long-term error bound. Trajectory differences use the FP32 naive baseline; energy conservation is not measured.

## Files

- BENCH_RAW / BENCH_SUMMARY: full-step samples and medians.
- EXACT_PAIRED_SPEEDUP: fixed baseline comparisons.
- ACCURACY / TRAJECTORY: approximation evidence.
- COUNTERS_PER_LAUNCH / COUNTERS_SUMMARY: full vs reduced-cache captures.
- SHARD_STATUS: missing/failed/timed-out units.
- shards/*/attempts: immutable attempts, logs, telemetry and raw NCU reports.
