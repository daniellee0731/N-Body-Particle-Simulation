# GPU confirmation results



COMPLETE



{
  "complete": true,
  "build_gate_passed": true,
  "sessions_planned": 3,
  "unit_status_counts": {
    "complete": 51
  },
  "benchmark_samples": 5790,
  "accuracy_settings": 51,
  "all_included_samples_reach_actual_minimum": true,
  "gpu_results": "NEW measured results",
  "note": "Empty/missing output is never interpreted as zero runtime. No NumPy dependency."
}



Wall time includes synchronous production physics updates and per-step BH tree construction. Allocation, upload/reset, warmup, readback, recording and rendering are excluded.

Fused force_ms includes integration; its integration_ms is residual event-span time, not a second kernel. In SolverTimings, treeBuildSeconds/forceTraversalSeconds are parts of forceSeconds, not extra totals.

Every batch resets the same initial state, runs 2 untimed steps, then K=4 timed steps. Actual accumulated timing must reach at least 1000 ms per sample.

Candidates and BH share scenario/N/round/allocation in this confirmation. Primary references were frozen before new measurements; see config.json.

SESSION_PAIRED_SPEEDUP: within-allocation median time ratios and pointwise percentile bootstrap intervals (5000 resamples). >1 is faster. No multiple-comparison correction.

ACROSS_SESSIONS: one paired-ratio median per independent allocation, then median/min/max across allocations. Separate allocations may reuse the same physical GPU. No pooled 30-round hardware-independent confidence interval.

BH error: 256 sampled targets on the INITIAL snapshot vs independent CPU FP64 all-source summation. Performance measures steps 3-6. This is not a per-step or long-term accuracy bound.
New production integration/strict-minimum protocol differs from the old sweep. Treat this as independent confirmation, not extra interchangeable repetitions of the old data.

| Unit | Baseline | Candidate | Sessions | Median speedup | Session range | Initial NRMS % |
|---|---|---|---|---|---|---|
|plummer_N8192|packed-tiled:128:0|bh:256:0.375|3|0.171x|0.171-0.172|0.3842246203873041|
|plummer_N8192|packed-tiled:128:0|bh:256:0.5|3|0.248x|0.248-0.251|0.6912856354088334|
|plummer_N8192|packed-tiled:128:0|bh:256:0.75|3|0.472x|0.471-0.478|1.7530256758243428|
|plummer_N32768|packed-naive:128:0|bh:256:0.375|3|0.348x|0.347-0.348|0.2502804046853803|
|plummer_N32768|packed-naive:128:0|bh:256:0.5|3|0.584x|0.583-0.584|0.46138347558335085|
|plummer_N32768|packed-naive:128:0|bh:256:0.75|3|1.301x|1.301-1.302|1.108445496009287|
|plummer_N49152|packed-tiled:512:0|bh:256:0.375|3|0.431x|0.428-0.434|0.22362674970270954|
|plummer_N49152|packed-tiled:512:0|bh:256:0.5|3|0.783x|0.782-0.789|0.4076800916189304|
|plummer_N49152|packed-tiled:512:0|bh:256:0.75|3|1.895x|1.892-1.924|1.0373107381927456|
|plummer_N57344|packed-tiled:128:0|bh:256:0.375|3|0.580x|0.580-0.594|0.217021276736931|
|plummer_N57344|packed-tiled:128:0|bh:256:0.5|3|1.142x|1.141-1.167|0.3954866697401539|
|plummer_N57344|packed-tiled:128:0|bh:256:0.75|3|2.845x|2.835-2.846|1.0169336581060198|
|plummer_N65536|packed-tiled:128:0|bh:256:0.375|3|0.525x|0.508-0.525|0.2134603422002026|
|plummer_N65536|packed-tiled:128:0|bh:256:0.5|3|1.068x|1.027-1.070|0.3964583403820983|
|plummer_N65536|packed-tiled:128:0|bh:256:0.75|3|2.783x|2.783-2.807|0.9466193808108094|
|plummer_N73728|packed-tiled:128:0|bh:256:0.375|3|0.586x|0.585-0.594|0.19898981356716589|
|plummer_N73728|packed-tiled:128:0|bh:256:0.5|3|1.187x|1.185-1.199|0.37313892658078224|
|plummer_N73728|packed-tiled:128:0|bh:256:0.75|3|3.427x|3.424-3.454|0.9492666681466203|
|plummer_N131072|packed-tiled:256:0|bh:256:0.375|3|0.658x|0.658-0.668|0.19356778977731587|
|plummer_N131072|packed-tiled:256:0|bh:256:0.5|3|1.356x|1.347-1.379|0.35748610974324385|
|plummer_N131072|packed-tiled:256:0|bh:256:0.75|3|4.607x|4.603-4.655|0.8540592838719975|
|plummer_N262144|packed-tiled:128:0|bh:256:0.375|3|0.885x|0.884-0.902|0.1808280126531577|
|plummer_N262144|packed-tiled:128:0|bh:256:0.5|3|1.858x|1.858-1.889|0.3262227494717773|
|plummer_N262144|packed-tiled:128:0|bh:256:0.75|3|6.316x|6.294-6.492|0.8687367872295308|
|plummer_N1048576|fused:512:0|bh:256:0.375|3|1.994x|1.991-2.008|0.17514031378898662|
|plummer_N1048576|fused:512:0|bh:256:0.5|3|4.355x|4.346-4.379|0.31957562474799683|
|plummer_N1048576|fused:512:0|bh:256:0.75|3|15.112x|15.008-15.226|0.7839463869559254|
|disk_N32768|fused:256:0|bh:256:0.375|3|1.743x|1.741-1.745|0.8093612001133115|
|disk_N32768|fused:256:0|bh:256:0.5|3|2.621x|2.617-2.626|1.5434639204708616|
|disk_N32768|fused:256:0|bh:256:0.75|3|4.685x|4.667-4.706|3.8548425660598786|
|disk_N65536|fused:256:0|bh:256:0.375|3|3.446x|3.434-3.456|0.7922247775608104|
|disk_N65536|fused:256:0|bh:256:0.5|3|5.521x|5.519-5.522|1.4143361699336818|
|disk_N65536|fused:256:0|bh:256:0.75|3|10.470x|10.452-10.560|3.20297949153782|
|disk_N262144|fused:256:0|bh:256:0.375|3|5.778x|5.752-5.865|0.5704317251824939|
|disk_N262144|fused:256:0|bh:256:0.5|3|11.112x|11.071-11.164|1.0806652358438462|
|disk_N262144|fused:256:0|bh:256:0.75|3|28.494x|28.345-28.567|2.6021529158551124|
|disk_N1048576|fused:256:0|bh:256:0.375|3|12.567x|12.565-12.712|0.5570905989745035|
|disk_N1048576|fused:256:0|bh:256:0.5|3|24.310x|24.267-24.578|1.050105269320983|
|disk_N1048576|fused:256:0|bh:256:0.75|3|73.089x|72.706-73.928|2.6589958479601328|
|collapse_N32768|fused:256:0|bh:256:0.375|3|0.482x|0.480-0.483|0.25178946789324963|
|collapse_N32768|fused:256:0|bh:256:0.5|3|0.804x|0.804-0.804|0.43789770207483625|
|collapse_N32768|fused:256:0|bh:256:0.75|3|1.767x|1.767-1.782|1.0386160803679874|
|collapse_N65536|fused:256:0|bh:256:0.375|3|0.649x|0.642-0.655|0.21481447838111525|
|collapse_N65536|fused:256:0|bh:256:0.5|3|1.262x|1.221-1.262|0.3915405383364619|
|collapse_N65536|fused:256:0|bh:256:0.75|3|3.429x|3.426-3.440|1.0382149062717652|
|collapse_N262144|fused:256:0|bh:256:0.375|3|0.845x|0.834-0.846|0.19391070708196803|
|collapse_N262144|fused:256:0|bh:256:0.5|3|1.697x|1.693-1.703|0.33198192467553295|
|collapse_N262144|fused:256:0|bh:256:0.75|3|5.946x|5.914-6.226|0.7975322716302691|
|collapse_N1048576|fused:256:0|bh:256:0.375|3|1.969x|1.963-1.986|0.175329371004973|
|collapse_N1048576|fused:256:0|bh:256:0.5|3|4.181x|4.168-4.212|0.32886818628611725|
|collapse_N1048576|fused:256:0|bh:256:0.75|3|14.414x|14.409-14.512|0.9194398876674158|
