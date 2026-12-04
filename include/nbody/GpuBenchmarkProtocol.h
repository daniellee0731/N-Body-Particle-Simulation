#pragma once
#include <cmath>
#include <cstdint>
#include <stdexcept>
namespace nbody::gpu_benchmark {
struct Batch {
    double wallMs=0,buildMs=0,forceMs=0,integrationMs=0,gpuMs=0;
    std::uint64_t steps=0;
};
struct Sample : Batch {std::uint64_t batches=0;};
// Each callback resets the SAME initial state, runs two untimed steps, then
// measures exactly K steps. Only measured spans count towards minimumMs.
template<class MeasureBatch>
Sample measureAtLeast(int k,double minimumMs,std::uint64_t pilotBatches,MeasureBatch measureBatch) {
    if(k<1 || !(minimumMs>0) || !std::isfinite(minimumMs) || pilotBatches<1)
        throw std::invalid_argument("invalid fixed-trajectory sample settings");
    Sample r;
    do {
        const Batch b=measureBatch();
        if(b.steps!=static_cast<std::uint64_t>(k) || !(b.wallMs>0) ||
           !std::isfinite(b.wallMs) || !std::isfinite(b.buildMs) ||
           !std::isfinite(b.forceMs) || !std::isfinite(b.integrationMs) ||
           !std::isfinite(b.gpuMs) || b.buildMs<0 || b.forceMs<0 || b.integrationMs<0 || b.gpuMs<0)
            throw std::runtime_error("invalid measured batch: no valid positive timed span");
        r.wallMs+=b.wallMs;r.buildMs+=b.buildMs;r.forceMs+=b.forceMs;
        r.integrationMs+=b.integrationMs;r.gpuMs+=b.gpuMs;r.steps+=b.steps;++r.batches;
    } while(r.batches<pilotBatches || r.wallMs<minimumMs);
    return r;
}
}
