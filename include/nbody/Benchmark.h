#pragma once

#include <cstddef>
#include <cstdint>

#include "nbody/SimulationConfig.h"
#include "nbody/Solver.h"

namespace nbody {

struct BenchmarkRecord {
    Backend backend = Backend::Sequential;
    std::size_t particleCount = 0;
    int threads = 1;
    int blockSize = 0;
    std::uint64_t seed = 0;
    std::size_t measuredSteps = 0;
    int repetition = 0;
    SolverTimings meanTimings;
    double meanStepSeconds = 0.0;
    double medianStepSeconds = 0.0;
    double interactionsPerSecond = 0.0;
    double speedup = 0.0;
    double parallelEfficiency = 0.0;
};

}  // namespace nbody
