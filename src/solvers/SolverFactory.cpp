#include "nbody/Solver.h"

#include <stdexcept>
#include <thread>

namespace nbody {

#ifndef NBODY_HAS_CUDA
bool cudaBackendAvailable() {
    return false;
}

std::string hardwareDescription() {
    return "CPU host; logical_threads=" +
           std::to_string(std::thread::hardware_concurrency());
}

std::unique_ptr<Solver> makeCudaSolver(Backend, int) {
    throw std::runtime_error("CUDA backend is not available in this build");
}
#endif

Backend parseBackend(const std::string& name) {
    if (name == "sequential") {
        return Backend::Sequential;
    }
    if (name == "openmp") {
        return Backend::OpenMP;
    }
    if (name == "cuda-naive") {
        return Backend::CudaNaive;
    }
    if (name == "cuda-tiled") {
        return Backend::CudaTiled;
    }
    throw std::invalid_argument("backend must be sequential, openmp, cuda-naive, or cuda-tiled");
}

const char* backendName(Backend backend) {
    switch (backend) {
        case Backend::Sequential:
            return "sequential";
        case Backend::OpenMP:
            return "openmp";
        case Backend::CudaNaive:
            return "cuda-naive";
        case Backend::CudaTiled:
            return "cuda-tiled";
    }
    return "unknown";
}

}  // namespace nbody
