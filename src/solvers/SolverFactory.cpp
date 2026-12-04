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

std::unique_ptr<Solver> makeCudaSolver(Backend, int, float) {
    throw std::runtime_error("CUDA backend is not available in this build");
}
std::unique_ptr<Solver> makeGpuVariantSolver(const std::string&, int, float) {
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
    if (name == "simd-soa") {
        return Backend::SimdSoa;
    }
    if (name == "barnes-hut") {
        return Backend::BarnesHut;
    }
    if (name == "barnes-hut-openmp") {
        return Backend::BarnesHutOpenMP;
    }
    if (name == "cuda-naive") {
        return Backend::CudaNaive;
    }
    if (name == "cuda-tiled") {
        return Backend::CudaTiled;
    }
    if (name == "cuda-packed-naive") return Backend::CudaPackedNaive;
    if (name == "cuda-packed-tiled") return Backend::CudaPackedTiled;
    if (name == "cuda-fused") return Backend::CudaFused;
    if (name == "cuda-bh") return Backend::CudaBarnesHut;
    throw std::invalid_argument(
        "backend must be sequential, openmp, simd-soa, barnes-hut, barnes-hut-openmp, cuda-naive, cuda-tiled, cuda-packed-naive, cuda-packed-tiled, cuda-fused, or cuda-bh");
}

const char* backendName(Backend backend) {
    switch (backend) {
        case Backend::Sequential:
            return "sequential";
        case Backend::OpenMP:
            return "openmp";
        case Backend::SimdSoa:
            return "simd-soa";
        case Backend::BarnesHut:
            return "barnes-hut";
        case Backend::BarnesHutOpenMP:
            return "barnes-hut-openmp";
        case Backend::CudaNaive:
            return "cuda-naive";
        case Backend::CudaTiled:
            return "cuda-tiled";
        case Backend::CudaPackedNaive: return "cuda-packed-naive";
        case Backend::CudaPackedTiled: return "cuda-packed-tiled";
        case Backend::CudaFused: return "cuda-fused";
        case Backend::CudaBarnesHut: return "cuda-bh";

    }
    return "unknown";
}

BarnesHutSchedule parseBarnesHutSchedule(const std::string& name) {
    if (name == "static") return BarnesHutSchedule::Static;
    if (name == "dynamic-1") return BarnesHutSchedule::Dynamic1;
    if (name == "dynamic-8") return BarnesHutSchedule::Dynamic8;
    if (name == "dynamic-16") return BarnesHutSchedule::Dynamic16;
    if (name == "guided") return BarnesHutSchedule::Guided;
    throw std::invalid_argument(
        "Barnes-Hut schedule must be static, dynamic-1, dynamic-8, dynamic-16, or guided");
}

const char* barnesHutScheduleName(BarnesHutSchedule schedule) {
    switch (schedule) {
        case BarnesHutSchedule::Static:
            return "static";
        case BarnesHutSchedule::Dynamic1:
            return "dynamic-1";
        case BarnesHutSchedule::Dynamic8:
            return "dynamic-8";
        case BarnesHutSchedule::Dynamic16:
            return "dynamic-16";
        case BarnesHutSchedule::Guided:
            return "guided";
    }
    return "unknown";
}

}  // namespace nbody
