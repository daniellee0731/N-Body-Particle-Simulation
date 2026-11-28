#pragma once

#include <cstdint>

namespace nbody {

enum class Integrator { SemiImplicitEuler, Leapfrog };
enum class Backend { Sequential, OpenMP, SimdSoa, BarnesHut, BarnesHutOpenMP, CudaNaive, CudaTiled, CudaPackedNaive, CudaPackedTiled, CudaFused, CudaBarnesHut };

struct SimulationConfig {
    float timestep = 0.005f;
    float gravity = 1.0f;
    float softening = 0.05f;
    Integrator integrator = Integrator::SemiImplicitEuler;
    std::uint64_t seed = 42;
};

}  // namespace nbody
