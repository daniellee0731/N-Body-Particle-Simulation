#pragma once

#include <memory>
#include <string>
#include <vector>

#include "nbody/ParticleState.h"
#include "nbody/SimulationConfig.h"

namespace nbody {

struct SolverTimings {
    double forceSeconds = 0.0;
    double integrationSeconds = 0.0;
    double transferSeconds = 0.0;
};

class Solver {
  public:
    virtual ~Solver() = default;
    virtual std::string name() const = 0;
    virtual bool supports(Integrator integrator) const = 0;
    virtual std::vector<Vec3f> accelerations(const ParticleState& state,
                                              const SimulationConfig& config) = 0;
    virtual void step(ParticleState& state, const SimulationConfig& config) = 0;
    virtual void synchronize(ParticleState&) const {}
    virtual SolverTimings timings() const = 0;
};

std::unique_ptr<Solver> makeSequentialSolver();
std::unique_ptr<Solver> makeOpenMPSolver(int threads = 0);
bool cudaBackendAvailable();
std::string hardwareDescription();
std::unique_ptr<Solver> makeCudaSolver(Backend backend, int blockSize = 256);
Backend parseBackend(const std::string& name);
const char* backendName(Backend backend);

}  // namespace nbody
