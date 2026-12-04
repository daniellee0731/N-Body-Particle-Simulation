#pragma once

#include <cstdint>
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
    double allocationSeconds = 0.0;
    double preprocessingSeconds = 0.0;
    double treeBuildSeconds = 0.0;
    double massAggregationSeconds = 0.0;
    double forceTraversalSeconds = 0.0;
    std::uint64_t treeNodesVisited = 0;
    std::uint64_t acceptedApproximations = 0;
    std::uint64_t directInteractions = 0;
};

enum class BarnesHutSchedule { Static, Dynamic1, Dynamic8, Dynamic16, Guided };

class Solver {
  public:
    virtual ~Solver() = default;
    virtual std::string name() const = 0;
    virtual bool supports(Integrator integrator) const = 0;
    virtual std::vector<Vec3f> accelerations(const ParticleState& state,
                                              const SimulationConfig& config) = 0;
    // Explicitly upload/reset GPU state. CPU solvers already operate on the
    // caller's host state, so their default implementation does no extra work.
    virtual void upload(const ParticleState&, const SimulationConfig&) {}
    virtual void step(ParticleState& state, const SimulationConfig& config) = 0;
    virtual void synchronize(ParticleState&) const {}
    virtual SolverTimings timings() const = 0;
};

std::unique_ptr<Solver> makeSequentialSolver();
std::unique_ptr<Solver> makeOpenMPSolver(int threads = 0);
std::unique_ptr<Solver> makeSimdSoaSolver();
std::unique_ptr<Solver> makeBarnesHutSolver(float theta = 0.5f);
std::unique_ptr<Solver> makeOpenMPBarnesHutSolver(
    float theta = 0.5f, int threads = 0,
    BarnesHutSchedule schedule = BarnesHutSchedule::Static);
BarnesHutSchedule parseBarnesHutSchedule(const std::string& name);
const char* barnesHutScheduleName(BarnesHutSchedule schedule);
bool cudaBackendAvailable();
std::string hardwareDescription();
std::unique_ptr<Solver> makeCudaSolver(Backend backend, int blockSize = 256, float theta = 0.5f);
// Research variants share the same production adapter and resident-state rules.
std::unique_ptr<Solver> makeGpuVariantSolver(const std::string& variant,
                                           int blockSize = 256, float theta = 0.5f);
Backend parseBackend(const std::string& name);
const char* backendName(Backend backend);

}  // namespace nbody
