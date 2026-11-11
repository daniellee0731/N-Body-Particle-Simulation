#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "nbody/ParticleState.h"
#include "nbody/SimulationConfig.h"
#include "nbody/Solver.h"

namespace nbody {

class Simulation {
  public:
    Simulation(ParticleState initial, SimulationConfig config, std::unique_ptr<Solver> solver);
    void step();
    void validate() const;
    const ParticleState& particles() const {
        solver_->synchronize(particles_);
        return particles_;
    }
    const SimulationConfig& config() const { return config_; }
    SolverTimings timings() const { return solver_->timings(); }
    std::uint64_t stepCount() const { return stepCount_; }

  private:
    mutable ParticleState particles_;
    SimulationConfig config_;
    std::unique_ptr<Solver> solver_;
    std::uint64_t stepCount_ = 0;
};

}  // namespace nbody
