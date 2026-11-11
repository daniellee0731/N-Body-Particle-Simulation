#pragma once
#include <memory>
#include <string>
#include <vector>

#include "nbody/scientific/Solver.h"

namespace nbody::scientific {
struct SimulationConfig {
    double timestep = 0.005, gravity = 1.0, softening = 0.05;
    Integrator integrator = Integrator::Leapfrog;
};
class Simulation {
   public:
    Simulation(std::vector<Particle> particles, SimulationConfig config,
               std::unique_ptr<Solver> solver);
    void step();
    std::vector<Particle>& particles() {
        return particles_;
    }
    const std::vector<Particle>& particles() const {
        return particles_;
    }
    std::vector<Vec3> accelerations(const std::vector<Particle>& state) const {
        return solver_->accelerations(state, config_.gravity, config_.softening);
    }
    SolverTimings lastTimings() const {
        return solver_->lastTimings();
    }
    void reset(std::vector<Particle> particles);
    const SimulationConfig& config() const {
        return config_;
    }
    double lastStepMs() const {
        return lastStepMs_;
    }
    double simulatedTime() const {
        return simulatedTime_;
    }
    std::uint64_t stepCount() const {
        return stepCount_;
    }

   private:
    std::vector<Particle> particles_;
    SimulationConfig config_;
    std::unique_ptr<Solver> solver_;
    double lastStepMs_ = 0, simulatedTime_ = 0;
    std::uint64_t stepCount_ = 0;
};

}  // namespace nbody::scientific
