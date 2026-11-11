#include "nbody/scientific/Simulation.h"

#include <chrono>
#include <stdexcept>

namespace nbody::scientific {
Simulation::Simulation(std::vector<Particle> p, SimulationConfig c, std::unique_ptr<Solver> s)
    : particles_(std::move(p)), config_(c), solver_(std::move(s)) {
    if (!solver_)
        throw std::invalid_argument("solver is required");
    if (!(c.timestep > 0) || !(c.gravity >= 0) || !(c.softening > 0))
        throw std::invalid_argument(
            "timestep and softening must be positive; gravity must be nonnegative");
}
void Simulation::step() {
    auto a = std::chrono::steady_clock::now();
    solver_->step(particles_, config_.timestep, config_.gravity, config_.softening,
                  config_.integrator);
    auto b = std::chrono::steady_clock::now();
    lastStepMs_ = std::chrono::duration<double, std::milli>(b - a).count();
    simulatedTime_ += config_.timestep;
    ++stepCount_;
}
void Simulation::reset(std::vector<Particle> p) {
    particles_ = std::move(p);
    lastStepMs_ = 0;
    simulatedTime_ = 0;
    stepCount_ = 0;
}
}  // namespace nbody::scientific
