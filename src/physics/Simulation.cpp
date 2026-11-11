#include "nbody/Simulation.h"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace nbody {

Simulation::Simulation(ParticleState initial, SimulationConfig config,
                       std::unique_ptr<Solver> solver)
    : particles_(std::move(initial)), config_(config), solver_(std::move(solver)) {
    if (!solver_) throw std::invalid_argument("simulation solver is required");
    if (!solver_->supports(config_.integrator))
        throw std::invalid_argument("selected backend does not support requested integrator");
    validate();
}

void Simulation::step() {
    solver_->step(particles_, config_);
    ++stepCount_;
}

void Simulation::validate() const {
    solver_->synchronize(particles_);
    if (!(config_.timestep > 0.0f) || !std::isfinite(config_.timestep) ||
        !(config_.gravity >= 0.0f) || !std::isfinite(config_.gravity) ||
        !(config_.softening > 0.0f) || !std::isfinite(config_.softening))
        throw std::invalid_argument("invalid simulation parameters");
    for (const auto& particle : particles_) {
        if (!(particle.mass >= 0.0f) || !std::isfinite(particle.mass) ||
            !std::isfinite(particle.position.x) || !std::isfinite(particle.position.y) ||
            !std::isfinite(particle.position.z) || !std::isfinite(particle.velocity.x) ||
            !std::isfinite(particle.velocity.y) || !std::isfinite(particle.velocity.z))
            throw std::invalid_argument("initial state contains invalid or non-finite values");
    }
}

}  // namespace nbody
