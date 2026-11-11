#include "nbody/scientific/Solver.h"

#include <cmath>
#include <stdexcept>

namespace nbody::scientific {
void Solver::step(std::vector<Particle>& p, double dt, double G, double e, Integrator method) {
    if (!(dt > 0) || !std::isfinite(dt))
        throw std::invalid_argument("timestep must be finite and positive");
    const auto start = std::chrono::steady_clock::now();
    computeAccelerations(p, G, e, firstAccelerations_);
    const auto firstForceEnd = std::chrono::steady_clock::now();
    if (method == Integrator::SemiImplicitEuler) {
        for (std::size_t i = 0; i < p.size(); ++i) {
            p[i].velocity += firstAccelerations_[i] * dt;
            p[i].position += p[i].velocity * dt;
        }
        const auto end = std::chrono::steady_clock::now();
        timings_.forceSeconds = std::chrono::duration<double>(firstForceEnd - start).count();
        timings_.integrationSeconds = std::chrono::duration<double>(end - firstForceEnd).count();
    } else {
        for (std::size_t i = 0; i < p.size(); ++i)
            p[i].position += p[i].velocity * dt + firstAccelerations_[i] * (.5 * dt * dt);
        const auto positionEnd = std::chrono::steady_clock::now();
        computeAccelerations(p, G, e, nextAccelerations_);
        const auto secondForceEnd = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < p.size(); ++i)
            p[i].velocity += (firstAccelerations_[i] + nextAccelerations_[i]) * (.5 * dt);
        const auto end = std::chrono::steady_clock::now();
        timings_.forceSeconds = std::chrono::duration<double>(firstForceEnd - start).count() +
                                std::chrono::duration<double>(secondForceEnd - positionEnd).count();
        timings_.integrationSeconds =
            std::chrono::duration<double>(positionEnd - firstForceEnd).count() +
            std::chrono::duration<double>(end - secondForceEnd).count();
    }
    for (const auto& b : p)
        if (!std::isfinite(b.position.x) || !std::isfinite(b.position.y) ||
            !std::isfinite(b.position.z) || !std::isfinite(b.velocity.x) ||
            !std::isfinite(b.velocity.y) || !std::isfinite(b.velocity.z))
            throw std::runtime_error("nonfinite particle state");
}
}  // namespace nbody::scientific
