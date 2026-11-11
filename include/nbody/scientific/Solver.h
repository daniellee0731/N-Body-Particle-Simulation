#pragma once
#include <chrono>
#include <memory>
#include <vector>

#include "nbody/scientific/Particle.h"

namespace nbody::scientific {
enum class Integrator { SemiImplicitEuler, Leapfrog };
struct SolverTimings {
    double forceSeconds = 0, integrationSeconds = 0;
};
// A backend advances a shared host state by dt. Future GPU backends may retain device
// buffers between calls and copy positions to host only when Simulation requests rendering data.
class Solver {
   public:
    virtual ~Solver() = default;
    void step(std::vector<Particle>& particles, double dt, double G, double softening,
              Integrator integrator = Integrator::SemiImplicitEuler);
    virtual std::vector<Vec3> accelerations(const std::vector<Particle>& particles, double G,
                                            double softening) const = 0;
    virtual void computeAccelerations(const std::vector<Particle>& particles, double G,
                                      double softening, std::vector<Vec3>& output) const {
        output = accelerations(particles, G, softening);
    }
    SolverTimings lastTimings() const {
        return timings_;
    }

   protected:
    std::vector<Vec3> firstAccelerations_, nextAccelerations_;
    SolverTimings timings_{};
};
std::unique_ptr<Solver> makeSequentialSolver();
std::unique_ptr<Solver> makeOpenMPSolver(int threads = 0);

}  // namespace nbody::scientific
