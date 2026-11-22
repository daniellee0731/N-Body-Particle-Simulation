#pragma once

#include <chrono>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "nbody/Solver.h"

#ifdef NBODY_HAS_OPENMP
#include <omp.h>
#endif

namespace nbody {
namespace detail {

class CpuSolverBase : public Solver {
  public:
    CpuSolverBase(bool parallel, int threads) : parallel_(parallel), threads_(threads) {}

    bool supports(Integrator) const override {
        return true;
    }

    std::vector<Vec3f> accelerations(const ParticleState& state,
                                     const SimulationConfig& config) override {
        validateConfig(config);
        validateState(state);
        resetDetailedTimings();
        std::vector<Vec3f> result;
        computeAccelerations(state, config, result);
        return result;
    }

    void step(ParticleState& state, const SimulationConfig& config) override {
        validateConfig(config);
        if (!supports(config.integrator)) {
            throw std::invalid_argument("solver does not support selected integrator");
        }

        resetDetailedTimings();
        const auto forceStart = Clock::now();
        computeAccelerations(state, config, first_);
        const auto forceEnd = Clock::now();
        if (config.integrator == Integrator::SemiImplicitEuler) {
            integrateEuler(state, first_, config.timestep);
            const auto end = Clock::now();
            timings_ = {elapsed(forceStart, forceEnd), elapsed(forceEnd, end), 0.0};
            return;
        }

        integratePositions(state, first_, config.timestep);
        const auto positionEnd = Clock::now();
        computeAccelerations(state, config, next_);
        const auto nextForceEnd = Clock::now();
        integrateLeapfrogVelocity(state, first_, next_, config.timestep);
        const auto end = Clock::now();
        timings_ = {elapsed(forceStart, forceEnd) + elapsed(positionEnd, nextForceEnd),
                    elapsed(forceEnd, positionEnd) + elapsed(nextForceEnd, end), 0.0};
    }

    SolverTimings timings() const override {
        SolverTimings result = timings_;
        const SolverTimings detailed = detailedTimings();
        result.allocationSeconds = detailed.allocationSeconds;
        result.preprocessingSeconds = detailed.preprocessingSeconds;
        result.treeBuildSeconds = detailed.treeBuildSeconds;
        result.massAggregationSeconds = detailed.massAggregationSeconds;
        result.forceTraversalSeconds = detailed.forceTraversalSeconds;
        result.treeNodesVisited = detailed.treeNodesVisited;
        result.acceptedApproximations = detailed.acceptedApproximations;
        result.directInteractions = detailed.directInteractions;
        return result;
    }

  protected:
    virtual void computeAccelerations(const ParticleState& state,
                                      const SimulationConfig& config,
                                      std::vector<Vec3f>& output) const = 0;

    virtual void resetDetailedTimings() const {}
    virtual SolverTimings detailedTimings() const { return {}; }

    template <typename Function>
    void forEachParticle(std::size_t count, const Function& function) const {
        const auto n = static_cast<long long>(count);
#ifdef NBODY_HAS_OPENMP
        if (parallel_) {
            const int threadCount = threads_ > 0 ? threads_ : omp_get_max_threads();
#pragma omp parallel for schedule(static) num_threads(threadCount)
            for (long long i = 0; i < n; ++i) {
                function(static_cast<std::size_t>(i));
            }
            return;
        }
#endif
        for (long long i = 0; i < n; ++i) {
            function(static_cast<std::size_t>(i));
        }
    }

    int configuredThreads() const {
        return threads_;
    }

  private:
    using Clock = std::chrono::steady_clock;

    static double elapsed(Clock::time_point start, Clock::time_point end) {
        return std::chrono::duration<double>(end - start).count();
    }

    static void validateConfig(const SimulationConfig& config) {
        if (!(config.timestep > 0.0f) || !std::isfinite(config.timestep) ||
            !(config.gravity >= 0.0f) || !std::isfinite(config.gravity) ||
            !(config.softening > 0.0f) || !std::isfinite(config.softening)) {
            throw std::invalid_argument(
                "timestep and softening must be positive; gravity must be nonnegative");
        }
    }

    static void validateState(const ParticleState& state) {
        for (const auto& particle : state) {
            if (!std::isfinite(particle.mass) || particle.mass < 0.0f ||
                !std::isfinite(particle.position.x) || !std::isfinite(particle.position.y) ||
                !std::isfinite(particle.position.z) || !std::isfinite(particle.velocity.x) ||
                !std::isfinite(particle.velocity.y) || !std::isfinite(particle.velocity.z)) {
                throw std::runtime_error("particle state contains invalid or non-finite values");
            }
        }
    }

    void integrateEuler(ParticleState& state, const std::vector<Vec3f>& acceleration,
                        float timestep) const {
        forEachParticle(state.size(), [&](std::size_t i) {
            auto& particle = state[i];
            const Vec3f a = acceleration[i];
            particle.velocity.x += a.x * timestep;
            particle.velocity.y += a.y * timestep;
            particle.velocity.z += a.z * timestep;
            particle.position.x += particle.velocity.x * timestep;
            particle.position.y += particle.velocity.y * timestep;
            particle.position.z += particle.velocity.z * timestep;
        });
    }

    void integratePositions(ParticleState& state, const std::vector<Vec3f>& acceleration,
                            float timestep) const {
        const float halfTimestepSquared = 0.5f * timestep * timestep;
        forEachParticle(state.size(), [&](std::size_t i) {
            auto& particle = state[i];
            particle.position.x +=
                particle.velocity.x * timestep + acceleration[i].x * halfTimestepSquared;
            particle.position.y +=
                particle.velocity.y * timestep + acceleration[i].y * halfTimestepSquared;
            particle.position.z +=
                particle.velocity.z * timestep + acceleration[i].z * halfTimestepSquared;
        });
    }

    void integrateLeapfrogVelocity(ParticleState& state, const std::vector<Vec3f>& first,
                                   const std::vector<Vec3f>& next, float timestep) const {
        const float halfTimestep = 0.5f * timestep;
        forEachParticle(state.size(), [&](std::size_t i) {
            state[i].velocity.x += (first[i].x + next[i].x) * halfTimestep;
            state[i].velocity.y += (first[i].y + next[i].y) * halfTimestep;
            state[i].velocity.z += (first[i].z + next[i].z) * halfTimestep;
        });
    }

    bool parallel_;
    int threads_;
    std::vector<Vec3f> first_;
    std::vector<Vec3f> next_;
    SolverTimings timings_;
};

}  // namespace detail
}  // namespace nbody
