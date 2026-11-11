#include "CpuSolverBase.h"

#include <memory>
#include <stdexcept>
#include <string>

#ifdef NBODY_HAS_OPENMP
#include <omp.h>
#endif

namespace nbody {
namespace {

class OpenMPSolver final : public detail::CpuSolverBase {
  public:
    explicit OpenMPSolver(int threads) : CpuSolverBase(true, threads) {
        if (threads < 0) {
            throw std::invalid_argument("OpenMP thread count cannot be negative");
        }
    }

    std::string name() const override {
        return "openmp";
    }

  private:
    void computeAccelerations(const ParticleState& state, const SimulationConfig& config,
                              std::vector<Vec3f>& output) const override {
        output.resize(state.size());
        const float softeningSquared = config.softening * config.softening;
        const long long count = static_cast<long long>(state.size());
#ifdef NBODY_HAS_OPENMP
        const int threadCount = configuredThreads() > 0 ? configuredThreads() : omp_get_max_threads();
#pragma omp parallel for schedule(static) num_threads(threadCount)
#endif
        for (long long targetIndex = 0; targetIndex < count; ++targetIndex) {
            const auto i = static_cast<std::size_t>(targetIndex);
            const Vec3f target = state[i].position;
            float ax = 0.0f;
            float ay = 0.0f;
            float az = 0.0f;
            for (std::size_t j = 0; j < state.size(); ++j) {
                if (i == j) {
                    continue;
                }
                const float dx = state[j].position.x - target.x;
                const float dy = state[j].position.y - target.y;
                const float dz = state[j].position.z - target.z;
                const float radiusSquared = dx * dx + dy * dy + dz * dz + softeningSquared;
                const float inverseRadius = 1.0f / std::sqrt(radiusSquared);
                const float scale = config.gravity * state[j].mass * inverseRadius *
                                    inverseRadius * inverseRadius;
                ax += dx * scale;
                ay += dy * scale;
                az += dz * scale;
            }
            output[i] = {ax, ay, az};
        }
    }
};

}  // namespace

std::unique_ptr<Solver> makeOpenMPSolver(int threads) {
#ifndef NBODY_HAS_OPENMP
    (void)threads;
    throw std::runtime_error("OpenMP backend is unavailable in this build");
#else
    if (threads < 0) {
        throw std::invalid_argument("OpenMP thread count cannot be negative");
    }
    return std::make_unique<OpenMPSolver>(threads);
#endif
}
}  // namespace nbody
