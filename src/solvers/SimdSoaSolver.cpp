#include "CpuSolverBase.h"

#include <chrono>
#include <memory>
#include <string>
#include <vector>

namespace nbody {
namespace {

class SimdSoaSolver final : public detail::CpuSolverBase {
  public:
    SimdSoaSolver() : CpuSolverBase(false, 1) {}

    std::string name() const override {
        return "simd-soa";
    }

  private:
    void computeAccelerations(const ParticleState& state, const SimulationConfig& config,
                              std::vector<Vec3f>& output) const override {
        const std::size_t count = state.size();
        const bool needsAllocation = x_.capacity() < count || y_.capacity() < count ||
                                     z_.capacity() < count || mass_.capacity() < count ||
                                     output.capacity() < count;
        const auto allocationStart = Clock::now();
        x_.resize(count);
        y_.resize(count);
        z_.resize(count);
        mass_.resize(count);
        output.resize(count);
        if (needsAllocation) {
            detailed_.allocationSeconds += elapsed(allocationStart, Clock::now());
        }

        const auto preprocessingStart = Clock::now();
        for (std::size_t j = 0; j < count; ++j) {
            x_[j] = state[j].position.x;
            y_[j] = state[j].position.y;
            z_[j] = state[j].position.z;
            mass_[j] = state[j].mass;
        }
        detailed_.preprocessingSeconds += elapsed(preprocessingStart, Clock::now());

        const float softeningSquared = config.softening * config.softening;
        const long long sourceCount = static_cast<long long>(count);
        const auto traversalStart = Clock::now();
        for (std::size_t i = 0; i < count; ++i) {
            const float targetX = x_[i];
            const float targetY = y_[i];
            const float targetZ = z_[i];
            float ax = 0.0f;
            float ay = 0.0f;
            float az = 0.0f;
#ifdef NBODY_HAS_OPENMP
#pragma omp simd reduction(+ : ax, ay, az)
#endif
            for (long long sourceIndex = 0; sourceIndex < sourceCount; ++sourceIndex) {
                const auto j = static_cast<std::size_t>(sourceIndex);
                const float dx = x_[j] - targetX;
                const float dy = y_[j] - targetY;
                const float dz = z_[j] - targetZ;
                const float radiusSquared = dx * dx + dy * dy + dz * dz + softeningSquared;
                const float inverseRadius = 1.0f / std::sqrt(radiusSquared);
                // A particle's self term has zero displacement. Positive softening keeps
                // the denominator finite, so including it contributes exactly zero.
                const float scale = config.gravity * mass_[j] * inverseRadius *
                                    inverseRadius * inverseRadius;
                ax += dx * scale;
                ay += dy * scale;
                az += dz * scale;
            }
            output[i] = {ax, ay, az};
        }
        detailed_.forceTraversalSeconds += elapsed(traversalStart, Clock::now());
    }

    void resetDetailedTimings() const override {
        detailed_ = {};
    }

    SolverTimings detailedTimings() const override {
        return detailed_;
    }

    using Clock = std::chrono::steady_clock;
    static double elapsed(Clock::time_point start, Clock::time_point end) {
        return std::chrono::duration<double>(end - start).count();
    }

    // Retain capacity between force evaluations in a multi-step simulation.
    mutable std::vector<float> x_;
    mutable std::vector<float> y_;
    mutable std::vector<float> z_;
    mutable std::vector<float> mass_;
    mutable SolverTimings detailed_;
};

}  // namespace

std::unique_ptr<Solver> makeSimdSoaSolver() {
    return std::make_unique<SimdSoaSolver>();
}
}  // namespace nbody
