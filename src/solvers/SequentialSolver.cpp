#include "CpuSolverBase.h"

#include <memory>
#include <string>

namespace nbody {
namespace {

class SequentialSolver final : public detail::CpuSolverBase {
  public:
    SequentialSolver() : CpuSolverBase(false, 1) {}

    std::string name() const override {
        return "sequential";
    }

  private:
    void computeAccelerations(const ParticleState& state, const SimulationConfig& config,
                              std::vector<Vec3f>& output) const override {
        output.resize(state.size());
        const float softeningSquared = config.softening * config.softening;
        for (std::size_t i = 0; i < state.size(); ++i) {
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

std::unique_ptr<Solver> makeSequentialSolver() {
    return std::make_unique<SequentialSolver>();
}
}  // namespace nbody
