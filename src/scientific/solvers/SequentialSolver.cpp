#include <cmath>
#include <stdexcept>

#include "nbody/scientific/Solver.h"

namespace nbody::scientific {
namespace {
void validate(const std::vector<Particle>& p, double G, double e) {
    if (!(G >= 0) || !(e > 0) || !std::isfinite(G) || !std::isfinite(e))
        throw std::invalid_argument("invalid force parameters");
    for (const auto& b : p)
        if (!std::isfinite(b.mass) || b.mass < 0 || !std::isfinite(b.position.x) ||
            !std::isfinite(b.position.y) || !std::isfinite(b.position.z) ||
            !std::isfinite(b.velocity.x) || !std::isfinite(b.velocity.y) ||
            !std::isfinite(b.velocity.z))
            throw std::runtime_error("nonfinite or invalid particle state");
}
class SequentialSolver final : public Solver {
   public:
    std::vector<Vec3> accelerations(const std::vector<Particle>& p, double G,
                                    double e) const override {
        std::vector<Vec3> a;
        computeAccelerations(p, G, e, a);
        return a;
    }
    void computeAccelerations(const std::vector<Particle>& p, double G, double e,
                              std::vector<Vec3>& a) const override {
        validate(p, G, e);
        a.resize(p.size());
        const double e2 = e * e;
        for (std::size_t i = 0; i < p.size(); ++i) {
            const double xi = p[i].position.x, yi = p[i].position.y, zi = p[i].position.z;
            double ax = 0, ay = 0, az = 0;
            for (std::size_t j = 0; j < p.size(); ++j)
                if (i != j) {
                    const double dx = p[j].position.x - xi, dy = p[j].position.y - yi,
                                 dz = p[j].position.z - zi;
                    const double r2 = dx * dx + dy * dy + dz * dz + e2;
                    const double scale = (G * p[j].mass) / (r2 * std::sqrt(r2));
                    ax += dx * scale;
                    ay += dy * scale;
                    az += dz * scale;
                }
            a[i] = {ax, ay, az};
        }
    }
};
}  // namespace
std::unique_ptr<Solver> makeSequentialSolver() {
    return std::make_unique<SequentialSolver>();
}
}  // namespace nbody::scientific
