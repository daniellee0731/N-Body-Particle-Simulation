#include "CpuSolverBase.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef NBODY_HAS_OPENMP
#include <omp.h>
#endif

namespace nbody {
namespace {

class BarnesHutSolver final : public detail::CpuSolverBase {
  public:
    explicit BarnesHutSolver(float theta, bool parallel = false, int threads = 1,
                             BarnesHutSchedule schedule = BarnesHutSchedule::Static)
        : CpuSolverBase(false, 1), thetaSquared_(theta * theta), parallel_(parallel),
          threads_(threads), schedule_(schedule) {
        if (!std::isfinite(theta) || theta < 0.0f) {
            throw std::invalid_argument("Barnes-Hut opening angle must be finite and nonnegative");
        }
        if (threads < 0) throw std::invalid_argument("OpenMP thread count cannot be negative");
    }

    std::string name() const override {
        return parallel_ ? "barnes-hut-openmp" : "barnes-hut";
    }

  private:
    using Clock = std::chrono::steady_clock;
    static constexpr std::size_t LeafCapacity = 8;
    static constexpr unsigned MaximumDepth = 48;

    struct Node {
        double centerX = 0.0;
        double centerY = 0.0;
        double centerZ = 0.0;
        double halfSize = 0.0;
        double mass = 0.0;
        double comX = 0.0;
        double comY = 0.0;
        double comZ = 0.0;
        std::array<int, 8> children{};
        std::vector<std::size_t> particles;
        bool leaf = true;

        Node() {
            children.fill(-1);
        }
    };

    struct alignas(64) TraversalStats {
        std::uint64_t nodesVisited = 0;
        std::uint64_t acceptedApproximations = 0;
        std::uint64_t directInteractions = 0;
    };

    static double elapsed(Clock::time_point start, Clock::time_point end) {
        return std::chrono::duration<double>(end - start).count();
    }

    static unsigned octantFor(const ParticleState& state, std::size_t particle,
                              double centerX, double centerY, double centerZ) {
        const auto& p = state[particle].position;
        return (p.x >= centerX ? 1u : 0u) | (p.y >= centerY ? 2u : 0u) |
               (p.z >= centerZ ? 4u : 0u);
    }

    bool allCoincident(const ParticleState& state,
                       const std::vector<std::size_t>& particles) const {
        if (particles.size() < 2) return true;
        const auto& first = state[particles.front()].position;
        for (const auto index : particles) {
            const auto& p = state[index].position;
            if (p.x != first.x || p.y != first.y || p.z != first.z) return false;
        }
        return true;
    }

    int buildNode(const ParticleState& state, std::vector<std::size_t> particles,
                  double centerX, double centerY, double centerZ, double halfSize,
                  unsigned depth) const {
        const int nodeIndex = static_cast<int>(nodes_.size());
        nodes_.emplace_back();
        nodes_[nodeIndex].centerX = centerX;
        nodes_[nodeIndex].centerY = centerY;
        nodes_[nodeIndex].centerZ = centerZ;
        nodes_[nodeIndex].halfSize = halfSize;

        if (particles.size() <= LeafCapacity || depth >= MaximumDepth ||
            halfSize == 0.0 || allCoincident(state, particles)) {
            nodes_[nodeIndex].particles = std::move(particles);
            return nodeIndex;
        }

        const double childHalf = halfSize * 0.5;
        if (childHalf == halfSize || childHalf == 0.0) {
            nodes_[nodeIndex].particles = std::move(particles);
            return nodeIndex;
        }

        std::array<std::vector<std::size_t>, 8> buckets;
        for (const auto index : particles) {
            buckets[octantFor(state, index, centerX, centerY, centerZ)].push_back(index);
        }
        std::size_t occupied = 0;
        for (const auto& bucket : buckets) occupied += !bucket.empty();
        if (occupied <= 1 && allCoincident(state, particles)) {
            nodes_[nodeIndex].particles = std::move(particles);
            return nodeIndex;
        }

        nodes_[nodeIndex].leaf = false;
        for (unsigned octant = 0; octant < 8; ++octant) {
            if (buckets[octant].empty()) continue;
            const double childX = centerX + ((octant & 1u) ? childHalf : -childHalf);
            const double childY = centerY + ((octant & 2u) ? childHalf : -childHalf);
            const double childZ = centerZ + ((octant & 4u) ? childHalf : -childHalf);
            const int child = buildNode(state, std::move(buckets[octant]), childX, childY,
                                        childZ, childHalf, depth + 1);
            nodes_[nodeIndex].children[octant] = child;
        }
        return nodeIndex;
    }

    void aggregateNode(const ParticleState& state, int nodeIndex) const {
        Node& node = nodes_[nodeIndex];
        double weightedX = 0.0, weightedY = 0.0, weightedZ = 0.0;
        if (node.leaf) {
            for (const auto index : node.particles) {
                const auto& p = state[index];
                const double mass = p.mass;
                node.mass += mass;
                weightedX += mass * p.position.x;
                weightedY += mass * p.position.y;
                weightedZ += mass * p.position.z;
            }
        } else {
            for (const int childIndex : node.children) {
                if (childIndex < 0) continue;
                aggregateNode(state, childIndex);
                const Node& child = nodes_[childIndex];
                node.mass += child.mass;
                weightedX += child.mass * child.comX;
                weightedY += child.mass * child.comY;
                weightedZ += child.mass * child.comZ;
            }
        }
        if (node.mass > 0.0) {
            node.comX = weightedX / node.mass;
            node.comY = weightedY / node.mass;
            node.comZ = weightedZ / node.mass;
        } else {
            node.comX = node.centerX;
            node.comY = node.centerY;
            node.comZ = node.centerZ;
        }
    }

    void recordTraversalStats(const TraversalStats& stats) const {
        detailed_.treeNodesVisited += stats.nodesVisited;
        detailed_.acceptedApproximations += stats.acceptedApproximations;
        detailed_.directInteractions += stats.directInteractions;
    }

    void addDirect(const ParticleState& state, std::size_t targetIndex,
                   const std::vector<std::size_t>& sources, const SimulationConfig& config,
                   float& ax, float& ay, float& az, TraversalStats& stats) const {
        const auto& target = state[targetIndex].position;
        const float softeningSquared = config.softening * config.softening;
        for (const std::size_t sourceIndex : sources) {
            if (sourceIndex == targetIndex) continue;
            const auto& source = state[sourceIndex];
            const float dx = source.position.x - target.x;
            const float dy = source.position.y - target.y;
            const float dz = source.position.z - target.z;
            const float radiusSquared = dx * dx + dy * dy + dz * dz + softeningSquared;
            const float inverseRadius = 1.0f / std::sqrt(radiusSquared);
            const float scale = config.gravity * source.mass * inverseRadius *
                                inverseRadius * inverseRadius;
            ax += dx * scale;
            ay += dy * scale;
            az += dz * scale;
            stats.directInteractions++;
        }
    }

    bool evaluateNode(const ParticleState& state, int nodeIndex, std::size_t targetIndex,
                      bool containsTarget, const SimulationConfig& config, float& ax,
                      float& ay, float& az, TraversalStats& stats) const {
        const Node& node = nodes_[nodeIndex];
        stats.nodesVisited++;
        if (node.leaf) {
            addDirect(state, targetIndex, node.particles, config, ax, ay, az, stats);
            return false;
        }

        const auto& target = state[targetIndex].position;
        const double dx = node.comX - target.x;
        const double dy = node.comY - target.y;
        const double dz = node.comZ - target.z;
        const double distanceSquared = dx * dx + dy * dy + dz * dz;
        const double width = 2.0 * node.halfSize;
        if (!containsTarget && node.mass > 0.0 && distanceSquared > 0.0 &&
            width * width < static_cast<double>(thetaSquared_) * distanceSquared) {
            const float fx = static_cast<float>(dx);
            const float fy = static_cast<float>(dy);
            const float fz = static_cast<float>(dz);
            const float radiusSquared = fx * fx + fy * fy + fz * fz +
                                        config.softening * config.softening;
            const float inverseRadius = 1.0f / std::sqrt(radiusSquared);
            const float scale = config.gravity * static_cast<float>(node.mass) * inverseRadius *
                                inverseRadius * inverseRadius;
            ax += fx * scale;
            ay += fy * scale;
            az += fz * scale;
            stats.acceptedApproximations++;
            return false;
        }
        return true;
    }

    void traverse(const ParticleState& state, int nodeIndex, std::size_t targetIndex,
                  bool containsTarget, const SimulationConfig& config, float& ax, float& ay,
                  float& az, TraversalStats& stats) const {
        if (!evaluateNode(state, nodeIndex, targetIndex, containsTarget, config, ax, ay, az,
                          stats)) {
            return;
        }
        const Node& node = nodes_[nodeIndex];
        const unsigned targetOctant = octantFor(state, targetIndex, node.centerX, node.centerY,
                                                node.centerZ);
        for (unsigned octant = 0; octant < 8; ++octant) {
            const int childIndex = node.children[octant];
            if (childIndex < 0) continue;
            traverse(state, childIndex, targetIndex,
                     containsTarget && octant == targetOctant, config, ax, ay, az, stats);
        }
    }

    void computeAccelerations(const ParticleState& state, const SimulationConfig& config,
                              std::vector<Vec3f>& output) const override {
        output.resize(state.size());
        nodes_.clear();
        if (state.empty()) return;

        const auto buildStart = Clock::now();
        double minX = state.front().position.x, maxX = minX;
        double minY = state.front().position.y, maxY = minY;
        double minZ = state.front().position.z, maxZ = minZ;
        for (const auto& particle : state) {
            minX = std::min(minX, static_cast<double>(particle.position.x));
            maxX = std::max(maxX, static_cast<double>(particle.position.x));
            minY = std::min(minY, static_cast<double>(particle.position.y));
            maxY = std::max(maxY, static_cast<double>(particle.position.y));
            minZ = std::min(minZ, static_cast<double>(particle.position.z));
            maxZ = std::max(maxZ, static_cast<double>(particle.position.z));
        }
        const double centerX = (minX + maxX) * 0.5;
        const double centerY = (minY + maxY) * 0.5;
        const double centerZ = (minZ + maxZ) * 0.5;
        double halfSize = std::max({maxX - minX, maxY - minY, maxZ - minZ}) * 0.5;
        if (halfSize == 0.0) halfSize = 1.0;
        std::vector<std::size_t> indices(state.size());
        for (std::size_t i = 0; i < indices.size(); ++i) indices[i] = i;
        const int root = buildNode(state, std::move(indices), centerX, centerY, centerZ,
                                   halfSize, 0);
        detailed_.treeBuildSeconds += elapsed(buildStart, Clock::now());

        const auto aggregationStart = Clock::now();
        aggregateNode(state, root);
        detailed_.massAggregationSeconds += elapsed(aggregationStart, Clock::now());

        const auto traversalStart = Clock::now();
        if (!parallel_) {
            TraversalStats stats;
            for (std::size_t i = 0; i < state.size(); ++i) {
                float ax = 0.0f, ay = 0.0f, az = 0.0f;
                traverse(state, root, i, true, config, ax, ay, az, stats);
                output[i] = {ax, ay, az};
            }
            recordTraversalStats(stats);
        } else {
#ifdef NBODY_HAS_OPENMP
            const int threadCount = threads_ > 0 ? threads_ : omp_get_max_threads();
            const auto allocationStart = Clock::now();
            const bool needsThreadStatsAllocation =
                threadStats_.capacity() < static_cast<std::size_t>(threadCount);
            threadStats_.resize(static_cast<std::size_t>(threadCount));
            if (needsThreadStatsAllocation) {
                detailed_.allocationSeconds += elapsed(allocationStart, Clock::now());
            }
            std::fill(threadStats_.begin(), threadStats_.end(), TraversalStats{});
            const long long particleCount = static_cast<long long>(state.size());
#pragma omp parallel num_threads(threadCount)
            {
                auto processTarget = [&](long long targetIndex) {
                    const auto i = static_cast<std::size_t>(targetIndex);
                    float ax = 0.0f, ay = 0.0f, az = 0.0f;
                    auto& stats = threadStats_[static_cast<std::size_t>(omp_get_thread_num())];
                    traverse(state, root, i, true, config, ax, ay, az, stats);
                    output[i] = {ax, ay, az};
                };
                switch (schedule_) {
                    case BarnesHutSchedule::Static:
#pragma omp for schedule(static)
                        for (long long i = 0; i < particleCount; ++i) processTarget(i);
                        break;
                    case BarnesHutSchedule::Dynamic1:
#pragma omp for schedule(dynamic, 1)
                        for (long long i = 0; i < particleCount; ++i) processTarget(i);
                        break;
                    case BarnesHutSchedule::Dynamic8:
#pragma omp for schedule(dynamic, 8)
                        for (long long i = 0; i < particleCount; ++i) processTarget(i);
                        break;
                    case BarnesHutSchedule::Dynamic16:
#pragma omp for schedule(dynamic, 16)
                        for (long long i = 0; i < particleCount; ++i) processTarget(i);
                        break;
                    case BarnesHutSchedule::Guided:
#pragma omp for schedule(guided)
                        for (long long i = 0; i < particleCount; ++i) processTarget(i);
                        break;
                }
            }
            for (const auto& stats : threadStats_) recordTraversalStats(stats);
#else
            throw std::runtime_error("OpenMP Barnes-Hut backend is unavailable in this build");
#endif
        }
        detailed_.forceTraversalSeconds += elapsed(traversalStart, Clock::now());
    }

    void resetDetailedTimings() const override {
        detailed_ = {};
    }

    SolverTimings detailedTimings() const override {
        return detailed_;
    }

    float thetaSquared_;
    bool parallel_;
    int threads_;
    BarnesHutSchedule schedule_;
    mutable std::vector<Node> nodes_;
    mutable std::vector<TraversalStats> threadStats_;
    mutable SolverTimings detailed_;
};

}  // namespace

std::unique_ptr<Solver> makeBarnesHutSolver(float theta) {
    return std::make_unique<BarnesHutSolver>(theta);
}

std::unique_ptr<Solver> makeOpenMPBarnesHutSolver(float theta, int threads,
                                                  BarnesHutSchedule schedule) {
#ifndef NBODY_HAS_OPENMP
    (void)theta;
    (void)threads;
    (void)schedule;
    throw std::runtime_error("OpenMP Barnes-Hut backend is unavailable in this build");
#else
    return std::make_unique<BarnesHutSolver>(theta, true, threads, schedule);
#endif
}
}  // namespace nbody
