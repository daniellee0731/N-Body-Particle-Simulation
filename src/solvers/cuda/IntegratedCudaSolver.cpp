#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>

#include "nbody/Solver.h"
#include "nbody/detail/GpuKernels.h"

namespace nbody {
namespace {
using Clock = std::chrono::steady_clock;
void validateConfig(const SimulationConfig& c) {
    if (c.integrator != Integrator::SemiImplicitEuler)
        throw std::invalid_argument(
            "GPU backends support semi-implicit Euler; use --integrator euler");
    if (!(c.timestep > 0) || !std::isfinite(c.timestep) || !(c.softening > 0) ||
        !std::isfinite(c.softening) || !(c.gravity >= 0) || !std::isfinite(c.gravity))
        throw std::invalid_argument("invalid GPU simulation parameters");
}

// One resident engine serves simulation, recording, viewer, and confirmation.
// GPU step() never downloads a frame. synchronize() is the readback boundary.
class IntegratedGpuSolver final : public Solver {
   public:
    IntegratedGpuSolver(std::string variant, int block, float theta)
        : variant_(std::move(variant)), block_(block), theta_(theta) {
        auto names = gpu_detail::variants();
        if (std::find(names.begin(), names.end(), variant_) == names.end())
            throw std::invalid_argument("unknown GPU variant: " + variant_);
        if (block_ != 64 && block_ != 128 && block_ != 256 && block_ != 512)
            throw std::invalid_argument("GPU block size must be 64, 128, 256, or 512");
        if (!(theta_ >= 0) || !std::isfinite(theta_))
            throw std::invalid_argument("GPU theta must be finite and nonnegative");
    }
    std::string name() const override {
        if (variant_ == "orig-naive")
            return "cuda-naive";
        if (variant_ == "orig-tiled")
            return "cuda-tiled";
        if (variant_ == "bh")
            return "cuda-bh";
        return "cuda-" + variant_;
    }
    bool supports(Integrator i) const override {
        return i == Integrator::SemiImplicitEuler;
    }
    void upload(const ParticleState& state, const SimulationConfig& c) override {
        validateConfig(c);
        ensure(state.size(), c);
        const auto start = Clock::now();
        device_->reset(state);  // Explicit host state is authoritative.
        uploaded_ = true;
        hostSynchronized_ = true;
        timings_ = {};
        timings_.transferSeconds = std::chrono::duration<double>(Clock::now() - start).count();
    }
    std::vector<Vec3f> accelerations(const ParticleState& state,
                                     const SimulationConfig& c) override {
        upload(state, c);
        device_->force();
        setStepTimings();
        const auto start = Clock::now();
        auto result = device_->acceleration();
        timings_.transferSeconds = std::chrono::duration<double>(Clock::now() - start).count();
        return result;
    }
    void step(ParticleState& state, const SimulationConfig& c) override {
        validateConfig(c);
        ensure(state.size(), c);
        if (!uploaded_)
            upload(state, c);
        device_->step();
        hostSynchronized_ = false;
        setStepTimings();
    }
    void synchronize(ParticleState& state) const override {
        if (!uploaded_)
            return;
        if (state.size() != count_)
            throw std::invalid_argument("host/GPU particle counts differ");
        if (hostSynchronized_)
            return;
        const auto start = Clock::now();
        state = device_->download();  // Position/velocity/mass, original particle order.
        hostSynchronized_ = true;
        timings_.transferSeconds = std::chrono::duration<double>(Clock::now() - start).count();
    }
    SolverTimings timings() const override {
        return timings_;
    }

   private:
    void ensure(std::size_t n, const SimulationConfig& c) {
        if (!device_ || count_ != n) {
            gpu_detail::Config gc;
            gc.variant = variant_;
            gc.block = block_;
            gc.theta = theta_;
            gc.gravity = c.gravity;
            gc.softening = c.softening;
            gc.dt = c.timestep;
            device_ = std::make_unique<gpu_detail::Solver>(n, gc);
            count_ = n;
            uploaded_ = false;
            hostSynchronized_ = false;
        }
        // A dt/G/softening change preserves the current resident GPU state.
        device_->configurePhysics(c.gravity, c.softening, c.timestep);
    }
    void setStepTimings() {
        const auto t = device_->timings();
        timings_ = {};
        // Detailed tree/force fields are parts of forceSeconds, not extras.
        timings_.forceSeconds = (t.build_ms + t.force_ms) * 1e-3;
        timings_.integrationSeconds = t.integration_ms * 1e-3;
        timings_.treeBuildSeconds = t.build_ms * 1e-3;
        timings_.forceTraversalSeconds = t.force_ms * 1e-3;
    }
    std::string variant_;
    int block_;
    float theta_;
    std::size_t count_ = 0;
    std::unique_ptr<gpu_detail::Solver> device_;
    bool uploaded_ = false;
    mutable bool hostSynchronized_ = false;
    mutable SolverTimings timings_;
};
}  // namespace
bool cudaBackendAvailable() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}
std::string hardwareDescription() {
    if (!cudaBackendAvailable())
        return "CUDA device unavailable";
    return gpu_detail::hardware();
}
std::unique_ptr<Solver> makeGpuVariantSolver(const std::string& variant, int block, float theta) {
    if (!cudaBackendAvailable())
        throw std::runtime_error("CUDA runtime found no available GPU");
    return std::make_unique<IntegratedGpuSolver>(variant, block, theta);
}
std::unique_ptr<Solver> makeCudaSolver(Backend backend, int block, float theta) {
    switch (backend) {
        case Backend::CudaNaive:
            return makeGpuVariantSolver("orig-naive", block, theta);
        case Backend::CudaTiled:
            return makeGpuVariantSolver("orig-tiled", block, theta);
        case Backend::CudaPackedNaive:
            return makeGpuVariantSolver("packed-naive", block, theta);
        case Backend::CudaPackedTiled:
            return makeGpuVariantSolver("packed-tiled", block, theta);
        case Backend::CudaFused:
            return makeGpuVariantSolver("fused", block, theta);
        case Backend::CudaBarnesHut:
            return makeGpuVariantSolver("bh", block, theta);
        default:
            throw std::invalid_argument("makeCudaSolver requires a CUDA backend");
    }
}
}  // namespace nbody
