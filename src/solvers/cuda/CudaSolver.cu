/*
 * CUDA force kernel organization informed by Jason-NBody/cuda/nbody_cuda.cu.
 * Jason-NBody identifies MarcVivas/N-body as its MIT-licensed upstream.
 *
 * MIT License
 *
 * Copyright (c) 2023 MarcVivas
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
#include "nbody/Solver.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace nbody {
namespace {
void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

struct DeviceState {
    float4* positions = nullptr;
    float4* velocities = nullptr;
    float* masses = nullptr;
    float4* acceleration = nullptr;
    std::size_t count = 0;

    explicit DeviceState(std::size_t n) : count(n) {
        if (n > static_cast<std::size_t>(INT_MAX))
            throw std::invalid_argument("CUDA particle count exceeds supported integer range");
        if (n == 0) return;
        if (n > SIZE_MAX / sizeof(float4))
            throw std::invalid_argument("CUDA state allocation size overflows");
        const auto vecBytes = n * sizeof(float4);
        const auto massBytes = n * sizeof(float);
        try {
            checkCuda(cudaMalloc(reinterpret_cast<void**>(&positions), vecBytes),
                      "allocate CUDA positions");
            checkCuda(cudaMalloc(reinterpret_cast<void**>(&velocities), vecBytes),
                      "allocate CUDA velocities");
            checkCuda(cudaMalloc(reinterpret_cast<void**>(&masses), massBytes),
                      "allocate CUDA masses");
            checkCuda(cudaMalloc(reinterpret_cast<void**>(&acceleration), vecBytes),
                      "allocate CUDA accelerations");
        } catch (...) {
            release();
            throw;
        }
    }

    ~DeviceState() { release(); }
    DeviceState(const DeviceState&) = delete;
    DeviceState& operator=(const DeviceState&) = delete;

    void release() noexcept {
        if (positions) cudaFree(positions);
        if (velocities) cudaFree(velocities);
        if (masses) cudaFree(masses);
        if (acceleration) cudaFree(acceleration);
        positions = nullptr;
        velocities = nullptr;
        masses = nullptr;
        acceleration = nullptr;
    }

    void upload(const ParticleState& state) {
        std::vector<float4> positionsHost(count), velocitiesHost(count);
        std::vector<float> massesHost(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto& p = state[i];
            positionsHost[i] = make_float4(p.position.x, p.position.y, p.position.z, 0.0f);
            velocitiesHost[i] = make_float4(p.velocity.x, p.velocity.y, p.velocity.z, 0.0f);
            massesHost[i] = p.mass;
        }
        if (count == 0) return;
        checkCuda(cudaMemcpy(positions, positionsHost.data(), count * sizeof(float4),
                             cudaMemcpyHostToDevice), "upload CUDA positions");
        checkCuda(cudaMemcpy(velocities, velocitiesHost.data(), count * sizeof(float4),
                             cudaMemcpyHostToDevice), "upload CUDA velocities");
        checkCuda(cudaMemcpy(masses, massesHost.data(), count * sizeof(float),
                             cudaMemcpyHostToDevice), "upload CUDA masses");
    }

    void download(ParticleState& state) const {
        if (count == 0) return;
        std::vector<float4> positionsHost(count), velocitiesHost(count);
        checkCuda(cudaMemcpy(positionsHost.data(), positions, count * sizeof(float4),
                             cudaMemcpyDeviceToHost), "download CUDA positions");
        checkCuda(cudaMemcpy(velocitiesHost.data(), velocities, count * sizeof(float4),
                             cudaMemcpyDeviceToHost), "download CUDA velocities");
        for (std::size_t i = 0; i < count; ++i) {
            state[i].position = {positionsHost[i].x, positionsHost[i].y, positionsHost[i].z};
            state[i].velocity = {velocitiesHost[i].x, velocitiesHost[i].y, velocitiesHost[i].z};
        }
    }
};

enum class KernelKind { Naive, Tiled };

__device__ __forceinline__ void addSource(float3 target, float3 source, float mass, float g,
                                          float eps2, float& ax, float& ay, float& az) {
    const float dx = source.x - target.x;
    const float dy = source.y - target.y;
    const float dz = source.z - target.z;
    const float inverseDistance = rsqrtf(dx * dx + dy * dy + dz * dz + eps2);
    const float scale = g * mass * inverseDistance * inverseDistance * inverseDistance;
    ax += dx * scale;
    ay += dy * scale;
    az += dz * scale;
}

__global__ void forceNaive(const float4* positions, const float* masses, float4* acceleration,
                           int count, float gravity, float eps2) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= static_cast<unsigned int>(count)) return;
    const float3 target = make_float3(positions[i].x, positions[i].y, positions[i].z);
    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    for (int j = 0; j < count; ++j) {
        if (i == static_cast<unsigned int>(j)) continue;
        const float4 source = positions[j];
        addSource(target, make_float3(source.x, source.y, source.z), masses[j], gravity, eps2,
                  ax, ay, az);
    }
    acceleration[i] = make_float4(ax, ay, az, 0.0f);
}

template <int BlockSize>
__global__ void forceTiled(const float4* positions, const float* masses, float4* acceleration,
                           int count, float gravity, float eps2) {
    __shared__ float4 sourceTile[BlockSize];
    __shared__ float sourceMass[BlockSize];
    const unsigned int i = blockIdx.x * BlockSize + threadIdx.x;
    const unsigned int lane = threadIdx.x;
    const bool validTarget = i < static_cast<unsigned int>(count);
    const float3 target = validTarget
                              ? make_float3(positions[i].x, positions[i].y, positions[i].z)
                              : make_float3(0.0f, 0.0f, 0.0f);
    float ax = 0.0f, ay = 0.0f, az = 0.0f;

    for (unsigned int base = 0; base < static_cast<unsigned int>(count); base += BlockSize) {
        const unsigned int j = base + lane;
        if (j < static_cast<unsigned int>(count)) {
            sourceTile[lane] = positions[j];
            sourceMass[lane] = masses[j];
        } else {
            sourceTile[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            sourceMass[lane] = 0.0f;
        }
        __syncthreads();
        const unsigned int tileCount =
            min(static_cast<unsigned int>(BlockSize), static_cast<unsigned int>(count) - base);
        if (validTarget) {
#pragma unroll 4
            for (unsigned int k = 0; k < tileCount; ++k) {
                if (base + k != i) {
                    const float4 source = sourceTile[k];
                    addSource(target, make_float3(source.x, source.y, source.z), sourceMass[k],
                              gravity, eps2, ax, ay, az);
                }
            }
        }
        // Tail target lanes must reach both barriers even when they own no particle.
        __syncthreads();
    }
    if (validTarget) acceleration[i] = make_float4(ax, ay, az, 0.0f);
}

__global__ void integrateSemiImplicit(float4* positions, float4* velocities,
                                      const float4* acceleration, int count, float dt) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= static_cast<unsigned int>(count)) return;
    float4 p = positions[i];
    float4 v = velocities[i];
    const float4 a = acceleration[i];
    v.x += a.x * dt;
    v.y += a.y * dt;
    v.z += a.z * dt;
    p.x += v.x * dt;
    p.y += v.y * dt;
    p.z += v.z * dt;
    positions[i] = p;
    velocities[i] = v;
}

class CudaSolver final : public Solver {
  public:
    CudaSolver(Backend backend, int blockSize)
        : backend_(backend), kind_(backend == Backend::CudaNaive ? KernelKind::Naive
                                                                  : KernelKind::Tiled),
          blockSize_(blockSize) {
        if (backend != Backend::CudaNaive && backend != Backend::CudaTiled)
            throw std::invalid_argument("CUDA solver requires cuda-naive or cuda-tiled backend");
        if (blockSize_ != 64 && blockSize_ != 128 && blockSize_ != 256 && blockSize_ != 512)
            throw std::invalid_argument("CUDA block size must be 64, 128, 256, or 512");
        checkCuda(cudaEventCreate(&forceStart_), "create CUDA force start event");
        try {
            checkCuda(cudaEventCreate(&forceEnd_), "create CUDA force end event");
            checkCuda(cudaEventCreate(&stepEnd_), "create CUDA step end event");
        } catch (...) {
            if (forceStart_) cudaEventDestroy(forceStart_);
            if (forceEnd_) cudaEventDestroy(forceEnd_);
            throw;
        }
    }

    ~CudaSolver() override {
        if (forceStart_) cudaEventDestroy(forceStart_);
        if (forceEnd_) cudaEventDestroy(forceEnd_);
        if (stepEnd_) cudaEventDestroy(stepEnd_);
    }

    std::string name() const override { return backendName(backend_); }
    bool supports(Integrator integrator) const override {
        return integrator == Integrator::SemiImplicitEuler;
    }

    std::vector<Vec3f> accelerations(const ParticleState& state,
                                     const SimulationConfig& config) override {
        validateConfig(config);
        ensureState(state.size());
        state_->upload(state);
        uploaded_ = true;
        hostSynchronized_ = true;
        launchForce(config);
        checkCuda(cudaDeviceSynchronize(), "synchronize CUDA force evaluation");
        std::vector<float4> host(state.size());
        if (!host.empty())
            checkCuda(cudaMemcpy(host.data(), state_->acceleration, host.size() * sizeof(float4),
                                 cudaMemcpyDeviceToHost), "download CUDA accelerations");
        std::vector<Vec3f> output(host.size());
        for (std::size_t i = 0; i < host.size(); ++i)
            output[i] = {host[i].x, host[i].y, host[i].z};
        return output;
    }

    void step(ParticleState& state, const SimulationConfig& config) override {
        validateConfig(config);
        if (!supports(config.integrator))
            throw std::invalid_argument("CUDA backends support semi-implicit Euler only");
        ensureState(state.size());
        if (!uploaded_) {
            state_->upload(state);
            uploaded_ = true;
            hostSynchronized_ = true;
        }
        if (state.empty()) return;
        checkCuda(cudaEventRecord(forceStart_), "record CUDA force start");
        launchForce(config);
        checkCuda(cudaEventRecord(forceEnd_), "record CUDA force end");
        const unsigned int groups =
            static_cast<unsigned int>((state.size() + blockSize_ - 1) / blockSize_);
        integrateSemiImplicit<<<groups, blockSize_>>>(state_->positions, state_->velocities,
                                                       state_->acceleration,
                                                       static_cast<int>(state.size()),
                                                       config.timestep);
        checkCuda(cudaGetLastError(), "launch CUDA integration kernel");
        checkCuda(cudaEventRecord(stepEnd_), "record CUDA step end");
        checkCuda(cudaEventSynchronize(stepEnd_), "wait for CUDA step");
        hostSynchronized_ = false;
        float forceMilliseconds = 0.0f, totalMilliseconds = 0.0f;
        checkCuda(cudaEventElapsedTime(&forceMilliseconds, forceStart_, forceEnd_),
                  "measure CUDA force time");
        checkCuda(cudaEventElapsedTime(&totalMilliseconds, forceStart_, stepEnd_),
                  "measure CUDA step time");
        timings_ = {forceMilliseconds * 1e-3,
                    std::max(0.0, totalMilliseconds - forceMilliseconds) * 1e-3, 0.0};
    }

    void synchronize(ParticleState& state) const override {
        if (!uploaded_) return;
        if (!state_ || state.size() != state_->count)
            throw std::invalid_argument("host and CUDA particle state sizes differ");
        if (hostSynchronized_) return;
        const auto start = std::chrono::steady_clock::now();
        state_->download(state);
        hostSynchronized_ = true;
        timings_.transferSeconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }

    SolverTimings timings() const override { return timings_; }

  private:
    void validateConfig(const SimulationConfig& config) const {
        if (!(config.timestep > 0.0f) || !std::isfinite(config.timestep) ||
            !(config.gravity >= 0.0f) || !std::isfinite(config.gravity) ||
            !(config.softening > 0.0f) || !std::isfinite(config.softening))
            throw std::invalid_argument("invalid CUDA simulation parameters");
    }

    void ensureState(std::size_t count) {
        if (state_ && state_->count == count) return;
        state_ = std::make_unique<DeviceState>(count);
        uploaded_ = false;
    }

    void launchForce(const SimulationConfig& config) {
        if (state_->count == 0) return;
        const unsigned int groups =
            static_cast<unsigned int>((state_->count + blockSize_ - 1) / blockSize_);
        const float eps2 = config.softening * config.softening;
        const int count = static_cast<int>(state_->count);
        if (kind_ == KernelKind::Naive) {
            forceNaive<<<groups, blockSize_>>>(state_->positions, state_->masses,
                                                state_->acceleration, count, config.gravity,
                                                eps2);
        } else {
            switch (blockSize_) {
                case 64:
                    forceTiled<64><<<groups, 64>>>(state_->positions, state_->masses,
                                                   state_->acceleration, count, config.gravity, eps2);
                    break;
                case 128:
                    forceTiled<128><<<groups, 128>>>(state_->positions, state_->masses,
                                                     state_->acceleration, count, config.gravity, eps2);
                    break;
                case 256:
                    forceTiled<256><<<groups, 256>>>(state_->positions, state_->masses,
                                                     state_->acceleration, count, config.gravity, eps2);
                    break;
                case 512:
                    forceTiled<512><<<groups, 512>>>(state_->positions, state_->masses,
                                                     state_->acceleration, count, config.gravity, eps2);
                    break;
            }
        }
        checkCuda(cudaGetLastError(), "launch CUDA force kernel");
    }

    Backend backend_;
    KernelKind kind_;
    int blockSize_;
    std::unique_ptr<DeviceState> state_;
    bool uploaded_ = false;
    mutable bool hostSynchronized_ = false;
    cudaEvent_t forceStart_ = nullptr, forceEnd_ = nullptr, stepEnd_ = nullptr;
    mutable SolverTimings timings_;
};
}  // namespace

bool cudaBackendAvailable() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

std::string hardwareDescription() {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) device = 0;
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, device) != cudaSuccess)
        return "CUDA device metadata unavailable";
    return std::string(properties.name) + "; compute_capability=" +
           std::to_string(properties.major) + "." + std::to_string(properties.minor);
}

std::unique_ptr<Solver> makeCudaSolver(Backend backend, int blockSize) {
    if (!cudaBackendAvailable()) throw std::runtime_error("CUDA runtime found no available GPU");
    return std::make_unique<CudaSolver>(backend, blockSize);
}
}  // namespace nbody
