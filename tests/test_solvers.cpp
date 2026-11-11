#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "nbody/scientific/InitialConditions.h"
#include "nbody/scientific/Solver.h"
#include "nbody/InitialConditions.h"
#include "nbody/Simulation.h"

namespace {
namespace scientific = nbody::scientific;
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

double distance(const nbody::Vec3f& a, const nbody::Vec3f& b) {
    const double dx = static_cast<double>(a.x) - b.x;
    const double dy = static_cast<double>(a.y) - b.y;
    const double dz = static_cast<double>(a.z) - b.z;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

}  // namespace

int main() {
    try {
        using namespace nbody;
        const auto binaryConfig = loadExperimentConfig(
            std::filesystem::path(NBODY_SOURCE_DIR) / "experiments/configs/two_body.json");
        require(binaryConfig.scenario == "two_body" && binaryConfig.particleCount == 2 &&
                    binaryConfig.recommendedSteps == 12566,
                "experiment config load");
        SimulationConfig config;
        config.timestep = 0.0005f;
        config.gravity = 1.0f;
        config.softening = 0.03f;
        config.integrator = nbody::Integrator::SemiImplicitEuler;

        ParticleState sample = {{{0.0f, 0.0f, 0.0f}, {}, 2.0f},
                                {{1.0f, 0.0f, 0.0f}, {}, 3.0f},
                                {{0.0f, 0.0f, 0.0f}, {}, 0.0f}};
        auto cpu = nbody::makeSequentialSolver();
        const auto forces = cpu->accelerations(sample, config);
        const double softenedR2 = 1.0 + 0.03 * 0.03;
        const double expected = 3.0 / std::pow(softenedR2, 1.5);
        require(std::abs(forces[0].x - expected) < 2e-6, "single-precision softened force mismatch");
        require(std::abs(forces[2].x - expected) < 2e-6, "zero-mass target force mismatch");

        auto initial = createInitialState("plummer", 96, 991, config.gravity);
        const auto repeated = createInitialState("plummer", 96, 991, config.gravity);
        require(initial.size() == repeated.size(), "deterministic state size");
        for (std::size_t i = 0; i < initial.size(); ++i) {
            require(initial[i].position.x == repeated[i].position.x &&
                        initial[i].velocity.z == repeated[i].velocity.z &&
                        initial[i].mass == repeated[i].mass,
                    "single-precision initialization is not deterministic");
        }

        auto doubleState = scientific::createInitialConditions("plummer", 96, 991, 1.0);
        auto doubleForce = scientific::makeSequentialSolver();
        const auto reference = doubleForce->accelerations(doubleState, 1.0, 0.03);
        const auto floatForce = cpu->accelerations(initial, config);
        double maxError = 0.0;
        for (std::size_t i = 0; i < initial.size(); ++i) {
            const Vec3f doubleForceValue{static_cast<float>(reference[i].x),
                                       static_cast<float>(reference[i].y),
                                       static_cast<float>(reference[i].z)};
            maxError = std::max(maxError, distance(floatForce[i], doubleForceValue));
        }
        require(maxError < 2e-5, "single-precision force exceeds the double-precision tolerance");

        auto floatOneStep = initial;
        auto doubleOneStep = doubleState;
        nbody::Simulation oneStep(floatOneStep, config, nbody::makeSequentialSolver());
        oneStep.step();
        doubleForce->step(doubleOneStep, config.timestep, config.gravity, config.softening,
                          scientific::Integrator::SemiImplicitEuler);
        for (std::size_t i = 0; i < initial.size(); ++i) {
            require(distance(oneStep.particles()[i].position,
                             {static_cast<float>(doubleOneStep[i].position.x),
                              static_cast<float>(doubleOneStep[i].position.y),
                              static_cast<float>(doubleOneStep[i].position.z)}) < 2e-5,
                    "single/double precision one-step position mismatch");
            require(distance(oneStep.particles()[i].velocity,
                             {static_cast<float>(doubleOneStep[i].velocity.x),
                              static_cast<float>(doubleOneStep[i].velocity.y),
                              static_cast<float>(doubleOneStep[i].velocity.z)}) < 2e-5,
                    "single/double precision one-step velocity mismatch");
        }

        nbody::Simulation floatRepeated(initial, config, nbody::makeSequentialSolver());
        auto doubleRepeated = scientific::createInitialConditions("plummer", 96, 991, 1.0);
        auto doubleRepeatedSolver = scientific::makeSequentialSolver();
        for (int step = 0; step < 8; ++step) {
            floatRepeated.step();
            doubleRepeatedSolver->step(doubleRepeated, config.timestep, config.gravity,
                                       config.softening, scientific::Integrator::SemiImplicitEuler);
        }
        for (std::size_t i = 0; i < initial.size(); ++i) {
            const nbody::Vec3f doublePosition{
                static_cast<float>(doubleRepeated[i].position.x),
                static_cast<float>(doubleRepeated[i].position.y),
                static_cast<float>(doubleRepeated[i].position.z)};
            const nbody::Vec3f doubleVelocity{
                static_cast<float>(doubleRepeated[i].velocity.x),
                static_cast<float>(doubleRepeated[i].velocity.y),
                static_cast<float>(doubleRepeated[i].velocity.z)};
            require(distance(floatRepeated.particles()[i].position, doublePosition) < 5e-5,
                    "single/double precision repeated-step position mismatch");
            require(distance(floatRepeated.particles()[i].velocity, doubleVelocity) < 5e-5,
                    "single/double precision repeated-step velocity mismatch");
        }

        for (const int threads : {1, 2, 4, 8}) {
            nbody::Simulation serial(initial, config, nbody::makeSequentialSolver());
            nbody::Simulation parallel(initial, config, nbody::makeOpenMPSolver(threads));
            for (int i = 0; i < 8; ++i) {
                serial.step();
                parallel.step();
            }
            for (std::size_t i = 0; i < initial.size(); ++i) {
                require(distance(serial.particles()[i].position, parallel.particles()[i].position) < 1e-7,
                        "sequential/OpenMP position mismatch");
                require(distance(serial.particles()[i].velocity, parallel.particles()[i].velocity) < 1e-7,
                        "sequential/OpenMP velocity mismatch");
            }
        }

        const auto encounter = createInitialState("encounter", 100, 17, 1.0f);
        auto center = [](const ParticleState& state, std::size_t begin, std::size_t end) {
            Vec3f result{};
            float mass = 0.0f;
            for (std::size_t i = begin; i < end; ++i) {
                result.x += state[i].position.x * state[i].mass;
                result.y += state[i].position.y * state[i].mass;
                result.z += state[i].position.z * state[i].mass;
                mass += state[i].mass;
            }
            result.x /= mass;
            result.y /= mass;
            result.z /= mass;
            return result;
        };
        const auto before = distance(center(encounter, 0, 50), center(encounter, 50, 100));
        nbody::Simulation encounterSimulation(encounter, config, nbody::makeSequentialSolver());
        encounterSimulation.step();
        const auto after = distance(center(encounterSimulation.particles(), 0, 50),
                                    center(encounterSimulation.particles(), 50, 100));
        require(after < before, "encounter galaxies do not initially approach");

        bool rejected = false;
        try {
            auto invalid = sample;
            invalid[0].position.x = std::numeric_limits<float>::infinity();
            nbody::Simulation bad(std::move(invalid), config, nbody::makeSequentialSolver());
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "non-finite initial state accepted");

#ifdef NBODY_HAS_CUDA
        if (cudaBackendAvailable()) {
            auto irregular = createInitialState("plummer", 65, 27, config.gravity);
            for (const auto backend : {Backend::CudaNaive, Backend::CudaTiled}) {
                Simulation gpu(irregular, config, makeCudaSolver(backend, 64));
                Simulation referenceCpu(irregular, config, makeSequentialSolver());
                for (int step = 0; step < 6; ++step) {
                    gpu.step();
                    referenceCpu.step();
                }
                const auto& gpuState = gpu.particles();
                for (std::size_t i = 0; i < irregular.size(); ++i) {
                    require(distance(gpuState[i].position, referenceCpu.particles()[i].position) < 2e-4,
                            "CUDA/CPU position mismatch");
                    require(distance(gpuState[i].velocity, referenceCpu.particles()[i].velocity) < 2e-4,
                            "CUDA/CPU velocity mismatch");
                }
            }
            std::cout << "CUDA runtime checks passed for irregular N=65.\n";
        } else {
            std::cout << "SKIP: CUDA runtime checks; no CUDA device available.\n";
        }
#else
        std::cout << "SKIP: CUDA runtime checks; this is a CPU-only build.\n";
#endif

        std::cout << "Performance solver checks passed; maximum force difference vs double precision=" << maxError << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Solver test failure: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
