#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "nbody/scientific/InitialConditions.h"
#include "nbody/scientific/Solver.h"
#include "nbody/InitialConditions.h"
#include "nbody/Simulation.h"
#include "nbody/Trajectory.h"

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
                    binaryConfig.physicsSteps() == 15000 &&
                    binaryConfig.gravity == 1.0f && binaryConfig.softening == 0.05f &&
                    binaryConfig.timestep == 0.001f && binaryConfig.recordingFrameCount() == 1800,
                "experiment config load");
        const auto binary001 = scientific::createInitialConditions("two-body", 2, 42, 1.0, .01);
        const auto binary005 = scientific::createInitialConditions("two-body", 2, 42, 1.0, .05);
        require(binary005[1].velocity.y < binary001[1].velocity.y &&
                    std::abs(binary005[1].velocity.y /
                                 std::sqrt(2.0 / std::pow(4.0 + .05 * .05, 1.5)) - 1.0) < 1e-12,
                "two-body circular speed follows the requested softened force law");
        const std::filesystem::path configRoot =
            std::filesystem::path(NBODY_SOURCE_DIR) / "experiments/configs";
        const std::size_t expectedSteps[] = {15000, 20000, 30000, 55000, 20000};
        const char* scenarios[] = {"two_body", "plummer", "disk", "encounter", "collapse"};
        for (std::size_t i = 0; i < 5; ++i) {
            const auto c = loadExperimentConfig(configRoot / (std::string(scenarios[i]) + ".json"));
            require(c.physicsSteps() == expectedSteps[i] && c.recordingFrameCount() == 1800,
                    "scenario derived steps and recording frame count");
            require(c.gravity == 1.0f && c.softening == 0.05f && c.timestep == 0.001f && c.seed == 42,
                    "shared scenario physics parameters");
            std::size_t previous = 0;
            for (std::size_t frame = 0; frame < 1800; ++frame) {
                const auto step = recordingStep(frame, 1800, expectedSteps[i]);
                require((frame == 0 && step == 0) || (frame > 0 && step > previous),
                        "strictly increasing deterministic recording schedule");
                previous = step;
            }
            require(previous == expectedSteps[i], "recording schedule includes final physics step");
        }
        require(derivePhysicsSteps(1.001, 0.001) == 1001,
                "nonintegral duration/timestep rounds upward to cover requested duration");
        const auto invalidConfig = std::filesystem::temp_directory_path() / "nbody-invalid-config.json";
        {
            std::ofstream invalid(invalidConfig);
            invalid << "{\"scenario\":\"plummer\",\"particle_count\":10}";
        }
        bool invalidRejected = false;
        try { (void)loadExperimentConfig(invalidConfig); }
        catch (const std::invalid_argument&) { invalidRejected = true; }
        std::filesystem::remove(invalidConfig);
        require(invalidRejected, "missing required experiment config fields are rejected");
        {
            std::ifstream source(configRoot / "plummer.json");
            std::string text((std::istreambuf_iterator<char>(source)), std::istreambuf_iterator<char>());
            const auto integrator = text.find("leapfrog");
            text.replace(integrator, std::string("leapfrog").size(), "unsupported");
            std::ofstream invalid(invalidConfig);
            invalid << text;
        }
        invalidRejected = false;
        try { (void)loadExperimentConfig(invalidConfig); }
        catch (const std::invalid_argument&) { invalidRejected = true; }
        std::filesystem::remove(invalidConfig);
        require(invalidRejected, "unsupported experiment integrators are rejected");
        std::size_t legacyRecordings = 0;
        for (const auto& entry : std::filesystem::directory_iterator(
                 std::filesystem::path(NBODY_SOURCE_DIR) / "experiments/recordings")) {
            if (entry.path().extension() != ".nbody") continue;
            TrajectoryReader legacy(entry.path().string());
            require(legacy.metadata().version <= 3 && legacy.metadata().frameCount == 1800 &&
                        !legacy.readFrame(0).empty() &&
                        legacy.readFrame(legacy.metadata().frameCount - 1).size() ==
                            legacy.metadata().particleCount,
                    "legacy recording remains readable");
            ++legacyRecordings;
        }
        require(legacyRecordings == 10, "all preserved legacy recordings are checked");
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
        auto encounterConfig = config;
        encounterConfig.timestep = 0.001f;
        encounterConfig.softening = 0.05f;
        nbody::Simulation encounterSimulation(encounter, encounterConfig,
                                              nbody::makeSequentialSolver());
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
