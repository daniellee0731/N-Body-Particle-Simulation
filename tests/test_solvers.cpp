#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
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
        const std::size_t expectedSteps[] = {15000, 20000, 30000, 55000, 20000, 25000};
        const std::size_t expectedCounts[] = {2, 2048, 4096, 4096, 2048, 16384};
        const char* scenarios[] = {"two_body", "plummer", "disk", "encounter", "collapse", "milky_way"};
        for (std::size_t i = 0; i < 6; ++i) {
            const auto c = loadExperimentConfig(configRoot / (std::string(scenarios[i]) + ".json"));
            require(c.particleCount == expectedCounts[i] && c.physicsSteps() == expectedSteps[i] &&
                        c.recordingFrameCount() == 1800,
                    "scenario derived steps and recording frame count");
            require(c.gravity == 1.0f && c.softening == 0.05f && c.timestep == 0.001f && c.seed == 42,
                    "shared scenario physics parameters");
            require(c.integrator == (i == 0 ? "semi-implicit-euler" : "leapfrog"),
                    "scenario preset integrator");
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

            if (entry.path().extension() != ".nbody")
                continue;

            TrajectoryReader legacy(entry.path().string());

            // Verify the recording is readable, regardless of version or frame count.
            require(legacy.metadata().frameCount > 0 &&
                        !legacy.readFrame(0).empty() &&
                        legacy.readFrame(legacy.metadata().frameCount - 1).size() ==
                            legacy.metadata().particleCount,
                    "recording remains readable");

            ++legacyRecordings;
        }

        std::cout << "Recordings checked: " << legacyRecordings << '\n';
        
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
        auto simd = nbody::makeSimdSoaSolver();
        const auto simdForces = simd->accelerations(sample, config);
        const double softenedR2 = 1.0 + 0.03 * 0.03;
        const double expected = 3.0 / std::pow(softenedR2, 1.5);
        require(std::abs(forces[0].x - expected) < 2e-6, "single-precision softened force mismatch");
        require(std::abs(forces[2].x - expected) < 2e-6, "zero-mass target force mismatch");
        for (std::size_t i = 0; i < sample.size(); ++i) {
            require(distance(forces[i], simdForces[i]) < 2e-6,
                    "SIMD/SoA force mismatch on coincident or zero-mass particles");
        }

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
        const auto simdFloatForce = simd->accelerations(initial, config);
        double maxError = 0.0;
        double maxSimdAbsoluteError = 0.0;
        double sumSimdErrorSquared = 0.0;
        double sumDirectForceSquared = 0.0;
        for (std::size_t i = 0; i < initial.size(); ++i) {
            const Vec3f doubleForceValue{static_cast<float>(reference[i].x),
                                       static_cast<float>(reference[i].y),
                                       static_cast<float>(reference[i].z)};
            maxError = std::max(maxError, distance(floatForce[i], doubleForceValue));
            const double simdAbsoluteError = distance(floatForce[i], simdFloatForce[i]);
            const double directMagnitude = distance(floatForce[i], Vec3f{});
            maxSimdAbsoluteError = std::max(maxSimdAbsoluteError, simdAbsoluteError);
            sumSimdErrorSquared += simdAbsoluteError * simdAbsoluteError;
            sumDirectForceSquared += directMagnitude * directMagnitude;
            require(simdAbsoluteError < 2e-5 * std::max(1.0, directMagnitude),
                    "SIMD/SoA acceleration differs from the original direct solver");
        }
        require(maxError < 2e-5, "single-precision force exceeds the double-precision tolerance");

        const auto bhInitial = createInitialState("plummer", 128, 114, config.gravity,
                                                  config.softening);
        const auto bhDirect = cpu->accelerations(bhInitial, config);
        for (const float theta : {0.2f, 0.3f, 0.5f, 0.7f, 1.0f}) {
            auto bh = makeBarnesHutSolver(theta);
            const auto approximation = bh->accelerations(bhInitial, config);
            std::vector<double> relativeErrors;
            double errorSquared = 0.0, referenceSquared = 0.0;
            double maxAbsoluteError = 0.0;
            for (std::size_t i = 0; i < bhInitial.size(); ++i) {
                const double error = distance(approximation[i], bhDirect[i]);
                const double magnitude = distance(bhDirect[i], Vec3f{});
                relativeErrors.push_back(error / std::max(magnitude, 1e-30));
                errorSquared += error * error;
                referenceSquared += magnitude * magnitude;
                maxAbsoluteError = std::max(maxAbsoluteError, error);
            }
            std::sort(relativeErrors.begin(), relativeErrors.end());
            const double meanRelative = std::accumulate(relativeErrors.begin(),
                                                        relativeErrors.end(), 0.0) /
                                        relativeErrors.size();
            const double p95Relative = relativeErrors[(95 * relativeErrors.size() + 99) / 100 - 1];
            const double maxRelative = relativeErrors.back();
            const double normalizedRms = std::sqrt(errorSquared / referenceSquared);
            const auto treeTimings = bh->timings();
            require(treeTimings.treeBuildSeconds > 0.0 &&
                        treeTimings.massAggregationSeconds > 0.0 &&
                        treeTimings.forceTraversalSeconds > 0.0 &&
                        treeTimings.treeNodesVisited > 0,
                    "Barnes-Hut build, aggregation, or traversal diagnostics are missing");
            for (const int threads : {1, 2, 4}) {
                for (const auto schedule : {BarnesHutSchedule::Static,
                                            BarnesHutSchedule::Dynamic1,
                                            BarnesHutSchedule::Dynamic8,
                                            BarnesHutSchedule::Dynamic16,
                                            BarnesHutSchedule::Guided}) {
                    auto parallelBh = makeOpenMPBarnesHutSolver(theta, threads, schedule);
                    const auto parallelForce = parallelBh->accelerations(bhInitial, config);
                    for (std::size_t i = 0; i < bhInitial.size(); ++i) {
                        require(distance(approximation[i], parallelForce[i]) < 1e-7,
                                "parallel Barnes-Hut acceleration differs from sequential Barnes-Hut");
                    }
                    const auto parallelTiming = parallelBh->timings();
                    require(parallelTiming.treeNodesVisited == treeTimings.treeNodesVisited &&
                                parallelTiming.acceptedApproximations ==
                                    treeTimings.acceptedApproximations &&
                                parallelTiming.directInteractions == treeTimings.directInteractions,
                            "parallel Barnes-Hut thread-local diagnostics did not combine correctly");
                }
            }
            std::cout << "Barnes-Hut theta=" << theta << " mean_rel=" << meanRelative
                      << " p95_rel=" << p95Relative << " max_rel=" << maxRelative
                      << " normalized_rms=" << normalizedRms
                      << " max_abs=" << maxAbsoluteError << '\n';
            if (theta == 0.2f) {
                require(maxAbsoluteError < 2e-5,
                        "small-theta Barnes-Hut force does not approach the direct solver");
            }
        }
        auto zeroTheta = makeBarnesHutSolver(0.0f);
        const auto exactTreeForce = zeroTheta->accelerations(bhInitial, config);
        for (std::size_t i = 0; i < bhInitial.size(); ++i) {
            require(distance(exactTreeForce[i], bhDirect[i]) < 2e-5,
                    "zero-theta Barnes-Hut traversal does not agree with the direct solver");
        }

        Simulation directEvolution(bhInitial, config, makeSequentialSolver());
        Simulation treeEvolution(bhInitial, config, makeBarnesHutSolver(0.0f));
        for (int step = 0; step < 4; ++step) {
            directEvolution.step();
            treeEvolution.step();
        }
        for (std::size_t i = 0; i < bhInitial.size(); ++i) {
            require(distance(directEvolution.particles()[i].position,
                             treeEvolution.particles()[i].position) < 2e-5 &&
                        distance(directEvolution.particles()[i].velocity,
                                 treeEvolution.particles()[i].velocity) < 2e-5,
                    "Barnes-Hut did not rebuild and follow the direct solver as particles moved");
        }

        auto compareParallelBarnes = [&](const ParticleState& particles, float theta) {
            auto sequentialBh = makeBarnesHutSolver(theta);
            const auto sequentialForce = sequentialBh->accelerations(particles, config);
            for (const int threads : {1, 2, 4}) {
                auto parallelBh = makeOpenMPBarnesHutSolver(theta, threads);
                const auto parallelForce = parallelBh->accelerations(particles, config);
                require(parallelForce.size() == sequentialForce.size(),
                        "parallel Barnes-Hut returned the wrong acceleration count");
                for (std::size_t i = 0; i < particles.size(); ++i) {
                    require(distance(parallelForce[i], sequentialForce[i]) < 1e-7,
                            "parallel Barnes-Hut scenario force mismatch");
                }
            }
        };
        compareParallelBarnes(createInitialState("disk", 128, 214, config.gravity,
                                                  config.softening), 0.5f);
        ParticleState clustered(96);
        for (std::size_t i = 0; i < clustered.size(); ++i) {
            const float centerX = static_cast<float>(i % 3) * 4.0f;
            const float centerY = static_cast<float>((i % 2) * 2.0f);
            const float offset = static_cast<float>(i / 3) * 1e-3f;
            clustered[i] = {{centerX + offset, centerY - offset, 0.25f * offset}, {},
                            1.0f / clustered.size()};
        }
        compareParallelBarnes(clustered, 0.5f);
        compareParallelBarnes({}, 0.5f);
        compareParallelBarnes(ParticleState{{{0.0f, 0.0f, 0.0f}, {}, 1.0f}}, 0.5f);
        compareParallelBarnes(ParticleState{
                                  {{1.0f, 1.0f, 1.0f}, {}, 0.5f},
                                  {{1.0f, 1.0f, 1.0f}, {}, 0.5f},
                                  {{1.0f + 1e-7f, 1.0f, 1.0f}, {}, 0.5f}},
                              0.5f);

        for (const int threads : {1, 2, 4}) {
            Simulation sequentialMultiStep(bhInitial, config, makeBarnesHutSolver(0.5f));
            Simulation parallelMultiStep(bhInitial, config,
                                         makeOpenMPBarnesHutSolver(0.5f, threads));
            for (int step = 0; step < 6; ++step) {
                sequentialMultiStep.step();
                parallelMultiStep.step();
            }
            for (std::size_t i = 0; i < bhInitial.size(); ++i) {
                require(distance(sequentialMultiStep.particles()[i].position,
                                 parallelMultiStep.particles()[i].position) < 1e-7 &&
                            distance(sequentialMultiStep.particles()[i].velocity,
                                     parallelMultiStep.particles()[i].velocity) < 1e-7,
                        "parallel Barnes-Hut multi-step state differs from sequential Barnes-Hut");
            }
        }

        ParticleState aggregationState;
        double clusterMass = 0.0, clusterMomentX = 0.0;
        for (int i = 0; i < 16; ++i) {
            const float x = -0.2f + 0.01f * i;
            const float mass = static_cast<float>(i + 1);
            aggregationState.push_back({{x, 0.0f, 0.0f}, {}, mass});
            clusterMass += mass;
            clusterMomentX += static_cast<double>(mass) * x;
        }
        aggregationState.push_back({{10.0f, 0.0f, 0.0f}, {}, 0.0f});
        auto aggregationSolver = makeBarnesHutSolver(10.0f);
        const auto aggregatedForce = aggregationSolver->accelerations(aggregationState, config);
        const double clusterComX = clusterMomentX / clusterMass;
        const double deltaX = clusterComX - 10.0;
        const double expectedAggregateX = config.gravity * clusterMass * deltaX /
            std::pow(deltaX * deltaX + config.softening * config.softening, 1.5);
        require(std::abs(aggregatedForce.back().x - expectedAggregateX) < 2e-5,
                "Barnes-Hut node mass or center-of-mass aggregation is incorrect");

        ParticleState coincident(40, Particle{{1.0f, -2.0f, 0.5f}, {}, 0.25f});
        auto degenerateTree = makeBarnesHutSolver(0.7f);
        const auto coincidentForce = degenerateTree->accelerations(coincident, config);
        for (const auto& force : coincidentForce) {
            require(std::isfinite(force.x) && std::isfinite(force.y) &&
                        std::isfinite(force.z) && distance(force, Vec3f{}) == 0.0,
                    "Barnes-Hut coincident-particle handling is not finite and self-free");
        }
        require(makeBarnesHutSolver(0.5f)->accelerations({}, config).empty(),
                "Barnes-Hut empty-state handling");
        bool invalidThetaRejected = false;
        try {
            (void)makeBarnesHutSolver(-0.1f);
        } catch (const std::invalid_argument&) {
            invalidThetaRejected = true;
        }
        require(invalidThetaRejected, "Barnes-Hut accepted a negative opening angle");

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
        nbody::Simulation simdRepeated(initial, config, nbody::makeSimdSoaSolver());
        auto doubleRepeated = scientific::createInitialConditions("plummer", 96, 991, 1.0);
        auto doubleRepeatedSolver = scientific::makeSequentialSolver();
        for (int step = 0; step < 8; ++step) {
            floatRepeated.step();
            simdRepeated.step();
            doubleRepeatedSolver->step(doubleRepeated, config.timestep, config.gravity,
                                       config.softening, scientific::Integrator::SemiImplicitEuler);
        }
        for (std::size_t i = 0; i < initial.size(); ++i) {
            require(distance(floatRepeated.particles()[i].position,
                             simdRepeated.particles()[i].position) < 1e-7,
                    "SIMD/SoA repeated-step position mismatch");
            require(distance(floatRepeated.particles()[i].velocity,
                             simdRepeated.particles()[i].velocity) < 1e-7,
                    "SIMD/SoA repeated-step velocity mismatch");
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

        for (const int threads : {1, 2, 4}) {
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

        std::cout << "Solver checks passed; max float/double force difference=" << maxError
                  << ", max SIMD absolute acceleration error=" << maxSimdAbsoluteError
                  << ", normalized SIMD RMS acceleration error="
                  << std::sqrt(sumSimdErrorSquared / sumDirectForceSquared) << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Solver test failure: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
