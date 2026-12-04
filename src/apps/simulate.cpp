#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <chrono>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>

#include "nbody/InitialConditions.h"
#include "nbody/Simulation.h"
#include "nbody/Trajectory.h"

namespace {
std::vector<nbody::scientific::Particle> toRecordingState(const nbody::ParticleState& state) {
    std::vector<nbody::scientific::Particle> result;
    result.reserve(state.size());
    for (const auto& p : state) {
        result.push_back({{p.position.x, p.position.y, p.position.z},
                          {p.velocity.x, p.velocity.y, p.velocity.z}, p.mass});
    }
    return result;
}

std::unique_ptr<nbody::Solver> makeSolver(nbody::Backend backend, int threads, int blockSize,
                                         float theta, nbody::BarnesHutSchedule schedule) {
    switch (backend) {
        case nbody::Backend::Sequential: return nbody::makeSequentialSolver();
        case nbody::Backend::OpenMP: return nbody::makeOpenMPSolver(threads);
        case nbody::Backend::SimdSoa: return nbody::makeSimdSoaSolver();
        case nbody::Backend::BarnesHut: return nbody::makeBarnesHutSolver(theta);
        case nbody::Backend::BarnesHutOpenMP:
            return nbody::makeOpenMPBarnesHutSolver(theta, threads, schedule);
        case nbody::Backend::CudaNaive:
        case nbody::Backend::CudaPackedNaive:
        case nbody::Backend::CudaPackedTiled:
        case nbody::Backend::CudaFused:
        case nbody::Backend::CudaBarnesHut:
        case nbody::Backend::CudaTiled: return nbody::makeCudaSolver(backend, blockSize, theta);
    }
    throw std::invalid_argument("unsupported backend");
}

void usage() {
    std::cout << "nbody_simulate --backend sequential|openmp|simd-soa|barnes-hut|barnes-hut-openmp|cuda-naive|cuda-tiled|cuda-packed-naive|cuda-packed-tiled|cuda-fused|cuda-bh "
                 "--scenario two_body|plummer|disk|encounter|collapse|milky_way [options]\n"
                 "Options: --config FILE --particles N --threads N --theta THETA --schedule NAME --block-size N --steps N --timestep DT "
                 "--softening E --gravity G --seed N --integrator semi-implicit-euler|leapfrog "
                 "--output FILE\n";
}
}  // namespace

int main(int argc, char** argv) {
    try {
        std::string backendText = "sequential", scenario = "encounter", output;
        std::size_t count = 0, steps = 0;
        int threads = 0, blockSize = 256;
        float theta = 0.5f;
        nbody::BarnesHutSchedule schedule = nbody::BarnesHutSchedule::Static;
        bool scenarioSet = false, timestepSet = false, gravitySet = false, softeningSet = false;
        bool seedSet = false, integratorSet = false;
        float requestedTimestep = 0, requestedGravity = 0, requestedSoftening = 0;
        std::uint64_t requestedSeed = 0;
        nbody::Integrator requestedIntegrator = nbody::Integrator::Leapfrog;
        nbody::SimulationConfig config;
        nbody::ExperimentConfig experiment;
        bool configLoaded = false;
        bool countSet = false, stepsSet = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto value = [&]() {
                if (i + 1 >= argc) throw std::invalid_argument("missing value for " + arg);
                return std::string(argv[++i]);
            };
            if (arg == "--help") { usage(); return 0; }
            if (arg == "--backend") backendText = value();
            else if (arg == "--config") {
                experiment = nbody::loadExperimentConfig(value());
                configLoaded = true;
                scenario = experiment.scenario;
                count = experiment.particleCount;
                config.seed = experiment.seed;
                config.gravity = experiment.gravity;
                config.softening = experiment.softening;
                config.timestep = experiment.timestep;
                config.integrator = experiment.integrator == "leapfrog"
                                        ? nbody::Integrator::Leapfrog
                                        : nbody::Integrator::SemiImplicitEuler;
            }
            else if (arg == "--scenario" || arg == "--initialization" || arg == "-i") { scenario = value(); scenarioSet = true; }
            else if (arg == "--particles" || arg == "-n") { count = std::stoull(value()); countSet = true; }
            else if (arg == "--threads") threads = std::stoi(value());
            else if (arg == "--theta") theta = std::stof(value());
            else if (arg == "--schedule") schedule = nbody::parseBarnesHutSchedule(value());
            else if (arg == "--block-size") blockSize = std::stoi(value());
            else if (arg == "--steps") { steps = std::stoull(value()); stepsSet = true; }
            else if (arg == "--timestep" || arg == "-t") { requestedTimestep = std::stof(value()); timestepSet = true; }
            else if (arg == "--softening" || arg == "-s") { requestedSoftening = std::stof(value()); softeningSet = true; }
            else if (arg == "--gravity") { requestedGravity = std::stof(value()); gravitySet = true; }
            else if (arg == "--seed") { requestedSeed = std::stoull(value()); seedSet = true; }
            else if (arg == "--output") output = value();
            else if (arg == "--integrator") {
                const auto selected = value();
                if (selected == "semi-implicit-euler") requestedIntegrator = nbody::Integrator::SemiImplicitEuler;
                else if (selected == "leapfrog") requestedIntegrator = nbody::Integrator::Leapfrog;
                else throw std::invalid_argument("integrator must be semi-implicit-euler or leapfrog");
                integratorSet = true;
            } else throw std::invalid_argument("unknown argument: " + arg);
        }
        const auto backend = nbody::parseBackend(backendText);
        if (!configLoaded) {
            std::string configScenario = scenario;
            if (configScenario == "two-body") configScenario = "two_body";
            experiment = nbody::loadExperimentConfig("experiments/configs/" + configScenario + ".json");
        } else if (scenarioSet) experiment.scenario = scenario;
        scenario = nbody::scenarioName(experiment.scenario);
        if (!countSet) count = experiment.particleCount;
        config.seed = experiment.seed;
        config.gravity = experiment.gravity;
        config.softening = experiment.softening;
        config.timestep = experiment.timestep;
        config.integrator = experiment.integrator == "leapfrog" ? nbody::Integrator::Leapfrog
                                                                  : nbody::Integrator::SemiImplicitEuler;
        if (seedSet) config.seed = requestedSeed;
        if (gravitySet) config.gravity = requestedGravity;
        if (softeningSet) config.softening = requestedSoftening;
        if (timestepSet) config.timestep = requestedTimestep;
        if (integratorSet) config.integrator = requestedIntegrator;
        if (!count || threads < 0)
            throw std::invalid_argument("particle count must be positive and thread count nonnegative");
        if (!stepsSet) steps = nbody::derivePhysicsSteps(experiment.simulationDuration, config.timestep);
        if (!steps || steps == std::numeric_limits<std::size_t>::max()) {
            throw std::invalid_argument("step count must be positive and representable");
        }

        auto state = nbody::createInitialState(scenario, count, config.seed, config.gravity, config.softening);
        nbody::Simulation simulation(std::move(state), config,
                                     makeSolver(backend, threads, blockSize, theta, schedule));
        std::unique_ptr<nbody::TrajectoryWriter> writer;
        if (!output.empty()) {
            const auto parent = std::filesystem::path(output).parent_path();
            if (!parent.empty()) std::filesystem::create_directories(parent);
            nbody::TrajectoryMetadata metadata;
            metadata.particleCount = simulation.particles().size();
            metadata.seed = config.seed;
            metadata.timestep = config.timestep;
            metadata.interval = 1;
            metadata.playbackFps = experiment.playbackFps;
            metadata.gravity = config.gravity;
            metadata.softening = config.softening;
            metadata.preset = scenario;
            metadata.backend = (backendText == "barnes-hut-openmp") ? "barnes-hut-omp" : backendText;
            metadata.integrator = config.integrator == nbody::Integrator::Leapfrog ? "leapfrog" : "semi-implicit-euler";
            writer = std::make_unique<nbody::TrajectoryWriter>(output, metadata);
            if (steps < experiment.recordingFrameCount() - 1)
                throw std::invalid_argument("recording needs at least one physics step per frame interval");
            writer->append(toRecordingState(simulation.particles()), 0);
        }
        double totalSeconds = 0.0;
        const auto runStart = std::chrono::steady_clock::now();
        auto lastProgress = runStart;
        std::size_t nextFrame = 1;
        for (std::size_t step = 1; step <= steps; ++step) {
            const auto start = std::chrono::steady_clock::now();
            simulation.step();
            totalSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            if (writer && nextFrame < experiment.recordingFrameCount() &&
                nbody::recordingStep(nextFrame, experiment.recordingFrameCount(), steps) == step) {
                writer->append(toRecordingState(simulation.particles()), step);
                ++nextFrame;
            }
            const auto now = std::chrono::steady_clock::now();
            if (now - lastProgress >= std::chrono::seconds(1) || step == steps) {
                const double elapsed = std::chrono::duration<double>(now - runStart).count();
                const double remaining = elapsed * (steps - step) / step;
                std::cerr << "scenario=" << scenario << " backend=" << backendText
                          << " particles=" << count << " integrator="
                          << (config.integrator == nbody::Integrator::Leapfrog ? "leapfrog" : "semi-implicit-euler")
                          << " steps=" << steps << " completed=" << step << " percent="
                          << (100.0 * step / steps) << " elapsed_seconds=" << elapsed
                          << " remaining_seconds=" << remaining << '\n';
                lastProgress = now;
            }
        }
        if (writer && nextFrame != experiment.recordingFrameCount())
            throw std::runtime_error("recording scheduler did not produce the requested frame count");
        simulation.validate();
        if (writer) {
            writer->finish();
            // Keep .nbody format backward compatible. Extra run settings are
            // recorded beside it, including BH theta, which its header lacks.
            std::ofstream manifest(output + ".run.json");
            if (!manifest) throw std::runtime_error("cannot write recording run metadata");
            manifest << "{\n  \"backend\": \"" << backendText
                     << "\",\n  \"theta\": " << theta
                     << ",\n  \"block_size\": " << blockSize
                     << ",\n  \"steps\": " << steps
                     << ",\n  \"seed\": " << config.seed
                     << ",\n  \"timestep\": " << config.timestep
                     << ",\n  \"softening\": " << config.softening
                     << ",\n  \"gravity\": " << config.gravity << "\n}\n";
            if (!manifest) throw std::runtime_error("recording run metadata write failed");
        }
        const auto timings = simulation.timings();
        std::cout << "backend=" << backendText << " precision=single scenario=" << scenario
                  << " particles=" << count << " steps=" << steps << " timestep=" << config.timestep
                  << " simulated_time=" << steps * config.timestep << " total_seconds=" << totalSeconds
                  << " avg_step_ms=" << 1000.0 * totalSeconds / steps
                  << " last_force_ms=" << timings.forceSeconds * 1000.0
                  << " last_integration_ms=" << timings.integrationSeconds * 1000.0
                  << " recording=" << (output.empty() ? "none" : output) << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 2;
    }
    return 0;
}
