#include <algorithm>
#include <cmath>
#include <filesystem>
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

std::unique_ptr<nbody::Solver> makeSolver(nbody::Backend backend, int threads, int blockSize) {
    switch (backend) {
        case nbody::Backend::Sequential: return nbody::makeSequentialSolver();
        case nbody::Backend::OpenMP: return nbody::makeOpenMPSolver(threads);
        case nbody::Backend::CudaNaive:
        case nbody::Backend::CudaTiled: return nbody::makeCudaSolver(backend, blockSize);
    }
    throw std::invalid_argument("unsupported backend");
}

void usage() {
    std::cout << "nbody_simulate --backend sequential|openmp|cuda-naive|cuda-tiled "
                 "--scenario two_body|plummer|disk|encounter|collapse [options]\n"
                 "Options: --config FILE --particles N --threads N --block-size N --steps N --timestep DT "
                 "--softening E --gravity G --seed N --integrator euler|leapfrog "
                 "--output FILE --record-interval N --fps N --duration-seconds S\n";
}
}  // namespace

int main(int argc, char** argv) {
    try {
        std::string backendText = "sequential", scenario = "encounter", output;
        std::size_t count = 1000, steps = 0, recordInterval = 1;
        int threads = 0, blockSize = 256;
        double fps = 30.0, duration = 60.0;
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
                recordInterval = experiment.recordingInterval;
                fps = experiment.playbackFps;
                duration = experiment.playbackDurationSeconds;
            }
            else if (arg == "--scenario" || arg == "--initialization" || arg == "-i") scenario = value();
            else if (arg == "--particles" || arg == "-n") { count = std::stoull(value()); countSet = true; }
            else if (arg == "--threads") threads = std::stoi(value());
            else if (arg == "--block-size") blockSize = std::stoi(value());
            else if (arg == "--steps") { steps = std::stoull(value()); stepsSet = true; }
            else if (arg == "--timestep" || arg == "-t") config.timestep = std::stof(value());
            else if (arg == "--softening" || arg == "-s") config.softening = std::stof(value());
            else if (arg == "--gravity") config.gravity = std::stof(value());
            else if (arg == "--seed") config.seed = std::stoull(value());
            else if (arg == "--record-interval") recordInterval = std::stoull(value());
            else if (arg == "--fps") fps = std::stod(value());
            else if (arg == "--duration-seconds") duration = std::stod(value());
            else if (arg == "--output") output = value();
            else if (arg == "--integrator") {
                const auto selected = value();
                if (selected == "euler" || selected == "semi-implicit-euler")
                    config.integrator = nbody::Integrator::SemiImplicitEuler;
                else if (selected == "leapfrog") config.integrator = nbody::Integrator::Leapfrog;
                else throw std::invalid_argument("integrator must be euler or leapfrog");
            } else throw std::invalid_argument("unknown argument: " + arg);
        }
        const auto backend = nbody::parseBackend(backendText);
        scenario = nbody::scenarioName(scenario);
        if (scenario == "two-body" && !countSet) count = 2;
        if (!count || threads < 0 || !recordInterval || !(fps > 0.0) || !(duration > 0.0) ||
            !std::isfinite(fps) || !std::isfinite(duration))
            throw std::invalid_argument("particle count, recording interval, FPS, and duration must be positive");
        if (!stepsSet) {
            if (!output.empty()) {
                const long double requestedFrames =
                    std::round(static_cast<long double>(duration) * fps);
                if (!std::isfinite(requestedFrames) || requestedFrames < 2.0L ||
                    requestedFrames > std::numeric_limits<std::size_t>::max()) {
                    throw std::invalid_argument("requested recording frame count is invalid");
                }
                const auto frames = static_cast<std::size_t>(requestedFrames);
                if (frames - 1 > std::numeric_limits<std::size_t>::max() / recordInterval) {
                    throw std::invalid_argument("requested recording workload is invalid");
                }
                steps = (frames - 1) * recordInterval;
            } else steps = configLoaded ? experiment.recommendedSteps : 1000;
        }
        if (!steps || steps == std::numeric_limits<std::size_t>::max()) {
            throw std::invalid_argument("step count must be positive and representable");
        }

        auto state = nbody::createInitialState(scenario, count, config.seed, config.gravity);
        nbody::Simulation simulation(std::move(state), config,
                                     makeSolver(backend, threads, blockSize));
        std::unique_ptr<nbody::TrajectoryWriter> writer;
        if (!output.empty()) {
            const auto parent = std::filesystem::path(output).parent_path();
            if (!parent.empty()) std::filesystem::create_directories(parent);
            nbody::TrajectoryMetadata metadata;
            metadata.particleCount = simulation.particles().size();
            metadata.seed = config.seed;
            metadata.timestep = config.timestep;
            metadata.interval = recordInterval;
            metadata.playbackFps = fps;
            metadata.gravity = config.gravity;
            metadata.softening = config.softening;
            metadata.preset = scenario;
            metadata.backend = backendText;
            metadata.integrator = config.integrator == nbody::Integrator::Leapfrog ? "leapfrog" : "euler";
            writer = std::make_unique<nbody::TrajectoryWriter>(output, metadata);
            writer->append(toRecordingState(simulation.particles()));
        }
        double totalSeconds = 0.0;
        for (std::size_t step = 1; step <= steps; ++step) {
            const auto start = std::chrono::steady_clock::now();
            simulation.step();
            totalSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            if (writer && (step % recordInterval == 0 || step == steps))
                writer->append(toRecordingState(simulation.particles()));
        }
        simulation.validate();
        if (writer) writer->finish();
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
