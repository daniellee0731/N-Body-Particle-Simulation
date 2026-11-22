#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

#include "nbody/PlaybackCursor.h"
#include "nbody/rendering/Renderer.h"
#include "nbody/InitialConditions.h"
#include "nbody/Simulation.h"
#include "nbody/Trajectory.h"

namespace {
std::unique_ptr<nbody::Solver> makeSolver(nbody::Backend backend, int threads, int blockSize,
                                         float theta, nbody::BarnesHutSchedule schedule) {
    if (backend == nbody::Backend::Sequential) return nbody::makeSequentialSolver();
    if (backend == nbody::Backend::OpenMP) return nbody::makeOpenMPSolver(threads);
    if (backend == nbody::Backend::SimdSoa) return nbody::makeSimdSoaSolver();
    if (backend == nbody::Backend::BarnesHut) return nbody::makeBarnesHutSolver(theta);
    if (backend == nbody::Backend::BarnesHutOpenMP)
        return nbody::makeOpenMPBarnesHutSolver(theta, threads, schedule);
    return nbody::makeCudaSolver(backend, blockSize);
}

void usage() {
    std::cout << "nbody_viewer [--backend sequential|openmp|simd-soa|barnes-hut|barnes-hut-openmp|cuda-naive|cuda-tiled] "
                 "[--threads N] [--theta THETA] [--schedule NAME] [--block-size N] [--scenario NAME] [--particles N] "
                 "[--timestep DT] [--softening E] [--gravity G] [--seed N] "
                 "[--integrator euler|leapfrog] [--playback FILE]\n"
                 "Controls: Esc exit, Space pause/resume, arrows step playback, +/- playback "
                 "speed, drag orbit/pan, wheel zoom, R reset, 1-5 select scenario.\n";
}
}  // namespace

int main(int argc, char** argv) {
    try {
        std::string scenario = "encounter", backendText = "sequential", playbackPath;
        std::string renderMode = "points";
        std::size_t particleCount = 1000;
        int threads = 0, blockSize = 256;
        float theta = 0.5f;
        nbody::BarnesHutSchedule schedule = nbody::BarnesHutSchedule::Static;
        float densityExposure = 0.18f;
        nbody::SimulationConfig config;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto value = [&]() {
                if (i + 1 >= argc) throw std::invalid_argument("missing value for " + arg);
                return std::string(argv[++i]);
            };
            if (arg == "--help") { usage(); return 0; }
            else if (arg == "--backend") backendText = value();
            else if (arg == "--threads") threads = std::stoi(value());
            else if (arg == "--theta") theta = std::stof(value());
            else if (arg == "--schedule") schedule = nbody::parseBarnesHutSchedule(value());
            else if (arg == "--block-size") blockSize = std::stoi(value());
            else if (arg == "--scenario" || arg == "--initialization") scenario = value();
            else if (arg == "--particles") particleCount = std::stoull(value());
            else if (arg == "--timestep") config.timestep = std::stof(value());
            else if (arg == "--softening") config.softening = std::stof(value());
            else if (arg == "--gravity") config.gravity = std::stof(value());
            else if (arg == "--seed") config.seed = std::stoull(value());
            else if (arg == "--playback") playbackPath = value();
            else if (arg == "--render-mode") renderMode = value();
            else if (arg == "--density-exposure") densityExposure = std::stof(value());
            else if (arg == "--integrator") {
                const auto method = value();
                if (method == "euler") config.integrator = nbody::Integrator::SemiImplicitEuler;
                else if (method == "leapfrog") config.integrator = nbody::Integrator::Leapfrog;
                else throw std::invalid_argument("integrator must be euler or leapfrog");
            } else throw std::invalid_argument("unknown argument: " + arg);
        }
        const auto backend = nbody::parseBackend(backendText);
        scenario = nbody::scenarioName(scenario);
        if (!particleCount || threads < 0) throw std::invalid_argument("invalid particle or thread count");

        std::unique_ptr<nbody::TrajectoryReader> trajectory;
        std::unique_ptr<PlaybackCursor> cursor;
        nbody::ParticleState state;
        std::unique_ptr<nbody::Simulation> simulation;
        if (!playbackPath.empty()) {
            trajectory = std::make_unique<nbody::TrajectoryReader>(playbackPath);
            cursor = std::make_unique<PlaybackCursor>(trajectory->metadata().frameCount);
            const auto frame = trajectory->readFrame(0);
            state.resize(frame.size());
            for (std::size_t i = 0; i < frame.size(); ++i)
                state[i].position = {static_cast<float>(frame[i].x),
                                     static_cast<float>(frame[i].y),
                                     static_cast<float>(frame[i].z)};
            scenario = trajectory->metadata().preset;
        } else {
            state = nbody::createInitialState(scenario, particleCount, config.seed, config.gravity,
                                              config.softening);
            simulation = std::make_unique<nbody::Simulation>(
                state, config, makeSolver(backend, threads, blockSize, theta, schedule));
        }

        Renderer renderer;
        if (!renderer.initialize(1280, 720)) return 1;
        renderer.setRenderMode(renderMode);
        renderer.setDensityExposure(densityExposure);
        const std::string scenarios[] = {"two-body", "plummer", "disk", "encounter", "collapse"};
        const auto configuredCount = particleCount;
        auto originalInitial = state;
        auto last = std::chrono::steady_clock::now();
        auto fpsStart = last;
        double accumulator = 0.0;
        int frameCounter = 0;
        while (!renderer.shouldClose()) {
            const auto now = std::chrono::steady_clock::now();
            const double elapsed = std::chrono::duration<double>(now - last).count();
            last = now;
            renderer.processInput();
            if (trajectory) {
                const auto& metadata = trajectory->metadata();
                if (renderer.consumeReset()) cursor->restart();
                const int requested = renderer.consumePlaybackStep();
                if (requested) cursor->advance(requested);
                if (!renderer.isPaused())
                    cursor->accumulator() += std::min(elapsed, 0.25) *
                                             renderer.playbackSpeed() * metadata.playbackFps;
                while (!renderer.isPaused() && cursor->accumulator() >= 1.0) {
                    cursor->advance();
                    cursor->accumulator() -= 1.0;
                }
                const auto positions = trajectory->readFrame(cursor->frame());
                for (std::size_t i = 0; i < positions.size(); ++i)
                    state[i].position = {static_cast<float>(positions[i].x),
                                         static_cast<float>(positions[i].y),
                                         static_cast<float>(positions[i].z)};
                std::ostringstream title;
                title << "Playback | " << metadata.backend << ' ' << metadata.precision << " | "
                      << positions.size() << " particles | " << metadata.preset
                      << " | frame " << cursor->frame() + 1 << '/' << metadata.frameCount
                      << " | simulated time "
                      << trajectory->stepIndex(cursor->frame()) * metadata.timestep << " | speed "
                      << renderer.playbackSpeed() << 'x';
                renderer.setTitleInfo(title.str());
            } else {
                if (renderer.consumeReset()) {
                    simulation = std::make_unique<nbody::Simulation>(
                        originalInitial, config, makeSolver(backend, threads, blockSize, theta,
                                                            schedule));
                    accumulator = 0.0;
                }
                const int selected = renderer.consumePresetRequest();
                if (selected > 0) {
                    scenario = scenarios[selected - 1];
                    const auto count = scenario == "two-body" ? 2 : configuredCount;
                    originalInitial =
                        nbody::createInitialState(scenario, count, config.seed, config.gravity,
                                                  config.softening);
                    simulation = std::make_unique<nbody::Simulation>(
                        originalInitial, config, makeSolver(backend, threads, blockSize, theta,
                                                            schedule));
                    accumulator = 0.0;
                }
                accumulator += std::min(elapsed, 0.25);
                int advanced = 0;
                while (!renderer.isPaused() && accumulator >= config.timestep && advanced < 8) {
                    simulation->step();
                    accumulator -= config.timestep;
                    ++advanced;
                }
                simulation->validate();
                const auto& current = simulation->particles();
                std::ostringstream title;
                title << backendText << " | single | " << current.size() << " particles | "
                      << scenario << " | " << (config.integrator == nbody::Integrator::Leapfrog
                                                    ? "leapfrog" : "semi-implicit Euler")
                      << " | simulated time " << simulation->stepCount() * config.timestep
                      << (renderer.isPaused() ? " | paused" : "");
                renderer.setTitleInfo(title.str());
            }
            renderer.render(trajectory ? state : simulation->particles());
            ++frameCounter;
            if (std::chrono::duration<double>(now - fpsStart).count() >= 0.5) {
                frameCounter = 0;
                fpsStart = now;
            }
        }
        renderer.shutdown();
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << "\nUse --help for usage.\n";
        return 2;
    }
    return 0;
}
