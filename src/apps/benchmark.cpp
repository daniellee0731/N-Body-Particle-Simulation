#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "nbody/InitialConditions.h"
#include "nbody/Simulation.h"

namespace {
using Clock = std::chrono::steady_clock;

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

std::unique_ptr<nbody::Solver> solver(nbody::Backend backend, int threads, int blockSize) {
    if (backend == nbody::Backend::Sequential) return nbody::makeSequentialSolver();
    if (backend == nbody::Backend::OpenMP) return nbody::makeOpenMPSolver(threads);
    return nbody::makeCudaSolver(backend, blockSize);
}

struct Variant {
    nbody::Backend backend;
    int threads;
    int blockSize;
};
}  // namespace

int main(int argc, char** argv) {
    try {
        std::string scenario = "plummer", backendFilter = "all", outputPath;
        std::vector<std::size_t> counts{1024, 2048, 4096, 8192, 16384};
        bool countsSpecified = false;
        std::size_t steps = 10;
        int repetitions = 5, requestedThreads = 0, blockSize = 256;
        std::vector<int> requestedThreadCounts;
        nbody::SimulationConfig config;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto value = [&]() {
                if (i + 1 >= argc) throw std::invalid_argument("missing value for " + arg);
                return std::string(argv[++i]);
            };
            if (arg == "--help") {
                std::cout << "nbody_benchmark [--backend all|sequential|openmp|cuda-naive|cuda-tiled] "
                             "[--scenario NAME] [--particle-counts 1024,2048,...] [--steps N] "
                             "[--repetitions N] [--threads N | --thread-counts 1,2,4,...] "
                             "[--block-size N] [--output CSV] "
                             "[--config FILE] [--timestep DT] [--softening E] [--gravity G] [--seed N]\n";
                return 0;
            } else if (arg == "--backend") backendFilter = value();
            else if (arg == "--config") {
                const auto experiment = nbody::loadExperimentConfig(value());
                scenario = experiment.scenario;
                counts = {experiment.particleCount};
                countsSpecified = true;
                config.seed = experiment.seed;
                config.gravity = experiment.gravity;
                config.softening = experiment.softening;
                config.timestep = experiment.timestep;
            }
            else if (arg == "--scenario") scenario = value();
            else if (arg == "--particle-counts") {
                counts.clear();
                countsSpecified = true;
                std::string list = value();
                std::size_t start = 0;
                while (start < list.size()) {
                    const auto end = list.find(',', start);
                    counts.push_back(std::stoull(list.substr(start, end - start)));
                    if (end == std::string::npos) break;
                    start = end + 1;
                }
            } else if (arg == "--steps") steps = std::stoull(value());
            else if (arg == "--repetitions") repetitions = std::stoi(value());
            else if (arg == "--threads") requestedThreads = std::stoi(value());
            else if (arg == "--thread-counts") {
                std::string list = value();
                std::size_t start = 0;
                while (start < list.size()) {
                    const auto end = list.find(',', start);
                    requestedThreadCounts.push_back(std::stoi(list.substr(start, end - start)));
                    if (end == std::string::npos) break;
                    start = end + 1;
                }
            }
            else if (arg == "--block-size") blockSize = std::stoi(value());
            else if (arg == "--output") outputPath = value();
            else if (arg == "--timestep") config.timestep = std::stof(value());
            else if (arg == "--softening") config.softening = std::stof(value());
            else if (arg == "--gravity") config.gravity = std::stof(value());
            else if (arg == "--seed") config.seed = std::stoull(value());
            else throw std::invalid_argument("unknown argument: " + arg);
        }
        if (!steps || repetitions < 1 || requestedThreads < 0 || blockSize < 1 || counts.empty() ||
            (requestedThreads > 0 && !requestedThreadCounts.empty()) ||
            std::any_of(requestedThreadCounts.begin(), requestedThreadCounts.end(),
                        [](int count) { return count < 1; }))
            throw std::invalid_argument("invalid step, repetition, thread, block, or count option");
        if (backendFilter != "all") nbody::parseBackend(backendFilter);
        if (backendFilter != "all" && backendFilter != "sequential" &&
            backendFilter != "openmp" && !nbody::cudaBackendAvailable())
            throw std::runtime_error("requested CUDA backend is unavailable in this build or runtime");
        if (backendFilter == "all" && !nbody::cudaBackendAvailable())
            std::cerr << "SKIP: CUDA benchmark variants; CUDA runtime/device unavailable.\n";
        scenario = nbody::scenarioName(scenario);
        if (scenario == "two-body" && !countsSpecified) {
            counts = {2};
        }
        config.integrator = nbody::Integrator::SemiImplicitEuler;

        std::ofstream file;
        if (!outputPath.empty()) {
            file.open(outputPath);
            if (!file) throw std::runtime_error("cannot open benchmark CSV: " + outputPath);
        }
        std::ostream& csv = outputPath.empty() ? std::cout : file;
        csv << "backend,particles,threads,block_size,precision,integrator,timestep,softening,gravity,seed,"
               "measured_steps,repetition,mean_force_seconds,mean_integration_seconds,"
               "mean_wall_step_seconds,median_repetition_mean_step_seconds,"
               "interactions_per_second,speedup,"
               "parallel_efficiency,host_device_transfer_seconds,"
               "transfer_inclusive_step_seconds,compiler,hardware_metadata\n";
        csv << std::setprecision(10);

        for (const std::size_t count : counts) {
            const auto initial = nbody::createInitialState(scenario, count, config.seed, config.gravity);
            std::vector<Variant> variants;
            variants.push_back({nbody::Backend::Sequential, 1, 0});
            if (backendFilter == "all" || backendFilter == "openmp") {
                const std::vector<int> threadCounts =
                    !requestedThreadCounts.empty()
                        ? requestedThreadCounts
                        : (requestedThreads ? std::vector<int>{requestedThreads}
                                            : std::vector<int>{1, 2, 4, 8});
                for (int t : threadCounts)
                    variants.push_back({nbody::Backend::OpenMP, t, 0});
            }
            if ((backendFilter == "all" && nbody::cudaBackendAvailable()) ||
                backendFilter == "cuda-naive")
                variants.push_back({nbody::Backend::CudaNaive, 0, blockSize});
            if ((backendFilter == "all" && nbody::cudaBackendAvailable()) ||
                backendFilter == "cuda-tiled")
                variants.push_back({nbody::Backend::CudaTiled, 0, blockSize});

            double sequentialMedian = 0.0;
            for (const auto& variant : variants) {
                std::vector<double> wallSamples;
                std::vector<double> forceSamples, integrationSamples, transferSamples;
                for (int repetition = 0; repetition < repetitions; ++repetition) {
                    nbody::Simulation simulation(initial, config,
                                                 solver(variant.backend, variant.threads,
                                                        variant.blockSize));
                    for (int warmup = 0; warmup < 2; ++warmup) simulation.step();
                    double force = 0.0, integration = 0.0, transfer = 0.0;
                    const auto start = Clock::now();
                    for (std::size_t step = 0; step < steps; ++step) {
                        simulation.step();
                        const auto timing = simulation.timings();
                        force += timing.forceSeconds;
                        integration += timing.integrationSeconds;
                        transfer += timing.transferSeconds;
                    }
                    const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
                    (void)simulation.particles();
                    transfer += simulation.timings().transferSeconds;
                    simulation.validate();
                    wallSamples.push_back(elapsed / steps);
                    forceSamples.push_back(force / steps);
                    integrationSamples.push_back(integration / steps);
                    transferSamples.push_back(transfer / steps);
                }
                const double med = median(wallSamples);
                if (variant.backend == nbody::Backend::Sequential) sequentialMedian = med;
                const double speedup = sequentialMedian > 0.0 ? sequentialMedian / med : 0.0;
                const double efficiency = variant.backend == nbody::Backend::OpenMP &&
                                                  variant.threads > 0
                                              ? speedup / variant.threads
                                              : 0.0;
                const double interactions = static_cast<double>(count) * (count - 1);
                for (int repetition = 0; repetition < repetitions; ++repetition) {
                    const double sampleSpeedup =
                        variant.backend == nbody::Backend::Sequential
                            ? 1.0
                            : sequentialMedian / wallSamples[repetition];
                    const double sampleEfficiency =
                        variant.backend == nbody::Backend::OpenMP && variant.threads > 0
                            ? sampleSpeedup / variant.threads
                            : 0.0;
                    csv << nbody::backendName(variant.backend) << ',' << count << ','
                        << variant.threads << ',' << variant.blockSize
                        << ",single,semi-implicit-euler," << config.timestep << ','
                        << config.softening << ',' << config.gravity << ',' << config.seed << ','
                        << steps << ',' << repetition + 1 << ',' << forceSamples[repetition] << ','
                        << integrationSamples[repetition] << ',' << wallSamples[repetition] << ','
                        << med << ',' << interactions / wallSamples[repetition] << ','
                        << sampleSpeedup << ',' << sampleEfficiency << ','
                        << transferSamples[repetition] << ','
                        << wallSamples[repetition] + transferSamples[repetition] << ",\""
                        << __VERSION__ << "\",\"" << nbody::hardwareDescription() << "\"\n";
                    csv.flush();
                }
                std::cerr << nbody::backendName(variant.backend) << " N=" << count
                          << " median_step_ms=" << med * 1000.0 << '\n';
            }
        }
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 2;
    }
    return 0;
}
