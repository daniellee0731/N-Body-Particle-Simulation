#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "nbody/InitialConditions.h"
#include "nbody/Simulation.h"

namespace {
const char* compilerDescription() {
#ifdef __VERSION__
    return __VERSION__;
#elif defined(_MSC_VER)
    return "MSVC";
#else
    return "unknown";
#endif
}
using Clock = std::chrono::steady_clock;

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

std::unique_ptr<nbody::Solver> solver(nbody::Backend backend, int threads, int blockSize,
                                     float theta, nbody::BarnesHutSchedule schedule) {
    if (backend == nbody::Backend::Sequential) return nbody::makeSequentialSolver();
    if (backend == nbody::Backend::OpenMP) return nbody::makeOpenMPSolver(threads);
    if (backend == nbody::Backend::SimdSoa) return nbody::makeSimdSoaSolver();
    if (backend == nbody::Backend::BarnesHut) return nbody::makeBarnesHutSolver(theta);
    if (backend == nbody::Backend::BarnesHutOpenMP)
        return nbody::makeOpenMPBarnesHutSolver(theta, threads, schedule);
    return nbody::makeCudaSolver(backend, blockSize, theta);
}

struct Variant {
    nbody::Backend backend;
    int threads;
    int blockSize;
    float theta;
    nbody::BarnesHutSchedule schedule;
};
}  // namespace

int main(int argc, char** argv) {
    try {
        std::string scenario = "plummer", backendFilter = "all", outputPath;
        std::vector<std::size_t> counts{128, 256, 512, 1024, 2048, 4096};
        std::vector<float> thetaValues{0.5f};
        std::vector<nbody::BarnesHutSchedule> bhSchedules{
            nbody::BarnesHutSchedule::Static};
        bool countsSpecified = false;
        std::size_t steps = 5;
        int repetitions = 3, requestedThreads = 0, blockSize = 256;
        std::vector<int> requestedThreadCounts;
        nbody::SimulationConfig config;
        config.timestep = 0.001f;
        config.softening = 0.05f;
        config.gravity = 1.0f;
        config.integrator = nbody::Integrator::SemiImplicitEuler;
        config.seed = 42;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto value = [&]() {
                if (i + 1 >= argc) throw std::invalid_argument("missing value for " + arg);
                return std::string(argv[++i]);
            };
            if (arg == "--help") {
                std::cout << "nbody_benchmark [--backend all|sequential|openmp|simd-soa|barnes-hut|barnes-hut-openmp|cuda-naive|cuda-tiled|cuda-packed-naive|cuda-packed-tiled|cuda-fused|cuda-bh] "
                             "[--scenario NAME] [--particle-counts 1024,2048,...] [--steps N] "
                             "[--repetitions N] [--threads N | --thread-counts 1,2,4,...] "
                             "[--theta-values 0.2,0.3,0.5,0.7,1.0] "
                             "[--barnes-schedules static,dynamic-1,dynamic-8,dynamic-16,guided] "
                             "[--block-size N] [--output CSV]\n";
                return 0;
            } else if (arg == "--backend") backendFilter = value();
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
            else if (arg == "--theta-values") {
                thetaValues.clear();
                std::string list = value();
                std::size_t start = 0;
                while (start < list.size()) {
                    const auto end = list.find(',', start);
                    thetaValues.push_back(std::stof(list.substr(start, end - start)));
                    if (end == std::string::npos) break;
                    start = end + 1;
                }
            }
            else if (arg == "--barnes-schedules") {
                bhSchedules.clear();
                std::string list = value();
                std::size_t start = 0;
                while (start < list.size()) {
                    const auto end = list.find(',', start);
                    bhSchedules.push_back(nbody::parseBarnesHutSchedule(
                        list.substr(start, end - start)));
                    if (end == std::string::npos) break;
                    start = end + 1;
                }
            }
            else if (arg == "--block-size") blockSize = std::stoi(value());
            else if (arg == "--output") outputPath = value();
            else throw std::invalid_argument("unknown argument: " + arg);
        }
        if (!steps || repetitions < 1 || requestedThreads < 0 || blockSize < 1 || counts.empty() ||
            thetaValues.empty() || bhSchedules.empty() ||
            std::any_of(thetaValues.begin(), thetaValues.end(),
                        [](float theta) { return !std::isfinite(theta) || theta < 0.0f; }) ||
            (requestedThreads > 0 && !requestedThreadCounts.empty()) ||
            requestedThreads > 128 ||
            std::any_of(requestedThreadCounts.begin(), requestedThreadCounts.end(),
                        [](int count) { return count < 1 || count > 128; }))
            throw std::invalid_argument(
                "invalid step, repetition, block, or thread option; OpenMP thread counts must be between 1 and 128");
        if (backendFilter != "all") nbody::parseBackend(backendFilter);
        if (backendFilter != "all" && backendFilter != "sequential" &&
            backendFilter != "openmp" && backendFilter != "simd-soa" &&
            backendFilter != "barnes-hut" && backendFilter != "barnes-hut-openmp" &&
            !nbody::cudaBackendAvailable())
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
        csv << "backend,opening_angle,schedule,particles,threads,block_size,precision,integrator,timestep,softening,gravity,seed,"
               "measured_steps,repetition,mean_force_seconds,mean_integration_seconds,"
               "mean_wall_step_seconds,median_repetition_mean_step_seconds,"
               "interactions_per_second,speedup,"
               "parallel_efficiency,host_device_transfer_seconds,"
               "transfer_inclusive_step_seconds,initial_allocation_seconds,mean_allocation_seconds,"
               "mean_preprocessing_seconds,mean_tree_build_seconds,"
               "mean_mass_aggregation_seconds,mean_force_traversal_seconds,"
               "mean_tree_nodes_visited,mean_accepted_approximations,"
               "mean_direct_interactions,mean_relative_acceleration_error,"
               "p95_relative_acceleration_error,max_relative_acceleration_error,"
               "normalized_rms_acceleration_error,speedup_vs_sequential_barnes_hut,"
               "speedup_vs_openmp_direct_same_threads,compiler,hardware_metadata,"
               "max_absolute_acceleration_error,rms_absolute_acceleration_error\n";
        csv << std::setprecision(10);

        for (const std::size_t count : counts) {
            const auto initial = nbody::createInitialState(scenario, count, config.seed, config.gravity,
                                                           config.softening);
            const bool needsBhReference =
                backendFilter == "all" || backendFilter == "barnes-hut" ||
                backendFilter == "barnes-hut-openmp" || backendFilter == "cuda-bh";
            std::vector<nbody::Vec3f> directReference;
            if (needsBhReference) {
                directReference =
                    nbody::makeSequentialSolver()->accelerations(initial, config);
            }
            std::vector<Variant> variants;
            variants.push_back(
                {nbody::Backend::Sequential, 1, 0, 0.0f, nbody::BarnesHutSchedule::Static});
            if (backendFilter == "all" || backendFilter == "openmp" ||
                backendFilter == "barnes-hut-openmp") {
                const std::vector<int> threadCounts =
                    !requestedThreadCounts.empty()
                        ? requestedThreadCounts
                        : (requestedThreads ? std::vector<int>{requestedThreads}
                                            : std::vector<int>{1, 2, 4});
                for (int t : threadCounts)
                    variants.push_back(
                        {nbody::Backend::OpenMP, t, 0, 0.0f,
                         nbody::BarnesHutSchedule::Static});
            }
            if (backendFilter == "all" || backendFilter == "simd-soa")
                variants.push_back(
                    {nbody::Backend::SimdSoa, 1, 0, 0.0f,
                     nbody::BarnesHutSchedule::Static});
            if (backendFilter == "all" || backendFilter == "barnes-hut" ||
                backendFilter == "barnes-hut-openmp")
                for (const float theta : thetaValues)
                    variants.push_back({nbody::Backend::BarnesHut, 1, 0, theta,
                                        nbody::BarnesHutSchedule::Static});
            if (backendFilter == "all" || backendFilter == "barnes-hut-openmp") {
                const std::vector<int> threadCounts =
                    !requestedThreadCounts.empty()
                        ? requestedThreadCounts
                        : (requestedThreads ? std::vector<int>{requestedThreads}
                                            : std::vector<int>{1, 2, 4});
                for (const auto schedule : bhSchedules) {
                    for (const float theta : thetaValues) {
                        for (const int t : threadCounts) {
                            variants.push_back({nbody::Backend::BarnesHutOpenMP, t, 0, theta,
                                                schedule});
                        }
                    }
                }
            }
            if ((backendFilter == "all" && nbody::cudaBackendAvailable()) ||
                backendFilter == "cuda-naive")
                variants.push_back({nbody::Backend::CudaNaive, 0, blockSize, 0.0f,
                                    nbody::BarnesHutSchedule::Static});
            if ((backendFilter == "all" && nbody::cudaBackendAvailable()) ||
                backendFilter == "cuda-tiled")
                variants.push_back({nbody::Backend::CudaTiled, 0, blockSize, 0.0f,
                                    nbody::BarnesHutSchedule::Static});

            if ((backendFilter == "all" && nbody::cudaBackendAvailable()) || backendFilter == "cuda-packed-naive")
                variants.push_back({nbody::Backend::CudaPackedNaive, 0, blockSize, 0.0f, nbody::BarnesHutSchedule::Static});
            if ((backendFilter == "all" && nbody::cudaBackendAvailable()) || backendFilter == "cuda-packed-tiled")
                variants.push_back({nbody::Backend::CudaPackedTiled, 0, blockSize, 0.0f, nbody::BarnesHutSchedule::Static});
            if ((backendFilter == "all" && nbody::cudaBackendAvailable()) || backendFilter == "cuda-fused")
                variants.push_back({nbody::Backend::CudaFused, 0, blockSize, 0.0f, nbody::BarnesHutSchedule::Static});
            if ((backendFilter == "all" && nbody::cudaBackendAvailable()) || backendFilter == "cuda-bh")
                for (float angle : thetaValues)
                    variants.push_back({nbody::Backend::CudaBarnesHut, 0, blockSize, angle, nbody::BarnesHutSchedule::Static});

            double sequentialMedian = 0.0;
            std::map<int, double> openmpDirectMedians;
            std::map<float, double> sequentialBarnesHutMedians;
            for (const auto& variant : variants) {
                double meanRelativeError = 0.0, p95RelativeError = 0.0;
                double maxRelativeError = 0.0, normalizedRmsError = 0.0;
                double maxAbsoluteError = 0.0, rmsAbsoluteError = 0.0;
                if (variant.backend == nbody::Backend::BarnesHut ||
                    variant.backend == nbody::Backend::BarnesHutOpenMP ||
                    variant.backend == nbody::Backend::CudaBarnesHut) {
                    const auto approximation =
                        solver(variant.backend, variant.threads, variant.blockSize, variant.theta,
                               variant.schedule)
                            ->accelerations(initial, config);
                    std::vector<double> relativeErrors;
                    relativeErrors.reserve(count);
                    double errorSquared = 0.0, referenceSquared = 0.0;
                    for (std::size_t i = 0; i < count; ++i) {
                        const double dx = static_cast<double>(approximation[i].x) - directReference[i].x;
                        const double dy = static_cast<double>(approximation[i].y) - directReference[i].y;
                        const double dz = static_cast<double>(approximation[i].z) - directReference[i].z;
                        const double error = std::sqrt(dx * dx + dy * dy + dz * dz);
                        maxAbsoluteError = std::max(maxAbsoluteError, error);
                        const double rx = directReference[i].x;
                        const double ry = directReference[i].y;
                        const double rz = directReference[i].z;
                        const double magnitude = std::sqrt(rx * rx + ry * ry + rz * rz);
                        relativeErrors.push_back(error / std::max(magnitude, 1e-30));
                        errorSquared += error * error;
                        referenceSquared += magnitude * magnitude;
                    }
                    std::sort(relativeErrors.begin(), relativeErrors.end());
                    meanRelativeError = std::accumulate(relativeErrors.begin(),
                                                        relativeErrors.end(), 0.0) /
                                        relativeErrors.size();
                    p95RelativeError =
                        relativeErrors[(95 * relativeErrors.size() + 99) / 100 - 1];
                    maxRelativeError = relativeErrors.back();
                    normalizedRmsError =
                        std::sqrt(errorSquared / std::max(referenceSquared, 1e-60));
                    rmsAbsoluteError = std::sqrt(errorSquared / relativeErrors.size());
                }
                std::vector<double> wallSamples;
                std::vector<double> forceSamples, integrationSamples, transferSamples;
                std::vector<double> initialAllocationSamples, allocationSamples, preprocessingSamples;
                std::vector<double> treeBuildSamples, aggregationSamples, traversalSamples;
                std::vector<double> nodesVisitedSamples, acceptedSamples, directSamples;
                for (int repetition = 0; repetition < repetitions; ++repetition) {
                    nbody::Simulation simulation(
                        initial, config, solver(variant.backend, variant.threads,
                                                variant.blockSize, variant.theta,
                                                variant.schedule));
                    double initialAllocation = 0.0;
                    for (int warmup = 0; warmup < 2; ++warmup) {
                        simulation.step();
                        if (warmup == 0) {
                            initialAllocation = simulation.timings().allocationSeconds;
                        }
                    }
                    double force = 0.0, integration = 0.0, transfer = 0.0;
                    double allocation = 0.0, preprocessing = 0.0, treeBuild = 0.0;
                    double aggregation = 0.0, traversal = 0.0;
                    std::uint64_t nodesVisited = 0, accepted = 0, direct = 0;
                    const auto start = Clock::now();
                    for (std::size_t step = 0; step < steps; ++step) {
                        simulation.step();
                        const auto timing = simulation.timings();
                        force += timing.forceSeconds;
                        integration += timing.integrationSeconds;
                        transfer += timing.transferSeconds;
                        allocation += timing.allocationSeconds;
                        preprocessing += timing.preprocessingSeconds;
                        treeBuild += timing.treeBuildSeconds;
                        aggregation += timing.massAggregationSeconds;
                        traversal += timing.forceTraversalSeconds;
                        nodesVisited += timing.treeNodesVisited;
                        accepted += timing.acceptedApproximations;
                        direct += timing.directInteractions;
                    }
                    const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
                    (void)simulation.particles();
                    transfer += simulation.timings().transferSeconds;
                    simulation.validate();
                    wallSamples.push_back(elapsed / steps);
                    forceSamples.push_back(force / steps);
                    integrationSamples.push_back(integration / steps);
                    transferSamples.push_back(transfer / steps);
                    initialAllocationSamples.push_back(initialAllocation);
                    allocationSamples.push_back(allocation / steps);
                    preprocessingSamples.push_back(preprocessing / steps);
                    treeBuildSamples.push_back(treeBuild / steps);
                    aggregationSamples.push_back(aggregation / steps);
                    traversalSamples.push_back(traversal / steps);
                    nodesVisitedSamples.push_back(static_cast<double>(nodesVisited) / steps);
                    acceptedSamples.push_back(static_cast<double>(accepted) / steps);
                    directSamples.push_back(static_cast<double>(direct) / steps);
                }
                const double med = median(wallSamples);
                if (variant.backend == nbody::Backend::Sequential) sequentialMedian = med;
                if (variant.backend == nbody::Backend::OpenMP)
                    openmpDirectMedians[variant.threads] = med;
                if (variant.backend == nbody::Backend::BarnesHut)
                    sequentialBarnesHutMedians[variant.theta] = med;
                const double speedup = sequentialMedian > 0.0 ? sequentialMedian / med : 0.0;
                const double efficiency = (variant.backend == nbody::Backend::OpenMP ||
                                           variant.backend == nbody::Backend::BarnesHutOpenMP) &&
                                                  variant.threads > 0
                                              ? speedup / variant.threads
                                              : 0.0;
                for (int repetition = 0; repetition < repetitions; ++repetition) {
                    const double sampleSpeedup =
                        variant.backend == nbody::Backend::Sequential
                            ? 1.0
                            : sequentialMedian / wallSamples[repetition];
                    const double sampleEfficiency =
                        (variant.backend == nbody::Backend::OpenMP ||
                         variant.backend == nbody::Backend::BarnesHutOpenMP) &&
                                variant.threads > 0
                            ? sampleSpeedup / variant.threads
                            : 0.0;
                    double speedupVsSequentialBarnesHut = 0.0;
                    double speedupVsOpenMPDirect = 0.0;
                    if (variant.backend == nbody::Backend::BarnesHutOpenMP) {
                        const auto seqBh = sequentialBarnesHutMedians.find(variant.theta);
                        const auto ompDirect = openmpDirectMedians.find(variant.threads);
                        if (seqBh != sequentialBarnesHutMedians.end())
                            speedupVsSequentialBarnesHut =
                                seqBh->second / wallSamples[repetition];
                        if (ompDirect != openmpDirectMedians.end())
                            speedupVsOpenMPDirect = ompDirect->second / wallSamples[repetition];
                    }
                    const double interactionCount =
                        variant.backend == nbody::Backend::BarnesHut
                            ? directSamples[repetition]
                            : static_cast<double>(count) * (count - 1);
                    csv << nbody::backendName(variant.backend) << ',' << variant.theta << ','
                        << nbody::barnesHutScheduleName(variant.schedule) << ',' << count << ','
                        << variant.threads << ',' << variant.blockSize
                        << ",float32,semi-implicit-euler," << config.timestep << ','
                        << config.softening << ',' << config.gravity << ',' << config.seed << ','
                        << steps << ',' << repetition + 1 << ',' << forceSamples[repetition] << ','
                        << integrationSamples[repetition] << ',' << wallSamples[repetition] << ','
                        << med << ',' << (variant.backend == nbody::Backend::CudaBarnesHut ? std::string{} : std::to_string(interactionCount / wallSamples[repetition])) << ','
                        << sampleSpeedup << ',' << sampleEfficiency << ','
                        << transferSamples[repetition] << ','
                        << wallSamples[repetition] + transferSamples[repetition] << ','
                        << initialAllocationSamples[repetition] << ','
                        << allocationSamples[repetition] << ','
                        << preprocessingSamples[repetition] << ','
                        << treeBuildSamples[repetition] << ','
                        << aggregationSamples[repetition] << ','
                        << traversalSamples[repetition] << ','
                        << nodesVisitedSamples[repetition] << ','
                        << acceptedSamples[repetition] << ','
                        << directSamples[repetition] << ','
                        << meanRelativeError << ',' << p95RelativeError << ','
                        << maxRelativeError << ',' << normalizedRmsError << ','
                        << speedupVsSequentialBarnesHut << ',' << speedupVsOpenMPDirect << ",\""
                        << compilerDescription() << "\",\"" << nbody::hardwareDescription() << "\","
                        << maxAbsoluteError << ',' << rmsAbsoluteError << '\n';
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
