#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "nbody/scientific/InitialConditions.h"
#include "nbody/InitialConditions.h"
#include "nbody/PlaybackCursor.h"
#include "nbody/scientific/SequentialSolver.h"
#include "nbody/scientific/Simulation.h"
#include "nbody/scientific/Trajectory.h"

using namespace nbody::scientific;

void check(bool b, const char* m) {
    if (!b)
        throw std::runtime_error(m);
}
double energy(const std::vector<Particle>& p, double G, double e) {
    double E = 0;
    for (auto& b : p)
        E += .5 * b.mass * normSquared(b.velocity);
    for (std::size_t i = 0; i < p.size(); ++i)
        for (std::size_t j = i + 1; j < p.size(); ++j)
            E -= G * p[i].mass * p[j].mass /
                 std::sqrt(normSquared(p[i].position - p[j].position) + e * e);
    return E;
}
Vec3 momentum(const std::vector<Particle>& p) {
    Vec3 x;
    for (auto& b : p)
        x += b.velocity * b.mass;
    return x;
}
Vec3 angular(const std::vector<Particle>& p) {
    Vec3 x;
    for (auto& b : p)
        x += cross(b.position, b.velocity) * b.mass;
    return x;
}
int main() {
    try {
        auto solver = makeSequentialSolver();
        const double G = 1, e = .05;
        std::vector<Particle> fixed = {{{0, 0, 0}, {}, 2}, {{1, 0, 0}, {}, 3}};
        auto a = solver->accelerations(fixed, G, e);
        double ref = G * 3 / std::pow(1 + e * e, 1.5);
        check(std::abs(a[0].x - ref) < 1e-12 &&
                  std::abs(a[1].x + G * 2 / std::pow(1 + e * e, 1.5)) < 1e-12,
              "softened direct-force reference");
        auto binary = createBinary(2, 3, 2, G, e);
        check(std::abs(norm(binary[0].position - binary[1].position) - 2) < 1e-12,
              "binary separation");
        check(std::abs(binary[0].mass * binary[0].velocity.y +
                       binary[1].mass * binary[1].velocity.y) < 1e-12,
              "binary center-of-mass velocity");
        const double expectedOmega = std::sqrt(G * 5 / std::pow(4 + e * e, 1.5));
        check(std::abs(binary[1].velocity.y - expectedOmega * .8) < 1e-12,
              "softened binary circular velocity");
        auto q = binary;
        double E0 = energy(q, G, e);
        Vec3 L0 = angular(q);
        for (int i = 0; i < 10000; ++i)
            solver->step(q, .001, G, e, Integrator::Leapfrog);
        check(std::abs((energy(q, G, e) - E0) / E0) < 2e-5, "leapfrog binary energy conservation");
        check(norm(angular(q) - L0) < 1e-8, "binary angular momentum conservation");
        std::vector<Particle> sys = {
            {{-1, 0, 0}, {0, -.3, 0}, 1}, {{1, 0, 0}, {0, .3, 0}, 1}, {{0, 1, 0}, {-.1, 0, 0}, .5}};
        Vec3 p0 = momentum(sys), l0 = angular(sys);
        for (int i = 0; i < 1000; ++i)
            solver->step(sys, .001, G, .02, Integrator::Leapfrog);
        check(norm(momentum(sys) - p0) < 1e-12, "linear momentum conservation");
        check(norm(angular(sys) - l0) < 1e-9, "angular momentum conservation");
        auto x = createInitialConditions("plummer", 2000, 77, G),
             y = createInitialConditions("plummer", 2000, 77, G);
        for (std::size_t i = 0; i < x.size(); ++i)
            check(x[i].position.x == y[i].position.x && x[i].velocity.z == y[i].velocity.z,
                  "seed determinism");
        double K = 0, U = 0, r2 = 0;
        for (auto& b : x) {
            K += .5 * b.mass * normSquared(b.velocity);
            r2 += b.mass * normSquared(b.position);
        }
        for (std::size_t i = 0; i < x.size(); ++i)
            for (std::size_t j = i + 1; j < x.size(); ++j)
                U -= G * x[i].mass * x[j].mass /
                     std::sqrt(normSquared(x[i].position - x[j].position) + .05 * .05);
        check(2 * K / std::abs(U) > .75 && 2 * K / std::abs(U) < 1.25, "Plummer virial ratio");
        check(r2 > 0, "Plummer radial sample");
        auto halfMassRadius = [](const std::vector<Particle>& particles) {
            std::vector<std::pair<double, double>> radii;
            double mass = 0;
            for (const auto& particle : particles) {
                radii.emplace_back(norm(particle.position), particle.mass);
                mass += particle.mass;
            }
            std::sort(radii.begin(), radii.end());
            double enclosed = 0;
            for (const auto& item : radii) {
                enclosed += item.second;
                if (enclosed >= .5 * mass)
                    return item.first;
            }
            return 0.0;
        };
        auto stableCluster = createInitialConditions("plummer", 128, 88, G);
        const double initialClusterEnergy = energy(stableCluster, G, .05);
        const double initialHalfMassRadius = halfMassRadius(stableCluster);
        for (int step = 0; step < 200; ++step)
            solver->step(stableCluster, .0005, G, .05, Integrator::Leapfrog);
        const double finalClusterEnergy = energy(stableCluster, G, .05);
        const double finalHalfMassRadius = halfMassRadius(stableCluster);
        check(std::abs((finalClusterEnergy - initialClusterEnergy) / initialClusterEnergy) < .02,
              "short Plummer cluster energy stability");
        check(finalHalfMassRadius > .7 * initialHalfMassRadius &&
                  finalHalfMassRadius < 1.3 * initialHalfMassRadius,
              "short Plummer cluster half-mass radius stability");
        auto contractingCloud = createInitialConditions("collapse", 128, 88, G);
        const double initialCloudRadius = halfMassRadius(contractingCloud);
        for (int step = 0; step < 300; ++step)
            solver->step(contractingCloud, .001, G, .05, Integrator::Leapfrog);
        check(halfMassRadius(contractingCloud) < initialCloudRadius,
              "cold collapse contracts under self-gravity");
        for (const auto& particle : contractingCloud)
            check(std::isfinite(particle.position.x) && std::isfinite(particle.velocity.y),
                  "finite cold-collapse evolution");
        auto collapseInitial = createInitialConditions("collapse", 128, 88, G);
        const double collapseEnergy0 = energy(collapseInitial, G, .05);
        auto collapseDt1 = collapseInitial, collapseDtHalf = collapseInitial;
        for (int step = 0; step < 100; ++step)
            solver->step(collapseDt1, .001, G, .05, Integrator::Leapfrog);
        for (int step = 0; step < 200; ++step)
            solver->step(collapseDtHalf, .0005, G, .05, Integrator::Leapfrog);
        const double collapseError1 = std::abs((energy(collapseDt1, G, .05) - collapseEnergy0) /
                                               collapseEnergy0);
        const double collapseErrorHalf = std::abs((energy(collapseDtHalf, G, .05) - collapseEnergy0) /
                                                  collapseEnergy0);
        for (const auto& particle : collapseDt1)
            check(std::isfinite(particle.position.x) && std::isfinite(particle.velocity.y),
                  "collapse dt=0.001 finite over short convergence interval");
        check(collapseError1 < .25 && collapseErrorHalf <= collapseError1 + 1e-8,
              "collapse dt=0.001 energy stability and timestep convergence");
        std::cout << "Cold-collapse short-run relative energy drift: dt=0.001 " << collapseError1
                  << ", dt=0.0005 " << collapseErrorHalf << '\n';
        auto stableDisk = createInitialConditions("disk", 128, 88, G);
        const double initialDiskRadius = halfMassRadius(stableDisk);
        for (int step = 0; step < 200; ++step)
            solver->step(stableDisk, .0005, G, .05, Integrator::Leapfrog);
        const double finalDiskRadius = halfMassRadius(stableDisk);
        check(
            finalDiskRadius > .65 * initialDiskRadius && finalDiskRadius < 1.35 * initialDiskRadius,
            "short rotating disk stability");
        auto cold = createInitialConditions("collapse", 1000, 77, G);
        for (const auto& particle : cold)
            check(normSquared(particle.velocity) == 0, "cold collapse starts with zero velocity");
        for (const std::string preset : {"plummer", "disk", "encounter", "collapse", "milky_way"}) {
            const auto first = createInitialConditions(preset, 101, 321, G);
            const auto second = createInitialConditions(preset, 101, 321, G);
            check(first.size() == 101 && second.size() == first.size(),
                  "requested initialization particle count");
            Vec3 centerOfMass{}, totalMomentum{};
            double totalMass = 0;
            for (std::size_t i = 0; i < first.size(); ++i) {
                const auto& particle = first[i];
                check(particle.position.x == second[i].position.x &&
                          particle.position.y == second[i].position.y &&
                          particle.position.z == second[i].position.z &&
                          particle.velocity.x == second[i].velocity.x &&
                          particle.velocity.y == second[i].velocity.y &&
                          particle.velocity.z == second[i].velocity.z,
                      "deterministic scenario initialization");
                check(std::isfinite(particle.position.x) && std::isfinite(particle.position.y) &&
                          std::isfinite(particle.position.z) &&
                          std::isfinite(particle.velocity.x) &&
                          std::isfinite(particle.velocity.y) && std::isfinite(particle.velocity.z),
                      "finite initialized state");
                centerOfMass += particle.position * particle.mass;
                totalMomentum += particle.velocity * particle.mass;
                totalMass += particle.mass;
            }
            if (preset == "plummer" || preset == "disk" || preset == "encounter" ||
                preset == "milky_way") {
                check(norm(centerOfMass / totalMass) < 1e-10, "scenario center-of-mass position");
                check(norm(totalMomentum) < 1e-10, "scenario center-of-mass velocity");
            }
            if (preset == "encounter") {
                double firstSystemMass = 0, secondSystemMass = 0;
                for (std::size_t i = 0; i < first.size() / 2; ++i)
                    firstSystemMass += first[i].mass;
                for (std::size_t i = first.size() / 2; i < first.size(); ++i)
                    secondSystemMass += first[i].mass;
                check(
                    std::abs(firstSystemMass - 1) < 1e-12 && std::abs(secondSystemMass - 1) < 1e-12,
                    "equal encounter component masses independent of particle split");
            }
        }
        const auto galaxy = createInitialConditions("milky_way", 4096, 1234, G, .05);
        const auto repeatedGalaxy = createInitialConditions("milky_way", 4096, 1234, G, .05);
        std::size_t armAligned = 0, armCandidates = 0;
        for (std::size_t i = 0; i < galaxy.size(); ++i) {
            const auto& p = galaxy[i];
            check(p.mass > 0 && p.position.x == repeatedGalaxy[i].position.x &&
                      p.velocity.z == repeatedGalaxy[i].velocity.z,
                  "Milky Way positive masses and deterministic generation");
            const double radius = std::hypot(p.position.x, p.position.z);
            if (radius >= 2.0 && radius <= 9.5) {
                const double angle = std::atan2(p.position.z, p.position.x);
                const double armPhase = std::log(radius / 1.55) / std::tan(17.0 * 3.141592653589793 / 180.0);
                const double residual = std::remainder(angle - armPhase, 3.141592653589793);
                ++armCandidates;
                if (std::abs(residual) < .22) ++armAligned;
            }
        }
        check(armCandidates > 1000 && static_cast<double>(armAligned) / armCandidates > .55,
              "Milky Way two-arm density contrast");
        auto shortGalaxy = createInitialConditions("milky_way", 128, 1234, G, .05);
        const double galaxyEnergy0 = energy(shortGalaxy, G, .05);
        auto armFraction = [](const std::vector<Particle>& particles) {
            std::size_t aligned = 0, candidates = 0;
            for (const auto& p : particles) {
                const double radius = std::hypot(p.position.x, p.position.z);
                if (radius < 2.0 || radius > 9.5) continue;
                const double angle = std::atan2(p.position.z, p.position.x);
                const double phase = std::log(radius / 1.55) /
                                     std::tan(17.0 * 3.141592653589793 / 180.0);
                ++candidates;
                if (std::abs(std::remainder(angle - phase, 3.141592653589793)) < .28) ++aligned;
            }
            return candidates ? static_cast<double>(aligned) / candidates : 0.0;
        };
        const double galaxyArmFraction0 = armFraction(shortGalaxy);
        for (int step = 0; step < 100; ++step)
            solver->step(shortGalaxy, .001, G, .05, Integrator::Leapfrog);
        const double galaxyEnergyDrift =
            std::abs((energy(shortGalaxy, G, .05) - galaxyEnergy0) / galaxyEnergy0);
        check(galaxyEnergyDrift < .03, "Milky Way small direct-force energy conservation");
        const double galaxyArmFraction1 = armFraction(shortGalaxy);
        check(galaxyArmFraction1 > .65 * galaxyArmFraction0,
              "Milky Way arms remain recognizable during a short direct-force evolution");
        std::cout << "Milky Way small direct run: relative energy drift=" << galaxyEnergyDrift
                  << ", arm alignment=" << galaxyArmFraction0 << " -> " << galaxyArmFraction1
                  << " over simulated time 0.1\n";
        auto conv = [&](Integrator method, double dt) {
            auto p = createBinary(1, 1, 2, G);
            auto initial = createBinary(1, 1, 2, G);
            for (int i = 0; i < int(2 * 3.141592653589793 / dt); ++i)
                solver->step(p, dt, G, .001, method);
            return norm(p[0].position - initial[0].position);
        };
        double el = conv(Integrator::SemiImplicitEuler, .02), lf = conv(Integrator::Leapfrog, .02),
               lfh = conv(Integrator::Leapfrog, .01);
        check(lfh < lf, "leapfrog timestep convergence");
        check(std::isfinite(el), "Euler convergence scenario");
        auto resetInitial = createInitialConditions("disk", 32, 999, G);
        Simulation resetSim(resetInitial, SimulationConfig{}, makeSequentialSolver());
        resetSim.step();
        resetSim.reset(createInitialConditions("disk", 32, 999, G));
        check(resetSim.stepCount() == 0 && resetSim.simulatedTime() == 0,
              "simulation reset counters");
        for (std::size_t i = 0; i < resetInitial.size(); ++i)
            check(norm(resetSim.particles()[i].position - resetInitial[i].position) == 0 &&
                      norm(resetSim.particles()[i].velocity - resetInitial[i].velocity) == 0 &&
                      resetSim.particles()[i].mass == resetInitial[i].mass,
                  "deterministic reset state");
        PlaybackCursor cursor(17);
        cursor.advance(8);
        cursor.accumulator() = 1.25;
        cursor.restart();
        check(cursor.frame() == 0 && cursor.accumulator() == 0, "playback reset to frame zero");
        bool bad = false;
        try {
            solver->step(sys, 0, G, e);
        } catch (const std::invalid_argument&) {
            bad = true;
        }
        check(bad, "reject zero timestep");
        bad = false;
        try {
            createInitialConditions("binary", 3, 1, G);
        } catch (const std::invalid_argument&) {
            bad = true;
        }
        check(bad, "reject invalid binary count");
        auto reference = createInitialConditions("disk", 96, 818, G);
        for (auto method : {Integrator::SemiImplicitEuler, Integrator::Leapfrog}) {
            auto expected = reference;
            for (int k = 0; k < 12; ++k)
                solver->step(expected, .0002, G, .03, method);
            for (int threads : {1, 2, 4}) {
                auto actual = reference, repeated = reference;
                auto omp = makeOpenMPSolver(threads), ompRepeat = makeOpenMPSolver(threads);
                for (int k = 0; k < 12; ++k) {
                    omp->step(actual, .0002, G, .03, method);
                    ompRepeat->step(repeated, .0002, G, .03, method);
                }
                for (std::size_t i = 0; i < actual.size(); ++i) {
                    check(norm(actual[i].position - expected[i].position) < 1e-12,
                          "OpenMP position agreement");
                    check(norm(actual[i].velocity - expected[i].velocity) < 1e-12,
                          "OpenMP velocity agreement");
                    check(norm(actual[i].position - repeated[i].position) < 1e-14,
                          "OpenMP deterministic repeat");
                    check(
                        std::isfinite(actual[i].position.x) && std::isfinite(actual[i].velocity.y),
                        "finite OpenMP state");
                }
            }
        }
        auto ompBinary = createBinary(1, 1, 2, G);
        double ompEnergy = energy(ompBinary, G, e);
        auto ompEnergySolver = makeOpenMPSolver(2);
        for (int k = 0; k < 1000; ++k)
            ompEnergySolver->step(ompBinary, .001, G, e, Integrator::Leapfrog);
        check(std::abs((energy(ompBinary, G, e) - ompEnergy) / ompEnergy) < 2e-5,
              "OpenMP leapfrog energy conservation");
        auto ompMomentumState = std::vector<Particle>{
            {{-1, 0, 0}, {0, -.3, 0}, 1}, {{1, 0, 0}, {0, .3, 0}, 1}, {{0, 1, 0}, {-.1, 0, 0}, .5}};
        auto ompP0 = momentum(ompMomentumState);
        auto ompMomentumSolver = makeOpenMPSolver(4);
        for (int k = 0; k < 100; ++k)
            ompMomentumSolver->step(ompMomentumState, .001, G, .02, Integrator::Leapfrog);
        check(norm(momentum(ompMomentumState) - ompP0) < 1e-12,
              "OpenMP linear momentum conservation");
        const std::string trajectory = "nbody_test_trajectory.bin";
        TrajectoryMetadata metadata;
        metadata.particleCount = reference.size();
        metadata.timestep = .001;
        metadata.interval = 3;
        metadata.playbackFps = 30;
        metadata.seed = 9;
        metadata.gravity = G;
        metadata.softening = e;
        metadata.preset = "disk";
        metadata.backend = "openmp";
        metadata.integrator = "leapfrog";
        metadata.precision = "double";
        {
            TrajectoryWriter writer(trajectory, metadata);
            for (int frame = 0; frame < 1800; ++frame)
                writer.append(reference, nbody::recordingStep(frame, 1800, 30000));
        }
        {
            TrajectoryReader reader(trajectory);
            check(reader.metadata().frameCount == 1800, "trajectory frame count");
            check(reader.metadata().version == 4 && reader.stepIndex(0) == 0 &&
                      reader.stepIndex(1799) == 30000 && reader.stepIndex(899) < reader.stepIndex(900),
                  "version 4 trajectory has monotonic actual physics step indices");
            check(reader.metadata().playbackFps == 30 &&
                      reader.metadata().frameCount / reader.metadata().playbackFps == 60,
                  "60 second playback duration");
            check(reader.metadata().precision == "double", "trajectory precision metadata");
            auto frame = reader.readFrame(0);
            check(frame.size() == reference.size(), "trajectory particle count");
            check(std::abs(frame[4].x - reference[4].position.x) < 1e-6,
                  "trajectory position round trip");
        }
        std::filesystem::remove(trajectory);
        std::cout << "All scientific sequential/OpenMP and trajectory tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Test failure: " << e.what() << '\n';
        return 1;
    }
}
