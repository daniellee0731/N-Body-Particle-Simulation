#include "nbody/scientific/InitialConditions.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace nbody::scientific {
namespace {
constexpr double pi = 3.14159265358979323846;
double uniformUnit(std::mt19937_64& random) {
    return std::generate_canonical<double, 53>(random);
}
Vec3 isotropicDirection(std::mt19937_64& random) {
    const double verticalComponent = 2 * uniformUnit(random) - 1;
    const double azimuth = 2 * pi * uniformUnit(random);
    const double planarRadius = std::sqrt(1 - verticalComponent * verticalComponent);
    return {planarRadius * std::cos(azimuth), planarRadius * std::sin(azimuth), verticalComponent};
}
Vec3 gaussianVector(std::mt19937_64& random, double standardDeviation) {
    std::normal_distribution<double> distribution(0, standardDeviation);
    return {distribution(random), distribution(random), distribution(random)};
}
std::vector<Particle> plummer(std::size_t particleCount, std::mt19937_64& random, double gravity,
                              double scaleRadius, bool cold) {
    std::vector<Particle> particles(particleCount);
    for (auto& particle : particles) {
        double radialSample = uniformUnit(random);
        while (radialSample < 1e-12)
            radialSample = uniformUnit(random);
        const double radius = scaleRadius / std::sqrt(std::pow(radialSample, -2.0 / 3.0) - 1.0);
        particle.position = isotropicDirection(random) * radius;
        particle.mass = 1.0 / particleCount;
        if (!cold) {
            double speedFraction = 0, rejectionSample = 0;
            do {
                speedFraction = uniformUnit(random);
                rejectionSample = .1 * uniformUnit(random);
            } while (rejectionSample > speedFraction * speedFraction *
                                           std::pow(1 - speedFraction * speedFraction, 3.5));
            const double escapeSpeed =
                std::sqrt(2 * gravity / std::sqrt(radius * radius + scaleRadius * scaleRadius));
            particle.velocity = isotropicDirection(random) * (speedFraction * escapeSpeed);
        }
    }
    if (!cold) {
        Vec3 centerOfMass{}, meanVelocity{};
        for (const auto& particle : particles) {
            centerOfMass += particle.position * particle.mass;
            meanVelocity += particle.velocity * particle.mass;
        }
        for (auto& particle : particles) {
            particle.position -= centerOfMass;
            particle.velocity -= meanVelocity;
        }
    }
    return particles;
}
std::vector<Particle> disk(std::size_t particleCount, std::mt19937_64& random, double gravity,
                           double totalMass, const Vec3& center, const Vec3& bulkVelocity) {
    std::vector<Particle> particles(particleCount);
    constexpr double scaleLength = 2.0;
    for (auto& particle : particles) {
        double radius;
        do {
            radius = -scaleLength * std::log(std::max(1e-14, uniformUnit(random)) *
                                             std::max(1e-14, uniformUnit(random)));
        } while (radius > 12 * scaleLength);
        const double azimuth = 2 * pi * uniformUnit(random);
        const double dimensionlessRadius = radius / (2 * scaleLength);
        const double besselTerm =
            std::cyl_bessel_i(0, dimensionlessRadius) * std::cyl_bessel_k(0, dimensionlessRadius) -
            std::cyl_bessel_i(1, dimensionlessRadius) * std::cyl_bessel_k(1, dimensionlessRadius);
        const double circularSpeed =
            std::sqrt(std::max(0.0, 2 * gravity * totalMass / scaleLength * dimensionlessRadius *
                                        dimensionlessRadius * besselTerm));
        particle.mass = totalMass / particleCount;
        particle.position = {center.x + radius * std::cos(azimuth),
                             center.y + gaussianVector(random, .035).y,
                             center.z + radius * std::sin(azimuth)};
        particle.velocity = {bulkVelocity.x - circularSpeed * std::sin(azimuth),
                             bulkVelocity.y + gaussianVector(random, .008).y,
                             bulkVelocity.z + circularSpeed * std::cos(azimuth)};
    }

    Vec3 centerOfMass{}, meanVelocity{};
    for (const auto& particle : particles) {
        centerOfMass += particle.position * particle.mass;
        meanVelocity += particle.velocity * particle.mass;
    }
    centerOfMass = centerOfMass / totalMass;
    meanVelocity = meanVelocity / totalMass;
    for (auto& particle : particles) {
        particle.position += center - centerOfMass;
        particle.velocity += bulkVelocity - meanVelocity;
    }
    return particles;
}

double exponentialDiskRadius(std::mt19937_64& random, double scaleLength) {
    return -scaleLength * std::log(std::max(1e-14, uniformUnit(random)) *
                                   std::max(1e-14, uniformUnit(random)));
}

double galaxyCircularSpeed(double radius, double enclosedMass, double gravity,
                           double softening) {
    const double radiusSquared = radius * radius;
    const double softened = radiusSquared + softening * softening;
    return std::sqrt(gravity * enclosedMass * radiusSquared /
                     std::pow(softened, 1.5));
}

void setGalaxyOrbit(Particle& particle, double radius, double azimuth, double enclosedMass,
                    double gravity, double softening, std::mt19937_64& random,
                    double dispersion, double rotationFraction = 1.0) {
    const double speed = rotationFraction *
                         galaxyCircularSpeed(radius, enclosedMass, gravity, softening);
    particle.velocity = {-speed * std::sin(azimuth), 0, speed * std::cos(azimuth)};
    particle.velocity += gaussianVector(random, dispersion);
}

std::vector<Particle> milkyWay(std::size_t count, std::mt19937_64& random, double gravity,
                               double softening) {
    constexpr double bulgeFraction = .08;
    constexpr double barFraction = .18;
    constexpr double armFraction = .58;
    constexpr double diskFraction = .14;
    constexpr double haloFraction = .02;
    const auto componentCount = [count](double fraction) {
        return static_cast<std::size_t>(std::round(count * fraction));
    };
    const std::size_t bulgeCount = componentCount(bulgeFraction);
    const std::size_t barCount = componentCount(barFraction);
    const std::size_t armCount = componentCount(armFraction);
    const std::size_t haloCount = componentCount(haloFraction);
    const std::size_t diskCount = count - bulgeCount - barCount - armCount - haloCount;
    std::vector<Particle> particles;
    particles.reserve(count);
    const double particleMass = 1.0 / count;
    constexpr double pitch = 17.0 * pi / 180.0;
    constexpr double armStart = 1.55;
    constexpr double diskScale = 3.2;

    for (std::size_t i = 0; i < bulgeCount; ++i) {
        const double radius = .12 * std::sqrt(std::pow(uniformUnit(random), -2.0 / 3.0) - 1.0);
        const Vec3 direction = isotropicDirection(random);
        Particle p;
        p.position = direction * std::min(radius, 1.1);
        p.mass = particleMass;
        const double speed = std::sqrt(gravity * .08 / std::sqrt(radius * radius + softening * softening));
        p.velocity = gaussianVector(random, .32 * speed);
        particles.push_back(p);
    }

    for (std::size_t i = 0; i < barCount; ++i) {
        const double x = (2 * uniformUnit(random) - 1) * 2.0;
        const double y = gaussianVector(random, .40).y * std::sqrt(std::max(0.0, 1 - x * x / 4));
        const double radius = std::max(std::hypot(x, y), .08);
        const double azimuth = std::atan2(y, x);
        Particle p;
        p.position = {x, gaussianVector(random, .06).y, y};
        p.mass = particleMass;
        setGalaxyOrbit(p, radius, azimuth, .28, gravity, softening, random, .035, .72);
        particles.push_back(p);
    }

    for (std::size_t i = 0; i < armCount; ++i) {
        double radius;
        do {
            radius = exponentialDiskRadius(random, diskScale);
        } while (radius < armStart || radius > 11.5);
        const int arm = (i & 1) ? 1 : 0;
        const double scatter = .09 + .025 * radius / 11.5;
        const double phase = std::log(radius / armStart) / std::tan(pitch) + arm * pi;
        const double azimuth = phase + gaussianVector(random, scatter).x;
        const double thickness = .045 + .012 * radius;
        Particle p;
        p.position = {radius * std::cos(azimuth), gaussianVector(random, thickness).y,
                      radius * std::sin(azimuth)};
        p.mass = particleMass;
        const double enclosed = .28 + .67 * (1 - std::exp(-radius / 4.0));
        setGalaxyOrbit(p, radius, azimuth, enclosed, gravity, softening, random,
                       .018 + .004 * radius);
        particles.push_back(p);
    }

    for (std::size_t i = 0; i < diskCount; ++i) {
        double radius;
        do {
            radius = exponentialDiskRadius(random, diskScale);
        } while (radius > 11.5);
        const double azimuth = 2 * pi * uniformUnit(random);
        Particle p;
        p.position = {radius * std::cos(azimuth), gaussianVector(random, .055 + .01 * radius).y,
                      radius * std::sin(azimuth)};
        p.mass = particleMass;
        const double enclosed = .28 + .67 * (1 - std::exp(-radius / 4.0));
        setGalaxyOrbit(p, std::max(radius, .08), azimuth, enclosed, gravity, softening, random,
                       .025 + .006 * radius);
        particles.push_back(p);
    }

    for (std::size_t i = 0; i < haloCount; ++i) {
        const double radius = 4.0 + 5.0 * uniformUnit(random);
        Particle p;
        p.position = isotropicDirection(random) * radius;
        p.mass = particleMass;
        p.velocity = gaussianVector(random, .08);
        particles.push_back(p);
    }

    Vec3 centerOfMass{}, meanVelocity{};
    for (const auto& particle : particles) {
        centerOfMass += particle.position * particle.mass;
        meanVelocity += particle.velocity * particle.mass;
    }
    for (auto& particle : particles) {
        particle.position -= centerOfMass;
        particle.velocity -= meanVelocity;
    }
    return particles;
}
}  // namespace
std::vector<Particle> createBinary(double m1, double m2, double separation, double G,
                                   double softening) {
    if (m1 <= 0 || m2 <= 0 || separation <= 0 || G < 0 || !(softening > 0) ||
        !std::isfinite(softening))
        throw std::invalid_argument(
            "binary masses, separation, and softening must be positive and gravity nonnegative");
    const double softenedRadiusSquared = separation * separation + softening * softening;
    double total = m1 + m2;
    double omega = std::sqrt(G * total / std::pow(softenedRadiusSquared, 1.5));
    return {{{-separation * m2 / total, 0, 0}, {0, -omega * separation * m2 / total, 0}, m1},
            {{separation * m1 / total, 0, 0}, {0, omega * separation * m1 / total, 0}, m2}};
}
std::vector<Particle> createInitialConditions(const std::string& preset, std::size_t n,
                                              std::uint64_t seed, double G, double softening) {
    if (n < 1)
        throw std::invalid_argument("particle count must be positive");
    if (!(G >= 0) || !std::isfinite(G) || !(softening > 0) || !std::isfinite(softening))
        throw std::invalid_argument("gravity must be nonnegative and softening positive");
    std::mt19937_64 r(seed);
    if (preset == "binary" || preset == "two-body") {
        if (n != 2)
            throw std::invalid_argument("binary preset requires --particles 2");
        return createBinary(1, 1, 2, G, softening);
    }
    if (preset == "plummer")
        return plummer(n, r, G, 1.0, false);
    if (preset == "collapse")
        return plummer(n, r, G, 1.0, true);
    if (preset == "milky_way")
        return milkyWay(n, r, G, softening);
    if (preset == "disk")
        return disk(n, r, G, 1.0, {}, {});
    if (preset == "encounter" || preset == "galaxies") {
        std::size_t n1 = n / 2, n2 = n - n1;
        const double separation = 12.0;
        const double impactParameter = 6.0;
        const double asymptoticSpeed = .8;
        const double relativeMass = 2.0;
        const Vec3 separationVector{separation, 0, impactParameter};
        const double initialRadius = norm(separationVector);
        const Vec3 radialDirection = separationVector / initialRadius;
        const Vec3 tangentialDirection{-radialDirection.z, 0, radialDirection.x};
        const double tangentialSpeed = impactParameter * asymptoticSpeed / initialRadius;
        const double radialSpeed = -std::sqrt(
            std::max(0.0, asymptoticSpeed * asymptoticSpeed + 2 * G * relativeMass / initialRadius -
                              tangentialSpeed * tangentialSpeed));
        const Vec3 relativeVelocity =
            radialDirection * radialSpeed + tangentialDirection * tangentialSpeed;
        const Vec3 firstCenter = separationVector * -.5;
        const Vec3 secondCenter = separationVector * .5;
        // relativeVelocity points from the second galaxy toward the first so that the
        // relative velocity (second minus first) closes the initial separation.
        const Vec3 firstVelocity = -relativeVelocity / 2;
        const Vec3 secondVelocity = relativeVelocity / 2;
        auto a = disk(n1, r, G, 1.0, firstCenter, firstVelocity);
        auto b = disk(n2, r, G, 1.0, secondCenter, secondVelocity);
        return [&] {
            a.insert(a.end(), b.begin(), b.end());
            return a;
        }();
    }
    throw std::invalid_argument("preset must be binary, plummer, disk, encounter, or collapse");
}
std::string presetName(const std::string& p) {
    if (p == "binary" || p == "two-body")
        return "Binary-star orbit";
    if (p == "plummer")
        return "Plummer star cluster";
    if (p == "disk")
        return "Rotating disk galaxy";
    if (p == "encounter" || p == "galaxies")
        return "Two-galaxy encounter";
    if (p == "collapse")
        return "Cold gravitational collapse";
    if (p == "milky_way")
        return "Milky Way spiral galaxy";
    return p;
}
}  // namespace nbody::scientific
