#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "nbody/scientific/Particle.h"

namespace nbody::scientific {
std::vector<Particle> createInitialConditions(const std::string& preset, std::size_t count,
                                              std::uint64_t seed, double gravity);
std::string presetName(const std::string& preset);
std::vector<Particle> createBinary(double m1, double m2, double separation, double gravity);

}  // namespace nbody::scientific
