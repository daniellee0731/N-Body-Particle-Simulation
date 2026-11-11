#pragma once

#include <cstddef>
#include <vector>

namespace nbody {

struct Vec3f {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

struct Particle {
    Vec3f position;
    Vec3f velocity;
    float mass = 1.0f;
};

using ParticleState = std::vector<Particle>;

}  // namespace nbody
