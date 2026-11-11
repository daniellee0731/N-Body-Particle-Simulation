#pragma once

#include "nbody/scientific/Vec3.h"

namespace nbody::scientific {

struct Particle {
    Vec3 position;
    Vec3 velocity;
    double mass = 1.0;
};

}  // namespace nbody::scientific
