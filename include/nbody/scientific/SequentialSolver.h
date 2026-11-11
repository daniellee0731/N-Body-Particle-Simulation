#pragma once
#include <memory>

#include "nbody/scientific/Solver.h"

namespace nbody::scientific {
std::unique_ptr<Solver> makeSequentialSolver();
}  // namespace nbody::scientific
