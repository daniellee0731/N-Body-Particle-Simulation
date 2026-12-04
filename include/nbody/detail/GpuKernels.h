#pragma once
#include <memory>
#include <string>
#include <vector>

#include "nbody/ParticleState.h"
namespace nbody::gpu_detail {
struct Config {
    float gravity = 1, softening = .05f, dt = .001f, theta = .5f;
    int block = 256;
    std::string variant = "orig-naive";
};
struct Timings {
    double build_ms = 0, force_ms = 0, integration_ms = 0, gpu_ms = 0;
};
class Solver {
   public:
    Solver(std::size_t n, Config config);
    ~Solver();
    Solver(const Solver&) = delete;
    Solver& operator=(const Solver&) = delete;
    void reset(const nbody::ParticleState& state);
    void configurePhysics(float gravity, float softening, float dt);
    void force();
    void step();
    nbody::ParticleState download() const;
    std::vector<nbody::Vec3f> acceleration() const;
    Timings timings() const;

   private:
    struct Impl;
    std::unique_ptr<Impl> p;
};
std::vector<std::string> variants();
std::string hardware();
void profileStart();
void profileStop();
}  // namespace nbody::gpu_detail
