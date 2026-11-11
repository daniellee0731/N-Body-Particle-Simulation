#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

#include "nbody/ParticleState.h"

namespace nbody {

struct ExperimentConfig {
    std::string scenario;
    std::size_t particleCount = 1024;
    std::uint64_t seed = 42;
    float gravity = 1.0f;
    float softening = 0.05f;
    float timestep = 0.005f;
    std::string integrator = "semi-implicit-euler";
    std::size_t recommendedSteps = 1000;
    std::size_t recordingInterval = 1;
    float playbackFps = 30.0f;
    float playbackDurationSeconds = 60.0f;
};

ExperimentConfig loadExperimentConfig(const std::filesystem::path& path);
ParticleState createInitialState(const std::string& scenario, std::size_t count,
                                 std::uint64_t seed, float gravity);
const char* scenarioName(const std::string& scenario);

}  // namespace nbody
