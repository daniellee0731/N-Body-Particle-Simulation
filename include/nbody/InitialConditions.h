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
    float timestep = 0.001f;
    std::string integrator = "semi-implicit-euler";
    double simulationDuration = 1.0;
    int playbackFps = 30;
    int playbackDurationSeconds = 60;
    std::size_t physicsSteps() const;
    std::size_t recordingFrameCount() const;
};

ExperimentConfig loadExperimentConfig(const std::filesystem::path& path);
ParticleState createInitialState(const std::string& scenario, std::size_t count,
                                 std::uint64_t seed, float gravity, float softening = 0.05f);
std::size_t derivePhysicsSteps(double duration, double timestep);
std::size_t recordingStep(std::size_t frameIndex, std::size_t frameCount,
                          std::size_t totalSteps);
const char* scenarioName(const std::string& scenario);

}  // namespace nbody
