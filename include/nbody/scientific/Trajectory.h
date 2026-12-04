#pragma once
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "nbody/scientific/Particle.h"

struct TrajectoryMetadata {
    std::uint64_t particleCount = 0, frameCount = 0, seed = 0, interval = 1, lastStepIndex = 0;
    std::uint32_t version = 3;
    double timestep = 0, gravity = 1, softening = .05, playbackFps = 30;
    std::string preset, backend, integrator, precision = "single";
};

// Versions 2 and 3 add playback FPS and precision metadata to the original fixed-width header.
// All versions store frames of xyz IEEE-754 float positions in particle order.
// On disk, backend uses a 16-byte field. Known long names use short tags
// (cuda-pnaive, cuda-ptiled, bh-openmp); this reader restores canonical names.
class TrajectoryWriter {
   public:
    TrajectoryWriter(const std::string& path, const TrajectoryMetadata& metadata);
    void append(const std::vector<nbody::scientific::Particle>& particles);
    void append(const std::vector<nbody::scientific::Particle>& particles, std::uint64_t stepIndex);
    void finish();
    ~TrajectoryWriter();

   private:
    std::fstream file_;
    TrajectoryMetadata metadata_;
    std::filesystem::path outputPath_;
    std::filesystem::path temporaryPath_;
    bool committed_ = false;
};
class TrajectoryReader {
   public:
    explicit TrajectoryReader(const std::string& path);
    const TrajectoryMetadata& metadata() const {
        return metadata_;
    }
    std::vector<nbody::scientific::Vec3> readFrame(std::uint64_t frame);
    std::uint64_t stepIndex(std::uint64_t frame) const;

   private:
    std::ifstream file_;
    TrajectoryMetadata metadata_;
    std::uint64_t headerSize_ = 0;
    std::vector<std::uint64_t> stepIndices_;
};
