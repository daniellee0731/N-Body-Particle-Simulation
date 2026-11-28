#include "nbody/Trajectory.h"
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
struct TemporaryDirectory {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("nbody-recording-backends-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    TemporaryDirectory() { require(std::filesystem::create_directory(path), "cannot create test directory"); }
    ~TemporaryDirectory() { std::error_code error; std::filesystem::remove_all(path, error); }
};
}

int main() {
    try {
        TemporaryDirectory temp;
        struct Example { const char* name; const char* diskTag; };
        const Example examples[] = {
            {"sequential", "sequential"}, {"openmp", "openmp"},
            {"simd-soa", "simd-soa"}, {"barnes-hut", "barnes-hut"},
            {"barnes-hut-openmp", "bh-openmp"},
            {"cuda-naive", "cuda-naive"}, {"cuda-tiled", "cuda-tiled"},
            {"cuda-packed-naive", "cuda-pnaive"},
            {"cuda-packed-tiled", "cuda-ptiled"},
            {"cuda-fused", "cuda-fused"}, {"cuda-bh", "cuda-bh"},
            {"custom-backend", "custom-backend"},
        };
        std::vector<nbody::scientific::Particle> particles(2);
        particles[0].position = {1.25, -2.5, 3.75};
        particles[1].position = {-4., 5., -6.};
        for (const auto& example : examples) {
            nbody::TrajectoryMetadata metadata;
            metadata.particleCount = particles.size(); metadata.timestep = .001;
            metadata.preset = "plummer"; metadata.backend = example.name;
            metadata.integrator = "semi-implicit-euler";
            const auto path = temp.path / (std::string(example.diskTag) + ".nbody");
            {
                nbody::TrajectoryWriter writer(path.string(), metadata);
                writer.append(particles, 0); writer.append(particles, 4); writer.finish();
            }
            // Check unchanged wire layout independently of the reader.
            require(std::filesystem::file_size(path) == 192 + 2 * (8 + 2 * 12),
                    "recording wire layout changed");
            std::ifstream raw(path, std::ios::binary);
            raw.seekg(8); require(raw.get() == 4, "writer changed format version");
            raw.seekg(136); std::array<char, 16> tag{}; raw.read(tag.data(), tag.size());
            require(bool(raw) && tag.back() == '\0', "backend field is not fixed-width/NUL terminated");
            require(std::string(tag.data()) == example.diskTag, "wrong backend disk tag");
            nbody::TrajectoryReader reader(path.string());
            require(reader.metadata().backend == example.name, "canonical backend name was lost");
            require(reader.metadata().version == 4 && reader.metadata().frameCount == 2 &&
                    reader.stepIndex(1) == 4, "recording dimensions or step indices changed");
            auto frame = reader.readFrame(1);
            require(frame.size() == 2 && frame[0].x == 1.25 && frame[1].z == -6.,
                    "particle data changed during metadata encoding");
        }
        // Reject unknown overlong values without creating .partial files.
        for (int field = 0; field < 4; ++field) {
            nbody::TrajectoryMetadata m; m.particleCount = 2; m.timestep = .001;
            if (field == 0) m.backend = std::string(16, 'x');
            if (field == 1) m.preset = std::string(64, 'x');
            if (field == 2) m.integrator = std::string(24, 'x');
            if (field == 3) m.precision = std::string(8, 'x');
            const auto path = temp.path / ("invalid-" + std::to_string(field) + ".nbody");
            bool rejected = false;
            try { nbody::TrajectoryWriter writer(path.string(), m); }
            catch (const std::invalid_argument&) { rejected = true; }
            require(rejected, "unknown oversized metadata silently accepted/truncated");
            require(!std::filesystem::exists(path) &&
                    !std::filesystem::exists(path.string() + ".partial"),
                    "invalid metadata created an orphan recording");
        }
        std::cout << "PASS 12 backend names, canonical-name roundtrip, fixed v4 layout, frame data, and pre-file validation; no GPU needed\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
