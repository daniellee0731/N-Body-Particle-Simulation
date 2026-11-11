#include "nbody/InitialConditions.h"

#include <fstream>
#include <regex>
#include <stdexcept>
#include <unordered_map>

#include "nbody/scientific/InitialConditions.h"

namespace nbody {

ExperimentConfig loadExperimentConfig(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open experiment config: " + path.string());
    const std::string contents((std::istreambuf_iterator<char>(input)),
                               std::istreambuf_iterator<char>());
    const std::regex field(R"json("([^"]+)"\s*:\s*("([^"]*)"|[-+0-9.eE]+))json");
    std::unordered_map<std::string, std::string> values;
    for (std::sregex_iterator it(contents.begin(), contents.end(), field), end; it != end; ++it)
        values[(*it)[1].str()] = (*it)[3].matched ? (*it)[3].str() : (*it)[2].str();
    auto get = [&](const char* key, const std::string& fallback) {
        const auto found = values.find(key);
        return found == values.end() ? fallback : found->second;
    };
    ExperimentConfig config;
    config.scenario = get("scenario", config.scenario);
    config.particleCount = std::stoull(get("particle_count", std::to_string(config.particleCount)));
    config.seed = std::stoull(get("seed", std::to_string(config.seed)));
    config.gravity = std::stof(get("gravity", std::to_string(config.gravity)));
    config.softening = std::stof(get("softening", std::to_string(config.softening)));
    config.timestep = std::stof(get("timestep", std::to_string(config.timestep)));
    config.integrator = get("integrator", config.integrator);
    config.recommendedSteps = std::stoull(
        get("recommended_steps", std::to_string(config.recommendedSteps)));
    config.recordingInterval = std::stoull(
        get("recording_interval", std::to_string(config.recordingInterval)));
    config.playbackFps = std::stof(get("playback_fps", std::to_string(config.playbackFps)));
    config.playbackDurationSeconds = std::stof(
        get("playback_duration_seconds", std::to_string(config.playbackDurationSeconds)));
    (void)scenarioName(config.scenario);
    if (!config.particleCount || !config.recommendedSteps || !config.recordingInterval ||
        !(config.timestep > 0.0f) || !(config.gravity >= 0.0f) ||
        !(config.softening > 0.0f) || !(config.playbackFps > 0.0f) ||
        !(config.playbackDurationSeconds > 0.0f))
        throw std::invalid_argument("experiment config contains invalid values: " + path.string());
    if (config.integrator != "leapfrog" && config.integrator != "semi-implicit-euler" &&
        config.integrator != "euler")
        throw std::invalid_argument("unsupported integrator in experiment config");
    return config;
}

ParticleState createInitialState(const std::string& scenario, std::size_t count,
                                 std::uint64_t seed, float gravity) {
    const auto source = nbody::scientific::createInitialConditions(scenario, count, seed, gravity);
    ParticleState result;
    result.reserve(source.size());
    for (const auto& particle : source) {
        result.push_back({{static_cast<float>(particle.position.x),
                           static_cast<float>(particle.position.y),
                           static_cast<float>(particle.position.z)},
                          {static_cast<float>(particle.velocity.x),
                           static_cast<float>(particle.velocity.y),
                           static_cast<float>(particle.velocity.z)},
                          static_cast<float>(particle.mass)});
    }
    return result;
}

const char* scenarioName(const std::string& scenario) {
    if (scenario == "binary" || scenario == "two_body" || scenario == "two-body")
        return "two-body";
    if (scenario == "plummer") return "plummer";
    if (scenario == "disk") return "disk";
    if (scenario == "encounter") return "encounter";
    if (scenario == "collapse") return "collapse";
    throw std::invalid_argument("unknown experiment scenario: " + scenario);
}

}  // namespace nbody
