#include "nbody/InitialConditions.h"

#include <fstream>
#include <algorithm>
#include <cmath>
#include <limits>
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
    std::smatch recordingMatch;
    if (!std::regex_search(contents, recordingMatch,
                           std::regex(R"json("recording"\s*:\s*\{([^{}]*)\})json")))
        throw std::invalid_argument("missing required recording object in experiment config: " +
                                    path.string());
    std::unordered_map<std::string, std::string> values;
    for (std::sregex_iterator it(contents.begin(), contents.end(), field), end; it != end; ++it) {
        const auto key = (*it)[1].str();
        if (!values.emplace(key, (*it)[3].matched ? (*it)[3].str() : (*it)[2].str()).second)
            throw std::invalid_argument("duplicate field '" + key + "' in experiment config: " +
                                        path.string());
    }
    const std::string recordingContents = recordingMatch[1].str();
    for (const char* key : {"playback_fps", "playback_duration_seconds"}) {
        const std::regex nestedField("\\\"" + std::string(key) + "\\\"\\s*:");
        if (!std::regex_search(recordingContents, nestedField))
            throw std::invalid_argument("missing required recording field '" + std::string(key) +
                                        "' in experiment config: " + path.string());
    }
    auto get = [&](const char* key) {
        const auto found = values.find(key);
        if (found == values.end())
            throw std::invalid_argument("missing required field '" + std::string(key) +
                                        "' in experiment config: " + path.string());
        return found->second;
    };
    auto parseUnsigned = [&](const char* key) -> std::uint64_t {
        const auto text = get(key);
        if (text.empty() || text.front() == '-')
            throw std::invalid_argument("field '" + std::string(key) + "' must be a nonnegative integer");
        std::size_t used = 0;
        try {
            const auto value = std::stoull(text, &used);
            if (used != text.size()) throw std::invalid_argument("trailing characters");
            return value;
        } catch (const std::exception&) {
            throw std::invalid_argument("field '" + std::string(key) +
                                        "' must be a valid nonnegative integer");
        }
    };
    auto parseFloat = [&](const char* key) {
        const auto text = get(key);
        std::size_t used = 0;
        try {
            const float value = std::stof(text, &used);
            if (used != text.size() || !std::isfinite(value)) throw std::invalid_argument("invalid");
            return value;
        } catch (const std::exception&) {
            throw std::invalid_argument("field '" + std::string(key) + "' must be a finite number");
        }
    };
    for (const char* key : {"scenario", "particle_count", "seed", "gravity", "softening",
                            "timestep", "integrator", "simulation_duration", "playback_fps",
                            "playback_duration_seconds"})
        (void)get(key);
    for (const char* key : {"recommended_steps", "recording_interval"})
        if (values.count(key))
            throw std::invalid_argument("obsolete config field '" + std::string(key) +
                                        "' is not supported: " + path.string());
    ExperimentConfig config;
    config.scenario = get("scenario");
    const auto particleCount = parseUnsigned("particle_count");
    if (particleCount > std::numeric_limits<std::size_t>::max())
        throw std::invalid_argument("particle_count is out of range in experiment config: " + path.string());
    config.particleCount = static_cast<std::size_t>(particleCount);
    config.seed = parseUnsigned("seed");
    config.gravity = parseFloat("gravity");
    config.softening = parseFloat("softening");
    config.timestep = parseFloat("timestep");
    config.integrator = get("integrator");
    {
        const auto text = get("simulation_duration");
        std::size_t used = 0;
        try {
            config.simulationDuration = std::stod(text, &used);
            if (used != text.size() || !std::isfinite(config.simulationDuration))
                throw std::invalid_argument("invalid");
        } catch (const std::exception&) {
            throw std::invalid_argument("field 'simulation_duration' must be a finite number");
        }
    }
    auto parsePositiveInt = [&](const char* key) {
        const auto value = parseUnsigned(key);
        if (value > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("field '" + std::string(key) + "' is out of range");
        return static_cast<int>(value);
    };
    config.playbackFps = parsePositiveInt("playback_fps");
    config.playbackDurationSeconds = parsePositiveInt("playback_duration_seconds");
    (void)scenarioName(config.scenario);
    if (!config.particleCount ||
        !(config.timestep > 0.0f) || !(config.gravity >= 0.0f) ||
        !(config.softening > 0.0f) || !std::isfinite(config.timestep) ||
        !std::isfinite(config.gravity) || !std::isfinite(config.softening) ||
        !(config.simulationDuration > 0.0) || !std::isfinite(config.simulationDuration) ||
        config.playbackFps <= 0 || config.playbackDurationSeconds <= 0)
        throw std::invalid_argument("experiment config contains invalid values: " + path.string());
    if (config.integrator != "leapfrog" && config.integrator != "semi-implicit-euler")
        throw std::invalid_argument("unsupported integrator '" + config.integrator +
                                    "' in experiment config: " + path.string());
    (void)config.physicsSteps();
    (void)config.recordingFrameCount();
    return config;
}

std::size_t derivePhysicsSteps(double duration, double timestep) {
    if (!(duration > 0) || !std::isfinite(duration) || !(timestep > 0) ||
        !std::isfinite(timestep))
        throw std::invalid_argument("simulation duration and timestep must be finite and positive");
    const long double ratio = static_cast<long double>(duration) / timestep;
    const long double nearest = std::round(ratio);
    const long double tolerance = 16 * std::numeric_limits<double>::epsilon() *
                                 std::max(1.0L, std::abs(ratio));
    const long double steps = std::abs(ratio - nearest) <= tolerance ? nearest : std::ceil(ratio);
    if (steps < 1 || steps > std::numeric_limits<std::size_t>::max())
        throw std::invalid_argument("derived physics step count is out of range");
    return static_cast<std::size_t>(steps);
}

std::size_t ExperimentConfig::physicsSteps() const {
    return derivePhysicsSteps(simulationDuration, timestep);
}

std::size_t ExperimentConfig::recordingFrameCount() const {
    const auto frames = static_cast<long double>(playbackFps) * playbackDurationSeconds;
    if (frames < 2 || frames > std::numeric_limits<std::size_t>::max() ||
        frames != std::floor(frames))
        throw std::invalid_argument("recording playback settings must produce an integral frame count");
    return static_cast<std::size_t>(frames);
}

std::size_t recordingStep(std::size_t frameIndex, std::size_t frameCount,
                          std::size_t totalSteps) {
    if (frameCount < 2 || frameIndex >= frameCount || totalSteps < frameCount - 1)
        throw std::invalid_argument("recording requires valid frames and at least one step per interval");
    const std::size_t denominator = frameCount - 1;
    const std::size_t quotient = totalSteps / denominator;
    const std::size_t remainder = totalSteps % denominator;
    const std::size_t fractionalNumerator = remainder * frameIndex;
    return quotient * frameIndex + (fractionalNumerator + denominator / 2) / denominator;
}

ParticleState createInitialState(const std::string& scenario, std::size_t count,
                                 std::uint64_t seed, float gravity, float softening) {
    const auto source = nbody::scientific::createInitialConditions(scenario, count, seed, gravity, softening);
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
    if (scenario == "milky_way" || scenario == "milky-way") return "milky_way";
    throw std::invalid_argument("unknown experiment scenario: " + scenario);
}

}  // namespace nbody
