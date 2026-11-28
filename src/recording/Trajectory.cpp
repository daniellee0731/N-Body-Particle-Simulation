#include "nbody/scientific/Trajectory.h"

#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace {
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "trajectory requires IEEE-754 float32");
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
              "trajectory requires IEEE-754 float64 metadata");
template <class T>
void writeLE(std::ostream& s, T value) {
    static_assert(std::is_integral<T>::value, "integer field");
    using U = typename std::make_unsigned<T>::type;
    U x = static_cast<U>(value);
    for (std::size_t i = 0; i < sizeof(T); ++i)
        s.put(static_cast<char>((x >> (8 * i)) & 0xff));
}
template <class T>
T readLE(std::istream& s) {
    static_assert(std::is_integral<T>::value, "integer field");
    using U = typename std::make_unsigned<T>::type;
    U x = 0;
    for (std::size_t i = 0; i < sizeof(T); ++i) {
        int c = s.get();
        if (c == EOF)
            throw std::runtime_error("truncated trajectory header or frame");
        x |= U(static_cast<unsigned char>(c)) << (8 * i);
    }
    return static_cast<T>(x);
}
void writeFloat(std::ostream& s, float v) {
    std::uint32_t b;
    std::memcpy(&b, &v, 4);
    writeLE(s, b);
}
float readFloat(std::istream& s) {
    auto b = readLE<std::uint32_t>(s);
    float v;
    std::memcpy(&v, &b, 4);
    return v;
}
void writeF64(std::ostream& s, double v) {
    std::uint64_t b;
    std::memcpy(&b, &v, 8);
    writeLE(s, b);
}
double readF64(std::istream& s) {
    auto b = readLE<std::uint64_t>(s);
    double v;
    std::memcpy(&v, &b, 8);
    return v;
}
void writeString(std::ostream& s, const std::string& v, std::size_t n) {
    if (v.size() >= n)
        throw std::invalid_argument("trajectory metadata string too long");
    for (std::size_t i = 0; i < n; ++i)
        s.put(i < v.size() ? v[i] : '\0');
}
std::string readString(std::istream& s, std::size_t n) {
    std::string v(n, '\0');
    s.read(v.data(), static_cast<std::streamsize>(n));
    if (!s)
        throw std::runtime_error("truncated trajectory metadata");
    auto end = v.find('\0');
    if (end != std::string::npos)
        v.resize(end);
    return v;
}
// Keep the v1-v4 16-byte backend field readable by existing viewers. The
// public metadata exposes canonical names; only the on-disk tag is shortened.
struct BackendTag { const char* full; const char* tag; };
constexpr BackendTag backendTags[] = {
    {"cuda-packed-naive", "cuda-pnaive"},
    {"cuda-packed-tiled", "cuda-ptiled"},
    {"barnes-hut-openmp", "bh-openmp"},
};
std::string encodeBackend(const std::string& name) {
    for (const auto& entry : backendTags)
        if (name == entry.full) return entry.tag;
    return name;
}
std::string decodeBackend(const std::string& tag) {
    for (const auto& entry : backendTags)
        if (tag == entry.tag) return entry.full;
    return tag;
}
void validateString(const std::string& value, std::size_t capacity, const char* field) {
    if (value.size() >= capacity)
        throw std::invalid_argument(std::string("trajectory ") + field +
                                    " metadata exceeds " + std::to_string(capacity - 1) +
                                    " bytes: " + value);
}
constexpr std::uint64_t v1HeaderSize = 168;
constexpr std::uint64_t v2HeaderSize = 176;
constexpr std::uint64_t v3HeaderSize = 184;
constexpr std::uint64_t v4HeaderSize = 192;
}  // namespace
TrajectoryWriter::TrajectoryWriter(const std::string& path, const TrajectoryMetadata& m)
    : metadata_(m), outputPath_(path), temporaryPath_(path + ".partial") {
    if (!m.particleCount || !m.interval || !(m.timestep > 0) || !std::isfinite(m.timestep) ||
        !(m.gravity >= 0) || !std::isfinite(m.gravity) || !(m.softening > 0) ||
        !std::isfinite(m.softening) || !(m.playbackFps > 0) || !std::isfinite(m.playbackFps))
        throw std::invalid_argument("invalid trajectory metadata");
    // Validate before creating .partial. A constructor that throws does not
    // run this object's destructor, so late validation would leave an orphan.
    const auto backendTag = encodeBackend(m.backend);
    validateString(m.preset, 64, "preset");
    validateString(backendTag, 16, "backend");
    validateString(m.integrator, 24, "integrator");
    validateString(m.precision, 8, "precision");
    if (std::filesystem::exists(outputPath_))
        throw std::runtime_error("trajectory output already exists: " + path);
    if (std::filesystem::exists(temporaryPath_))
        throw std::runtime_error("trajectory temporary output already exists: " +
                                 temporaryPath_.string());
    file_.open(temporaryPath_, std::ios::binary | std::ios::in | std::ios::out | std::ios::trunc);
    if (!file_)
        throw std::runtime_error("cannot create trajectory: " + path);
    file_.write("NBODYTRJ", 8);
    writeLE<std::uint32_t>(file_, 4);
    writeLE<std::uint32_t>(file_, 0x01020304);
    writeLE<std::uint64_t>(file_, m.particleCount);
    writeLE<std::uint64_t>(file_, 0);
    writeF64(file_, m.timestep);
    writeLE<std::uint64_t>(file_, m.interval);
    writeLE<std::uint64_t>(file_, m.seed);
    writeF64(file_, m.gravity);
    writeF64(file_, m.softening);
    writeString(file_, m.preset, 64);
    writeString(file_, backendTag, 16);
    writeString(file_, m.integrator, 24);
    writeF64(file_, m.playbackFps);
    writeString(file_, m.precision, 8);
    if (!file_)
        throw std::runtime_error("failed writing trajectory header");
}
void TrajectoryWriter::append(const std::vector<nbody::scientific::Particle>& p) {
    append(p, metadata_.frameCount * metadata_.interval);
}
void TrajectoryWriter::append(const std::vector<nbody::scientific::Particle>& p,
                              std::uint64_t stepIndex) {
    if (!file_.is_open() || committed_)
        throw std::logic_error("cannot append to a finalized trajectory");
    if (p.size() != metadata_.particleCount)
        throw std::invalid_argument("trajectory particle count changed");
    if (metadata_.frameCount && stepIndex <= metadata_.lastStepIndex)
        throw std::invalid_argument("trajectory step indices must be strictly increasing");
    writeLE<std::uint64_t>(file_, stepIndex);
    for (const auto& b : p) {
        const float x = static_cast<float>(b.position.x), y = static_cast<float>(b.position.y),
                    z = static_cast<float>(b.position.z);
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
            throw std::runtime_error(
                "particle position cannot be represented as trajectory float32");
        writeFloat(file_, x);
        writeFloat(file_, y);
        writeFloat(file_, z);
    }
    if (!file_)
        throw std::runtime_error("failed writing trajectory frame");
    ++metadata_.frameCount;
    metadata_.lastStepIndex = stepIndex;
}
void TrajectoryWriter::finish() {
    if (committed_)
        return;
    if (metadata_.frameCount == 0)
        throw std::runtime_error("cannot finalize a trajectory without frames");
    if (file_.is_open()) {
        file_.seekp(24);
        writeLE<std::uint64_t>(file_, metadata_.frameCount);
        file_.flush();
        if (!file_)
            throw std::runtime_error("failed finalizing trajectory header");
        file_.close();
        if (file_.fail())
            throw std::runtime_error("failed closing trajectory file");
    }
    std::filesystem::rename(temporaryPath_, outputPath_);
    committed_ = true;
}
TrajectoryWriter::~TrajectoryWriter() {
    if (std::uncaught_exceptions() > 0) {
        if (file_.is_open())
            file_.close();
        std::error_code error;
        std::filesystem::remove(temporaryPath_, error);
        return;
    }
    try {
        finish();
    } catch (...) {
        if (file_.is_open())
            file_.close();
        std::error_code error;
        std::filesystem::remove(temporaryPath_, error);
    }
}
TrajectoryReader::TrajectoryReader(const std::string& path) {
    file_.open(path, std::ios::binary);
    if (!file_)
        throw std::runtime_error("cannot open trajectory: " + path);
    std::array<char, 8> magic{};
    file_.read(magic.data(), 8);
    if (!file_ || std::memcmp(magic.data(), "NBODYTRJ", 8) != 0)
        throw std::runtime_error("invalid trajectory identifier");
    const auto version = readLE<std::uint32_t>(file_);
    if (version != 1 && version != 2 && version != 3 && version != 4)
        throw std::runtime_error("unsupported trajectory version");
    metadata_.version = version;
    headerSize_ = version == 1 ? v1HeaderSize : version == 2 ? v2HeaderSize :
                  version == 3 ? v3HeaderSize : v4HeaderSize;
    if (readLE<std::uint32_t>(file_) != 0x01020304)
        throw std::runtime_error("invalid trajectory byte-order marker");
    metadata_.particleCount = readLE<std::uint64_t>(file_);
    metadata_.frameCount = readLE<std::uint64_t>(file_);
    metadata_.timestep = readF64(file_);
    metadata_.interval = readLE<std::uint64_t>(file_);
    metadata_.seed = readLE<std::uint64_t>(file_);
    metadata_.gravity = readF64(file_);
    metadata_.softening = readF64(file_);
    metadata_.preset = readString(file_, 64);
    metadata_.backend = decodeBackend(readString(file_, 16));
    metadata_.integrator = readString(file_, version >= 4 ? 24 : 16);
    if (version >= 2)
        metadata_.playbackFps = readF64(file_);
    if (version >= 3)
        metadata_.precision = readString(file_, 8);
    else
        metadata_.precision = "unspecified";
    if (!metadata_.particleCount || !metadata_.frameCount || !metadata_.interval ||
        !(metadata_.timestep > 0) || !std::isfinite(metadata_.timestep) ||
        !(metadata_.gravity >= 0) || !std::isfinite(metadata_.gravity) ||
        !(metadata_.softening > 0) || !std::isfinite(metadata_.softening) ||
        !(metadata_.playbackFps > 0) || !std::isfinite(metadata_.playbackFps))
        throw std::runtime_error("invalid trajectory dimensions or parameters");
    if (metadata_.particleCount >
        std::numeric_limits<std::uint64_t>::max() / 12 / metadata_.frameCount)
        throw std::runtime_error("trajectory size overflow");
    const auto frameBytes = metadata_.particleCount * 12 + (version >= 4 ? 8 : 0);
    if (frameBytes > std::numeric_limits<std::uint64_t>::max() / metadata_.frameCount)
        throw std::runtime_error("trajectory size overflow");
    const auto payload = frameBytes * metadata_.frameCount;
    if (payload > std::numeric_limits<std::uint64_t>::max() - headerSize_)
        throw std::runtime_error("trajectory size overflow");
    file_.seekg(0, std::ios::end);
    auto size = static_cast<std::uint64_t>(file_.tellg());
    if (size != headerSize_ + payload)
        throw std::runtime_error("trajectory file size does not match header");
    stepIndices_.reserve(static_cast<std::size_t>(metadata_.frameCount));
    for (std::uint64_t frame = 0; frame < metadata_.frameCount; ++frame) {
        if (version >= 4) {
            file_.seekg(static_cast<std::streamoff>(headerSize_ + frame * frameBytes));
            const auto step = readLE<std::uint64_t>(file_);
            if (frame && step <= stepIndices_.back())
                throw std::runtime_error("trajectory step indices are not strictly increasing");
            stepIndices_.push_back(step);
        } else {
            stepIndices_.push_back(frame * metadata_.interval);
        }
    }
}
std::uint64_t TrajectoryReader::stepIndex(std::uint64_t frame) const {
    if (frame >= stepIndices_.size()) throw std::out_of_range("trajectory frame out of range");
    return stepIndices_[static_cast<std::size_t>(frame)];
}
std::vector<nbody::scientific::Vec3> TrajectoryReader::readFrame(std::uint64_t frame) {
    if (frame >= metadata_.frameCount)
        throw std::out_of_range("trajectory frame out of range");
    file_.clear();
    const auto frameBytes = metadata_.particleCount * 12 + (metadata_.version >= 4 ? 8 : 0);
    file_.seekg(static_cast<std::streamoff>(headerSize_ + frame * frameBytes +
                                            (metadata_.version >= 4 ? 8 : 0)));
    std::vector<nbody::scientific::Vec3> p(static_cast<std::size_t>(metadata_.particleCount));
    for (auto& v : p) {
        v.x = readFloat(file_);
        v.y = readFloat(file_);
        v.z = readFloat(file_);
        if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z))
            throw std::runtime_error("nonfinite position in trajectory frame");
    }
    return p;
}
