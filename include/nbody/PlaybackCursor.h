#pragma once
#include <cstdint>
#include <stdexcept>

class PlaybackCursor {
   public:
    explicit PlaybackCursor(std::uint64_t frameCount) : frameCount_(frameCount) {
        if (!frameCount_)
            throw std::invalid_argument("playback requires at least one frame");
    }
    std::uint64_t frame() const {
        return frame_;
    }
    void restart() {
        frame_ = 0;
        accumulator_ = 0;
    }
    void advance(int frames = 1) {
        frame_ = static_cast<std::uint64_t>(
            (static_cast<long long>(frame_) + frames + static_cast<long long>(frameCount_)) %
            static_cast<long long>(frameCount_));
    }
    double& accumulator() {
        return accumulator_;
    }

   private:
    std::uint64_t frameCount_, frame_ = 0;
    double accumulator_ = 0;
};
