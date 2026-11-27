#pragma once
#include <GL/glew.h>
#include <GLFW/glfw3.h>

#include <string>
#include <vector>

#include "nbody/scientific/Particle.h"
#include "nbody/ParticleState.h"
class Renderer {
   public:
    bool initialize(int width, int height);
    void render(const std::vector<nbody::scientific::Particle>& particles);
    void render(const nbody::ParticleState& particles);
    void processInput();
    bool shouldClose() const;
    void shutdown();
    void setRenderMode(const std::string& mode);
    void setDensityExposure(float exposure);
    bool isPaused() const {
        return paused_;
    }
    bool consumeReset() {
        bool x = resetRequested_;
        resetRequested_ = false;
        return x;
    }
    void setTitleInfo(const std::string& text);
    int consumePresetRequest() {
        int x = presetRequest_;
        presetRequest_ = 0;
        return x;
    }
    int consumePlaybackStep() {
        int x = playbackStep_;
        playbackStep_ = 0;
        return x;
    }
    double playbackSpeed() const {
        return playbackSpeed_;
    }

   private:
    GLFWwindow* window_ = nullptr;
    GLuint vao_ = 0, vbo_ = 0, quadVao_ = 0;
    GLuint particleProgram_ = 0;
    GLsizeiptr vboBytes_ = 0;
    float yaw_ = 0, pitch_ = 1.2f, distance_ = 22, targetX_ = 0, targetY_ = 0, targetZ_ = 0;
    bool leftDrag_ = false, rightDrag_ = false, paused_ = false, resetRequested_ = false;
    bool prevSpace_ = false, prevR_ = false;
    double lastMouseX_ = 0, lastMouseY_ = 0;
    int presetRequest_ = 0;
    bool prevPreset_[6]{};
    int playbackStep_ = 0;
    bool prevLeft_ = false, prevRight_ = false, prevFaster_ = false, prevSlower_ = false;
    bool prevDensity_ = false, densityMode_ = false;
    float densityExposure_ = 0.18f;
    double playbackSpeed_ = 1.0;
    static void scrollCallback(GLFWwindow*, double, double);
    bool createShaders();
    void renderPositions(const std::vector<float>& positions, std::size_t particleCount);
};
