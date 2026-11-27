#include "nbody/rendering/Renderer.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr float pi = 3.14159265358979f;
struct M {
    float v[16]{};
};
M perspective(float f, float a, float n, float z) {
    M m{};
    float t = 1 / std::tan(f / 2);
    m.v[0] = t / a;
    m.v[5] = t;
    m.v[10] = (z + n) / (n - z);
    m.v[11] = -1;
    m.v[14] = 2 * z * n / (n - z);
    return m;
}
M view(float y, float p, float d, float tx, float ty, float tz) {
    float cy = std::cos(y), sy = std::sin(y), cp = std::cos(p), sp = std::sin(p);
    float ex = tx + d * cp * sy, ey = ty + d * sp, ez = tz + d * cp * cy;
    float rx = cy, rz = -sy, ux = -sp * sy, uy = cp, uz = -sp * cy, bx = cp * sy, by = sp,
          bz = cp * cy;
    M m{};
    m.v[0] = rx;
    m.v[8] = rz;
    m.v[1] = ux;
    m.v[5] = uy;
    m.v[9] = uz;
    m.v[2] = bx;
    m.v[6] = by;
    m.v[10] = bz;
    m.v[12] = -(rx * ex + rz * ez);
    m.v[13] = -(ux * ex + uy * ey + uz * ez);
    m.v[14] = -(bx * ex + by * ey + bz * ez);
    m.v[15] = 1;
    return m;
}
GLuint compile(const char* src) {
    GLuint s = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        GLint n = 0;
        glGetShaderiv(s, GL_INFO_LOG_LENGTH, &n);
        std::string log(std::max(n, 1), 0);
        glGetShaderInfoLog(s, n, nullptr, log.data());
        std::cerr << "Shader compilation failed: " << log << '\n';
        glDeleteShader(s);
        return 0;
    }
    return s;
}
GLuint makeProgram() {
    const char* vs =
        "#version 410 core\nlayout(location=0)in vec3 pos;uniform mat4 uProjection,uView;void "
        "main(){gl_Position=uProjection*uView*vec4(pos,1);gl_PointSize=6.0;}";
    const char* fs =
        "#version 410 core\nuniform bool uDensity;uniform float uExposure;"
        "layout(location=0)out vec4 color;void main(){vec2 p=gl_PointCoord-.5;"
        "float r2=dot(p,p);if(r2>.25)discard;"
        "float value=uDensity?uExposure*exp(-12.*r2):1.;"
        "color=vec4(vec3(value),1.);}";
    GLuint a = compile(vs);
    if (!a)
        return 0;
    GLuint b = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(b, 1, &fs, nullptr);
    glCompileShader(b);
    GLint ok = 0;
    glGetShaderiv(b, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        glDeleteShader(a);
        glDeleteShader(b);
        return 0;
    }
    GLuint p = glCreateProgram();
    glAttachShader(p, a);
    glAttachShader(p, b);
    glLinkProgram(p);
    glDeleteShader(a);
    glDeleteShader(b);
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        glDeleteProgram(p);
        return 0;
    }
    return p;
}
}  // namespace
bool Renderer::createShaders() {
    particleProgram_ = makeProgram();
    return particleProgram_ != 0;
}
bool Renderer::initialize(int w, int h) {
    if (!glfwInit()) {
        std::cerr << "GLFW init failed\n";
        return false;
    }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    window_ = glfwCreateWindow(w, h, "N-body", nullptr, nullptr);
    if (!window_) {
        std::cerr << "OpenGL 4.1 window creation failed\n";
        glfwTerminate();
        return false;
    }
    glfwMakeContextCurrent(window_);
    glewExperimental = GL_TRUE;
    if (glewInit() != GLEW_OK) {
        std::cerr << "GLEW init failed\n";
        shutdown();
        return false;
    }
    while (glGetError() != GL_NO_ERROR) {
    }
    GLint major = 0, minor = 0;
    glGetIntegerv(GL_MAJOR_VERSION, &major);
    glGetIntegerv(GL_MINOR_VERSION, &minor);
    if (major < 4 || (major == 4 && minor < 1)) {
        std::cerr << "OpenGL 4.1 required\n";
        shutdown();
        return false;
    }
    if (!createShaders()) {
        shutdown();
        return false;
    }
    glGenVertexArrays(1, &vao_);
    glGenBuffers(1, &vbo_);
    glBindVertexArray(vao_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), nullptr);
    glBindVertexArray(0);
    glEnable(GL_PROGRAM_POINT_SIZE);
    glfwSetWindowUserPointer(window_, this);
    glfwSetScrollCallback(window_, scrollCallback);
    glfwSwapInterval(1);
    glfwGetFramebufferSize(window_, &w, &h);
    glViewport(0, 0, w, h);
    return true;
}
void Renderer::scrollCallback(GLFWwindow* w, double, double y) {
    auto* r = static_cast<Renderer*>(glfwGetWindowUserPointer(w));
    if (r)
        r->distance_ = std::clamp(r->distance_ * std::pow(.9f, float(y)), 2.f, 150.f);
}
void Renderer::processInput() {
    glfwPollEvents();
    if (glfwGetKey(window_, GLFW_KEY_ESCAPE) == GLFW_PRESS)
        glfwSetWindowShouldClose(window_, 1);
    auto edge = [&](int k, bool& prev) {
        bool down = glfwGetKey(window_, k) == GLFW_PRESS;
        bool hit = down && !prev;
        prev = down;
        return hit;
    };
    if (edge(GLFW_KEY_SPACE, prevSpace_))
        paused_ = !paused_;
    if (edge(GLFW_KEY_R, prevR_))
        resetRequested_ = true;
    for (int k = 0; k < 6; k++)
        if (edge(GLFW_KEY_1 + k, prevPreset_[k]))
            presetRequest_ = k + 1;
    if (edge(GLFW_KEY_RIGHT, prevRight_))
        playbackStep_ = 1;
    if (edge(GLFW_KEY_LEFT, prevLeft_))
        playbackStep_ = -1;
    if (edge(GLFW_KEY_EQUAL, prevFaster_))
        playbackSpeed_ = std::min(32.0, playbackSpeed_ * 2);
    if (edge(GLFW_KEY_MINUS, prevSlower_))
        playbackSpeed_ = std::max(0.125, playbackSpeed_ * .5);
    if (edge(GLFW_KEY_D, prevDensity_))
        densityMode_ = !densityMode_;
    double x, y;
    glfwGetCursorPos(window_, &x, &y);
    bool l = glfwGetMouseButton(window_, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS,
         rr = glfwGetMouseButton(window_, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
    if (l && leftDrag_) {
        yaw_ -= float(x - lastMouseX_) * .005f;
        pitch_ = std::clamp(pitch_ + float(y - lastMouseY_) * .005f, -pi * .49f, pi * .49f);
    }
    if (rr && rightDrag_) {
        float k = distance_ * .002f;
        targetX_ -= float(x - lastMouseX_) * k;
        targetY_ += float(y - lastMouseY_) * k;
    }
    leftDrag_ = l;
    rightDrag_ = rr;
    lastMouseX_ = x;
    lastMouseY_ = y;
}
void Renderer::render(const std::vector<nbody::scientific::Particle>& p) {
    std::vector<float> data;
    data.reserve(p.size() * 3);
    for (const auto& b : p) {
        data.push_back(static_cast<float>(b.position.x));
        data.push_back(static_cast<float>(b.position.y));
        data.push_back(static_cast<float>(b.position.z));
    }
    renderPositions(data, p.size());
}

void Renderer::render(const nbody::ParticleState& p) {
    std::vector<float> data;
    data.reserve(p.size() * 3);
    for (const auto& b : p) {
        data.push_back(b.position.x);
        data.push_back(b.position.y);
        data.push_back(b.position.z);
    }
    renderPositions(data, p.size());
}

void Renderer::renderPositions(const std::vector<float>& data, std::size_t particleCount) {
    int w, h;
    glfwGetFramebufferSize(window_, &w, &h);
    if (w <= 0 || h <= 0)
        return;
    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    GLsizeiptr bytes = GLsizeiptr(data.size() * sizeof(float));
    if (bytes > vboBytes_) {
        vboBytes_ = std::max(bytes, vboBytes_ * 2);
        glBufferData(GL_ARRAY_BUFFER, vboBytes_, nullptr, GL_STREAM_DRAW);
    }
    if (bytes)
        glBufferSubData(GL_ARRAY_BUFFER, 0, bytes, data.data());
    glViewport(0, 0, w, h);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_DEPTH_TEST);
    if (densityMode_) {
        glEnable(GL_BLEND);
        glBlendFunc(GL_ONE, GL_ONE);
    } else {
        glDisable(GL_BLEND);
    }
    glUseProgram(particleProgram_);
    M proj = perspective(pi / 4, float(w) / h, .1f, 500),
      v = view(yaw_, pitch_, distance_, targetX_, targetY_, targetZ_);
    glUniformMatrix4fv(glGetUniformLocation(particleProgram_, "uProjection"), 1, GL_FALSE, proj.v);
    glUniformMatrix4fv(glGetUniformLocation(particleProgram_, "uView"), 1, GL_FALSE, v.v);
    glUniform1i(glGetUniformLocation(particleProgram_, "uDensity"), densityMode_ ? 1 : 0);
    glUniform1f(glGetUniformLocation(particleProgram_, "uExposure"), densityExposure_);
    glBindVertexArray(vao_);
    if (particleCount)
        glDrawArrays(GL_POINTS, 0, GLsizei(particleCount));
    glfwSwapBuffers(window_);
}
void Renderer::setRenderMode(const std::string& mode) {
    if (mode != "points" && mode != "density")
        throw std::invalid_argument("render mode must be points or density");
    densityMode_ = mode == "density";
}
void Renderer::setDensityExposure(float exposure) {
    if (!(exposure > 0) || !std::isfinite(exposure))
        throw std::invalid_argument("density exposure must be finite and positive");
    densityExposure_ = exposure;
}
bool Renderer::shouldClose() const {
    return glfwWindowShouldClose(window_);
}
void Renderer::setTitleInfo(const std::string& s) {
    glfwSetWindowTitle(window_, s.c_str());
}
void Renderer::shutdown() {
    if (window_) {
        glfwMakeContextCurrent(window_);
        if (particleProgram_)
            glDeleteProgram(particleProgram_);
        if (vbo_)
            glDeleteBuffers(1, &vbo_);
        if (vao_)
            glDeleteVertexArrays(1, &vao_);
        glfwDestroyWindow(window_);
        window_ = nullptr;
    }
    glfwTerminate();
}
