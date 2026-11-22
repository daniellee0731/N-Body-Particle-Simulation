cmake_minimum_required(VERSION 3.20)
project(NBodyParticleSimulation LANGUAGES CXX)

option(NBODY_ENABLE_CUDA "Build CUDA backends when a CUDA compiler is available" OFF)
option(NBODY_ENABLE_OPENGL "Build the interactive OpenGL viewer when dependencies exist" ON)
option(NBODY_BUILD_TESTS "Build correctness and scientific tests" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP QUIET COMPONENTS CXX)
if(NBODY_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        set(NBODY_CUDA_AVAILABLE ON)
    else()
        message(WARNING "NBODY_ENABLE_CUDA=ON but no CUDA compiler was found; CUDA backends are disabled")
    endif()
endif()

add_library(nbody_physics
    src/scientific/Simulation.cpp
    src/scientific/Solver.cpp
    src/scientific/InitialConditions.cpp
    src/recording/Trajectory.cpp
    src/scientific/solvers/SequentialSolver.cpp
    src/scientific/solvers/OpenMPSolver.cpp
    src/physics/Simulation.cpp
    src/physics/InitialConditions.cpp
    src/solvers/SequentialSolver.cpp
    src/solvers/OpenMPSolver.cpp
    src/solvers/SimdSoaSolver.cpp
    src/solvers/BarnesHutSolver.cpp
    src/solvers/SolverFactory.cpp)
target_include_directories(nbody_physics PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(OpenMP_CXX_FOUND)
    target_link_libraries(nbody_physics PUBLIC OpenMP::OpenMP_CXX)
    target_compile_definitions(nbody_physics PRIVATE NBODY_HAS_OPENMP=1)
else()
    message(STATUS "OpenMP unavailable: OpenMP backend will report an explicit runtime error")
endif()
if(NBODY_CUDA_AVAILABLE)
    target_sources(nbody_physics PRIVATE src/solvers/cuda/CudaSolver.cu)
    target_compile_definitions(nbody_physics PUBLIC NBODY_HAS_CUDA=1)
    set_target_properties(nbody_physics PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(nbody_physics PRIVATE $<$<CONFIG:Release>:-O3>)
endif()

add_executable(nbody_simulate src/apps/simulate.cpp)
target_link_libraries(nbody_simulate PRIVATE nbody_physics)
add_executable(nbody_benchmark src/apps/benchmark.cpp)
target_link_libraries(nbody_benchmark PRIVATE nbody_physics)

if(NBODY_ENABLE_OPENGL)
    find_package(OpenGL QUIET)
    find_package(glfw3 QUIET)
    find_package(GLEW QUIET)
    if(OpenGL_FOUND AND TARGET glfw AND GLEW_FOUND)
        add_executable(nbody_viewer src/apps/viewer.cpp src/rendering/Renderer.cpp)
        target_link_libraries(nbody_viewer PRIVATE nbody_physics OpenGL::GL glfw GLEW::GLEW)
    else()
        message(STATUS "OpenGL viewer disabled: OpenGL, GLFW, or GLEW unavailable")
    endif()
endif()

if(NBODY_BUILD_TESTS)
    enable_testing()
    add_executable(nbody_scientific_tests tests/tests.cpp)
    target_link_libraries(nbody_scientific_tests PRIVATE nbody_physics)
    add_test(NAME nbody_scientific_tests COMMAND nbody_scientific_tests)
    add_executable(nbody_solver_tests tests/test_solvers.cpp)
    target_link_libraries(nbody_solver_tests PRIVATE nbody_physics)
    target_compile_definitions(nbody_solver_tests PRIVATE
        NBODY_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME nbody_solver_tests COMMAND nbody_solver_tests)
endif()
