cmake_minimum_required(VERSION 3.18)
project(AlignmentTest VERSION 1.0.0 LANGUAGES CXX CUDA)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Set CUDA standard
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Enable CUDA separable compilation
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

# Set build type if not specified
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Print build configuration
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "CUDA standard: ${CMAKE_CUDA_STANDARD}")

# Find CUDA Toolkit
find_package(CUDAToolkit REQUIRED)

# Set CUDA architecture (adjust based on your GPU)
# For Hopper (H100): 90a
# For Ampere (A100, A30): 80, 86
# For Turing (T4, RTX 20xx): 75
# For Volta (V100): 70
set(CMAKE_CUDA_ARCHITECTURES 90a)

# Find TileLang include directory
if(DEFINED ENV{TILELANG_ROOT})
    set(TILELANG_ROOT "$ENV{TILELANG_ROOT}")
else()
    set(TILELANG_ROOT "/workspace/tilelang")
endif()

find_path(TILELANG_INCLUDE_DIR
    NAMES tl_templates/cuda/common.h
    PATHS
        ${TILELANG_ROOT}/src
    REQUIRED
)

find_path(CUTLASS_INCLUDE_DIR
    NAMES cutlass/half.h
    PATHS
        ${TILELANG_ROOT}/3rdparty/cutlass/include
    REQUIRED
)

# Set CUDA flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3")

# Add CUDA flags for different build types
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -g -G")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -O0")
else()
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")
endif()

# Create executables
add_executable(simple_test simple_test.cu)
add_executable(matmul_test main.cpp tilelang_matmul.cu)

# Set CUDA properties
set_target_properties(simple_test matmul_test PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
)

# Add include directories
target_include_directories(simple_test PRIVATE
    ${TILELANG_INCLUDE_DIR}
    ${CUTLASS_INCLUDE_DIR}
)
target_include_directories(matmul_test PRIVATE
    ${TILELANG_INCLUDE_DIR}
    ${CUTLASS_INCLUDE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
)

# Link CUDA runtime
target_link_libraries(simple_test CUDA::cudart)
target_link_libraries(matmul_test CUDA::cudart)

# Add custom targets to run tests
add_custom_target(run_simple_test
    COMMAND $<TARGET_FILE:simple_test>
    DEPENDS simple_test
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    COMMENT "Running simple test"
)

add_custom_target(run_matmul
    COMMAND $<TARGET_FILE:matmul_test>
    DEPENDS matmul_test
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    COMMENT "Running matmul test"
)

# Print summary
message(STATUS "")
message(STATUS "Configuration summary:")
message(STATUS "  CUDA Toolkit found: ${CUDAToolkit_FOUND}")
message(STATUS "  CUDA version: ${CUDAToolkit_VERSION}")
message(STATUS "  CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "  TileLang root: ${TILELANG_ROOT}")
message(STATUS "  TileLang include: ${TILELANG_INCLUDE_DIR}")
message(STATUS "  Cutlass include: ${CUTLASS_INCLUDE_DIR}")
message(STATUS "  Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "")

# Print usage instructions
message(STATUS "To build and run:")
message(STATUS "  mkdir build && cd build")
message(STATUS "  cmake ..")
message(STATUS "  make")
message(STATUS "  make run_matmul")
message(STATUS "")
message(STATUS "To specify TileLang location:")
message(STATUS "  export TILELANG_ROOT=/path/to/tilelang")
message(STATUS "  cmake ..")
message(STATUS "")