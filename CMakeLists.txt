cmake_minimum_required(VERSION 3.18)
project(husk CXX)

option(HUSK_PROFILE "Instrument kernels with zone counters" OFF)

include(cmake/husk_programs.cmake)
include(cmake/husk_toolchains.cmake)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# tests build by default only when husk is the top-level project
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests")
    set(HUSK_TESTS_DEFAULT ON)
else()
    set(HUSK_TESTS_DEFAULT OFF)
endif()
option(HUSK_BUILD_TESTS "Build husk tests" ${HUSK_TESTS_DEFAULT})

option(HUSK_BACKEND_OPENCL "Build the OpenCL backend" ON)
option(HUSK_BACKEND_METAL "Build the Metal backend (macOS)" OFF)
option(HUSK_BACKEND_CUDA "Build the CUDA backend" OFF)

# extensions: include/husk/husk_<ext>.hpp, sources in src/ext
option(HUSK_EXT_RT "Build the ray tracing extension (husk_rt.hpp)" OFF)

if(NOT HUSK_BACKEND_OPENCL AND NOT HUSK_BACKEND_METAL AND NOT HUSK_BACKEND_CUDA)
    message(FATAL_ERROR "husk: no backend enabled")
endif()
if(HUSK_BACKEND_METAL AND NOT APPLE)
    message(FATAL_ERROR "husk: the metal backend requires macOS")
endif()

# Offline compilers for precompiled program representations
option(HUSK_TOOLCHAIN_CLSPV "Provide clspv (OpenCL C -> Vulkan SPIR-V), building it if absent" OFF)
if(HUSK_TOOLCHAIN_CLSPV)
    husk_toolchain_clspv()
endif()

# build-time kernel tool: include resolution, per-backend translation, embedding
add_executable(husk_kernel_tool tools/kernel_tool.cpp)
target_compile_definitions(husk_kernel_tool PRIVATE
    HUSK_TOOL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tools")

add_library(husk STATIC src/husk_api.cpp src/husk_c.cpp)
if(HUSK_PROFILE)
    target_compile_definitions(husk PRIVATE HUSK_PROFILE)
endif()
if(HUSK_BACKEND_OPENCL)
    find_package(OpenCL REQUIRED)
    target_sources(husk PRIVATE src/husk_opencl.cpp)
    target_compile_definitions(husk PRIVATE HUSK_HAVE_OPENCL)
    target_link_libraries(husk PUBLIC OpenCL::OpenCL)
    husk_add_language(opencl EXT cl)
endif()
if(HUSK_BACKEND_METAL)
    enable_language(OBJCXX)
    target_sources(husk PRIVATE src/husk_metal4.mm)
    target_compile_definitions(husk PRIVATE HUSK_HAVE_METAL)
    set_source_files_properties(src/husk_metal4.mm PROPERTIES COMPILE_OPTIONS -fobjc-arc)
    target_link_libraries(husk PUBLIC "-framework Metal" "-framework Foundation")
    # -fno-fast-math matches the runtime compile's MTLMathModeSafe
    husk_add_language(msl EXT metal
        COMPILE xcrun metal -fno-fast-math <SOURCE> -o <OUTPUT>
        BINARY_EXT metallib)
endif()
if(HUSK_BACKEND_CUDA)
    target_sources(husk PRIVATE src/husk_cuda.cpp)
    target_compile_definitions(husk PRIVATE HUSK_HAVE_CUDA)
    husk_add_language(cuda EXT cu)
    if(HUSK_EMBED_PROGRAMS)
        target_compile_definitions(husk PRIVATE HUSK_CUDA_NVRTC)
    endif()
    set(HUSK_CUDA_ARCH "" CACHE STRING
        "PTX target for runtime compilation, e.g. 52 (empty: each device's own)")
    if(HUSK_CUDA_ARCH)
        target_compile_definitions(husk PRIVATE HUSK_CUDA_ARCH="${HUSK_CUDA_ARCH}")
    endif()
    set(HUSK_CUDA_NVRTC_LIB "" CACHE STRING
        "NVRTC library to load, e.g. libnvrtc.so.12 (empty: search common names)")
    if(HUSK_CUDA_NVRTC_LIB)
        target_compile_definitions(husk PRIVATE HUSK_CUDA_NVRTC_LIB="${HUSK_CUDA_NVRTC_LIB}")
    endif()
endif()
if(HUSK_EXT_RT)
    target_sources(husk PRIVATE src/ext/rt.cpp src/ext/rt_c.cpp)
    target_compile_definitions(husk PUBLIC HUSK_EXT_RT)
    if(HUSK_BACKEND_METAL)
        target_sources(husk PRIVATE src/ext/rt_metal.mm)
        set_source_files_properties(src/ext/rt_metal.mm PROPERTIES COMPILE_OPTIONS -fobjc-arc)
    endif()
endif()
if(UNIX AND NOT APPLE)
    target_link_libraries(husk PRIVATE ${CMAKE_DL_LIBS})  # dladdr for module-relative program dirs
endif()

target_include_directories(husk PUBLIC include)
set_target_properties(husk PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(HUSK_BUILD_TESTS)
    enable_testing()

    husk_add_program(vec_ops
        SOURCE tests/kernels/vec_ops.cl
        INCLUDE_DIRS tests/kernels)
    husk_add_program(rt_probe
        SOURCE tests/kernels/rt_probe.cl
        INCLUDE_DIRS tests/kernels)
    if(HUSK_BACKEND_METAL)
        husk_native_includes(msl tests/kernels/msl)
    endif()

    # directory loaders read per-backend translations; .bin caches land
    # in the build tree, not the source tree
    set(HUSK_TEST_KERNEL_DIR ${CMAKE_BINARY_DIR}/test_kernels)
    husk_stage_programs(${HUSK_TEST_KERNEL_DIR} TARGET husk_test_kernels)

    enable_language(C)
    add_executable(husk_c_api_test tests/c_api_test.c)
    target_link_libraries(husk_c_api_test PRIVATE husk)
    add_test(NAME c_api COMMAND husk_c_api_test)

    add_executable(husk_runtime_test tests/runtime_test.cpp)
    target_link_libraries(husk_runtime_test PRIVATE husk)
    target_compile_definitions(husk_runtime_test PRIVATE
        HUSK_TEST_KERNEL_DIR="${HUSK_TEST_KERNEL_DIR}")
    add_test(NAME runtime COMMAND husk_runtime_test)

    add_executable(husk_embedded_test tests/embedded_test.cpp)
    husk_embed_programs(husk_embedded_test)
    target_link_libraries(husk_embedded_test PRIVATE husk)
    add_test(NAME embedded COMMAND husk_embedded_test)
endif()
