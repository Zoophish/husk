cmake_minimum_required(VERSION 3.18)
project(husk CXX)

option(HUSK_PROFILE "Instrument kernels with zone counters" OFF)

include(cmake/husk_programs.cmake)
include(cmake/husk_toolchains.cmake)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# tests build by default only when husk is the top-level project
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(HUSK_TESTS_DEFAULT ON)
else()
    set(HUSK_TESTS_DEFAULT OFF)
endif()
option(HUSK_BUILD_TESTS "Build husk tests" ${HUSK_TESTS_DEFAULT})

option(HUSK_BACKEND_OPENCL "Build the OpenCL backend" ON)
option(HUSK_BACKEND_METAL "Build the Metal 4 backend (macOS 26 or later)" OFF)
option(HUSK_BACKEND_METAL3 "Build the Metal 3 backend (earlier macOS)" OFF)
option(HUSK_BACKEND_CUDA "Build the CUDA backend" OFF)
option(HUSK_BACKEND_NATIVE "Build the native backend (kernels compiled with the application)" OFF)
option(HUSK_BACKEND_ISPC "Build the ISPC backend (kernels compiled by ISPC)" OFF)

# extensions: include/husk/husk_<ext>.hpp, src/ext, cmake/husk_ext_<ext>.cmake
option(HUSK_EXT_RT "Build the ray tracing extension (husk_rt.hpp)" OFF)

if(NOT HUSK_BACKEND_OPENCL AND NOT HUSK_BACKEND_METAL AND NOT HUSK_BACKEND_METAL3
   AND NOT HUSK_BACKEND_CUDA AND NOT HUSK_BACKEND_NATIVE AND NOT HUSK_BACKEND_ISPC)
    message(FATAL_ERROR "husk: no backend enabled")
endif()
if((HUSK_BACKEND_METAL OR HUSK_BACKEND_METAL3) AND NOT APPLE)
    message(FATAL_ERROR "husk: the metal backends require macOS")
endif()
if(HUSK_BACKEND_METAL AND HUSK_BACKEND_METAL3)
    message(FATAL_ERROR "husk: HUSK_BACKEND_METAL and HUSK_BACKEND_METAL3 can't be enabled simultaneously")
endif()

# Offline compilers for precompiled program representations
option(HUSK_TOOLCHAIN_CLSPV "Provide clspv (OpenCL C -> Vulkan SPIR-V), building it if absent" OFF)
if(HUSK_TOOLCHAIN_CLSPV)
    husk_toolchain_clspv()
endif()

# operating system services, shared by the runtime and the kernel tool
add_library(husk_platform STATIC src/platform.cpp)
target_link_libraries(husk_platform PUBLIC ${CMAKE_DL_LIBS})
set_target_properties(husk_platform PROPERTIES POSITION_INDEPENDENT_CODE ON)

# build-time kernel tool: checking, per-backend translation, embedding
husk_toolchain_libclang()
add_library(husk_frontend STATIC EXCLUDE_FROM_ALL
    tools/frontend/clang.cpp
    tools/frontend/diagnostics.cpp
    tools/frontend/parse.cpp
    tools/frontend/check.cpp
    tools/frontend/emit.cpp
    tools/frontend/emit_opencl.cpp
    tools/frontend/emit_msl.cpp
    tools/frontend/emit_cuda.cpp
    tools/frontend/emit_native.cpp
    tools/frontend/emit_ispc.cpp
    tools/frontend/kernel_args.cpp)
target_compile_definitions(husk_frontend PRIVATE HUSK_LIBCLANG_PATH="${HUSK_LIBCLANG_PATH}")
target_include_directories(husk_frontend SYSTEM PUBLIC "${HUSK_LIBCLANG_INCLUDE_DIR}")
target_link_libraries(husk_frontend PUBLIC husk_platform)
add_executable(husk_kernel_tool tools/kernel_tool.cpp)
target_compile_definitions(husk_kernel_tool PRIVATE
    HUSK_TOOL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tools")
target_link_libraries(husk_kernel_tool PRIVATE husk_frontend)

add_library(husk STATIC
    src/husk_api.cpp src/husk_c.cpp)
target_link_libraries(husk PRIVATE husk_platform)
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
if(HUSK_BACKEND_METAL OR HUSK_BACKEND_METAL3)
    enable_language(OBJCXX)
    if(HUSK_BACKEND_METAL3)
        set(metal_source src/husk_metal3.mm)
    else()
        set(metal_source src/husk_metal4.mm)
        target_compile_definitions(husk PRIVATE HUSK_HAVE_METAL4)
    endif()
    target_sources(husk PRIVATE ${metal_source})
    target_compile_definitions(husk PRIVATE HUSK_HAVE_METAL)
    set_source_files_properties(${metal_source} PROPERTIES COMPILE_OPTIONS -fobjc-arc)
    # libraries that load on the oldest system the project targets
    set(metal_target "")
    if(CMAKE_OSX_DEPLOYMENT_TARGET)
        set(metal_target -mmacosx-version-min=${CMAKE_OSX_DEPLOYMENT_TARGET})
    endif()
    target_link_libraries(husk PUBLIC "-framework Metal" "-framework Foundation")
    # the maths of the runtime compile, MTLMathModeSafe. -fno-fast-math would also take the
    # precise forms of exp, sin and the like
    husk_add_language(msl EXT metal
        COMPILE xcrun metal ${metal_target} -fmetal-math-mode=safe <SOURCE> -o <OUTPUT>
        BINARY_EXT metallib)
endif()
if(HUSK_BACKEND_CUDA)
    target_sources(husk PRIVATE src/husk_cuda.cpp)
    target_compile_definitions(husk PRIVATE HUSK_HAVE_CUDA)
    if(HUSK_EMBED_PROGRAMS)
        target_compile_definitions(husk PRIVATE HUSK_CUDA_NVRTC)
    endif()
    # NVRTC has no command line, so the kernel tool calls it through the backend
    target_sources(husk_kernel_tool PRIVATE src/husk_api.cpp src/husk_cuda.cpp)
    target_include_directories(husk_kernel_tool PRIVATE include)
    target_compile_definitions(husk_kernel_tool PRIVATE HUSK_HAVE_CUDA HUSK_CUDA_NVRTC)
    husk_add_language(cuda EXT cu
        COMPILE husk_kernel_tool <SOURCE> --lang cuda --compile -o <OUTPUT>
        BINARY_EXT ptx)
    set(HUSK_CUDA_ARCH "" CACHE STRING
        "PTX target, e.g. 52 (empty: 75 at build time, each device's own at runtime)")
    if(HUSK_CUDA_ARCH)
        target_compile_definitions(husk PRIVATE HUSK_CUDA_ARCH="${HUSK_CUDA_ARCH}")
        target_compile_definitions(husk_kernel_tool PRIVATE HUSK_CUDA_ARCH="${HUSK_CUDA_ARCH}")
    endif()
    set(HUSK_CUDA_NVRTC_LIB "" CACHE STRING
        "NVRTC library to load, e.g. libnvrtc.so.12 (empty: search common names)")
    if(HUSK_CUDA_NVRTC_LIB)
        target_compile_definitions(husk PRIVATE HUSK_CUDA_NVRTC_LIB="${HUSK_CUDA_NVRTC_LIB}")
        target_compile_definitions(husk_kernel_tool PRIVATE HUSK_CUDA_NVRTC_LIB="${HUSK_CUDA_NVRTC_LIB}")
    endif()
endif()
if(HUSK_BACKEND_NATIVE OR HUSK_BACKEND_ISPC)
    find_package(Threads REQUIRED)
    target_sources(husk PRIVATE src/husk_native.cpp)
    target_link_libraries(husk PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
endif()
if(HUSK_BACKEND_NATIVE)
    target_compile_definitions(husk PRIVATE HUSK_HAVE_NATIVE)
    if(MSVC)
        set(flags "/O2 /fp:precise /Zc:preprocessor")
    else()
        set(flags "-O3 -ffp-contract=off")
    endif()
    set(HUSK_NATIVE_KERNEL_FLAGS "${flags}" CACHE STRING
        "Compiler flags for kernels on the native backend")
    separate_arguments(flags NATIVE_COMMAND "${HUSK_NATIVE_KERNEL_FLAGS}")
    husk_add_language(native EXT native.cpp LINKED ${flags})
endif()
if(HUSK_BACKEND_ISPC)
    find_program(HUSK_ISPC ispc DOC "ISPC compiler, 1.25 or newer" REQUIRED)
    set(HUSK_ISPC_TARGET "" CACHE STRING "ISPC target, e.g. avx2-i32x8 (empty: the best for this machine)")
    set(HUSK_ISPC_FLAGS "-O2 --opt=disable-fma" CACHE STRING "Compiler flags for kernels on the ISPC backend")
    separate_arguments(flags NATIVE_COMMAND "${HUSK_ISPC_FLAGS}")
    if(HUSK_ISPC_TARGET)
        list(APPEND flags --target=${HUSK_ISPC_TARGET})
    endif()
    target_compile_definitions(husk PRIVATE HUSK_HAVE_ISPC)
    husk_add_language(ispc EXT ispc OBJECT ${HUSK_ISPC} ${flags} --pic --woff <SOURCE> -o <OUTPUT>)
endif()
if(HUSK_EXT_RT)
    include(cmake/husk_ext_rt.cmake)
endif()
if(UNIX AND NOT APPLE)
    target_link_libraries(husk PRIVATE ${CMAKE_DL_LIBS})  # dladdr for module-relative program dirs
endif()

target_include_directories(husk PUBLIC include)
set_target_properties(husk PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(HUSK_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
