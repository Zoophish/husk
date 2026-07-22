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
if(NOT HUSK_BACKEND_OPENCL AND NOT HUSK_BACKEND_METAL)
    message(FATAL_ERROR "husk: no backend enabled")
endif()
if(HUSK_BACKEND_METAL AND NOT APPLE)
    message(FATAL_ERROR "husk: the metal backend requires macOS")
endif()

# Offline compilers for precompiled program representations. Off by
# default; the Vulkan backend will require clspv when it lands.
option(HUSK_TOOLCHAIN_CLSPV "Provide clspv (OpenCL C -> Vulkan SPIR-V), building it if absent" OFF)
if(HUSK_TOOLCHAIN_CLSPV)
    husk_toolchain_clspv()
endif()

# build-time kernel tool: include resolution, dialect translation, embedding
add_executable(husk_kernel_tool tools/kernel_tool.cpp)

add_library(husk STATIC src/husk_api.cpp src/husk_c.cpp)
if(HUSK_PROFILE)
    target_compile_definitions(husk PRIVATE HUSK_PROFILE)
endif()
if(HUSK_BACKEND_OPENCL)
    find_package(OpenCL REQUIRED)
    target_sources(husk PRIVATE src/husk_opencl.cpp)
    target_compile_definitions(husk PRIVATE HUSK_HAVE_OPENCL)
    target_link_libraries(husk PUBLIC OpenCL::OpenCL)
endif()
if(HUSK_BACKEND_METAL)
    enable_language(OBJCXX)
    target_sources(husk PRIVATE src/husk_metal.mm)
    target_compile_definitions(husk PRIVATE HUSK_HAVE_METAL)
    set_source_files_properties(src/husk_metal.mm PROPERTIES COMPILE_OPTIONS -fobjc-arc)
    target_link_libraries(husk PUBLIC "-framework Metal" "-framework Foundation")
endif()
if(UNIX AND NOT APPLE)
    target_link_libraries(husk PRIVATE ${CMAKE_DL_LIBS})  # dladdr for module-relative program dirs
endif()

target_include_directories(husk PUBLIC include)
set_target_properties(husk PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(HUSK_BUILD_TESTS)
    enable_testing()

    # tests load kernels from a copy so .bin caches stay out of the source tree
    set(HUSK_TEST_KERNEL_DIR ${CMAKE_BINARY_DIR}/test_kernels)
    file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/tests/kernels/ DESTINATION ${HUSK_TEST_KERNEL_DIR})

    if(HUSK_BACKEND_METAL)
        # the Metal directory loader reads self-contained .metal translations
        add_custom_command(
            OUTPUT "${HUSK_TEST_KERNEL_DIR}/vec_ops.metal"
            COMMAND husk_kernel_tool "${CMAKE_CURRENT_SOURCE_DIR}/tests/kernels/vec_ops.cl"
                -I "${CMAKE_CURRENT_SOURCE_DIR}/tests/kernels"
                --lang msl --text ${HUSK_KERNEL_TOOL_PROFILE_ARG}
                -o "${HUSK_TEST_KERNEL_DIR}/vec_ops.metal"
            DEPENDS tests/kernels/vec_ops.cl tests/kernels/vec_ops_common.h husk_kernel_tool
            VERBATIM)
        add_custom_target(husk_test_metal_kernels ALL
            DEPENDS "${HUSK_TEST_KERNEL_DIR}/vec_ops.metal")
    endif()

    enable_language(C)
    add_executable(husk_c_api_test tests/c_api_test.c)
    target_link_libraries(husk_c_api_test PRIVATE husk)
    add_test(NAME c_api COMMAND husk_c_api_test)

    add_executable(husk_runtime_test tests/runtime_test.cpp)
    target_link_libraries(husk_runtime_test PRIVATE husk)
    target_compile_definitions(husk_runtime_test PRIVATE
        HUSK_TEST_KERNEL_DIR="${HUSK_TEST_KERNEL_DIR}")
    add_test(NAME runtime COMMAND husk_runtime_test)

    husk_add_program(vec_ops
        SOURCE tests/kernels/vec_ops.cl
        INCLUDE_DIRS tests/kernels)
    add_executable(husk_embedded_test tests/embedded_test.cpp)
    husk_embed_programs(husk_embedded_test)
    target_link_libraries(husk_embedded_test PRIVATE husk)
    add_test(NAME embedded COMMAND husk_embedded_test)
endif()
