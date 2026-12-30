# Tests labelled gpu need a GPU. To run the others: ctest -LE gpu

add_executable(husk_frontend_test frontend_test.cpp)
file(GLOB frontend_sources CONFIGURE_DEPENDS
    frontend/good/*.husk frontend/bad/*.husk)
add_test(NAME frontend COMMAND husk_frontend_test $<TARGET_FILE:husk_kernel_tool>
    "-I \"${CMAKE_CURRENT_SOURCE_DIR}/frontend/good\"" ${frontend_sources})

# Checks that a target's compiler accepts a translation.
# husk_add_translation_test(<name> <source> <lang> <extension>
#                           COMPILE <command>... [TOOL_ARGS <arg>...])
function(husk_add_translation_test name source lang extension)
    cmake_parse_arguments(ARG "" "" "COMPILE;TOOL_ARGS" ${ARGN})
    add_test(NAME translate_${name} COMMAND ${CMAKE_COMMAND}
        -DTOOL=$<TARGET_FILE:husk_kernel_tool> -DSOURCE=${source}
        -DLANG=${lang} -DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/${name}.${extension}
        "-DCOMPILE=${ARG_COMPILE}" "-DTOOL_ARGS=${ARG_TOOL_ARGS}"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/frontend/compile.cmake)
endfunction()

# C++ features are errors when translating for opencl
add_test(NAME opencl_refuses_cpp COMMAND husk_kernel_tool
    ${CMAKE_CURRENT_SOURCE_DIR}/frontend/good/language.husk -I ${CMAKE_CURRENT_SOURCE_DIR}/frontend/good
    --lang opencl --program language --text -o ${CMAKE_CURRENT_BINARY_DIR}/refused.cl)
set_tests_properties(opencl_refuses_cpp PROPERTIES
    PASS_REGULAR_EXPRESSION "language.husk:[0-9]+:[0-9]+: error: not valid OpenCL C")

# Compatibility headers define only what builtins.h declares, and every
# built-in compiles for every target.
add_executable(husk_builtins_test builtins_test.cpp)
target_link_libraries(husk_builtins_test PRIVATE husk_frontend)
set(tools ${CMAKE_CURRENT_SOURCE_DIR}/../tools)
add_test(NAME builtins_names COMMAND husk_builtins_test names ${tools}
    ${CMAKE_CURRENT_SOURCE_DIR}/frontend/cuda_declarations.h)
set(builtins ${CMAKE_CURRENT_BINARY_DIR}/builtins.husk)
add_test(NAME builtins_calls COMMAND husk_builtins_test calls ${tools} ${builtins})
set_tests_properties(builtins_calls PROPERTIES FIXTURES_SETUP builtins)

set(kernels ${CMAKE_CURRENT_SOURCE_DIR}/kernels)
set(rays_msl TOOL_ARGS --native ${kernels}/msl)
set(ray_filter_msl ${rays_msl})
set(rays_cuda TOOL_ARGS --native ${kernels}/cuda
    --compat ${CMAKE_CURRENT_SOURCE_DIR}/../src/ext/rt/rt_cuda_compat.h)
set(cuda_check ${CMAKE_CXX_COMPILER} -x cuda --cuda-device-only -nocudainc -nocudalib -std=c++17
    -Wno-unused-command-line-argument -Xclang -fcuda-allow-variadic-functions -fsyntax-only
    -include ${CMAKE_CURRENT_SOURCE_DIR}/frontend/cuda_declarations.h)
foreach(source ${CMAKE_CURRENT_SOURCE_DIR}/frontend/good/plain.husk
        ${CMAKE_CURRENT_SOURCE_DIR}/frontend/good/language.husk
        ${CMAKE_CURRENT_SOURCE_DIR}/kernels/rays.husk
        ${CMAKE_CURRENT_SOURCE_DIR}/kernels/ray_filter.husk ${builtins})
    get_filename_component(name ${source} NAME_WE)
    if(NOT name MATCHES "^ray")
        husk_add_translation_test(${name}_native ${source} native cpp ${${name}_native}
            COMPILE ${CMAKE_CXX_COMPILER} -std=c++17 -Wall -Werror -fsyntax-only)
    endif()
    if(APPLE)
        husk_add_translation_test(${name}_msl ${source} msl metal ${${name}_msl}
            COMPILE xcrun metal -fno-fast-math -Werror -c)
    endif()
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND name MATCHES "plain|builtins")
        husk_add_translation_test(${name}_opencl ${source} opencl cl
            COMPILE ${CMAKE_CXX_COMPILER} -x cl -cl-std=CL1.2 -target spir64 -fsyntax-only)
    endif()
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND NOT name STREQUAL "ray_filter")
        husk_add_translation_test(${name}_cuda ${source} cuda cu ${${name}_cuda}
            COMPILE ${cuda_check})
    endif()
endforeach()
foreach(lang native msl cuda opencl)
    if(TEST translate_builtins_${lang})
        set_tests_properties(translate_builtins_${lang} PROPERTIES FIXTURES_REQUIRED builtins)
    endif()
endforeach()
# the OptiX code, if HUSK_OPTIX_INCLUDE_DIR is set
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND EXISTS "${HUSK_OPTIX_INCLUDE_DIR}/optix_device.h")
    foreach(entry trace)
        husk_add_translation_test(rays_optix_${entry} ${CMAKE_CURRENT_SOURCE_DIR}/kernels/rays.husk cuda cu ${rays_cuda}
            COMPILE ${cuda_check} -I${HUSK_OPTIX_INCLUDE_DIR}
                -DHUSK_OPTIX -DHUSK_OPTIX_ENTRY_${entry})
    endforeach()
endif()

# programs shared by the tests below
husk_add_program(vec_ops SOURCE kernels/vec_ops.husk INCLUDE_DIRS kernels)
if(HUSK_BACKEND_NATIVE)
    husk_add_programs(SOURCES kernels/dispatch.husk)
    husk_add_programs(SOURCES kernels/basics.husk kernels/maths.husk EXCLUDE opencl)
    husk_add_programs(SOURCES kernels/groups.husk EXCLUDE opencl ispc)
    husk_add_program(fast_maths SOURCE kernels/maths.husk EXCLUDE opencl FAST_MATH)
    if(HUSK_EXT_RT)
        # queries exist for Metal, OptiX and Embree; the filter for Metal
        if(HUSK_RT_EMBREE)
            husk_native_includes(native kernels/native)
            if(HUSK_BACKEND_ISPC)
                husk_native_includes(ispc kernels/ispc)
            endif()
            husk_add_program(rays SOURCE kernels/rays.husk EXCLUDE opencl)
        else()
            husk_add_program(rays SOURCE kernels/rays.husk EXCLUDE opencl native ispc)
        endif()
        husk_add_program(ray_filter SOURCE kernels/ray_filter.husk EXCLUDE opencl native ispc cuda)
        if(HUSK_BACKEND_METAL OR HUSK_BACKEND_METAL3)
            husk_native_includes(msl kernels/msl)
        endif()
        if(HUSK_BACKEND_CUDA)
            husk_native_includes(cuda kernels/cuda)
        endif()
    endif()
endif()
set(program_dir ${CMAKE_CURRENT_BINARY_DIR}/programs)
husk_stage_programs(${program_dir} TARGET husk_test_programs)
add_library(husk_test_embedded STATIC)
husk_embed_programs(husk_test_embedded)
target_link_libraries(husk_test_embedded PUBLIC husk)

enable_language(C)
add_executable(husk_c_api_test c_api_test.c)
target_link_libraries(husk_c_api_test PRIVATE husk)
add_test(NAME c_api COMMAND husk_c_api_test)

set_tests_properties(c_api PROPERTIES LABELS gpu RUN_SERIAL ON)

if(HUSK_BACKEND_OPENCL OR HUSK_BACKEND_METAL OR HUSK_BACKEND_METAL3 OR HUSK_BACKEND_CUDA)
    add_executable(husk_runtime_test runtime_test.cpp)
    target_link_libraries(husk_runtime_test PRIVATE husk)
    target_compile_definitions(husk_runtime_test PRIVATE HUSK_TEST_KERNEL_DIR="${program_dir}")
    add_dependencies(husk_runtime_test husk_test_programs)
    add_test(NAME runtime COMMAND husk_runtime_test)

    add_executable(husk_embedded_test embedded_test.cpp)
    target_link_libraries(husk_embedded_test PRIVATE husk_test_embedded)
    target_include_directories(husk_embedded_test PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/husk_generated)
    add_test(NAME embedded COMMAND husk_embedded_test)
    set_tests_properties(runtime embedded PROPERTIES LABELS gpu RUN_SERIAL ON)
endif()

# kernel results: the CPU is compared with known values, the GPU with both
if(HUSK_BACKEND_NATIVE)
    set(gpu_tests trivial lifetimes checks indirect streams sharing fault ids arguments groups barriers
        atomics maths fast_maths)
    add_executable(husk_kernel_test kernel_test.cpp)
    if(HUSK_EXT_RT)
        target_sources(husk_kernel_test PRIVATE ray_test.cpp)
        list(APPEND gpu_tests rays)
        if(NOT HUSK_BACKEND_METAL3)
            list(APPEND gpu_tests rays_refused)
        endif()
    endif()
    target_link_libraries(husk_kernel_test PRIVATE husk_test_embedded)
    target_include_directories(husk_kernel_test PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/husk_generated)

    add_executable(husk_test_c_api c_api_programs_test.c)
    target_link_libraries(husk_test_c_api PRIVATE husk)
    add_dependencies(husk_test_c_api husk_test_programs)
    add_test(NAME c_api_cpu COMMAND husk_test_c_api cpu ${program_dir})

    add_test(NAME kernels_cpu COMMAND husk_kernel_test cpu)
    add_test(NAME kernels_cpu_validated COMMAND husk_kernel_test cpu)
    set_tests_properties(kernels_cpu_validated PROPERTIES ENVIRONMENT HUSK_VALIDATE=1)
    if(HUSK_BACKEND_ISPC)
        set(ispc_tests trivial lifetimes indirect streams sharing ids atomics maths fast_maths)
        if(HUSK_RT_EMBREE)
            list(APPEND ispc_tests rays)
        endif()
        add_test(NAME kernels_ispc COMMAND husk_kernel_test ispc ${ispc_tests})
        add_test(NAME ispc_refuses_barriers COMMAND husk_kernel_tool
            ${CMAKE_CURRENT_SOURCE_DIR}/kernels/groups.husk
            --lang ispc --program groups --text -o ${CMAKE_CURRENT_BINARY_DIR}/refused.ispc)
        set_tests_properties(ispc_refuses_barriers PROPERTIES
            PASS_REGULAR_EXPRESSION "groups.husk:[0-9]+: error: __local variables and barriers are not supported")
    endif()
    if(HUSK_BACKEND_METAL OR HUSK_BACKEND_METAL3 OR HUSK_BACKEND_CUDA)
        add_test(NAME c_api_gpu COMMAND husk_test_c_api gpu ${program_dir})
        set_tests_properties(c_api_gpu PROPERTIES
            LABELS gpu RUN_SERIAL ON ENVIRONMENT HUSK_VALIDATE=1)
        # one process per test, to identify hangs and slow compiles
        foreach(name ${gpu_tests})
            add_test(NAME kernels_gpu_${name} COMMAND husk_kernel_test gpu ${name})
            set_tests_properties(kernels_gpu_${name} PROPERTIES
                LABELS gpu RUN_SERIAL ON ENVIRONMENT HUSK_VALIDATE=1)
        endforeach()
        if(HUSK_EXT_RT)   # Metal's shader validation breaks acceleration structures
            set_tests_properties(kernels_gpu_rays PROPERTIES
                ENVIRONMENT "HUSK_VALIDATE=1;MTL_SHADER_VALIDATION=0")
        endif()
    endif()
endif()

# stop tests that hang
get_property(names DIRECTORY PROPERTY TESTS)
set_tests_properties(${names} PROPERTIES TIMEOUT 60)
