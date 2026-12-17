cmake_minimum_required(VERSION 3.24)
project(MCSim LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

option(MCSIM_USE_FP64 "Compile simulation physics with FP64 instead of FP32" OFF)
option(MCSIM_BUILD_WORLD "Build Mode 2 Full-World CUDA-Port (mccuda)" ON)
option(MCSIM_BUILD_TESTS "Build physics & CUDA parity test suite" ON)
option(MCSIM_BUILD_BENCHMARK "Build CUDA throughput benchmark" ON)

# Mode 1: Minimal PvP Arena Engine (mcsim_cuda)
add_library(mcsim_cuda SHARED src/mcsim_cuda.cu)
target_include_directories(mcsim_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(mcsim_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3>
)
if(MCSIM_USE_FP64)
    target_compile_definitions(mcsim_cuda PUBLIC MCSIM_USE_FP64)
endif()

if(MCSIM_BUILD_TESTS)
    add_executable(mcsim_test_physics tests/test_physics.cu)
    target_link_libraries(mcsim_test_physics PRIVATE mcsim_cuda)
    target_compile_options(mcsim_test_physics PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3>
    )
    enable_testing()
    add_test(NAME physics_and_cuda_parity COMMAND mcsim_test_physics)
endif()

if(MCSIM_BUILD_BENCHMARK)
    add_executable(mcsim_benchmark src/benchmark.cu)
    target_link_libraries(mcsim_benchmark PRIVATE mcsim_cuda)
    target_compile_options(mcsim_benchmark PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3>
    )
endif()

# Mode 2: Full-World CUDA-Port Engine (mccuda)
if(MCSIM_BUILD_WORLD)
    add_library(mccuda SHARED
        src/world/generated_registries.cpp
        src/world/worldgen_noiserouter.cu
        src/world/mccuda.cu
    )
    target_include_directories(mccuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(mccuda PRIVATE MCCUDA_BUILD_DLL)
    target_compile_options(mccuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
    )
    set_source_files_properties(src/world/mccuda.cu PROPERTIES COMPILE_OPTIONS "--use_fast_math")
    set_source_files_properties(src/world/worldgen_noiserouter.cu PROPERTIES COMPILE_OPTIONS "-O2")

    if(MCSIM_BUILD_TESTS)
        add_executable(mccuda_test tests/test_world.cu)
        target_link_libraries(mccuda_test PRIVATE mccuda)
        target_compile_options(mccuda_test PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
        )
        add_test(NAME world_cuda_port COMMAND mccuda_test)
    endif()

    if(MCSIM_BUILD_BENCHMARK)
        add_executable(mccuda_bench src/world/benchmark_world.cu)
        target_link_libraries(mccuda_bench PRIVATE mccuda)
        target_compile_options(mccuda_bench PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
        )
    endif()
endif()
