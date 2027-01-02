cmake_minimum_required(VERSION 3.24)
project(ECHO VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---------------------------------------------------------------------------
# Backend Selection
# ---------------------------------------------------------------------------
set(ECHO_BACKEND "OPENMP" CACHE STRING "Execution backend: OPENMP, THREADS, SERIAL, CUDA, HIP, SYCL, SYCL_METAL")
set_property(CACHE ECHO_BACKEND PROPERTY STRINGS OPENMP THREADS SERIAL CUDA HIP SYCL SYCL_METAL)

option(ECHO_USE_FP64_SOLVER "Use FP64 in 1D hydrostatic reference & vertical tridiagonal solver (disable on Metal GPUs without FP64)" ON)
option(ECHO_USE_BF16_STORAGE "Store P3 hydrometeors, eddy viscosity, radiative heating, and slow tendencies in 2-byte BFloat16 (compute remains FP32/FP64)" OFF)
option(ECHO_USE_CUDA_GRAPH "Capture RK3 dynamics macro-steps into native CUDA Graphs on CUDA backend" ON)
option(ECHO_ENABLE_MPI "Enable 2D GPU-aware MPI domain decomposition for multi-GPU scaling" OFF)
option(ECHO_BUILD_TESTS "Build ECHO unit tests and idealized atmospheric benchmarks" ON)
option(ECHO_ENABLE_NETCDF "Enable NetCDF4 output if NetCDF-C is installed" ON)
option(ECHO_FORCE_GPU_LAYOUT "Force GPU LayoutLeft views and GPU MDRange tile policies on host backends" OFF)

if(ECHO_BACKEND STREQUAL "OPENMP")
    include(cmake/AppleOpenMP.cmake)
    set(Kokkos_ENABLE_OPENMP ON CACHE BOOL "" FORCE)
    set(Kokkos_ENABLE_SERIAL ON CACHE BOOL "" FORCE)
elseif(ECHO_BACKEND STREQUAL "THREADS")
    set(Kokkos_ENABLE_THREADS ON CACHE BOOL "" FORCE)
    set(Kokkos_ENABLE_SERIAL ON CACHE BOOL "" FORCE)
elseif(ECHO_BACKEND STREQUAL "SERIAL")
    set(Kokkos_ENABLE_SERIAL ON CACHE BOOL "" FORCE)
elseif(ECHO_BACKEND STREQUAL "CUDA")
    set(Kokkos_ENABLE_CUDA ON CACHE BOOL "" FORCE)
    set(Kokkos_ENABLE_SERIAL ON CACHE BOOL "" FORCE)
    set(Kokkos_ENABLE_CUDA_CONSTEXPR ON CACHE BOOL "" FORCE)
elseif(ECHO_BACKEND STREQUAL "HIP")
    set(Kokkos_ENABLE_HIP ON CACHE BOOL "" FORCE)
elseif(ECHO_BACKEND STREQUAL "SYCL")
    set(Kokkos_ENABLE_SYCL ON CACHE BOOL "" FORCE)
elseif(ECHO_BACKEND STREQUAL "SYCL_METAL")
    set(Kokkos_ENABLE_SYCL ON CACHE BOOL "" FORCE)
    set(ECHO_USE_FP64_SOLVER OFF CACHE BOOL "" FORCE)
    add_compile_options(--acpp-targets=generic)
    add_link_options(--acpp-targets=generic)
else()
    message(FATAL_ERROR "Unsupported ECHO_BACKEND='${ECHO_BACKEND}'")
endif()

# ---------------------------------------------------------------------------
# Kokkos Dependency
# ---------------------------------------------------------------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/kokkos/CMakeLists.txt")
    message(STATUS "ECHO: Using vendored Kokkos at third_party/kokkos")
    set(Kokkos_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
    set(Kokkos_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
    add_subdirectory(third_party/kokkos)
else()
    find_package(Kokkos REQUIRED)
endif()

# ---------------------------------------------------------------------------
# Optional NetCDF-C Dependency
# ---------------------------------------------------------------------------
set(ECHO_HAS_NETCDF OFF)
if(ECHO_ENABLE_NETCDF)
    find_path(NETCDF_INCLUDE_DIR netcdf.h HINTS /opt/homebrew/opt/netcdf/include /usr/local/opt/netcdf/include)
    find_library(NETCDF_LIBRARY netcdf HINTS /opt/homebrew/opt/netcdf/lib /usr/local/opt/netcdf/lib)
    if(NETCDF_INCLUDE_DIR AND NETCDF_LIBRARY)
        set(ECHO_HAS_NETCDF ON)
        message(STATUS "ECHO: Found NetCDF-C (${NETCDF_LIBRARY})")
    else()
        message(STATUS "ECHO: NetCDF-C not found; falling back to binary/CSV diagnostics output")
    endif()
endif()

# ---------------------------------------------------------------------------
# ECHO Core Library
# ---------------------------------------------------------------------------
add_library(echo_core STATIC
    src/core/config.cpp
    src/core/grid.cpp
    src/core/mpi_halo.cpp
    src/core/reference_state.cpp
    src/dynamics/dycore.cpp
    src/dynamics/ffsl/ffsl_2d.cpp
    src/dynamics/ffsl/ffsl_3d.cpp
    src/dynamics/ffsl/ffsl_3d_setup.cpp
    src/dynamics/ffsl/ffsl_3d_diffusion.cpp
    src/dynamics/ffsl/ffsl_3d_advection.cpp
    src/dynamics/ffsl/ffsl_3d_implicit.cpp
    src/dynamics/ffsl/ffsl_3d_physics.cpp
    src/dynamics/ffsl/ffsl_3d_boundaries.cpp
    src/dynamics/ffsl/ffsl_helmholtz_3d.cpp
    src/dynamics/ffsl/ffsl_hazards.cpp
    src/dynamics/ffsl/ffsl_da.cpp
    src/physics/microphysics/p3.cpp
    src/physics/turbulence/smagorinsky.cpp
    src/physics/turbulence/pbl_tke.cpp
    src/physics/surface/surface_layer.cpp
    src/physics/radiation/radiation.cpp
    src/ensemble/stochastic.cpp
    src/ensemble/diagnostics.cpp
    src/ensemble/letkf.cpp
    src/io/snapshot_writer.cpp
    src/io/real_case_io.cpp
    src/io/lbc_streamer.cpp
    src/io/forecast_writer.cpp
    src/io/obs_io_and_oi.cpp
    src/io/var3d_background.cpp
    src/io/var3d_obs_ops.cpp
    src/io/var3d_solver.cpp
    src/io/radar_da.cpp
    src/io/radar_lh_iau.cpp
    src/io/dual_res_envar.cpp
    src/io/coarse_ensemble_stepper.cpp
    src/io/cloud_soil_da.cpp
)

target_include_directories(echo_core
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_link_libraries(echo_core PUBLIC Kokkos::kokkos)

if(ECHO_USE_FP64_SOLVER)
    target_compile_definitions(echo_core PUBLIC ECHO_USE_FP64_SOLVER=1)
else()
    target_compile_definitions(echo_core PUBLIC ECHO_USE_FP64_SOLVER=0)
endif()

if(ECHO_USE_BF16_STORAGE)
    target_compile_definitions(echo_core PUBLIC ECHO_USE_BF16_STORAGE=1)
else()
    target_compile_definitions(echo_core PUBLIC ECHO_USE_BF16_STORAGE=0)
endif()

if(ECHO_USE_CUDA_GRAPH)
    target_compile_definitions(echo_core PUBLIC ECHO_USE_CUDA_GRAPH=1)
else()
    target_compile_definitions(echo_core PUBLIC ECHO_USE_CUDA_GRAPH=0)
endif()

if(ECHO_FORCE_GPU_LAYOUT)
    target_compile_definitions(echo_core PUBLIC ECHO_FORCE_GPU_LAYOUT=1)
endif()

if(ECHO_ENABLE_MPI)
    find_package(MPI REQUIRED COMPONENTS CXX)
    target_compile_definitions(echo_core PUBLIC ECHO_ENABLE_MPI=1)
    target_link_libraries(echo_core PUBLIC MPI::MPI_CXX)
    message(STATUS "ECHO: Enabled GPU-Aware MPI 2D Domain Decomposition")
else()
    target_compile_definitions(echo_core PUBLIC ECHO_ENABLE_MPI=0)
endif()

if(ECHO_HAS_NETCDF)
    target_compile_definitions(echo_core PUBLIC ECHO_HAS_NETCDF=1)
    target_include_directories(echo_core SYSTEM PUBLIC "${NETCDF_INCLUDE_DIR}")
    target_link_libraries(echo_core PUBLIC "${NETCDF_LIBRARY}")
else()
    target_compile_definitions(echo_core PUBLIC ECHO_HAS_NETCDF=0)
endif()

# Strict compiler warning & optimization flags across all targets
set(ECHO_WARNING_FLAGS
    -Wall
    -Wextra
    -Wpedantic
    -Wunused
    -Wunused-parameter
    -Wunused-variable
    -Wunused-function
    -Wunused-value
    -Wsign-compare
    -Wmissing-field-initializers
    -Woverloaded-virtual
)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    list(APPEND ECHO_WARNING_FLAGS -Wunused-lambda-capture)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(echo_core PRIVATE ${ECHO_WARNING_FLAGS})
    if(NOT CMAKE_CXX_COMPILER MATCHES "nvcc_wrapper" AND NOT ECHO_BACKEND STREQUAL "CUDA")
        target_compile_options(echo_core PRIVATE $<$<CONFIG:Release>:-O3 -fno-math-errno>)
    endif()
    if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64")
        target_compile_options(echo_core PRIVATE $<$<CONFIG:Release>:-mcpu=native>)
    endif()
endif()

# ---------------------------------------------------------------------------
# ECHO CLI Executable
# ---------------------------------------------------------------------------
add_executable(echo
    src/main.cpp
    src/cli/real_case_helpers.cpp
    src/cli/run_real_case_ffsl.cpp
    src/cli/run_real_case_rk3.cpp
)
target_link_libraries(echo PRIVATE echo_core)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(echo PRIVATE ${ECHO_WARNING_FLAGS})
endif()

# ---------------------------------------------------------------------------
# Unit Tests & Idealized Atmospheric Benchmarks
# ---------------------------------------------------------------------------
if(ECHO_BUILD_TESTS)
    enable_testing()

    function(echo_add_test_warnings target_name)
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
            target_compile_options(${target_name} PRIVATE ${ECHO_WARNING_FLAGS})
        endif()
    endfunction()

    add_executable(test_core tests/unit/test_core.cpp)
    target_link_libraries(test_core PRIVATE echo_core)
    echo_add_test_warnings(test_core)
    add_test(NAME unit_core COMMAND test_core)

    add_executable(test_config tests/unit/test_config.cpp)
    target_link_libraries(test_config PRIVATE echo_core)
    echo_add_test_warnings(test_config)
    add_test(NAME unit_config COMMAND test_config WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

    add_executable(test_physics_invariants
        tests/unit/test_physics_invariants.cpp
        tests/unit/test_physics_pbl_micro.cpp
        tests/unit/test_physics_rad_clouds.cpp
    )
    target_link_libraries(test_physics_invariants PRIVATE echo_core)
    echo_add_test_warnings(test_physics_invariants)
    add_test(NAME unit_physics_invariants COMMAND test_physics_invariants)

    add_executable(test_surface_v5
        tests/unit/test_surface_v5.cpp
        tests/unit/test_surface_v5_extended.cpp
    )
    target_link_libraries(test_surface_v5 PRIVATE echo_core)
    echo_add_test_warnings(test_surface_v5)
    add_test(NAME unit_surface_v5 COMMAND test_surface_v5)

    add_executable(test_v5_integration tests/unit/test_v5_integration.cpp)
    target_link_libraries(test_v5_integration PRIVATE echo_core)
    echo_add_test_warnings(test_v5_integration)
    add_test(NAME unit_v5_integration COMMAND test_v5_integration)

    add_executable(test_satellite_ops tests/unit/test_satellite_ops.cpp)
    target_link_libraries(test_satellite_ops PRIVATE echo_core)
    echo_add_test_warnings(test_satellite_ops)
    add_test(NAME unit_satellite_ops COMMAND test_satellite_ops)

    add_executable(test_dual_res_envar
        tests/unit/test_dual_res_envar.cpp
        tests/unit/test_dual_res_envar_extended.cpp
    )
    target_link_libraries(test_dual_res_envar PRIVATE echo_core)
    echo_add_test_warnings(test_dual_res_envar)
    add_test(NAME unit_dual_res_envar COMMAND test_dual_res_envar)

    add_executable(test_universal_physics_laws tests/unit/test_universal_physics_laws.cpp)
    target_link_libraries(test_universal_physics_laws PRIVATE echo_core)
    echo_add_test_warnings(test_universal_physics_laws)
    add_test(NAME unit_universal_physics_laws COMMAND test_universal_physics_laws)

    add_executable(test_envar_math_invariants tests/unit/test_envar_math_invariants.cpp)
    target_link_libraries(test_envar_math_invariants PRIVATE echo_core)
    echo_add_test_warnings(test_envar_math_invariants)
    add_test(NAME unit_envar_math_invariants COMMAND test_envar_math_invariants)

    add_executable(test_micro_da_and_diag_laws tests/unit/test_micro_da_and_diag_laws.cpp)
    target_link_libraries(test_micro_da_and_diag_laws PRIVATE echo_core)
    echo_add_test_warnings(test_micro_da_and_diag_laws)
    add_test(NAME unit_micro_da_and_diag_laws COMMAND test_micro_da_and_diag_laws)

    add_executable(test_dynamics_analytic_balance tests/unit/test_dynamics_analytic_balance.cpp)
    target_link_libraries(test_dynamics_analytic_balance PRIVATE echo_core)
    echo_add_test_warnings(test_dynamics_analytic_balance)
    add_test(NAME unit_dynamics_analytic_balance COMMAND test_dynamics_analytic_balance)

    add_executable(bench_schar tests/benchmarks/bench_schar.cpp)
    target_link_libraries(bench_schar PRIVATE echo_core)
    echo_add_test_warnings(bench_schar)
    add_test(NAME benchmark_schar_mountain COMMAND bench_schar)

    add_executable(bench_straka tests/benchmarks/bench_straka.cpp)
    target_link_libraries(bench_straka PRIVATE echo_core)
    echo_add_test_warnings(bench_straka)
    add_test(NAME benchmark_straka_density_current COMMAND bench_straka)

    add_executable(bench_moist_bubble tests/benchmarks/bench_moist_bubble.cpp)
    target_link_libraries(bench_moist_bubble PRIVATE echo_core)
    echo_add_test_warnings(bench_moist_bubble)
    add_test(NAME benchmark_bryan_fritsch_moist_bubble COMMAND bench_moist_bubble)

    add_executable(bench_perf tests/benchmarks/bench_perf.cpp)
    target_link_libraries(bench_perf PRIVATE echo_core)
    echo_add_test_warnings(bench_perf)
    add_test(NAME benchmark_ensemble_throughput COMMAND bench_perf)

    add_executable(bench_lake_effect tests/benchmarks/bench_lake_effect.cpp)
    target_link_libraries(bench_lake_effect PRIVATE echo_core)
    echo_add_test_warnings(bench_lake_effect)
    add_test(NAME benchmark_lake_effect_snow COMMAND bench_lake_effect)

    add_executable(bench_supercell tests/benchmarks/bench_supercell.cpp)
    target_link_libraries(bench_supercell PRIVATE echo_core)
    echo_add_test_warnings(bench_supercell)
    add_test(NAME benchmark_weisman_klemp_supercell COMMAND bench_supercell)

    add_executable(bench_letkf tests/benchmarks/bench_letkf.cpp)
    target_link_libraries(bench_letkf PRIVATE echo_core)
    echo_add_test_warnings(bench_letkf)
    add_test(NAME benchmark_letkf_twin_experiment COMMAND bench_letkf)

    add_executable(test_real_case_io
        tests/benchmarks/test_real_case_io.cpp
        tests/benchmarks/test_real_case_io_var3d.cpp
        tests/benchmarks/test_real_case_io_radar_varbc.cpp
        tests/benchmarks/test_real_case_io_multiscale.cpp
    )
    target_link_libraries(test_real_case_io PRIVATE echo_core)
    echo_add_test_warnings(test_real_case_io)
    add_test(NAME integration_real_case_io COMMAND test_real_case_io)

    add_executable(bench_hazards tests/benchmarks/bench_hazards.cpp)
    target_link_libraries(bench_hazards PRIVATE echo_core)
    echo_add_test_warnings(bench_hazards)
    add_test(NAME benchmark_severe_winter_hazards COMMAND bench_hazards)

    add_executable(bench_advanced tests/benchmarks/bench_advanced_features.cpp)
    target_link_libraries(bench_advanced PRIVATE echo_core)
    echo_add_test_warnings(bench_advanced)
    add_test(NAME benchmark_advanced_features COMMAND bench_advanced)

    add_executable(bench_ffsl_2d tests/benchmarks/bench_ffsl_2d.cpp)
    target_link_libraries(bench_ffsl_2d PRIVATE echo_core)
    echo_add_test_warnings(bench_ffsl_2d)
    add_test(NAME benchmark_ffsl_2d_crucible COMMAND bench_ffsl_2d)

    add_executable(bench_ffsl_3d
        tests/benchmarks/bench_ffsl_3d.cpp
        tests/benchmarks/bench_ffsl_3d_stress.cpp
    )
    target_link_libraries(bench_ffsl_3d PRIVATE echo_core)
    echo_add_test_warnings(bench_ffsl_3d)
    add_test(NAME benchmark_ffsl_3d_crucible COMMAND bench_ffsl_3d)

    add_executable(bench_ffsl_gate2 tests/benchmarks/bench_ffsl_gate2.cpp)
    target_link_libraries(bench_ffsl_gate2 PRIVATE echo_core)
    echo_add_test_warnings(bench_ffsl_gate2)
    add_test(NAME benchmark_ffsl_gate2_hazards_da COMMAND bench_ffsl_gate2)

    add_executable(test_ffsl_e2e tests/benchmarks/test_ffsl_e2e.cpp)
    target_link_libraries(test_ffsl_e2e PRIVATE echo_core)
    echo_add_test_warnings(test_ffsl_e2e)
    add_test(NAME integration_ffsl_e2e COMMAND test_ffsl_e2e WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

    add_executable(bench_ffsl_parity tests/benchmarks/bench_ffsl_parity.cpp)
    target_link_libraries(bench_ffsl_parity PRIVATE echo_core)
    echo_add_test_warnings(bench_ffsl_parity)
    add_test(NAME benchmark_ffsl_parity COMMAND bench_ffsl_parity)
endif()
