cmake_minimum_required(VERSION 3.5)

# MagFEM3D and its tests live in solver3d/. Its CAD models (STEP, STL) go through
# tools/voxelizer, which needs Open CASCADE. With vcpkg, the manifest feature
# must be chosen before project().
option(OMFDM_BUILD_3D "Build the 3D solver MagFEM3D (solver3d/)" OFF)
option(OMFDM_BUILD_VOXELIZER "With OMFDM_BUILD_3D: read CAD models (needs Open CASCADE 7.6+)" ON)
if(OMFDM_BUILD_3D AND OMFDM_BUILD_VOXELIZER)
    list(APPEND VCPKG_MANIFEST_FEATURES "3d")
endif()

project(MagFDMsolver VERSION 2.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(CTest)

# An installed program finds shared libraries in lib/ beside it (the release
# packages) or in the lib/ next to its bin/.
if(APPLE)
    set(CMAKE_INSTALL_RPATH "@loader_path/lib;@loader_path/../lib")
elseif(UNIX)
    set(CMAKE_INSTALL_RPATH "$ORIGIN/lib;$ORIGIN/../lib")
endif()

add_executable(MagFDMsolver MagFDMsolver.cpp)
add_library(omfdm_core STATIC
    MagneticFieldAnalyzer.cpp
    MagneticFieldAnalyzer_nonlinear.cpp
    MagneticFieldAnalyzer_nonlinear_newton.cpp
    MagneticFieldAnalyzer_stencil.cpp
    MagneticFieldAnalyzer_tangent.cpp
    MagneticFieldAnalyzer_dd.cpp
    MagneticFieldAnalyzer_ironloss.cpp
    MagneticFieldAnalyzer.h
    IronLoss.h
    AsyncWriter.cpp
    AsyncWriter.h
    FemMesh.cpp
    FemMesh.h
    FemEngine.cpp
    FemEngine.h
    FemConstants.h
    tinyexpr/tinyexpr.cpp
    tinyexpr/tinyexpr.h
)
target_compile_definitions(MagFDMsolver PRIVATE
    OPENMAGFDM_VERSION_STRING="${PROJECT_VERSION}"
)

include(GNUInstallDirs)
install(TARGETS MagFDMsolver
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)


if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# GCC and Clang. Visual C++ keeps CMake's flags: without their /MD a program gets a
# C++ runtime of its own beside that of its libraries.
# "native" is for a program that runs where it was built. The release packages
# name a processor instead, or the program would end with an illegal instruction
# on a computer with an older one.
set(OMFDM_ARCH_FLAGS "-march=native" CACHE STRING "Processor options for GCC and Clang")
if(NOT MSVC)
    set(CMAKE_CXX_FLAGS_DEBUG "-g -O0 -Wall -Wextra")
    set(CMAKE_CXX_FLAGS_RELEASE "-O3 ${OMFDM_ARCH_FLAGS} -DNDEBUG")
endif()

# MSVC-specific optimization flags
# Background: MSVC Release defaults do NOT enable AVX2, while GCC -march=native does.
# AMGCL's AMG smoother and CG inner-product loops are heavily SIMD-friendly, so
# leaving AVX2 off makes the Windows binary ~30x slower than the Linux binary on
# the same hardware. Profiling confirmed amgs alone accounts for 50% of step time
# on Windows vs 30% on Linux.
# Requires CPU with AVX2 (Intel Haswell 2013+, AMD Excavator 2015+, Zen 2017+).
if(MSVC)
    target_compile_options(omfdm_core PUBLIC
        /utf-8
        $<$<CONFIG:Release>:/O2;/arch:AVX2;/fp:fast>
        $<$<CONFIG:RelWithDebInfo>:/O2;/arch:AVX2;/fp:fast>
    )
endif()

# ライブラリを探す
find_package(Eigen3 REQUIRED NO_MODULE)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(yaml-cpp REQUIRED)

# libtiff is needed by the TIFF result writer.
# We could rely on the libtiff that OpenCV's imgcodecs pulls in, but the
# OpenCV public API does not expose the floating-point predictor knob, which
# is what makes deflate compression actually effective on double-precision
# field data. So we link libtiff directly and call TIFFSetField ourselves.
find_package(TIFF REQUIRED)

# OpenMP (optional: single-threaded build if not available)
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    message(STATUS "OpenMP found: ${OpenMP_CXX_VERSION} — parallel build enabled")
else()
    message(STATUS "OpenMP not found — single-threaded build")
endif()

# AMGCL (header-only library)
include_directories(${CMAKE_SOURCE_DIR}/amgcl)
add_definitions(-DAMGCL_NO_BOOST)

# tinyexpr (header-only library)
include_directories(${CMAKE_SOURCE_DIR}/tinyexpr)

# 見つかったライブラリの情報を表示（デバッグ用）
message(STATUS "Eigen3 version: ${Eigen3_VERSION}")
message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV libraries: ${OpenCV_LIBS}")
message(STATUS "yaml-cpp version: ${yaml-cpp_VERSION}")

# ライブラリのリンク
# yaml-cpp::yaml-cpp はモダンCMakeターゲットで、インクルードパスも自動設定される
target_link_libraries(omfdm_core PUBLIC
    Eigen3::Eigen
    ${OpenCV_LIBS}
    yaml-cpp::yaml-cpp
    ${TIFF_LIBRARIES}
    $<$<BOOL:${OpenMP_CXX_FOUND}>:OpenMP::OpenMP_CXX>
)
target_include_directories(omfdm_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/CDT/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/picosha2
    PRIVATE ${TIFF_INCLUDE_DIRS})
target_link_libraries(MagFDMsolver PRIVATE omfdm_core)

if(BUILD_TESTING)
    add_executable(input_snapshot_test tests/input_snapshot_test.cpp)
    target_include_directories(input_snapshot_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(input_snapshot_test PRIVATE yaml-cpp::yaml-cpp)
    add_test(NAME input_snapshot COMMAND input_snapshot_test "${CMAKE_CURRENT_BINARY_DIR}/snapshot-test-artifacts")
endif()

if(BUILD_TESTING)
    find_package(Python3 COMPONENTS Interpreter)
    set(OMFDM_PIL_STATUS 1)
    if(Python3_Interpreter_FOUND)
        execute_process(COMMAND ${Python3_EXECUTABLE} -c "import PIL"
                        RESULT_VARIABLE OMFDM_PIL_STATUS OUTPUT_QUIET ERROR_QUIET)
    endif()
    if(OMFDM_PIL_STATUS EQUAL 0)
        add_test(NAME fdm_checksum
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/fdm_checksum.py
                    $<TARGET_FILE:MagFDMsolver>
                    ${CMAKE_CURRENT_BINARY_DIR}/fdm_checksum_artifacts)
    else()
        message(STATUS "fdm_checksum test not registered: it needs Python 3 with Pillow")
    endif()
endif()

# v1.6 domain-decomposition wall-time benchmark (reuses the analyzer as patch solvers)
add_executable(dd_bench dd_bench.cpp)
target_link_libraries(dd_bench PRIVATE omfdm_core)

if(BUILD_TESTING)
    add_executable(amperian_force_test tests/amperian_force_test.cpp)
    target_link_libraries(amperian_force_test PRIVATE omfdm_core)
    add_test(NAME amperian_force COMMAND amperian_force_test
        ${CMAKE_CURRENT_BINARY_DIR}/amperian_force_fixture)
    add_executable(contact_force_test tests/contact_force_test.cpp)
    target_link_libraries(contact_force_test PRIVATE omfdm_core)
    add_test(NAME contact_force COMMAND contact_force_test
        ${CMAKE_CURRENT_BINARY_DIR}/contact_force_fixture)
    add_executable(chunk_threads_test tests/chunk_threads_test.cpp)
    target_link_libraries(chunk_threads_test PRIVATE omfdm_core)
    add_test(NAME chunk_threads COMMAND chunk_threads_test
        ${CMAKE_CURRENT_BINARY_DIR}/chunk_threads_fixture)
    add_executable(solver_numerics_test tests/solver_numerics_test.cpp)
    target_link_libraries(solver_numerics_test PRIVATE omfdm_core)
    add_test(NAME solver_numerics COMMAND solver_numerics_test
        ${CMAKE_CURRENT_BINARY_DIR}/solver_numerics_fixture)
    add_executable(magnet_motion_test tests/magnet_motion_test.cpp)
    target_link_libraries(magnet_motion_test PRIVATE omfdm_core)
    add_test(NAME magnet_motion COMMAND magnet_motion_test
        ${CMAKE_CURRENT_BINARY_DIR}/magnet_motion_fixture)
    add_executable(iron_loss_test tests/iron_loss_test.cpp)
    target_link_libraries(iron_loss_test PRIVATE omfdm_core)
    foreach(PART signals errors fdm fem)
        add_test(NAME iron_loss_${PART} COMMAND iron_loss_test
            ${CMAKE_CURRENT_BINARY_DIR}/iron_loss_fixture_${PART} ${PART})
    endforeach()
    add_executable(nonlinear_prediction_sweep_test tests/nonlinear_prediction_sweep_test.cpp)
    target_link_libraries(nonlinear_prediction_sweep_test PRIVATE omfdm_core)
    add_test(NAME nonlinear_prediction_sweep COMMAND nonlinear_prediction_sweep_test
        ${CMAKE_CURRENT_BINARY_DIR}/prediction_sweep_fixture)
    add_executable(polar_magnetization_curl_test
        tests/polar_magnetization_curl_test.cpp
        PolarMagnetizationCurl.h
    )
    target_include_directories(polar_magnetization_curl_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
    )
    add_test(
        NAME polar_magnetization_curl
        COMMAND polar_magnetization_curl_test
    )
endif()

if(BUILD_TESTING)
    add_executable(fem_mesh_pipeline_test tests/fem_mesh_pipeline_test.cpp)
    target_include_directories(fem_mesh_pipeline_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(fem_mesh_pipeline_test PRIVATE omfdm_core)
    add_test(NAME fem_mesh_pipeline COMMAND fem_mesh_pipeline_test)

    add_executable(fem_linear_test tests/fem_linear_test.cpp)
    target_include_directories(fem_linear_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(fem_linear_test PRIVATE omfdm_core)
    add_test(NAME fem_linear COMMAND fem_linear_test)

    add_executable(fem_regression_test tests/fem_regression_test.cpp)
    target_include_directories(fem_regression_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(fem_regression_test PRIVATE omfdm_core)
    add_test(NAME fem_regression COMMAND fem_regression_test)

    add_executable(fem_analytic_test tests/fem_analytic_test.cpp)
    target_include_directories(fem_analytic_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(fem_analytic_test PRIVATE omfdm_core)
    add_test(NAME fem_analytic COMMAND fem_analytic_test)

    add_executable(fem_nonlinear_test tests/fem_nonlinear_test.cpp)
    target_include_directories(fem_nonlinear_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(fem_nonlinear_test PRIVATE omfdm_core)
    add_test(NAME fem_nonlinear COMMAND fem_nonlinear_test)

    add_executable(fem_adaptive_test tests/fem_adaptive_test.cpp)
    target_include_directories(fem_adaptive_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(fem_adaptive_test PRIVATE omfdm_core)
    add_test(NAME fem_adaptive COMMAND fem_adaptive_test)

    add_executable(fem_export_compat_test tests/fem_export_compat_test.cpp)
    target_include_directories(fem_export_compat_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(fem_export_compat_test PRIVATE omfdm_core)
    add_test(NAME fem_export_compat COMMAND fem_export_compat_test)

    add_executable(fem_review_fixes_test tests/fem_review_fixes_test.cpp)
    target_include_directories(fem_review_fixes_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(fem_review_fixes_test PRIVATE omfdm_core)
    add_test(NAME fem_review_fixes COMMAND fem_review_fixes_test)

    add_executable(fem_model_test tests/fem_model_test.cpp)
    target_include_directories(fem_model_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(fem_model_test PRIVATE omfdm_core)
    add_test(NAME fem_model COMMAND fem_model_test)
endif()

# --- 3D -------------------------------------------------------------------
# Off by default, as it needs Open CASCADE; the release packages have it.
if(OMFDM_BUILD_3D)
    add_subdirectory(solver3d)
    if(OMFDM_BUILD_VOXELIZER)
        add_subdirectory(tools/voxelizer)
    endif()
    # MagFEM3D reads CAD sections (STEP, STL) through the voxelizer when both are built
    if(TARGET omfdm_voxel_core AND TARGET MagFEM3D)
        cmake_policy(SET CMP0079 NEW)  # link a target made in another directory
        target_link_libraries(MagFEM3D PRIVATE omfdm_voxel_core)
        target_compile_definitions(MagFEM3D PRIVATE OMFDM3D_HAVE_CAD)
        # the CAD route: MagFEM3D on an STL of the test machine (written by solver3d_machine_case), whose torque
        # must equal that of the polygon section
        if(BUILD_TESTING AND TARGET solver3d_machine_case_tests)
            add_test(NAME solver3d_fem3d_cad COMMAND MagFEM3D ${OMFDM3D_CASE_DIR}/cad.yaml --output ${OMFDM3D_CASE_DIR}/cad-out)
            set_tests_properties(solver3d_fem3d_cad PROPERTIES FIXTURES_REQUIRED omfdm3d_case FIXTURES_SETUP omfdm3d_cad)
            add_test(NAME solver3d_fem3d_cad_torque COMMAND solver3d_machine_case_tests --compare
                     ${OMFDM3D_CASE_DIR}/cad-out/Torque/torque.csv ${OMFDM3D_CASE_DIR}/out/Torque/torque.csv 1e-3)
            set_tests_properties(solver3d_fem3d_cad_torque PROPERTIES FIXTURES_REQUIRED "omfdm3d_case;omfdm3d_cad")
        endif()
    endif()
endif()
