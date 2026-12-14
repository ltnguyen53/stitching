# This file declares the library, executable, tests, and C++17 build settings.

cmake_minimum_required(VERSION 3.16)
project(PanoramaStitching LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(JPEG REQUIRED)

# The current implementation is a sequential CPU pipeline; no parallel backend is enabled.
add_library(stitching_core STATIC
    src/image_io.cpp
    src/resample.cpp
    src/preprocess.cpp
    src/features.cpp
    src/matching.cpp
    src/model_selection.cpp
    src/homography.cpp
    src/camera_validation.cpp
    src/local_warp.cpp
    src/parallax_seam.cpp
    src/blending.cpp
    src/horizon.cpp
    src/camera_calibration.cpp
    src/warp_blend.cpp
    src/quality.cpp
    src/pipeline.cpp
)

target_include_directories(stitching_core PUBLIC include)
target_link_libraries(stitching_core PUBLIC JPEG::JPEG)

add_executable(panorama_stitcher src/main.cpp)
target_link_libraries(panorama_stitcher PRIVATE stitching_core)

if(MSVC)
    target_compile_options(stitching_core PRIVATE /W4)
    target_compile_options(panorama_stitcher PRIVATE /W4)
else()
    target_compile_options(stitching_core PRIVATE -Wall -Wextra -Wpedantic -O3)
    target_compile_options(panorama_stitcher PRIVATE -Wall -Wextra -Wpedantic -O3)
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(test_homography tests/test_homography.cpp src/homography.cpp)
    target_include_directories(test_homography PRIVATE include)
    add_test(NAME test_synthetic_homography_estimation COMMAND test_homography)

    add_executable(test_warp
        tests/test_warp.cpp src/warp_blend.cpp src/model_selection.cpp
        src/homography.cpp src/camera_validation.cpp src/parallax_seam.cpp
        src/local_warp.cpp src/blending.cpp src/horizon.cpp src/camera_calibration.cpp)
    target_include_directories(test_warp PRIVATE include)
    add_test(NAME test_spherical_camera_warp COMMAND test_warp)

    add_executable(test_features tests/test_features.cpp src/features.cpp src/matching.cpp)
    target_include_directories(test_features PRIVATE include)
    add_test(NAME test_multiscale_features COMMAND test_features)

    add_executable(test_scale_policy tests/test_scale_policy.cpp)
    target_include_directories(test_scale_policy PRIVATE include)
    add_test(NAME test_scale_policy COMMAND test_scale_policy)

    add_executable(test_resample_geometry
        tests/test_resample_geometry.cpp src/resample.cpp src/homography.cpp)
    target_include_directories(test_resample_geometry PRIVATE include)
    add_test(NAME test_resample_geometry COMMAND test_resample_geometry)

    add_executable(test_matching tests/test_matching.cpp src/matching.cpp)
    target_include_directories(test_matching PRIVATE include)
    add_test(NAME test_bidirectional_matching COMMAND test_matching)

    add_executable(test_model_selection tests/test_model_selection.cpp src/model_selection.cpp)
    target_include_directories(test_model_selection PRIVATE include)
    add_test(NAME test_spatial_validation_split COMMAND test_model_selection)

    add_executable(test_camera_calibration
        tests/test_camera_calibration.cpp src/camera_calibration.cpp)
    target_include_directories(test_camera_calibration PRIVATE include src)
    add_test(NAME test_camera_calibration COMMAND test_camera_calibration)

    add_executable(test_camera_validation
        tests/test_camera_validation.cpp src/camera_validation.cpp)
    target_include_directories(test_camera_validation PRIVATE include)
    add_test(NAME test_camera_validation COMMAND test_camera_validation)

    add_executable(test_quality_gate tests/test_quality_gate.cpp src/quality.cpp)
    target_include_directories(test_quality_gate PRIVATE include)
    add_test(NAME test_quality_gate COMMAND test_quality_gate)

    add_executable(test_parallax_seam tests/test_parallax_seam.cpp src/parallax_seam.cpp)
    target_include_directories(test_parallax_seam PRIVATE include)
    add_test(NAME test_parallax_seam COMMAND test_parallax_seam)

    add_executable(test_local_warp tests/test_local_warp.cpp src/local_warp.cpp)
    target_include_directories(test_local_warp PRIVATE include)
    add_test(NAME test_local_warp COMMAND test_local_warp)

    add_executable(test_model_selection_policy
        tests/test_model_selection_policy.cpp src/model_selection.cpp)
    target_include_directories(test_model_selection_policy PRIVATE include)
    add_test(NAME test_conservative_model_selection COMMAND test_model_selection_policy)

    add_executable(test_homography_validation
        tests/test_homography_validation.cpp src/homography.cpp)
    target_include_directories(test_homography_validation PRIVATE include)
    add_test(NAME test_homography_validation COMMAND test_homography_validation)

    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME test_command_line_interface
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cli.py $<TARGET_FILE:panorama_stitcher>)
        add_test(NAME test_synthetic_pair_overlap
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_synthetic_pair_generation.py)
    endif()
endif()
