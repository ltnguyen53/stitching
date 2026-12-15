cmake_minimum_required(VERSION 3.16)
project(PanoramaStitchingHomographyOnly LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(JPEG REQUIRED)

add_library(stitching_core STATIC
    src/image_io.cpp
    src/resample.cpp
    src/preprocess.cpp
    src/features.cpp
    src/matching.cpp
    src/validation_split.cpp
    src/homography.cpp
    src/blending.cpp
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
    add_test(NAME homography_ransac COMMAND test_homography)

    add_executable(test_warp
        tests/test_warp.cpp src/warp_blend.cpp src/homography.cpp src/blending.cpp)
    target_include_directories(test_warp PRIVATE include src)
    add_test(NAME projective_warp_seam_blending_and_crop COMMAND test_warp)

    add_executable(test_features tests/test_features.cpp src/features.cpp src/matching.cpp)
    target_include_directories(test_features PRIVATE include)
    add_test(NAME multiscale_harris_and_descriptors COMMAND test_features)

    add_executable(test_scale_policy tests/test_scale_policy.cpp)
    target_include_directories(test_scale_policy PRIVATE include)
    add_test(NAME runtime_scale_policy COMMAND test_scale_policy)

    add_executable(test_resample_geometry
        tests/test_resample_geometry.cpp src/resample.cpp src/homography.cpp)
    target_include_directories(test_resample_geometry PRIVATE include)
    add_test(NAME image_resampling_geometry COMMAND test_resample_geometry)

    add_executable(test_matching tests/test_matching.cpp src/matching.cpp)
    target_include_directories(test_matching PRIVATE include)
    add_test(NAME descriptor_matching_filters COMMAND test_matching)

    add_executable(test_validation_split
        tests/test_validation_split.cpp src/validation_split.cpp)
    target_include_directories(test_validation_split PRIVATE include)
    add_test(NAME spatial_homography_validation_split COMMAND test_validation_split)

    add_executable(test_quality_gate tests/test_quality_gate.cpp src/quality.cpp)
    target_include_directories(test_quality_gate PRIVATE include)
    add_test(NAME homography_quality_gate COMMAND test_quality_gate)

    add_executable(test_homography_validation
        tests/test_homography_validation.cpp src/homography.cpp)
    target_include_directories(test_homography_validation PRIVATE include)
    add_test(NAME independent_homography_validation COMMAND test_homography_validation)

    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME command_line_interface
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cli.py $<TARGET_FILE:panorama_stitcher>)
        add_test(NAME synthetic_pair_generation
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_synthetic_pair_generation.py)
    endif()
endif()
