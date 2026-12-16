cmake_minimum_required(VERSION 3.18)
project(PanoramaStitchingHomographyOnly LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(STITCH_ENABLE_CUDA "Build the optional CUDA backend" OFF)
set(STITCH_CUDA_ARCHITECTURES "75" CACHE STRING
    "CUDA GPU architectures to compile for (Colab Tesla T4 uses 75)")
option(STITCH_CUDA_DISABLE_FMAD
    "Disable fused multiply-add in CUDA kernels for V0/V1 numerical comparisons" OFF)

find_package(JPEG REQUIRED)

# -----------------------------------------------------------------------------
# CPU V0: keep this target independent of CUDA so the reference implementation
# remains buildable on machines without the NVIDIA Toolkit or a CUDA GPU.
# -----------------------------------------------------------------------------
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

# -----------------------------------------------------------------------------
# CUDA common layer and V1 backend entry point.
# The CPU-only stubs expose the same C++ API, but do not include CUDA headers
# or link CUDA runtime libraries.
# -----------------------------------------------------------------------------
if(STITCH_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    add_library(stitch_cuda_common STATIC
        cuda_common/src/cuda_runtime.cu
    )
    target_include_directories(stitch_cuda_common PUBLIC
        include
        cuda_common/include
    )
    target_link_libraries(stitch_cuda_common PUBLIC CUDA::cudart)
    set_target_properties(stitch_cuda_common PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CUDA_ARCHITECTURES "${STITCH_CUDA_ARCHITECTURES}"
        POSITION_INDEPENDENT_CODE ON
    )

    add_library(stitch_cuda_v1 STATIC
        cuda_v1/src/cuda_pipeline.cu
        cuda_v1/src/Stage1V1.cu
        cuda_v1/src/Stage2V1.cu
        cuda_v1/src/Stage3V1.cu
        cuda_v1/src/Stage4V1.cu
        cuda_v1/src/Stage4MatchingPolicy.cpp
        cuda_v1/src/Stage5V1.cu
        cuda_v1/src/Stage5HomographyPolicy.cpp
        cuda_v1/src/Stage6V1.cu
        cuda_v1/src/Stage6WarpBlendPolicy.cpp
    )
    target_include_directories(stitch_cuda_v1 PUBLIC
        include
        cuda_common/include
        cuda_v1/include
    )
    # End-to-end V1 orchestration reuses only the agreed CPU helper APIs
    # (resize, validation split, hold-out evaluation, quality gate and JPEG I/O).
    # CUDA image/feature/matching/homography/warp computation stays in .cu files.
    target_link_libraries(stitch_cuda_v1 PUBLIC
        stitching_core
        stitch_cuda_common
        CUDA::cudart
    )
    set_target_properties(stitch_cuda_v1 PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CUDA_ARCHITECTURES "${STITCH_CUDA_ARCHITECTURES}"
        POSITION_INDEPENDENT_CODE ON
    )

    target_compile_definitions(stitch_cuda_common PUBLIC STITCH_ENABLE_CUDA=1)
    target_compile_definitions(stitch_cuda_v1 PUBLIC STITCH_ENABLE_CUDA=1)

    if(STITCH_CUDA_DISABLE_FMAD)
        target_compile_options(stitch_cuda_v1 PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
        )
    endif()
else()
    add_library(stitch_cuda_common STATIC
        cuda_common/src/cuda_runtime_stub.cpp
    )
    target_include_directories(stitch_cuda_common PUBLIC include)

    add_library(stitch_cuda_v1 STATIC
        cuda_v1/src/cuda_pipeline_stub.cpp
        cuda_v1/src/Stage4MatchingPolicy.cpp
        cuda_v1/src/Stage5HomographyPolicy.cpp
        cuda_v1/src/Stage6WarpBlendPolicy.cpp
    )
    target_include_directories(stitch_cuda_v1 PUBLIC include cuda_v1/include)
    target_link_libraries(stitch_cuda_v1 PUBLIC stitch_cuda_common)
endif()

# The executable owns dispatch only. The numerical CPU implementation stays in
# stitching_core; CUDA V1 is isolated behind the stable stitch_cuda_v1 API.
add_executable(panorama_stitcher src/main.cpp)
target_link_libraries(panorama_stitcher PRIVATE
    stitching_core
    stitch_cuda_v1
)

if(MSVC)
    target_compile_options(stitching_core PRIVATE /W4)
    target_compile_options(panorama_stitcher PRIVATE /W4)
else()
    target_compile_options(stitching_core PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(panorama_stitcher PRIVATE -Wall -Wextra -Wpedantic)
endif()

# CUDA is deliberately not required by CPU V0 regression tests. There is no
# separate CUDA smoke-test executable; --version 1 is the user-facing entry point.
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

    add_executable(test_matching
        tests/test_matching.cpp
        src/matching.cpp
        cuda_v1/src/Stage4MatchingPolicy.cpp)
    target_include_directories(test_matching PRIVATE include cuda_v1/include)
    add_test(NAME descriptor_matching_filters COMMAND test_matching)

    add_executable(test_validation_split
        tests/test_validation_split.cpp src/validation_split.cpp)
    target_include_directories(test_validation_split PRIVATE include)
    add_test(NAME spatial_homography_validation_split COMMAND test_validation_split)

    add_executable(test_quality_gate tests/test_quality_gate.cpp src/quality.cpp)
    target_include_directories(test_quality_gate PRIVATE include)
    add_test(NAME homography_quality_gate COMMAND test_quality_gate)

    add_executable(test_stage5_homography_policy
        tests/test_stage5_homography_policy.cpp
        cuda_v1/src/Stage5HomographyPolicy.cpp)
    target_include_directories(test_stage5_homography_policy PRIVATE include cuda_v1/include)
    add_test(NAME cuda_v1_stage5_homography_host_policy COMMAND test_stage5_homography_policy)

    add_executable(test_stage6_warp_blend_policy
        tests/test_stage6_warp_blend_policy.cpp
        cuda_v1/src/Stage6WarpBlendPolicy.cpp)
    target_include_directories(test_stage6_warp_blend_policy PRIVATE include cuda_v1/include)
    add_test(NAME cuda_v1_stage6_warp_blend_host_policy COMMAND test_stage6_warp_blend_policy)

    add_executable(test_homography_validation
        tests/test_homography_validation.cpp src/homography.cpp)
    target_include_directories(test_homography_validation PRIVATE include)
    add_test(NAME independent_homography_validation COMMAND test_homography_validation)

    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME command_line_interface
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cli.py $<TARGET_FILE:panorama_stitcher>)
        if(STITCH_ENABLE_CUDA)
            set_tests_properties(command_line_interface PROPERTIES
                ENVIRONMENT "STITCH_TEST_CUDA_ENABLED=1")
        endif()
        add_test(NAME synthetic_pair_generation
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_synthetic_pair_generation.py)
    endif()
endif()
