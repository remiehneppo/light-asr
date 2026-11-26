cmake_minimum_required(VERSION 3.16)
project(light_asr_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(LIGHT_ASR_BACKEND "ONNX_HOST" CACHE STRING "Inference backend: ONNX_HOST | RKNN_RV1106 | MOCK")
option(BUILD_TESTING "Build C++ unit tests" ON)

add_library(light_asr_core STATIC
    src/dsp_frontend.cpp
    src/vad_gate.cpp
    src/ctc_decoder.cpp
    src/itn_vi.cpp
    src/npu_engine.cpp
)

target_include_directories(light_asr_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm|armv7")
    target_compile_options(light_asr_core PRIVATE -O3 -mfpu=neon -mfloat-abi=hard)
else()
    target_compile_options(light_asr_core PRIVATE -O3 -Wall -Wextra)
endif()

if(LIGHT_ASR_BACKEND STREQUAL "RKNN_RV1106")
    target_compile_definitions(light_asr_core PUBLIC LIGHT_ASR_USE_RKNN=1)
    # Link librknnrt from Luckfox / Rockchip SDK when cross-compiling
    find_library(RKNNRT_LIB rknnrt HINTS ${RKNN_SDK_DIR}/lib)
    if(RKNNRT_LIB)
        target_link_libraries(light_asr_core PUBLIC ${RKNNRT_LIB})
    endif()
elseif(LIGHT_ASR_BACKEND STREQUAL "ONNX_HOST")
    find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h HINTS ${ONNXRUNTIME_DIR}/include /usr/include/onnxruntime)
    find_library(ORT_LIB onnxruntime HINTS ${ONNXRUNTIME_DIR}/lib /usr/lib)
    if(ORT_INCLUDE_DIR AND ORT_LIB)
        target_compile_definitions(light_asr_core PUBLIC LIGHT_ASR_USE_ORT=1)
        target_include_directories(light_asr_core PUBLIC ${ORT_INCLUDE_DIR})
        target_link_libraries(light_asr_core PUBLIC ${ORT_LIB})
    else()
        message(STATUS "ONNX Runtime C++ headers/lib not found; building with built-in MockHostEngine fallback.")
    endif()
endif()

add_executable(light_asr_cli src/main_cli.cpp)
target_link_libraries(light_asr_cli PRIVATE light_asr_core)

if(BUILD_TESTING)
    enable_testing()
    add_executable(test_cpp_pipeline tests/test_cpp_pipeline.cpp)
    target_link_libraries(test_cpp_pipeline PRIVATE light_asr_core)
    add_test(NAME test_cpp_pipeline COMMAND test_cpp_pipeline)
endif()
