cmake_minimum_required(VERSION 3.20)
project(qwen3_asr_engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG -fno-math-errno")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -DNDEBUG --use_fast_math")

add_library(qasr_core STATIC
    src/gguf.cpp
    src/tokenizer.cpp
    src/audio.cpp
    src/text_utils.cpp
    src/mel.cu
    src/kernels.cu
    src/audio_encoder.cu
    src/llm_engine.cu
    src/aligner.cu
    src/pipeline.cpp
)
target_include_directories(qasr_core PUBLIC src third_party ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(qasr_core PUBLIC CUDA::cudart CUDA::cublas CUDA::cublasLt Threads::Threads)
target_compile_options(qasr_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Wno-unused-parameter>
)

add_executable(test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(test_tokenizer PRIVATE qasr_core)

add_executable(test_assemble tests/test_assemble.cpp)
target_link_libraries(test_assemble PRIVATE qasr_core)

add_executable(test_mel_and_aut tests/test_mel_and_aut.cu)
target_link_libraries(test_mel_and_aut PRIVATE qasr_core)

add_executable(test_asr_parity tests/test_asr_parity.cu)
target_link_libraries(test_asr_parity PRIVATE qasr_core)

add_executable(test_aligner_parity tests/test_aligner_parity.cu)
target_link_libraries(test_aligner_parity PRIVATE qasr_core)

add_executable(test_seam tests/test_seam.cpp)
target_link_libraries(test_seam PRIVATE qasr_core)

add_executable(qasr-engine
    src/server.cpp
    src/main.cpp
)
target_link_libraries(qasr-engine PRIVATE qasr_core)
target_compile_options(qasr-engine PRIVATE -Wall -Wextra -Wno-unused-parameter)
