cmake_minimum_required(VERSION 3.18)
project(qwen38_engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 89)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin)

find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)

# This repo targets one specific machine: a Zen 4 CPU next to an sm_89 GPU.
# Every binary below touches the shared Q5_K/Q8_K kernels, so they all need
# the same instruction set. One -Xcompiler per flag, not a comma/space list,
# since nvcc forwards each -Xcompiler argument to the host compiler as its
# own token; a single multi-flag string gets forwarded unsplit and gcc
# rejects it.
set(ZEN4_HOST_FLAGS -march=znver4 -mavx512f -mavx512vnni -mavx512vl -mavx512bw -mf16c)

add_library(qwen38_arch_flags INTERFACE)
target_compile_options(qwen38_arch_flags INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:${ZEN4_HOST_FLAGS}>
)
foreach(flag IN LISTS ZEN4_HOST_FLAGS)
  target_compile_options(qwen38_arch_flags INTERFACE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${flag}>)
endforeach()
target_compile_options(qwen38_arch_flags INTERFACE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-pthread>)
target_link_libraries(qwen38_arch_flags INTERFACE Threads::Threads)
target_include_directories(qwen38_arch_flags INTERFACE ${CMAKE_SOURCE_DIR})

# --- milestones 1-4 (pre-existing CPU/GPU offload benchmarks, kept as-is) ---
add_executable(zen4_bench zen4_sparse_ffn_bench.cpp)
target_link_libraries(zen4_bench PRIVATE qwen38_arch_flags OpenMP::OpenMP_CXX)

add_executable(milestone3_bench milestone3_hybrid_bench.cu)
target_link_libraries(milestone3_bench PRIVATE qwen38_arch_flags)

add_executable(milestone4_pathA milestone4_pathA_bench.cu)
target_link_libraries(milestone4_pathA PRIVATE qwen38_arch_flags)

# --- milestones 5-6 (offline safetensors -> Q5_K repacker tools) ---
add_executable(repack_full_model tools/repack_full_model.cpp)
target_link_libraries(repack_full_model PRIVATE qwen38_arch_flags OpenMP::OpenMP_CXX)

add_executable(verify_layer0 tools/repack_and_verify_layer0.cpp)
target_link_libraries(verify_layer0 PRIVATE qwen38_arch_flags OpenMP::OpenMP_CXX)

add_executable(check_attn_decode tools/check_attn_decode.cu)
target_link_libraries(check_attn_decode PRIVATE qwen38_arch_flags)

add_executable(check_deltanet_conv tools/check_deltanet_conv.cu)
target_link_libraries(check_deltanet_conv PRIVATE qwen38_arch_flags)

add_executable(check_mtp_head tools/check_mtp_head.cu src/gpu/mtp_head.cu)
target_link_libraries(check_mtp_head PRIVATE qwen38_arch_flags OpenMP::OpenMP_CXX)
target_compile_options(check_mtp_head PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)

add_executable(repack_head_and_mtp tools/repack_head_and_mtp.cpp)
target_link_libraries(repack_head_and_mtp PRIVATE qwen38_arch_flags OpenMP::OpenMP_CXX)

# --- milestone 7 (the real engine): driver + CPU workers + GPU kernels ---
add_executable(qwen38_full_bench
  qwen38_full_64layer_bench.cu
  src/cpu/zen4_fused_ffn.cpp
  src/cpu/zen4_threadpool.cpp
  src/gpu/deltanet_48.cu
  src/gpu/full_attn_16.cu
  src/gpu/gate_and_ffn_gpu.cu
  src/gpu/mtp_head.cu
)
target_link_libraries(qwen38_full_bench PRIVATE qwen38_arch_flags OpenMP::OpenMP_CXX)
target_compile_options(qwen38_full_bench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
