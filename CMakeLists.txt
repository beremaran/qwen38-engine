cmake_minimum_required(VERSION 3.18)
project(qwen38_engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 89)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(NOT CMAKE_RUNTIME_OUTPUT_DIRECTORY)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin)
endif()

find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)

# This repo targets one specific machine: a Zen 4 CPU next to an sm_89 GPU.
# Every binary below touches the shared weight/Q8_K kernels, so they all need
# the same instruction set. One -Xcompiler per flag, not a comma/space list,
# since nvcc forwards each -Xcompiler argument to the host compiler as its
# own token; a single multi-flag string gets forwarded unsplit and gcc
# rejects it.
set(ZEN4_HOST_FLAGS -march=znver4 -mavx512f -mavx512vnni -mavx512vl -mavx512bw -mf16c)

set(QUANT "Q5_K" CACHE STRING "Weight quantization format: Q4_K or Q5_K")
set_property(CACHE QUANT PROPERTY STRINGS Q4_K Q5_K)
if(NOT QUANT STREQUAL "Q4_K" AND NOT QUANT STREQUAL "Q5_K")
  message(FATAL_ERROR "Unsupported QUANT=${QUANT}; expected Q4_K or Q5_K")
endif()

add_library(qwen38_arch_flags INTERFACE)
target_compile_definitions(qwen38_arch_flags INTERFACE QWEN38_QUANT_${QUANT})
target_compile_options(qwen38_arch_flags INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:${ZEN4_HOST_FLAGS}>
)
foreach(flag IN LISTS ZEN4_HOST_FLAGS)
  target_compile_options(qwen38_arch_flags INTERFACE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${flag}>)
endforeach()
target_compile_options(qwen38_arch_flags INTERFACE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-pthread>)
target_link_libraries(qwen38_arch_flags INTERFACE Threads::Threads)
target_include_directories(qwen38_arch_flags INTERFACE ${CMAKE_SOURCE_DIR})

# --- offline safetensors -> quantized weights repacker tools ---
add_executable(repack_full_model tools/repack_full_model.cpp)
target_link_libraries(repack_full_model PRIVATE qwen38_arch_flags OpenMP::OpenMP_CXX)

add_executable(verify_layer0 tools/repack_and_verify_layer0.cpp)
target_link_libraries(verify_layer0 PRIVATE qwen38_arch_flags OpenMP::OpenMP_CXX)

add_executable(check_attn_decode tools/check_attn_decode.cu src/kv/kv_cache.cu src/kv/cpu_attention.cpp)
target_link_libraries(check_attn_decode PRIVATE qwen38_arch_flags)

add_executable(check_prefill_gemm tools/check_prefill_gemm.cu)
target_link_libraries(check_prefill_gemm PRIVATE qwen38_arch_flags)

add_executable(check_prefill_attention tools/check_prefill_attention.cu src/prefill/prefill_attention.cu src/kv/kv_cache.cu src/kv/cpu_attention.cpp)
target_link_libraries(check_prefill_attention PRIVATE qwen38_arch_flags)

add_executable(check_deltanet_conv tools/check_deltanet_conv.cu)
target_link_libraries(check_deltanet_conv PRIVATE qwen38_arch_flags)
add_executable(check_deltanet_replay tools/check_deltanet_replay.cu src/gpu/deltanet_48.cu)
target_link_libraries(check_deltanet_replay PRIVATE qwen38_arch_flags)

add_executable(check_cold_stream tools/check_cold_stream.cu src/gpu/gate_and_ffn_gpu.cu)
target_link_libraries(check_cold_stream PRIVATE qwen38_arch_flags)

add_executable(check_warp_dot tools/check_warp_dot.cu)
target_link_libraries(check_warp_dot PRIVATE qwen38_arch_flags)
add_executable(check_mtp_head tools/check_mtp_head.cu src/gpu/mtp_head.cu src/gpu/gate_and_ffn_gpu.cu src/kv/kv_cache.cu src/kv/cpu_attention.cpp)
target_link_libraries(check_mtp_head PRIVATE qwen38_arch_flags OpenMP::OpenMP_CXX)
target_compile_options(check_mtp_head PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)

add_executable(repack_head_and_mtp tools/repack_head_and_mtp.cpp)
target_link_libraries(repack_head_and_mtp PRIVATE qwen38_arch_flags OpenMP::OpenMP_CXX)

# --- the engine: GPU kernels + CPU workers + driver, shared by bench and server ---
add_library(qwen38_engine STATIC
  src/engine/engine.cu
  src/kv/kv_cache.cu
  src/kv/cpu_attention.cpp
  src/prefill/prefill.cu
  src/prefill/prefill_attention.cu
  src/cpu/zen4_fused_ffn.cpp
  src/cpu/zen4_threadpool.cpp
  src/gpu/deltanet_48.cu
  src/gpu/full_attn_16.cu
  src/gpu/gate_and_ffn_gpu.cu
  src/gpu/mtp_head.cu
)
target_link_libraries(qwen38_engine PUBLIC qwen38_arch_flags OpenMP::OpenMP_CXX qwen38_sampler qwen38_disk_checkpoints)
target_compile_options(qwen38_engine PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)

# --- server stack: tokenizer, chat, engine, HTTP ---
find_package(PkgConfig REQUIRED)
pkg_check_modules(PCRE2 REQUIRED IMPORTED_TARGET libpcre2-8)
pkg_check_modules(ICU REQUIRED IMPORTED_TARGET icu-uc)

add_library(qwen38_disk_checkpoints STATIC src/kv/disk_checkpoints.cpp)
target_include_directories(qwen38_disk_checkpoints PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(qwen38_disk_checkpoints PUBLIC Threads::Threads)
target_compile_options(qwen38_disk_checkpoints PRIVATE -Wall -Wextra)

add_library(qwen38_sampler STATIC src/engine/sampler.cpp)
target_include_directories(qwen38_sampler PUBLIC ${CMAKE_SOURCE_DIR})

add_library(qwen38_tokenizer STATIC src/tokenizer/tokenizer.cpp)
target_include_directories(qwen38_tokenizer PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(qwen38_tokenizer PUBLIC PkgConfig::PCRE2 PkgConfig::ICU)
target_compile_options(qwen38_tokenizer PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)

add_library(qwen38_chat STATIC src/chat/prompt.cpp src/chat/text.cpp src/chat/output_parser.cpp)
target_include_directories(qwen38_chat PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(qwen38_chat PUBLIC qwen38_tokenizer)
target_compile_options(qwen38_chat PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)

add_library(qwen38_httplib STATIC third_party/cpp-httplib/httplib.cpp)
target_include_directories(qwen38_httplib PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(qwen38_httplib PUBLIC Threads::Threads)

add_library(qwen38_server_lib STATIC
  src/server/generation.cpp
  src/server/request_log.cpp
  src/server/request_options.cpp
  src/server/stop_sequences.cpp
  src/server/wire.cpp
  src/server/chat_completions.cpp
  src/server/responses.cpp
  src/server/routes.cpp
)
target_include_directories(qwen38_server_lib PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(qwen38_server_lib PUBLIC qwen38_chat qwen38_sampler qwen38_httplib)
target_compile_options(qwen38_server_lib PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)

enable_testing()
function(qwen38_add_test name)
  add_executable(${name} tests/${name}.cpp)
  target_link_libraries(${name} PRIVATE ${ARGN})
  add_test(NAME ${name} COMMAND ${name} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
endfunction()

qwen38_add_test(test_tokenizer qwen38_tokenizer)
qwen38_add_test(test_sampler qwen38_sampler)
qwen38_add_test(test_disk_checkpoints qwen38_disk_checkpoints)
qwen38_add_test(test_prompt qwen38_chat)
qwen38_add_test(test_output_parser qwen38_chat)
qwen38_add_test(test_server_http qwen38_server_lib)
qwen38_add_test(test_stop_sequences qwen38_server_lib)
add_test(NAME check_attn_decode COMMAND check_attn_decode)
add_test(NAME check_prefill_gemm COMMAND check_prefill_gemm)
add_test(NAME check_deltanet_conv COMMAND check_deltanet_conv)
add_test(NAME check_deltanet_replay COMMAND check_deltanet_replay)
set_tests_properties(check_deltanet_replay PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME check_prefill_attention COMMAND check_prefill_attention)
add_test(NAME check_mtp_head COMMAND check_mtp_head)
add_test(NAME check_cold_stream COMMAND check_cold_stream)
set_tests_properties(check_cold_stream PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME check_warp_dot COMMAND check_warp_dot)
set_tests_properties(check_warp_dot PROPERTIES SKIP_RETURN_CODE 77)

add_executable(qwen38_full_bench tools/qwen38_full_64layer_bench.cpp)
target_link_libraries(qwen38_full_bench PRIVATE qwen38_engine qwen38_tokenizer)

qwen38_add_test(test_cold_ffn_kernel qwen38_engine)
qwen38_add_test(test_cold_ffn_rate qwen38_arch_flags)
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  add_test(NAME test_soak_client COMMAND ${Python3_EXECUTABLE} -I tests/test_soak_client.py WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  add_test(NAME test_longctx_client COMMAND ${Python3_EXECUTABLE} -I tests/test_longctx_client.py WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  add_test(NAME test_toolcall_client COMMAND ${Python3_EXECUTABLE} -I tests/test_toolcall_client.py WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()
qwen38_add_test(test_sparse_cold_attention qwen38_engine)
qwen38_add_test(test_quantize qwen38_arch_flags OpenMP::OpenMP_CXX)
add_executable(eval_nll tools/eval_nll.cpp)
target_link_libraries(eval_nll PRIVATE qwen38_engine qwen38_tokenizer)

add_executable(compute_imatrix tools/compute_imatrix.cpp)
target_link_libraries(compute_imatrix PRIVATE qwen38_engine qwen38_tokenizer)
# Reference scores from llama.cpp for eval_nll --reference. Needs a built llama.cpp checkout:
#   cmake ... -DLLAMA_CPP_DIR=/path/to/llama.cpp   (libllama.so in build/bin)
set(LLAMA_CPP_DIR "" CACHE PATH "llama.cpp checkout with build/bin/libllama.so, for ref_logprobs")
if(LLAMA_CPP_DIR)
  add_executable(ref_logprobs tools/ref_logprobs.cpp)
  target_include_directories(ref_logprobs PRIVATE ${LLAMA_CPP_DIR}/include ${LLAMA_CPP_DIR}/ggml/include)
  target_link_libraries(ref_logprobs PRIVATE qwen38_arch_flags ${LLAMA_CPP_DIR}/build/bin/libllama.so)
  set_target_properties(ref_logprobs PROPERTIES BUILD_RPATH ${LLAMA_CPP_DIR}/build/bin)
endif()
# Minutes on the GPU, so not a ctest: run it by hand when the sampler or MTP path changes.
add_executable(check_mtp_sampling tools/check_mtp_sampling.cpp)
target_link_libraries(check_mtp_sampling PRIVATE qwen38_engine qwen38_tokenizer)
add_executable(cold_ffn_bench tools/cold_ffn_bench.cpp)
target_link_libraries(cold_ffn_bench PRIVATE qwen38_engine)
qwen38_add_test(test_engine_continuation qwen38_engine qwen38_tokenizer)
qwen38_add_test(test_engine_kv_tiering qwen38_engine qwen38_tokenizer)
qwen38_add_test(test_engine_stream_cache qwen38_engine qwen38_tokenizer)
qwen38_add_test(test_engine_no_mtp qwen38_engine qwen38_tokenizer)
qwen38_add_test(test_engine_prefill qwen38_engine qwen38_tokenizer)
qwen38_add_test(test_engine_score qwen38_engine qwen38_tokenizer)
qwen38_add_test(test_engine_disk_checkpoints qwen38_engine qwen38_tokenizer)

add_executable(qwen38_server src/server/openai_http.cpp)
target_link_libraries(qwen38_server PRIVATE qwen38_server_lib qwen38_engine)
add_executable(bench_depth tools/bench_depth.cu src/prefill/prefill_attention.cu src/kv/kv_cache.cu src/kv/cpu_attention.cpp)
target_link_libraries(bench_depth PRIVATE qwen38_arch_flags)
