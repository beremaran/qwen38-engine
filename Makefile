# Thin wrapper over CMake. The weight quant is chosen at build time:
#   QUANT=Q4_K make model repack server
# Each quant has its own build/, bin/ and repacked/ directory.
JOBS ?= $(shell nproc)
PORT ?= 8338
QUANT ?= Q5_K
BUILD_DIR = build/$(QUANT)
BIN_DIR = bin/$(QUANT)
CMAKE_CONFIGURE = cmake -S . -B $(BUILD_DIR) -DQUANT=$(QUANT) $(if $(LLAMA_CPP_DIR),-DLLAMA_CPP_DIR=$(LLAMA_CPP_DIR))

.PHONY: all server test run clean format format-check lint model repack

all:
	$(CMAKE_CONFIGURE)
	cmake --build $(BUILD_DIR) -j $(JOBS)

server:
	$(CMAKE_CONFIGURE)
	cmake --build $(BUILD_DIR) -j $(JOBS) --target qwen38_server

test: all
	ctest --test-dir $(BUILD_DIR) --output-on-failure

run: server
	./$(BIN_DIR)/qwen38_server --port $(PORT) $(ARGS)

# --- weights: HF download -> repack (the repackers quantize BF16 to $(QUANT) inline) ---
HF_REPO ?= Qwen/Qwen3.8-27B
MODEL_DIR = model
REPACKED_DIR = repacked/$(QUANT)
MODEL_STAMP = $(MODEL_DIR)/model-00018-of-00018.safetensors

model: $(MODEL_STAMP)

# hf download resumes and skips files that are complete.
$(MODEL_STAMP):
	hf download $(HF_REPO) --local-dir $(MODEL_DIR)

# The repackers read ./model and write repacked/<quant> (kRepackedDir in include/qwen38_quant.hpp).
repack: $(REPACKED_DIR)/qwen38_gpu_weights.bin $(REPACKED_DIR)/qwen38_cold_down.bin $(REPACKED_DIR)/qwen38_mtp_head.bin

# One run writes the VRAM blob, the CPU neuron packets and prefill's copy of the cold down_proj.
$(REPACKED_DIR)/qwen38_gpu_weights.bin $(REPACKED_DIR)/qwen38_cold_down.bin &: $(MODEL_STAMP)
	$(CMAKE_CONFIGURE)
	cmake --build $(BUILD_DIR) -j $(JOBS) --target repack_full_model
	./$(BIN_DIR)/repack_full_model

$(REPACKED_DIR)/qwen38_mtp_head.bin: $(MODEL_STAMP)
	$(CMAKE_CONFIGURE)
	cmake --build $(BUILD_DIR) -j $(JOBS) --target repack_head_and_mtp
	./$(BIN_DIR)/repack_head_and_mtp

SOURCES = $(shell git ls-files '*.cpp' '*.hpp' '*.cu' '*.cuh' '*.h' ':!third_party')

format:
	clang-format -i $(SOURCES)

format-check:
	clang-format --dry-run --Werror $(SOURCES)

# C++ sources only: clang-tidy cannot parse the CUDA files with nvcc's flags.
lint:
	$(CMAKE_CONFIGURE) >/dev/null
	run-clang-tidy.py -p $(BUILD_DIR) -quiet $(shell git ls-files 'src/*.cpp' 'tests/*.cpp')

clean:
	rm -rf build bin
