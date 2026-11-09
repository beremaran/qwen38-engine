# Thin wrapper over CMake. Binaries land in bin/.
JOBS ?= $(shell nproc)
PORT ?= 8338

.PHONY: all server test run clean format format-check lint model repack

all:
	cmake -S . -B build
	cmake --build build -j $(JOBS)

server:
	cmake -S . -B build
	cmake --build build -j $(JOBS) --target qwen38_server

test: all
	ctest --test-dir build --output-on-failure

run: server
	./bin/qwen38_server --port $(PORT) $(ARGS)

# --- weights: HF download -> repack (the repackers quantize BF16 to Q5_K inline) ---
HF_REPO ?= Qwen/Qwen3.8-27B
MODEL_DIR = model
REPACKED_DIR = repacked
MODEL_STAMP = $(MODEL_DIR)/model-00018-of-00018.safetensors

model: $(MODEL_STAMP)

# hf download resumes and skips files that are complete.
$(MODEL_STAMP):
	hf download $(HF_REPO) --local-dir $(MODEL_DIR)

# The repackers read ./model and write ./repacked; both paths are fixed in the tools.
repack: $(REPACKED_DIR)/qwen38_gpu_weights.bin $(REPACKED_DIR)/qwen38_mtp_head.bin

$(REPACKED_DIR)/qwen38_gpu_weights.bin: $(MODEL_STAMP)
	cmake -S . -B build
	cmake --build build -j $(JOBS) --target repack_full_model
	./bin/repack_full_model

$(REPACKED_DIR)/qwen38_mtp_head.bin: $(MODEL_STAMP)
	cmake -S . -B build
	cmake --build build -j $(JOBS) --target repack_head_and_mtp
	./bin/repack_head_and_mtp

SOURCES = $(shell git ls-files '*.cpp' '*.hpp' '*.cu' '*.cuh' '*.h' ':!third_party')

format:
	clang-format -i $(SOURCES)

format-check:
	clang-format --dry-run --Werror $(SOURCES)

# C++ sources only: clang-tidy cannot parse the CUDA files with nvcc's flags.
lint:
	cmake -S . -B build >/dev/null
	run-clang-tidy.py -p build -quiet $(shell git ls-files 'src/*.cpp' 'tests/*.cpp')

clean:
	rm -rf build bin
