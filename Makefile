# Thin wrapper over CMake:
#   make model repack server install-service uninstall
JOBS ?= $(shell nproc)
PORT ?= 8338
BUILD_DIR = build
BIN_DIR = bin
CMAKE_CONFIGURE = cmake -S . -B $(BUILD_DIR) $(if $(LLAMA_CPP_DIR),-DLLAMA_CPP_DIR=$(LLAMA_CPP_DIR)) -Dcuda_static_rt=ON

.PHONY: all server test run clean format format-check lint model repack install-service uninstall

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

# --- systemd user service: unit link + helpers in ~/.local/bin (see systemd/) ---
USER_BIN_DIR = $(HOME)/.local/bin
HELPER_SCRIPTS = qwen38-start qwen38-stop qwen38-status qwen38-logs

install-service:
	install -m755 $(addprefix systemd/,$(HELPER_SCRIPTS)) $(USER_BIN_DIR)/
	systemctl --user link --force $(CURDIR)/systemd/qwen38.service

uninstall:
	systemctl --user disable qwen38.service 2>/dev/null || true
	systemctl --user stop qwen38 2>/dev/null || true
	systemctl --user unlink qwen38.service 2>/dev/null || true
	rm -f $(addprefix $(USER_BIN_DIR)/,$(HELPER_SCRIPTS))
	systemctl --user daemon-reload

# --- weights: HF download -> repack (the repackers quantize BF16 to Q4_K inline) ---
HF_REPO ?= Qwen/Qwen3.8-27B
MODEL_DIR = model
REPACKED_DIR = repacked
MODEL_STAMP = $(MODEL_DIR)/model-00018-of-00018.safetensors

model: $(MODEL_STAMP)

# hf download resumes and skips files that are complete.
$(MODEL_STAMP):
	hf download $(HF_REPO) --local-dir $(MODEL_DIR)

# The repackers read ./model and write repacked/ (kRepackedDir in include/qwen38_quant.hpp).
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

PY_SOURCES = $(shell git ls-files '*.py' ':!third_party')

format:
	clang-format -i $(SOURCES)
	ruff check --select I --fix --quiet $(PY_SOURCES)
	ruff format $(PY_SOURCES)

format-check:
	clang-format --dry-run --Werror $(SOURCES)
	ruff format --check $(PY_SOURCES)

# clang-tidy runs on C++ sources only: it cannot parse the CUDA files with nvcc's flags.
# ruff covers the Python files.
# The build compiler is gcc and the -fopenmp flag in compile_commands.json means gcc's libgomp.
# This clang-tidy has no omp.h in its own resource dir, so omp.h comes from the gcc include dir.
# -idirafter puts that dir last: clang's own builtin headers still win over the gcc ones.
GCC_INCLUDE_DIR = $(shell c++ -print-file-name=include)

lint:
	$(CMAKE_CONFIGURE) >/dev/null
	run-clang-tidy.py -p $(BUILD_DIR) -quiet -extra-arg=-idirafter$(GCC_INCLUDE_DIR) $(shell git ls-files 'src/*.cpp' 'tests/*.cpp')
	ruff check $(PY_SOURCES)
	shellcheck systemd/qwen38-*

clean:
	rm -rf build bin
