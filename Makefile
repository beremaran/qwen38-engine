# Thin wrapper over CMake. Binaries land in bin/.
JOBS ?= $(shell nproc)
PORT ?= 8338

.PHONY: all server test run clean format format-check lint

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
