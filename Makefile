# Thin wrapper over CMake. Binaries land in bin/.
JOBS ?= $(shell nproc)
PORT ?= 8338

.PHONY: all server test run clean format format-check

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

clean:
	rm -rf build bin
