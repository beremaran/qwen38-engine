# Thin wrapper over CMake. Binaries land in bin/.
JOBS ?= $(shell nproc)
PORT ?= 8338

.PHONY: all server test run clean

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

clean:
	rm -rf build bin
