BUILD_DIR ?= build
BUILD_TYPE ?= Release
PREFIX ?= /usr/local
JOBS ?= $(shell sysctl -n hw.ncpu 2>/dev/null || echo 8)

HOST_TARGETS := test_host_core test_host_speculation test_v2_invariants test_config_bind \
	test_serve_defaults test_wave6_host test_m2_server_host test_m2_sched_host \
	test_m2_budget_host test_m2_fuzz_host test_m5_depth_host test_qwen4_ple

.PHONY: all release debug test test-cpu install clean help

all: release

release:
	cmake -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=$(BUILD_TYPE) -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
	cmake --build $(BUILD_DIR) -j$(JOBS)

debug:
	cmake -B $(BUILD_DIR)-debug -DCMAKE_BUILD_TYPE=Debug -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
	cmake --build $(BUILD_DIR)-debug -j$(JOBS)

test: release
	ctest --test-dir $(BUILD_DIR) --output-on-failure

test-cpu:
	cmake -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=$(BUILD_TYPE) -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
	cmake --build $(BUILD_DIR) -j$(JOBS) --target $(HOST_TARGETS)
	ctest --test-dir $(BUILD_DIR) -L host --output-on-failure

install: release
	cmake --install $(BUILD_DIR) --prefix $(PREFIX)

clean:
	rm -rf $(BUILD_DIR) $(BUILD_DIR)-debug $(BUILD_DIR)-dev $(BUILD_DIR)-asan $(BUILD_DIR)-san

help:
	@echo "Targets:"
	@echo "  make           Build Release binary and tests in $(BUILD_DIR)/"
	@echo "  make debug     Build Debug binary in $(BUILD_DIR)-debug/"
	@echo "  make test      Build and run full ctest suite"
	@echo "  make test-cpu  Build and run host-only tests (no Metal GPU required)"
	@echo "  make install   Install mometal and shaders to PREFIX (default: $(PREFIX))"
	@echo "  make clean     Remove build directories"
