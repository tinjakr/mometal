BUILD_DIR ?= build
BUILD_TYPE ?= Release
PREFIX ?= /usr/local
JOBS ?= $(shell sysctl -n hw.ncpu 2>/dev/null || echo 8)

.PHONY: all release release-public debug test test-cpu install clean help

all: release

release:
	cmake -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=$(BUILD_TYPE) -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
	cmake --build $(BUILD_DIR) -j$(JOBS)

release-public:
	cmake -B $(BUILD_DIR)-public -DCMAKE_BUILD_TYPE=$(BUILD_TYPE) -DMOMETAL_PUBLIC_FRAMEWORKS_ONLY=ON
	cmake --build $(BUILD_DIR)-public -j$(JOBS)

debug:
	cmake -B $(BUILD_DIR)-debug -DCMAKE_BUILD_TYPE=Debug -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
	cmake --build $(BUILD_DIR)-debug -j$(JOBS)

test: release
	ctest --test-dir $(BUILD_DIR) --output-on-failure

test-cpu: release
	ctest --test-dir $(BUILD_DIR) -R '^(test_host_core|test_host_speculation|test_v2_invariants|test_dynamic_quant_cpu|python_syntax)$$' --output-on-failure

install: release
	cmake --install $(BUILD_DIR) --prefix $(PREFIX)

clean:
	rm -rf $(BUILD_DIR) $(BUILD_DIR)-public $(BUILD_DIR)-debug

help:
	@echo "Targets:"
	@echo "  make                Build Release binary and tests in $(BUILD_DIR)/"
	@echo "  make release-public Build Mac App Store / public-frameworks-only binary in $(BUILD_DIR)-public/"
	@echo "  make debug          Build Debug binary in $(BUILD_DIR)-debug/"
	@echo "  make test           Build and run full ctest suite"
	@echo "  make test-cpu       Build and run CPU-only tests (no Metal GPU required)"
	@echo "  make install        Install mometal and shaders to PREFIX (default: $(PREFIX))"
	@echo "  make clean          Remove build directories"
