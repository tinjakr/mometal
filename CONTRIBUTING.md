# Contributing to mometal

`mometal` is a zero-dependency C++20 / Objective-C++ / Metal / CoreML inference engine for Apple Silicon.
See [`docs/architecture.md`](docs/architecture.md) and [`docs/GUARANTEES.md`](docs/GUARANTEES.md) for the codebase layout and runtime contracts.

## Prerequisites

- Apple Silicon Mac running macOS 15.0+
- Xcode / Metal offline toolchain (`xcode-select --install`, plus `xcodebuild -downloadComponent MetalToolchain` on Xcode 26+)
- CMake 3.24+
- Python 3.10+ (standard library only for lint, CI probe, and release packaging; optional `mlx`/`mlx-lm`/`transformers`/`datasets` for reference parity and benchmark scripts)

## Building & Testing

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(sysctl -n hw.ncpu)"
ctest --test-dir build -L host --output-on-failure
python3 scripts/check_lint.py
```

On Apple Silicon with a local GPU, also run the GPU kernel and end-to-end suites:

```bash
ctest --test-dir build -L gpu --output-on-failure
MTL_SHADER_VALIDATION=1 ./build/test_gate2_blocks
MTL_SHADER_VALIDATION=1 ./build/test_gate3_blocks
MTL_SHADER_VALIDATION=1 ./build/test_gate4_blocks
MTL_SHADER_VALIDATION=1 ./build/test_gate5_blocks
```

All libraries and test targets build with `-Wall -Wextra -Werror`. Configure fails closed if the Metal offline toolchain is unavailable.

## Coding Conventions

- Format matches `.clang-format` (C++20 / Objective-C++ ARC).
- Zero third-party runtime or build dependencies — only standard C++20 and public Apple frameworks (`Metal`, `Foundation`, `CoreFoundation`, `CoreGraphics`, `CoreVideo`, `CoreML`, `ImageIO`, `IOSurface`, `Accelerate`). Never add private framework `dlopen` or private Objective-C class lookups.
- Keep all `getenv()` reads centralized in `src/core/options.cpp` and keep pure C++20 host directories (`src/cli/`, `src/text/`, `src/server/`) free of Metal/CoreML/model includes (verified by `python3 scripts/check_lint.py`).
