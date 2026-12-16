# Runtime Guarantees

`mometal` enforces strict correctness, determinism, and binary hygiene guarantees verified by automated host and GPU test suites.

## Determinism & Fidelity Contracts

| Contract | Guarantee | Default | Verification |
|---|---|---|---|
| **Repeatable (`R0`)** | Identical binary, device, files, config, and request produce identical tokens and logits across fresh processes and after unrelated requests | Yes | `test_e2e_synthetic`, `test_wave5_gates` |
| **Lossless Speculation (`L`)** | Speculative verification (DFlash 2, Wide-DAG PLD, M=8 Adaptive BTV Tree) matches exact target greedy tokens and preserves the exact target sampling distribution | Yes | `test_host_speculation`, `test_wave6_host`, `test_gate2_blocks`, `test_gate4_blocks`, `test_gate5_blocks` |
| **Layout Parity (`B`)** | Layout-only transforms (packed tile cache vs direct weights) preserve numerical parity | Yes | `test_k_gates`, `test_universal_linear` |
| **Multi-Quant Exactness** | All 20 native quantization formats (MLX Q4/Q6/Q8, FP8 E4M3, BF16/FP16/FP32, OCP MXFP4, and 12 GGUF formats `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q8_0`/`Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_NL`/`IQ4_XS`) match FP64 reference math within strict tolerance | Yes | `test_universal_linear`, `test_kernels_core`, `test_kernels_parity` |
| **Invariant Mode (`--invariant`)** | Disables approximate and async-split fast paths (`FastLmHead` and `ANE-Split` automatically forced off) | Opt-in (`--invariant`) | `test_m5_depth_host`, `test_serve_defaults` |
| **Default Quality Budget** | Shipped defaults (KV8, dynamic FWHT-W8A8 ANE-Split, Qwen4 ANE prefill, `FastLmHead`) stay bounded in full-vocabulary KL against GPU-only FP16-KV exact execution (`eval-ppl --full-vocab-kl --compare-ane`) | Yes | `mometal eval-ppl`, `test_gate2_blocks` |

## Security & Binary Hygiene

Verified by `python3 scripts/check_lint.py` and `ctest -L host`:

- **Single environment reader:** All `getenv()` calls are centralized in `src/core/options.cpp` (`getenv_sites == 1`).
- **Strict host/GPU layering:** Pure C++20 directories (`src/cli/`, `src/text/`, `src/server/`) never include `<Metal/>`, `<CoreML/>`, `<Foundation/>`, or model headers.
- **Public Apple frameworks only:** `otool -L build/mometal` links exclusively `/usr/lib/` and `/System/Library/Frameworks/`. Zero `PrivateFrameworks`, zero `_ANEClient`/`_ANEDeviceInfo` lookups, zero leaked compile-time build paths, and zero stripped `TestHook` option names in `strings build/mometal`.
- **Safe server defaults:** Both `mometal serve` and `mometal router` refuse non-loopback binds without `--api-key`, and `mometal router` passes `--parent-pid` so child servers exit cleanly if the router terminates.

## Running Verification Locally

```bash
# Pure-C++20 host suites (no GPU required)
ctest --test-dir build -L host --output-on-failure

# Repository & release binary hygiene audit
python3 scripts/check_lint.py

# GPU kernel and end-to-end suites (Apple Silicon)
ctest --test-dir build -L gpu --output-on-failure

# Run universal BlockGraphModel suites under Apple Metal Shader Validation
MTL_SHADER_VALIDATION=1 ./build/test_gate2_blocks
MTL_SHADER_VALIDATION=1 ./build/test_gate3_blocks
MTL_SHADER_VALIDATION=1 ./build/test_gate4_blocks
MTL_SHADER_VALIDATION=1 ./build/test_gate5_blocks
```
