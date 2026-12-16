# Architecture

`mometal` is a zero-dependency C++20 / Objective-C++ / Metal / CoreML inference engine built for Apple Silicon unified memory.

## High-Level Dataflow

```mermaid
flowchart LR
    Client["CLI / OpenAI / Anthropic Clients"] --> Server["src/server (HTTP + Continuous Batching + SSE + Router)"]
    Server --> Text["src/text (Pure-C++20 Tokenizer & Chat Templates)"]
    Text --> Registry["src/models/model_registry.mm"]
    Registry --> Universal["src/blocks/BlockGraphModel (Universal Declarative Engine)"]
    Registry --> Specialized["src/models (Qwen4 / Inkling 2)"]
    Universal --> Exec["LinearExec / GdnExec / AttnExec / MoeExec"]
    Universal --> ANE["src/ane (Universal ANE-Split v2 FWHT-W8A8)"]
    Specialized --> ANE4["src/ane (Qwen4 3-Slot CoreML Linear Packs)"]
    Exec --> GPU["shaders/ (Offline-Compiled Metal 3.0 / 3.1 / 4.0)"]
    Universal --> Spec["src/spec + dflash.mm (DFlash 2 + M=8 BTV Tree + FastLmHead)"]
    Specialized --> Spec4["src/spec (BitScreen + LogitCompactor)"]
    Universal --> Cache["src/core (Radix KV Pool + RAM COW Ring + MICACHE3)"]
```

## Source Tree

```text
src/
├── cli/                 # CLI entry point, HuggingFace cache/alias resolution, doctor/triage/router/eval
├── server/              # OpenAI + Anthropic HTTP server, continuous batch scheduler, SSE, prewarm
├── core/                # Metal runtime, Safetensors & GGUF mmap loaders, sampler, Radix KV,
│                        # MICACHE3 prefix cache, SuffixCache / Wide-DAG, FastLmHead, SMC, vision encoder
├── blocks/              # Declarative ArchSpec compiler (arch_specs.cpp), BlockGraphModel,
│                        # LinearExec (20 quants), GdnExec, AttnExec, MoeExec
├── ane/                 # SIP-safe CoreML ANE runtime, Universal ANE-Split v2 (FWHT-W8A8), Qwen4 linear pack builder
├── spec/                # BitScreen draft head (Qwen4), GPU sampled logit compaction
├── exec/                # StepRunner, shape-only checkpoint triage (`ShapeOnlyCheckpoint`)
├── hal/                 # Checked Metal proxy layer for debug/test hazard verification
├── text/                # Pure-C++20 UTF-8 / NFC tokenizer and chat template renderers
└── models/
    ├── model_registry.mm # Architecture dispatch and model loader entry point
    ├── dflash.mm         # Block-diffusion speculative drafter runtime
    ├── qwen4/            # Qwen4-35B-A3B (GDN + QSA + 256-expert MoE + HC + PLE + Loop + --edit + DynPrec/QTIP)
    └── inkling2/         # Inkling 2 Mini
```

## Build Library DAG

`CMakeLists.txt` organizes compilation into a strict 4-target DAG:

1. `mometal_host` — pure C++20 (`gguf.cpp`, `binding_check.cpp`, `options.cpp`, `sampler.cpp`, `arch_specs.cpp`, `tokenizer.cpp`, `chat_templates.cpp`, `server.cpp`); zero ObjC++ and zero Metal headers.
2. `mometal_runtime` — ObjC++ Apple framework bridge (`metal_ctx.mm`, `safetensors.mm`, `gguf_store.mm`, `tile_cache.mm`, `dyn_prec_moe.mm`, `fast_lmhead_cache.mm`, `qtip_moe_cache.mm`, `smc_controller.mm`, `vision.mm`, `src/ane/*`, `src/spec/*`, `src/blocks/*`, `src/models/dflash.mm`) plus offline-compiled embedded `.metallib` blobs (`mometal_embedded_shaders`).
3. `mometal_models` — model registry and specialized backends (`runtime.mm`, `model_registry.mm`, `qwen4/`, `inkling2/`).
4. `mometal` — CLI executable (`src/cli/main.cpp`, `src/cli/cli_eval.cpp`, `src/cli/options_release.cpp`, generated `version.cpp`).

## Core Design Elements

- **Universal Declarative `BlockGraphModel` (`src/blocks/`):** `arch_specs.cpp` compiles HuggingFace `config.json` and GGUF metadata into a `BlockPlan` of composable blocks (`LinearExec`, `GdnExec`, `AttnExec`, `MoeExec`). One unified execution engine runs Llama, Mistral, Mixtral, Qwen2/2.5/3/3.5/3.8 (dense & MoE), Gemma 2/3, and LFM3 checkpoints across all 20 native quantization formats (MLX Q4/Q6/Q8, FP8 E4M3, BF16/FP16/FP32, OCP MXFP4, and 12 GGUF formats) with full DFlash 2, M=8 Adaptive BTV Tree, Wide-DAG PLD, Quest sparse KV, `FastLmHead`, Vision/3D MRoPE (with RAM & disk prefix caching), and Universal ANE-Split v2 support. GGUF covers standard transformer architectures (`llama`, `mistral`, `mixtral`, `qwen2`, `qwen2_moe`, `qwen3`, `qwen3_moe`, `gemma2`, `gemma3`), whereas hybrid architectures (`qwen38`, `qwen3_5_moe`, `lfm3`, `qwen4`, `inkling2`) are safetensors-only.
- **Offline-compiled Metal shaders (`shaders/`):** Shaders are precompiled to `.metallib` archives at build time, embedded into `__DATA,__const` via `.incbin` (plus 7 companion precompiled `.metallib` archives for `universal_linear`, `universal_moe`, `block_gate2`, `ane_dyn_split`, `fast_lmhead`, `qtip_moe`, and `smc_twist`), and cached at runtime in `MTLBinaryArchive`. Baseline kernels target Metal 3.0; Metal 3.1 (`simdgroup_bfloat8x8`) is capability-gated and Metal 4 (`m4_matmul`) is opt-in (`MOMETAL_FORCE_METAL4=1`).
- **Heterogeneous ANE + GPU execution (`src/ane/`):** Long prompts offload bulk projections to Apple's Neural Engine via zero-copy `IOSurface ↔ MTLBuffer` bridging and `MTLSharedEvent` fences. `BlockGraphModel` uses Universal ANE-Split v2 (dynamic FWHT-W8A8 horizontal ANE-Split via `--ane-split auto`) across all 20 native quantization formats — supporting dense SwiGLU, GeGLU, 2-half `SANDWICH_NORM`, and MoE shared experts with `<0.5s` hardware-agnostic roofline auto-calibration (cached under `MOMETAL_ANE_CACHE_DIR` / `~/.cache/mometal/ane`). Qwen4 uses 3-slot CoreML linear packs (`w8a8` / `f16` / `i8`) on calibrated device classes (currently Apple M4 Max; off by default on uncalibrated devices).
- **Zero-copy weight residency & paged KV:** Checkpoint weights are memory-mapped from `.safetensors` or `.gguf`. Full-attention KV caches use a slab-indexed Copy-on-Write Radix KV pool (`KV8` default, `KV16`/`KV4` optional) that grows lazily.
- **Prefix caching & continuous batching:** In-RAM COW snapshots plus optional `--cache-dir` checksummed 16-byte-aligned `mmap` disk checkpoints (`MICACHE3`), paired with an OpenAI + Anthropic HTTP server (`src/server/`) supporting streaming SSE, tool calls, vision, prewarm, and mid-prefill disconnect cancellation.
