# mometal

[![CI](https://github.com/tinjakr/mometal/actions/workflows/ci.yml/badge.svg)](https://github.com/tinjakr/mometal/actions/workflows/ci.yml)
![Platform](https://img.shields.io/badge/macOS-Apple%20Silicon%20(M4%20Max%20verified)-black)
![Language](https://img.shields.io/badge/C%2B%2B20%20%2F%20Metal%20%2F%20ANE-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A zero-dependency C++20, Objective-C++, Metal, and Apple Neural Engine (ANE) inference engine for Apple Silicon.

`mometal` pairs a universal multi-quant block execution engine (`BlockGraphModel`) with offline-compiled Metal GPU shaders, SIP-safe CoreML Neural Engine prompt prefill, universal speculative decoding (DFlash 2 + Wide-DAG + M=8 Adaptive BTV Tree), paged Radix KV prefix caching, and an OpenAI + Anthropic HTTP server in one native binary.

---

## Highlights

- **Universal Block Engine (`BlockGraphModel`):** Declarative model execution across dense, MoE, hybrid Gated DeltaNet / full-attention, and multimodal vision architectures (Llama, Mistral, Mixtral, Qwen2/2.5/3/3.5/3.8 dense & MoE, Gemma 2/3, LFM3) backed by 20 native quantization formats (MLX Q4/Q6/Q8, FP8 E4M3, BF16/FP16/FP32, OCP MXFP4, and 12 GGUF formats: `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`). GGUF covers standard transformer architectures (`llama`, `mistral`, `mixtral`, `qwen2`, `qwen2_moe`, `qwen3`, `qwen3_moe`, `gemma2`, `gemma3`), while hybrid architectures (`qwen38`, `qwen3_5_moe`, `lfm3`, `qwen4`, `inkling2`) are safetensors-only.
- **Offline-compiled Metal shaders:** Precompiled Metal 3.0 / 3.1 / 4.0 `.metallib` libraries embedded directly into the binary, alongside 7 companion precompiled `.metallib` archives for universal multi-quant, ANE-Split, `FastLmHead`, QTIP, and SMC kernels. `CMakeLists.txt` requires the Xcode Metal offline toolchain.
- **Heterogeneous ANE + GPU prefill:**
  - **Universal ANE-Split v2 (`--ane-split auto`):** Dynamic FWHT-W8A8 horizontal ANE-Split across all 20 native quantization formats for dense SwiGLU, GeGLU (including 2-half `SANDWICH_NORM`), and MoE shared experts — offloads a roofline-calibrated slice of MLP channels to the Neural Engine via SIP-safe CoreML (`IOSurface ↔ MTLBuffer`, `MTLSharedEvent`) with `<0.5s` hardware-agnostic auto-calibration (cached under `MOMETAL_ANE_CACHE_DIR` / `~/.cache/mometal/ane`) while the GPU runs the remaining channels concurrently.
  - **Qwen4-35B-A3B:** Restored 3-slot CoreML ANE linear-pack prefill (`w8a8` on M4+, `f16` on M1–M3) with `--ane-unaligned` mid-sequence spans (**`2,755 tok/s`** cold prewarm on Q4), Metal-GPU-accelerated Shrunk-LDLQ QTIP-256st MoE (`--qtip-moe fisher_c|fisher_hq`), and standalone **Q8-spine + LDLQ QTIP-MoE** (`14.24 GB`, **`-5.0 GB`** vs Q4, **`8.11` WikiText-2 PPL / `86.1%` BF16 Top-1** vs Q4's `10.09` / `74.4%`, **`2,216 tok/s`** 3-slot ANE prefill, and **`215 tok/s`** DFlash 2 coding decode / **`284 tok/s`** `B=4` batched decode on M4 Max).
- **Universal Speculative Decoding:** Block-8 DFlash 2 drafter with CB1/CB2 overlapped M=8 Adaptive BTV Tree verification, GPU sampled candidate compaction, two-stage zero-calibration `FastLmHead`, SuffixCache / Wide-DAG prompt lookup, optional Feynman-Kac Twisted SMC (`--smc-particles`), plus Qwen4-specific `DynHorizon` dynamic verify width and 1-bit `BitScreen` draft head.
- **Zero runtime dependencies:** Pure C++20 / Objective-C++ against public Apple system frameworks (`Metal`, `Foundation`, `CoreFoundation`, `CoreGraphics`, `CoreVideo`, `CoreML`, `IOSurface`, `ImageIO`, `Accelerate`). No Python, no MLX, no external JSON/HTTP libraries, and zero private framework references.
- **OpenAI & Anthropic HTTP server:** `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/models`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/messages/prewarm`, `/v1/prewarm`, `/health`, `/v1/status`, streaming `reasoning_content`, tool calls, zero-copy `MIVF` Unix-socket vision (`--vision-sock`), `"cache_prompt": "prefix"` + `"priority": "background"` KV-isolated background slots, continuous batching, RAM COW snapshots, checksummed `MICACHE3` disk prefix caching, and multi-model `mometal router`.
- **Native macOS Assistant — [Lasta (`tools/lasta/`)](tools/lasta/README.md):** A 100% native Swift + C++20 menu-bar app (`build/Lasta.app` / `build/Lasta.dmg`) co-designed with `mometal` for sub-second local vision (`~314–335 ms` TTFT), frosted-glass HUD & CoreAnimation screen annotations, stereo MISO WebRTC AEC3 voice (`Right ⌘` / `2× Right ⌘` always-listening), and CoreAudio Process Tap live captions & zero-KV-collision translation (`⌃⌥C`).

---

## Quickstart

Requires **macOS 15.0+** on Apple Silicon, Xcode / Metal offline toolchain, and CMake `>= 3.24`.

### 1. Build & Test

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(sysctl -n hw.ncpu)"
ctest --test-dir build -L host --output-on-failure
python3 scripts/check_lint.py
```

Optional system install (`mometal` + precompiled shaders into `/usr/local`):

```bash
make install
```

### 2. Download a Checkpoint (Zero Python Required)

`mometal` includes a built-in resumable HuggingFace downloader (`mometal pull`, backed by macOS `NSURLSession`) and also resolves any local safetensors/GGUF directory, single `.gguf` file, cached `org/repo`, or built-in alias (`qwen4`, `qwen4-dflash`, `qwen3.8`, `qwen3.5-9b`, `qwen3.5-4b`):

```bash
# 32 GB+ Mac (or 24 GB Mac with --qtip-moe fisher_c): Qwen4-35B-A3B + DFlash 2 drafter
./build/mometal pull qwen4
./build/mometal pull qwen4-dflash

# 16 GB Mac (or 8 GB Mac with qwen3.5-4b): multimodal Vision + tools via BlockGraphModel
./build/mometal pull qwen3.5-9b

# Or any HuggingFace safetensors / GGUF repo directly:
./build/mometal pull <org/repo> [--file <model.gguf>]
```

### 3. Run, Benchmark, or Serve

```bash
# Start the OpenAI + Anthropic HTTP server on 127.0.0.1:8089
./build/mometal serve qwen4 \
  --cache-dir ~/.cache/mometal-prefix \
  --port 8089

# Interactive terminal chat, one-shot prompt, or benchmark
./build/mometal chat  qwen4 --temp 0.7 --top-p 0.95
./build/mometal run   qwen4 -p "Write a C++20 SPSC ring buffer." --temp 0.7
./build/mometal bench qwen3.8 --prompt-tokens 512 --gen-tokens 64

# Diagnostics and model shape inspection
./build/mometal doctor
./build/mometal triage /path/to/model_dir
```

Note: sampling parameters for `mometal serve` are sent per request in the HTTP JSON body (`temperature: 0` resolves to pure argmax with zero default penalties).

---

## Using with API Clients

```bash
# OpenAI chat completions
curl http://127.0.0.1:8089/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B-4bit","temperature":0,"messages":[{"role":"user","content":"Explain Radix KV caching."}]}'

# Anthropic Messages API
curl http://127.0.0.1:8089/v1/messages \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B-4bit","max_tokens":256,"temperature":0,"messages":[{"role":"user","content":"Hello!"}]}'
```

When binding a non-loopback address (`--host 0.0.0.0`), always configure `--api-key <key>`. See [`SECURITY.md`](SECURITY.md).

---

## Lasta (`Lasta.app`) — Native Local macOS Vision, Voice & Captions Assistant

`tools/lasta/` ships a 100% native Swift + C++20 macOS assistant (`build/Lasta.app`, zero Python or Homebrew runtime dependencies) built directly on top of `mometal`'s zero-copy `MIVF` `IOSurface` vision socket, 3-slot ANE prefill, and KV-isolated background slots:

```bash
# Build portable Lasta.app (with embedded mometal + WebRTC AEC3) and Lasta.dmg
brew install meson ninja abseil          # build-time only; runtime .app is self-contained
bash tools/lasta/build_app.sh --bundle-mometal --dmg

# Optional: local ANE speech-to-text for Push-to-Talk, Always-Listening & Live Captions
brew install speech && speech-server --port 8091

# Check macOS permissions & local services, then launch
./build/Lasta.app/Contents/MacOS/Lasta --doctor
open build/Lasta.app
```

- **Hotkeys:** Hold `Right ⌘` (Push-to-Talk), `2× Right ⌘` (continuous Always-Listening over stereo MISO WebRTC AEC3), `⌥Space` (tap to type / hold for voice), `⌃⌥C` (Bottom-Center Live Captions & Live Translation), `Esc` (cancel or clear on-screen annotations).
- **Gatekeeper note:** Prebuilt `.dmg` downloads without Apple Developer ID notarization can be opened via `xattr -cr /Applications/Lasta.app` or built directly from source with `build_app.sh`.
- Full setup, architecture, safety model, and eval suite: [`tools/lasta/README.md`](tools/lasta/README.md).

---

## Supported Models

| Family | Engine | Default Acceleration | KV Options |
|---|---|---|---|
| **Dense / MoE / Hybrid Transformers** (Llama, Mistral, Mixtral, Qwen2/2.5/3/3.5/3.8 dense & MoE, Gemma 2/3, LFM3) | Universal `BlockGraphModel` | 20 native quants (GGUF for standard transformers; safetensors for all incl. hybrids) + Universal ANE-Split v2 (`--ane-split auto`, FWHT-W8A8 across SwiGLU, GeGLU, 2-half `SANDWICH_NORM`, and MoE shared experts) + DFlash 2 + M=8 Adaptive BTV Tree + `FastLmHead` + Quest | 16-bit / 8-bit / 4-bit Radix KV |
| **Qwen4-35B-A3B** (`qwen4`) | Specialized `Qwen4Model` | 3-slot CoreML ANE (`w8a8`/`f16`, Q4 & Q8 spine) + DFlash 2 + `DynHorizon` + `BitScreen` + `FastLmHead` + optional `--loop` / `--edit` / `--dyn-prec` / `--qtip-moe` (incl. standalone Q8-spine + LDLQ QTIP checkpoints) | 16-bit / 8-bit / 4-bit Radix KV |
| **Inkling 2 Mini** | `Inkling2Model` | Metal 3.0 + NVFP4 / MXFP8 + MTP-3 | 16-bit KV |

---

## Project Layout & Documentation

```text
mometal/
├── src/
│   ├── cli/        # CLI entry point, HF cache/alias resolution, doctor/triage/router/eval subcommands
│   ├── server/     # OpenAI & Anthropic HTTP server, continuous batch scheduler, SSE, prewarm
│   ├── core/       # Metal runtime, safetensors/GGUF loaders, sampler, Radix KV, MICACHE3, FastLmHead, SMC, vision
│   ├── blocks/     # Universal BlockGraphModel, declarative arch_specs, LinearExec, GdnExec, AttnExec, MoeExec
│   ├── ane/        # SIP-safe CoreML ANE runtime, Universal ANE-Split v2 (FWHT-W8A8), Qwen4 linear pack builder
│   ├── spec/       # BitScreen draft head (Qwen4), GPU sampled logit compaction
│   ├── exec/       # StepRunner, shape-only checkpoint triage (`ShapeOnlyCheckpoint`)
│   ├── hal/        # Checked Metal proxy layer for debug/test hazard verification
│   ├── text/       # Pure-C++20 UTF-8 / NFC tokenizer and chat template renderers
│   └── models/     # model_registry.mm, dflash.mm, qwen4/, inkling2/
├── shaders/        # Offline-compiled Metal 3.0 / 3.1 / 4.0 shaders
├── tests/          # CTest pure-C++20 host suites and Metal GPU suites
├── scripts/        # Lint, CI GPU probe, reference parity, release packaging, golden text helpers
├── tools/
│   └── lasta/      # 100% native Swift + C++20 macOS vision/voice/captions assistant (Lasta.app / Lasta.dmg)
├── benchmarks/     # Head-to-head and quality/reliability harnesses
└── docs/           # Architecture, Qwen4 guide, benchmarks, guarantees, configuration
```

- [Lasta Native macOS Assistant](tools/lasta/README.md)
- [Architecture Overview](docs/architecture.md)
- [Qwen4-35B-A3B Guide](docs/qwen4.md)
- [Benchmarks & Methodology](docs/benchmarks.md)
- [Runtime Guarantees](docs/GUARANTEES.md)
- [CLI, HTTP API & Environment Reference](docs/configuration.md)
- [Security Policy](SECURITY.md)
- [Changelog](CHANGELOG.md)
- [Contributing](CONTRIBUTING.md)

## License

Released under the [MIT License](LICENSE).
