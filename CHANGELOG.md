# Changelog

## Unreleased

### Lasta Native macOS Assistant (`tools/lasta/`)
- **100% native Swift + C++20 macOS app (`build/Lasta.app` / `build/Lasta.dmg`):** Zero-Python, zero-Homebrew-runtime menu-bar assistant powered by `mometal` (auto-bundles Abseil dylibs into `Contents/Frameworks/` and optionally embeds `mometal` via `--bundle-mometal --dmg`).
- **Dual-bus audio & Live Captions:** Embedded stereo MISO WebRTC AEC3 (`arm64` NEON) on Bus A for simultaneous double-talk over Mac speakers without ducking; activity-gated CoreAudio Process Tap (`CATapDescription`) + `vDSP` FFT speech-band VAD + `LocalAgreement-2` STT + zero-KV-collision background translation (`⌃⌥C`) on Bus B.
- **Zero-copy vision, silent HUD & defense-in-depth safety:** `MIVF` Unix-socket `IOSurface` screen capture + parallel Accessibility grounding, adaptive frosted-glass HUD + CoreAnimation screen annotations, strict read-only `shell` allowlist with secret-path hard deny, and nonce-framed audio-taint isolation.
- **First-run UX & diagnostics:** `--doctor`, `--self-test`, live menu-bar **Setup & Permissions** shortcuts to macOS Privacy & Security panes, actionable startup error guidance, and `tools/lasta/eval_lasta.py`.

### Qwen4 Prefill, Scheduler & QTIP-256st Acceleration
- **Restored 3-slot CoreML ANE prefill & unaligned spans (`--ane-unaligned`):** Restores full 3-slot CoreML ANE throughput on Qwen4 (`2,755 tok/s` cold prewarm on M4 Max) and supports mid-sequence unaligned ANE spans for incremental multimodal turns.
- **Metal GPU QTIP-256st encoder & `M=512`/`BM=16` prefill (`--qtip-moe`):** Moves QTIP-256st encoding onto Metal GPU, uncaps MoE bucket sort to `4096` slots (`M=512`), adds branchless `BM=16` dense MMA + tiled MMA router/shared expert kernels, and enables 3-slot ANE `PACK_SH` offload — cutting Qwen4-35B-A3B mapped weight footprint from `19.3 GB` to `14.4 GB` (`-4.9 GB`) while boosting cold 3-slot ANE prewarm `2.26×` (`3.49 s → 1.54 s`, `2,255 tok/s`) and live vision TTFT `1.82×` (`~600 ms → ~334 ms`).
- **Prefix-only background caching & zero-copy vision ingest:** Adds `"cache_prompt": "prefix"` + `"priority": "background"` in `BatchScheduler` (COW prefix reuse on `slots[1..8]` with zero eviction of `slots[0]` live sessions) and local `MIVF` Unix-socket `IOSurface` frame ingest (`--vision-sock`) with T=2 temporal pair packing.

## Version `1.5.0`

### Universal Block Engine & Release Cleanup
- **Universal `BlockGraphModel` engine:** Unified declarative execution across Llama, Mistral, Mixtral, Qwen2/2.5/3/3.5/3.8 (dense & MoE), Gemma 2/3, and LFM3 over 20 native quantization formats (MLX Q4/Q6/Q8, FP8 E4M3, BF16/FP16/FP32, OCP MXFP4, and 12 GGUF formats). GGUF covers standard transformer architectures (`llama`, `mistral`, `mixtral`, `qwen2`, `qwen2_moe`, `qwen3`, `qwen3_moe`, `gemma2`, `gemma3`), while hybrid architectures (`qwen38`, `qwen3_5_moe`, `lfm3`, `qwen4`, `inkling2`) are safetensors-only.
- **Universal speculation & acceleration:** Block-8 DFlash 2 drafter with CB1/CB2 overlapped M=8 Adaptive BTV Tree verification, Universal ANE-Split v2 (dynamic FWHT-W8A8 horizontal ANE-Split across all 20 native quants covering dense SwiGLU, GeGLU, 2-half `SANDWICH_NORM`, and MoE shared experts with hardware-agnostic `<0.5s` roofline auto-calibration and `MOMETAL_ANE_CACHE_DIR`), multi-quant two-stage `FastLmHead`, Quest sparse KV decode, SuffixCache / Wide-DAG prompt lookup, and multimodal Vision + 3D MRoPE with RAM/disk prefix caching.
- **Offline shader precompilation:** All embedded Metal 3.0/3.1/4.0 libraries and all 7 companion `.metallib` archives (`universal_linear`, `universal_moe`, `block_gate2`, `ane_dyn_split`, `fast_lmhead`, `qtip_moe`, `smc_twist`) are precompiled at build time and bundled in standalone release packages.
- **Server & router hardening:** OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`), Anthropic (`/v1/messages`), continuous batching, `MICACHE3` disk prefix cache, non-loopback `--api-key` enforcement, and `mometal router` child-process parent-PID watchdog.

### Earlier Verified Milestones
- **M0:** Core build, binary hygiene, and server default contracts.
- **M1:** Offline TFC Metal shaders, pure-C++20 tokenizer/chat templates, and speculative host gates.
- **M2:** OpenAI + Anthropic HTTP server, continuous batching scheduler, byte budgets, and parser fuzzing.
- **M3–M5:** Qwen4-35B-A3B (GDN + QSA + 256-expert MoE + 3-slot CoreML ANE + Loop + `--edit`), multi-model `mometal router`, and `mometal triage` / `mometal doctor`.
