# Qwen4-35B-A3B Architecture & Features

`mometal` provides native Metal + ANE support for `mlx-community/Qwen4-35B-A3B-4bit` (and compatible variants), including its hybrid recurrent/sparse-attention backbone, 256-expert MoE, 3-gram PLE table, DFlash 2 speculative decoding, Open-Channel recurrent-depth looping, FP32 runtime output editing, and optional dynamic-precision / QTIP MoE compression.

## Model Execution Pipeline

- **40-layer hybrid trunk (30 Gated DeltaNet + 10 QSA attention):**
  - **Gated DeltaNet (GDN):** Chunkwise FP32 WY recurrence on prefill; fused ping-pong FP32 verify tape on speculative decode (`M = 1..8`).
  - **Qwen Sparse Attention (QSA):** Causal dense attention up to `indexer_budget` (`2048` tokens); past `2048`, each query attends to the top-512 four-token blocks scored by the QSA indexer plus its own partial block on paged `KV8`/`KV4`/`KV16` Radix KV slabs.
  - **Register-direct zero-`sKV` QSA kernels:** Unpacks paged KV directly into registers without threadgroup KV staging, using `BK=16` for decode/splits and `BK=32` for prefill.
- **4-stream HyperConnections (`HC=4`) & 256-expert MoE (`K=8` + shared):**
  - Register-direct MMA kernels handle `M = 1..16` decode and speculative verification across PLE, fused branch inputs, output+HC inject, LM head, and fused MoE routing + shared SwiGLU.
  - Optional MoE bandwidth compression modes: `--dyn-prec hq|q4|fast` (Cubic-246 + H_32) and `--qtip-moe fisher_c|fisher_a|fisher_e` (Apple9 Zero-LUT QTIP-256st, `3.21 bpw` for `fisher_c`).
  - **Metal GPU QTIP-256st encoder & prefill kernels:** Encodes QTIP-256st weights on Metal GPU (cached under `~/.cache/mometal/qtip_moe_*.bin`) and accelerates prefill with `4096`-slot (`M=512`) bucket sort, branchless `BM=16` dense MMA, tiled MMA router/shared expert (`MOE_ROUTERT_A16` + `BM=64`), and 3-slot ANE `PACK_SH` offload — cutting mapped weight footprint from `19.27 GB` to `14.42 GB` (`-4.85 GB`) with `2,255 tok/s` cold 3-slot ANE prefill and `~334 ms` live vision TTFT on M4 Max.
- **3-gram Per-Layer Embeddings (PLE):** Memory-mapped via CPU `mmap(MADV_RANDOM)` so the n-gram table stays unwired outside GPU working-set allocations.

## Speculative Decoding (DFlash 2 + DynHorizon + PLD)

- **DFlash 2 (`--dflash auto`, default):** Auto-discovers `RadixArk/Qwen4-35B-A3B-Dflash2` (causal block-8 drafter tapping layers `[19, 23, 27, 31, 35]`).
- **Dynamic verify horizon (`DynHorizon`, `M* ∈ [1..8]`):** Selects per-round verify width from estimated acceptance survival probabilities.
- **GPU sampled candidate compaction:** `LogitCompactor` (`v2_logit_compact_*` in `shaders/common.metal`) filters target logits on GPU before exact rejection sampling.
- **Adaptive hybrid 1-bit BitScreen draft head:** Uses Q4 MMA on the active vocabulary subset and switches to exact-reranked 1-bit sign BitScreen for full-vocabulary drafting.
- **SuffixCache (`PLD`):** Drafts verbatim spans linearly from prompt/history and indexed `--suffix-dir` files (Wide-DAG tree speculation is disabled on GDN architectures); disable with `--no-pld`.

## 3-Slot ANE Prefill & Loop `T=3`

- **3-slot two-phase CoreML ANE prefill:** Works with macOS SIP enabled on calibrated device classes (currently Apple M4 Max; builds `L_in` and `L_sh` linear packs into `~/.cache/mometal/ane/` on first run, defaulting to `w8a8` on M4+ and `f16` on M1–M3, verified via 64-bit `mometal.sum`). Pass `--ane-unaligned` to engage ANE on mid-sequence incremental turns as well (`2,755 tok/s` cold prewarm on Q4, `2,255 tok/s` on `--qtip-moe fisher_c`). Packs can also be prebuilt with `mometal build-ane qwen4`.
- **Open-Channel Recurrent-Depth Looping (`--loop`):** Auto-discovers `sliderforthewin/Looped-Qwen4-35B-A3B` (`T=3`, looping `L12..27`; pass `--loop-depth 2` or `--loop-cd-omega` to adjust).
  - Uses Metal 3.1 `simdgroup_bfloat8x8` MMA on Apple9+ with Metal 3.0 `simdgroup_half8x8` fallback.
  - Supports Loop-Aware ANE prefill across looped visits.

## Runtime Output Editing (`--edit`)

Apply FP32 low-rank orthogonal output projections at runtime without rewriting checkpoint weights:

```bash
./build/mometal serve qwen4 \
  --edit ~/models/Qwen4-35B-A3B-OpenUncensored-edit.safetensors \
  --edit-scale 1.0
```

## Memory Sizing Guide

| Mac Unified RAM | Recommended Configuration |
|---|---|
| **32 GB – 128 GB** | Default (`mometal serve qwen4 --ane-unaligned`) — 3-slot CoreML ANE prefill (on calibrated Macs) + DFlash 2 + KV8 (`~19.3 GB` mapped) |
| **24 GB** | `--qtip-moe fisher_c` (`~14.4 GB` mapped, `-4.9 GB` RAM) or GPU-only Q4 (`--ane-models off`, optionally `--no-dflash`) |

## Reasoning Effort Mapping

Qwen4 maps `reasoning_effort` onto four discrete modes: `none`/`off` → `off`, `minimal`/`low` → `low`, `medium`/`high` → `high`, `xhigh`/`max` → `xhigh`.
