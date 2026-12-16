# Qwen4-35B-A3B Architecture & Features

`mometal` provides native Metal + ANE support for `mlx-community/Qwen4-35B-A3B-4bit` (and compatible variants), including its hybrid recurrent/sparse-attention backbone, 256-expert MoE, 3-gram PLE table, DFlash 2 speculative decoding, Open-Channel recurrent-depth looping, FP32 runtime output editing, and optional dynamic-precision / QTIP MoE compression.

## Model Execution Pipeline

- **40-layer hybrid trunk (30 Gated DeltaNet + 10 QSA attention):**
  - **Gated DeltaNet (GDN):** Chunkwise FP32 WY recurrence on prefill; fused ping-pong FP32 verify tape on speculative decode (`M = 1..8`).
  - **Qwen Sparse Attention (QSA):** Causal dense attention up to `indexer_budget` (`2048` tokens); past `2048`, each query attends to the top-512 four-token blocks scored by the QSA indexer plus its own partial block on paged `KV8`/`KV4`/`KV16` Radix KV slabs.
  - **Register-direct zero-`sKV` QSA kernels:** Unpacks paged KV directly into registers without threadgroup KV staging, using `BK=16` for decode/splits and `BK=32` for prefill.
- **4-stream HyperConnections (`HC=4`) & 256-expert MoE (`K=8` + shared):**
  - Register-direct MMA kernels handle `M = 1..16` decode and speculative verification across PLE, fused branch inputs, output+HC inject, LM head, and fused MoE routing + shared SwiGLU.
  - Optional MoE bandwidth compression modes: `--dyn-prec hq|q4|fast` (Cubic-246 + H_32) and `--qtip-moe fisher_c|fisher_a|fisher_e|fisher_2|fisher_16g|fisher_w3|fisher_hq|r20|r25|r30|r35` (Apple9 Zero-LUT QTIP-256st, `3.21 bpw` for `fisher_c`, `3.19 bpw` Shrunk-LDLQ for `fisher_hq`).
  - **Metal GPU QTIP-256st encoder, Shrunk-LDLQ & standalone Q8-spine checkpoints:** Encodes QTIP-256st weights on Metal GPU (with Hessian-conditioned Shrunk-LDLQ error feedback when built from BF16 weights) and accelerates prefill/verify with `4096`-slot (`M=512`) bucket sort, branchless `BM=16` dense MMA, 4-way/2-way Split-K sparse verify kernels, single-read `M<=8` shared-down reduction, tiled MMA router/shared expert (`MOE_ROUTERT_A16` + `BM=64`), and 3-slot ANE `PACK_SH` offload. Standalone checkpoints exported with `scripts/export_qtip_checkpoint.py` (`--q8-level spine` + portable `qtip_moe.bin`) auto-load in `<1 ms` with native Q8 HyperConnections (decode + `M=3..8` MMA8 + prefill), Q8 GDN/Attn projections, universal Q8 `FastLmHead`, Q8 DFlash 2 + BitScreen, and 3-slot CoreML ANE — dropping active weights to **`14.24 GB`** (`-5.03 GB` vs Q4) while improving 4k WikiText-2 parity vs true BF16 from `10.09` PPL / `74.4%` Top-1 (Q4) to **`8.11` PPL / `0.1377` KL / `86.13%` Top-1**, hitting **`2,216 tok/s`** 3-slot ANE prefill, **`215 tok/s`** DFlash 2 coding decode, and **`284 tok/s`** `B=4` batched decode on M4 Max.
- **3-gram Per-Layer Embeddings (PLE):** Memory-mapped via CPU `mmap(MADV_RANDOM)` so the n-gram table stays unwired outside GPU working-set allocations.

## Speculative Decoding (DFlash 2 + DynHorizon + PLD)

- **DFlash 2 (`--dflash auto`, default):** Auto-discovers `RadixArk/Qwen4-35B-A3B-Dflash2` (causal block-8 drafter tapping layers `[19, 23, 27, 31, 35]`).
- **Dynamic verify horizon (`DynHorizon`, `M* ∈ [1..8]`):** Selects per-round verify width from estimated acceptance survival probabilities.
- **GPU sampled candidate compaction:** `LogitCompactor` (`v2_logit_compact_*` in `shaders/common.metal`) filters target logits on GPU before exact rejection sampling.
- **Adaptive hybrid 1-bit BitScreen draft head:** Uses Q4 or Q8 MMA on the active vocabulary subset (`98,304` rows) and switches to exact-reranked 1-bit sign BitScreen for full-vocabulary (`248k`) drafting.
- **SuffixCache (`PLD`):** Drafts verbatim spans linearly from prompt/history and indexed `--suffix-dir` files (Wide-DAG tree speculation is disabled on GDN architectures); disable with `--no-pld`.

## 3-Slot ANE Prefill & Loop `T=3`

- **3-slot two-phase CoreML ANE prefill:** Works with macOS SIP enabled on calibrated device classes (currently Apple M4 Max; builds `L_in`, `L_out`, and `L_sh` linear packs from both MLX Q4 and MLX Q8 spines into `~/.cache/mometal/ane/` on first run, defaulting to `w8a8` on M4+ and `f16` on M1–M3, verified via 64-bit `mometal.sum`). Pass `--ane-unaligned` to engage ANE on mid-sequence incremental turns as well (`2,755 tok/s` cold prewarm on Q4, `2,255 tok/s` on `--qtip-moe fisher_c`, `2,216 tok/s` on Q8-spine + LDLQ `fisher_hq` QTIP with `0.0123` KL / `95.1%` Top-1 vs GPU). Packs can also be prebuilt with `mometal build-ane <model>`.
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
| **24 GB** | Standalone Q8-spine + LDLQ QTIP checkpoint (`~14.2 GB` mapped, near-BF16 accuracy, full DFlash 2 + 3-slot ANE) or `--qtip-moe fisher_c` (`~14.4 GB` mapped, `-4.9 GB` RAM) |

## Reasoning Effort Mapping

Qwen4 maps `reasoning_effort` onto four discrete modes: `none`/`off` → `off`, `minimal`/`low` → `low`, `medium`/`high` → `high`, `xhigh`/`max` → `xhigh`.
