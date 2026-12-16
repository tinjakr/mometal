# Benchmarks & Methodology

Head-to-head and standalone benchmarks are driven by `mometal bench` and the Python harnesses under [`benchmarks/`](../benchmarks/README.md).

## Running Benchmarks Locally

```bash
# Built-in CLI benchmark (single-stream or concurrent batched)
./build/mometal bench /path/to/model --prompt-tokens 512 --gen-tokens 64
./build/mometal bench /path/to/model --prompt-tokens 512 --gen-tokens 64 --concurrency 4 --shared-prefix 256

# Head-to-head OpenAI API comparison
python3 benchmarks/h2h.py --help

# Quality and reliability suite (perplexity, KL, long context)
python3 benchmarks/harden_suite.py --help
```

## Methodology & Comparison Tiers

- **Same math:** Identical quantized weights, GPU-only execution, no speculative drafter, 16-bit KV cache, pinned greedy sampling (`temperature: 0`, zero penalties).
- **Matched drafter:** Same target weights and identical drafter checkpoint in both engines with pinned sampling fields.
- **As shipped:** Each engine's default accelerations (ANE prefill, speculative decoding, 8-bit KV, `FastLmHead`), reported separately from same-math kernel throughput.
- **Clean-window rules:** AC power, Low Power Mode off, nominal thermal state, macOS System Integrity Protection enabled, and one inference server running at a time.

## Measured Apple M4 Max Reference Points

Measured on Apple M4 Max (48 GiB unified RAM, macOS 26, Release ThinLTO build, SIP enabled):

| Model | Engine | Workload | Prefill | Decode | Notes |
|---|---|---|---:|---:|---|
| `Qwen3.8-27B-4bit` | Universal `BlockGraphModel` | 512p / 64g (`bench`, default DFlash 2 + Universal ANE-Split v2 + `FastLmHead`) | ~459 tok/s | ~96.5 tok/s | Packed tile cache `0.15 GB` (shared `lm_head` only) |
| `LFM3-1.7B-MLX4` | Universal `BlockGraphModel` | 512p / 64g (`bench`, GPU-only) | ~4,600 tok/s | ~404 tok/s | Hybrid conv + attention on unified blocks |
| `Qwen4-35B-A3B-4bit` | `Qwen4Model` | Plain decode (GPU-only) / DFlash 2 (`bench 512` / coding 256g) / `B=4` batched-spec | ~1,625 (GPU `M=512`) / ~2,755 tok/s (3-slot ANE) | 175.4 / 199.0–264.8 / 396.6 tok/s | 3-slot CoreML ANE (`--ane-unaligned`) + DFlash 2 + `DynHorizon`; `19.27 GB` mapped, `10.09` WikiText-2 PPL (`74.4%` BF16 Top-1), `~314 ms` live vision TTFT (`768px` `MIVF`) |
| `Qwen4-35B-A3B` (`--qtip-moe fisher_c`) | `Qwen4Model` | GPU-only `M=512` `bench` / 3-slot ANE `/v1/prewarm` | 1,422 / 2,255 tok/s | ~151.5 tok/s (M=1 `6.60 ms`) | `3.21 bpw` (`14.42 GB` mapped, `-4.85 GB` vs Q4); `M=512` + `BM=16` dense MMA + tiled router/shared + 3-slot ANE `PACK_SH`; `~334–336 ms` live vision TTFT |
| `Qwen4-35B-A3B` (Q8-spine + LDLQ `fisher_hq` QTIP) | `Qwen4Model` | Plain decode / DFlash 2 (`bench 512` / coding 256g) / `B=4` batched-spec / 3-slot ANE (`M=2048`–`3584`) | 1,470 (GPU `M=512`) / 2,208–2,216 tok/s (3-slot ANE) | 123.1 / 145.8–215.0 / 284.0 tok/s | `14.24 GB` mapped (`-5.03 GB` vs Q4); **WikiText-2 4k vs BF16: `8.11` PPL, `0.1377` KL, `86.13%` Top-1** (3-slot ANE: `8.12` PPL, `0.1355` KL, `85.64%` Top-1); `69.8%` DFlash 2 coding acceptance (`4.18 tok/rnd`) |

### Interactive Multimodal & Background Latency (Lasta on M4 Max)

Measured against a warm `mometal serve qwen4 --ane-unaligned --vision-sock ...` server:

- **Warm text turn (`slots[0]` pinned `[live]` KV):** `~40–60 ms` TTFT.
- **Live vision turn (`see_screen`, zero-copy `MIVF` `768px` IOSurface):** `~314 ms` TTFT (Q4) / `~334–336 ms` TTFT (`--qtip-moe fisher_c`).
- **Background live translation (`slots[1..8]`, `"cache_prompt": "prefix"`, `"priority": "background"`):** `~36–41 ms` TTFT with zero `slots[0]` KV eviction.
- **Cold 3-slot ANE `/v1/prewarm` (~3.7k system + tools prompt):** `1.35 s` (`2,755 tok/s`) on Q4, `1.54 s` (`2,255 tok/s`) on `--qtip-moe fisher_c`.

Use `mometal bench` and `benchmarks/h2h.py` on your own machine to verify numbers under your exact OS, thermal state, and checkpoint versions.
