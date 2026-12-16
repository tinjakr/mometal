# CLI, HTTP API & Configuration Reference

## Subcommands

```bash
mometal serve     [<model>] [options]   # OpenAI + Anthropic HTTP server
mometal run       [<model>] -p <text>   # One-shot generation
mometal chat      [<model>] [options]   # Interactive terminal chat
mometal bench     [<model>] [options]   # Prefill & decode benchmark
mometal eval-ppl  [<model>] --tokens-file <csv> [--prefix-len 256] [--full-vocab-kl] [--compare-ane] [--save-ref | --eval-ref]
mometal verify    [<model>] --tokens 1,2,3 [--top 10]
mometal build-ane [<model>] [--out <dir>] [--format auto|w8a8|f16|i8] [--ane-rows N] [--workers N]
mometal pull      <org/repo|alias> [--revision REV] [--file NAME]
mometal doctor    [--json] [--memory-budget-mb N]
mometal cache     ls|rm [--cache-dir <dir>] [--all]
mometal triage    <model_dir|file.gguf> [--json]
mometal router    --route id=spec [--route ...] [--max-resident N] [--host 127.0.0.1] [--port 8089] [--cors-origin ORIGIN] [--api-key KEY]
mometal -V | --version | -h | --help
```

`<model>` accepts a local directory (safetensors or GGUF), a single `.gguf` file, a locally cached HuggingFace `org/repo` (`$HF_HUB_CACHE` / `~/.cache/huggingface/hub` / `~/models`), or a short alias (`qwen4`, `qwen4-dflash`, `qwen3.8`, `qwen3.5-9b`, `qwen3.5-4b`). It can be passed positionally or via `-m` / `--model`.

## CLI Flags

| Flag | Description |
|---|---|
| `-m, --model <spec>` | Local model directory, single `.gguf` file, cached HF `org/repo`, or alias (`qwen4`, `qwen3.8`) |
| `--model-name <id>` | Model ID returned by `/v1/models` (alias: `--served-model-name`) |
| `--host <addr>` / `--port <N>` | Bind address and port for `serve` / `router` (default: `127.0.0.1:8089`) |
| `-p, --prompt <text>` | Prompt text for `run` |
| `-n, --max-tokens <N>` | Maximum tokens to generate in `run`/`chat` (default: `256`) |
| `--max-seq <N>` | Maximum full-attention KV capacity (defaults: `min(131072, max_position_embeddings)` on `BlockGraphModel`, `32768` on Qwen4, `8192` on Inkling 2; alias: `--max-context`; lazy Radix slabs) |
| `--kv-bits 16\|8\|4` | Full-attention KV cache precision: 16-bit, 8-bit, or 4-bit (default: 8-bit; 16-bit default on LFM3 and Inkling 2) |
| `--sparse-kv-budget <N>` | Opt-in Quest query-aware block-sparse decode budget (`0` = exact dense) |
| `--temp <T>` | Sampling temperature (`0` = greedy argmax; server fallback when omitted from HTTP request) |
| `--top-k <K>` / `--top-p <P>` | Top-k cutoff (`20`) and nucleus top-p (`0.95`) |
| `--presence-penalty <P>` | Presence penalty for `run`/`chat` (default: `0.0`; rejected by `serve` so penalties only apply when sent in request JSON) |
| `--seed <N>` | RNG seed for stochastic sampling (default: `42`) |
| `--effort <level>` | Reasoning effort: `none\|minimal\|low\|medium\|high\|xhigh\|max` |
| `--system <text>` / `--raw` | System prompt or skip chat template in `run`/`chat` |
| `--dflash [auto\|off\|spec]` | DFlash 2 speculative drafter (default: `auto`; `--no-dflash` disables DFlash 2) |
| `--mtp <auto\|off\|dir>` | Built-in MTP speculative decoding for Inkling 2 (argument required; not supported on `BlockGraphModel` architectures) |
| `--mtp-depth <N>` | Inkling 2 MTP speculative draft depth (default: `3`) |
| `--no-pld` / `--suffix-dir <dir>` | Disable or feed SuffixCache / Wide-DAG prompt-lookup drafting (repeatable) |
| `--fast-lmhead <mode>` | Two-stage zero-cal `lm_head`: `off\|auto\|slc_q2\|slc_q4\|hq_q2\|hq_q4` (default: `auto`; `--invariant` forces `off`) |
| `--ane-split <off\|none\|auto\|N>` | Universal ANE-Split v2 (dynamic FWHT-W8A8) on `BlockGraphModel` across all 20 native quants: dense SwiGLU, GeGLU (incl. 2-half `SANDWICH_NORM`), and MoE shared experts (`auto` runs `<0.5s` hardware-agnostic roofline auto-calibration; policy-auto default, disabled by `--invariant`) |
| `--ane-models <dir\|auto\|off>` | ANE `.mlmodelc` directory (`off` forces GPU-only across all models; on Qwen4, `auto` engages 3-slot CoreML linear packs only on calibrated device classes, whereas `BlockGraphModel` uses hardware-agnostic `--ane-split auto` roofline calibration) |
| `--ane-tag <tag>` / `--ane-rows <N>` | Qwen4 ANE linear pack tag (`auto\|w8a8\|f16\|i8`) and rows/dispatch (`64..512`, default `256`) |
| `--ane-unaligned` | Enable mid-sequence unaligned CoreML ANE prefill spans on incremental turns (Qwen4) |
| `--vision-sock <path>` | Local Unix domain socket for zero-copy `MIVF` `IOSurface`/BGRA frame ingest (`miframe://` URLs) |
| `--dyn-prec <mode>` | Dynamic-precision MoE decode for Qwen4: `off\|hq\|q4\|fast` (default: `off`) |
| `--qtip-moe <mode>` | Qwen4 Apple9 Zero-LUT QTIP-256st MoE: `off\|fisher_c\|fisher_a\|fisher_e\|fisher_2\|fisher_16g\|fisher_w3\|fisher_hq\|r20\|r25\|r30\|r35` (default: `off`; auto-loaded when a standalone `<model_dir>/qtip_moe.bin` is present) |
| `--smc-particles <N>` | Feynman-Kac Twisted SMC parallel worlds in `run`/`bench`: `0` (off) or `2..16` |
| `--smc-beta <B>` / `--smc-ess <F>` | SMC tempering twist exponent (`1.5`) and ESS resampling threshold (`0.5`) |
| `--loop [auto\|off\|spec]` | Qwen4 recurrent-depth loop adapter (`--loop` discovers `sliderforthewin/Looped-Qwen4-35B-A3B`; `--no-loop` disables) |
| `--loop-depth <N>` | Qwen4 loop passes `T` (default: adapter default `3`; `1` disables looping) |
| `--loop-cd-omega <F>` / `--loop-cd-ref` | Qwen4 `LoopCD-Hidden` extrapolation weight and reference pass (`first\|prev`) |
| `--edit <path>` / `--edit-scale <F>` | Qwen4 FP32 runtime rank-r output projection and strength override |
| `--invariant` | Disable approximate/async-split fast paths (`FastLmHead` and `ANE-Split`) |
| `--cache-dir <dir>` | Enable checksummed disk-backed `MICACHE3` prefix cache |
| `--max-disk-cache-gb <N>` | Disk prefix cache cap (default: 6 GiB; `0` = unlimited) |
| `--min-cache-tokens <N>` | Minimum tokens before saving a `.micache` checkpoint to SSD (default: `1024`) |
| `--memory-budget-mb <N>` | `doctor`: memory cap in MiB for the reference checkpoint fit table |
| `--json` | Machine-readable JSON output (`doctor`, `triage`) |
| `--route <id=spec>` / `--max-resident <N>` | `router` mode model routes and resident child limit (default: `1`) |
| `--cors-origin <origin>` | Extra allowed browser origin, or `*` (`localhost` origins are always allowed) |
| `--api-key <key>` | Require `Authorization: Bearer <key>` or `x-api-key: <key>` (default: `$MOMETAL_API_KEY`; required for non-loopback binds) |
| `--no-keep-warm` | Disable periodic idle GPU/ANE keep-warm pings in `serve` |
| `--no-strip-attribution` | Keep `x-anthropic-billing-header` attribution blocks in Anthropic requests |
| `-c, --concurrency <N>` / `--shared-prefix <K>` | `bench` concurrent batched decode streams and shared COW prefix length |
| `--prompt-tokens <N>` / `--gen-tokens <N>` | `bench` prompt length (`128`) and decode length (`64`) |
| `--prefix-chunk <N>` / `--eval-score-tokens <N>` | `eval-ppl` fixed prefill chunk size and scored-token limit |
| `--tokens-file <path>` | Token CSV input for `eval-ppl` or `verify` |
| `--synthetic` | Use uniform random token IDs in `mometal bench` |
| `--no-nvfp4-act` | Inkling 2: skip NVFP4 activation rounding |
| `--allow-lossy-q4` | Permit Q4 repacking for non-Q4 checkpoints when explicitly requested |
| `--checked` / `--dispatch-log <path>` | Enable Checked Metal dispatch validation proxy and optionally write JSON dispatch tape |

## HTTP API (`mometal serve`)

| Endpoint | Description |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible chat completions (streaming SSE + non-streaming, tools, `reasoning_content`, `reasoning_effort`, vision) |
| `POST /v1/completions` | OpenAI-compatible text completions |
| `POST /v1/responses` | OpenAI Responses API (streaming SSE + non-streaming, tools, reasoning, vision) |
| `GET /v1/models` | Lists the active model (`--model-name` or auto-detected repo name; all routes in `router` mode) |
| `POST /v1/messages` | Native Anthropic Messages API (`thinking`, `tool_use`/`tool_result`, `cache_control`, vision, SSE) |
| `POST /v1/messages/count_tokens` | Token count for Anthropic message payloads |
| `POST /v1/messages/prewarm` · `/v1/prewarm` | Preemptible background prefix pre-prefill |
| `GET /health` · `GET /v1/status` | Health check, active model metadata, and server/router metrics |

In every text-generation route (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/completions`), penalties apply only when explicitly sent in the request body (`presence_penalty` defaults to `0.0`, `repetition_penalty` defaults to `1.0`), and `temperature: 0` resolves to pure argmax. Request bodies on `/v1/chat/completions` also support `"cache_prompt": true | false | "prefix"` (where `"prefix"` caches only the static system prefix for COW reuse across independent calls) and `"priority": "interactive" | "background"` to route background work to secondary batch slots without evicting the active live slot.

## Environment Variables

All runtime environment reads are centralized in `src/core/options.cpp` (`getenv_sites = 1`).

### Public Options
- `MOMETAL_API_KEY`: Default API key for `mometal serve` / `router` when `--api-key` is omitted.
- `MOMETAL_DFLASH_CACHE_DIR`: Extra search directory for `--dflash auto`.
- `MOMETAL_PSO_CACHE_DIR`: Override persistent `MTLBinaryArchive` shader cache directory.
- `MOMETAL_ANE_CACHE_DIR`: Override directory for ANE dynamic bundle and calibration caches (default: `~/.cache/mometal/ane`).
- `MOMETAL_TILE_CACHE_DIR`: Override packed weight tile cache directory.
- `MOMETAL_DYN_PREC`: Default dynamic-precision decode mode for Qwen4 (`off|hq|q4|fast`).
- `MOMETAL_MAX_BATCH_SEQS`: Override maximum concurrent batch sequences in `serve`.
- `MOMETAL_POWER_SAVE_WAIT=1`: Use power-saving wait instead of spin-wait for GPU completion.
- `MI_ALLOW_LOCAL_IMAGE_PATHS=1`: Allow loading local filesystem image paths in multimodal API requests (`data:` base64 URIs always work).
- `MI_LOCAL_IMAGE_ROOT`: Optional root directory confinement when `MI_ALLOW_LOCAL_IMAGE_PATHS=1` is enabled.
- `HF_HUB_CACHE` / `HF_HOME` / `HF_TOKEN`: Respected by `mometal pull` and when resolving `org/repo` model specs.

### Developer, Profiling & Reference Test Options
- `MOMETAL_FAST_LMHEAD`: Override `FastLmHead` mode (`off|auto|slc_q2|slc_q4|hq_q2|hq_q4`).
- `MOMETAL_ANE_SPLIT`: Override Universal ANE-Split v2 horizontal ANE-GPU MLP split (`off|none|auto|N`).
- `MOMETAL_QTIP_MOE` / `MOMETAL_SMC_PARTICLES` / `MOMETAL_SMC_BETA`: Override QTIP MoE or SMC settings.
- `MOMETAL_FORCE_METAL4=1` / `MOMETAL_DISABLE_METAL4=1`: Opt in or force off experimental Metal 4 NAX matmul kernels.
- `MOMETAL_SHADER_OVERRIDE_DIR`: Live shader directory override for local shader development.
- `MOMETAL_CHECKED=1`: Enable Checked Metal dispatch proxy validation.
- `MOMETAL_PROFILE=1`: Per-stage timing diagnostics.
- `MOMETAL_QWEN4_PROFILE=1` (or `2` for verify rounds): Per-stage GPU timing for Qwen4.
- `MOMETAL_QWEN4_CHUNK=N`: Cap Qwen4 prefill chunk size (default `2048`).
- `MOMETAL_QWEN4_ANE_FORMAT=w8a8|f16|i8`: Override default Qwen4 ANE linear pack format.
- `MOMETAL_QWEN4_DF_VOCAB=N` / `MOMETAL_QWEN4_DF_HEAD=q4|bs|auto`: Override Qwen4 DFlash 2 draft vocab size or head mode.
- `MOMETAL_QWEN4_NO_TREE=1`: Disable Qwen4 M=8 Adaptive BTV Tree (force 1D linear speculation).
- `MOMETAL_QWEN4_BKEYS_F32=1`: Keep QSA block keys in FP32 instead of FP16.
- `MOMETAL_QWEN38_GDN_FP32=1`: Keep `BlockGraphModel` GDN recurrent state in FP32.
- `MOMETAL_QWEN4_REF=/path` / `MOMETAL_QWEN4_QSA_REF=/path`: Enable real-model `mlx-lm` FP32 reference checks in `ctest`.
- *Note:* Test-only hooks (`MOMETAL_QWEN4_DUMP`, `MOMETAL_QWEN4_DUMP_LAYERS`, `MOMETAL_QWEN4_DUMP_LAST`, `MOMETAL_SIMULATE_RAM_GB`, `MOMETAL_QWEN4_TEST_THROW`) are compiled only into test binaries and stripped from the release `mometal` executable (`src/cli/options_release.cpp`).
