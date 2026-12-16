# Benchmarks

`h2h.py` compares `mometal` with other local Apple Silicon runtimes through their OpenAI-compatible HTTP APIs.

## Method

- **Weights:** Use the same public checkpoint (and matched drafter where supported) for every arm.
- **Isolation:** Keep one server alive at a time, pin sampling fields (`temperature: 0`, zero penalties), and verify effective engine configuration.
- **Timing:** Measure on the client across isolated fresh-server decode reps and warm long-context cells (with bootstrap ratio CI utilities in `h2h.py`). Prefill rate uses wall time to first token; decode rate uses steady-state inter-token wall time.
- **Clean-window rules:** AC power, Low Power Mode off, nominal thermal state, System Integrity Protection enabled, and no competing inference servers running.
- **Three tiers:**
  - **Same math:** Exact weights, GPU only, no drafter, 16-bit KV.
  - **Matched drafter:** Same drafter file in both engines.
  - **As shipped:** Each engine's default accelerations (ANE prefill, speculative decoding, 8-bit KV); reported separately from same-math kernel throughput.

## Scripts

- `h2h.py`: head-to-head benchmark harness (warm start, prefill, decode).
- `harden_suite.py`: quality and reliability checks (WikiText-2 perplexity and KL, HumanEval, long-context sweep).
- `eval_quest.py`: Quest block-sparse KV quality and speed evaluation.
- `tools/qwen4_stage_timeline.py`: per-stage GPU/ANE timeline breakdown for Qwen4.
