<p align="center">
  <img src="AppIcon.png" width="128" alt="Lasta app icon — abstract swallow diving off Stari Most in Mostar" />
</p>

# Lasta (`Lasta.app`)

**Lasta** *(swallow)* is a 100% local, zero-Python, native macOS vision, voice, live-caption, and computer-use assistant powered by [`mometal`](../../README.md) on Apple Silicon.

## Why Lasta

- **100% Native Swift & C++ (`build/Lasta.app`) — Zero Python Runtime**:
  - Single native macOS menu-bar `.app` bundle (`LSUIElement`, ~3 MB Swift binary + embedded WebRTC AEC3 static library + bundled Abseil dylibs in `Contents/Frameworks/` — **zero Homebrew or Python runtime dependencies**).
  - Optional `--bundle-mometal` embeds `build/mometal` directly inside `Lasta.app`, and `--dmg` produces a drag-to-`/Applications` `build/Lasta.dmg`.
- **Co-Designed with `mometal` for Sub-Second Local Latency (Apple M4 Max)**:
  - Zero-copy `IOSurface` / raw BGRA (`MIVF` Unix socket, automatic JPEG fallback if no socket is active) screen capture (`~21 ms`) + parallel Accessibility tree snapshot (`<=18` elements).
  - Single append-only conversation pinned to `slots[0]` (`[live]` KV cache): **`~40–60 ms` warm text TTFT**, **`~314–335 ms` live vision TTFT**, **`150–230 tok/s`** speculative decode with DFlash2.
  - Zero-KV-collision background translation on `slots[1..8]` (`"cache_prompt": "prefix"`, `"priority": "background"`, **`~36–41 ms` TTFT**).
  - Supports `--qtip-moe fisher_c` (`3.21 bpw`): cuts Qwen4-35B-A3B mapped weight footprint from **`19.3 GB` → `14.4 GB`** (`-4.9 GB` RAM) with `~334 ms` live vision TTFT and `1.54 s` 3-slot ANE cold prewarm.
- **Silent Glass HUD + On-Screen Annotations**:
  - Top-Right pure-AppKit adaptive frosted glass HUD (`0 px` idle, micro-toasts, 30 Hz streaming micro-markdown with clickable verified local `~/paths`, 1-click Copy/Insert/Pin, fail-closed confirmation cards).
  - Click-through CoreAnimation screen annotations (`box`, `ring`, `arrow`, `step`, `label` anchored to Accessibility elements or `0..1000` coords; auto-clears on app/Space switch, scroll, click, or `Esc`).
- **Dual-Bus Echo-Cancelled Audio & Live Captions**:
  - **Bus A (Clean User Voice)**: Input-only CoreAudio AUHAL + embedded **Stereo MISO WebRTC AEC3** (`arm64` NEON static library, `34–45 dB` ERLE over MacBook speakers — eliminates YouTube/music bleed during simultaneous double-talk without ducking speakers or degrading AirPods A2DP).
  - **Bus B (System Audio & Live Captions)**: Activity-gated CoreAudio Process Tap (`CATapDescription`, zero purple screen-recording dot, `0%` idle CPU, 180 s rolling PCM ring) feeding pure-`vDSP` FFT speech-band VAD (`0.029 ms/chunk`), Growing-Window `LocalAgreement-2` STT, and Bottom-Center dark-glass Live Captions / Live Translation (`⌃⌥C`).
- **Defense-in-Depth Safety**:
  - `shell` runs a strict read-only allowlist (`zsh -fc`, bounded `4 KB` stdout / `2 KB` stderr) + hard-denies secret paths (`~/.ssh`, `~/.aws`, Keychain, browser Login Data, `.env`). Any write/delete/script/network command requires explicit confirmation with the full untruncated command preview.
  - System audio transcripts (`hear_audio`) are wrapped in per-call nonce `<audio_data id="xxxx">` boundaries and structurally taint the turn so spoken prompt injection in a video or call can never trigger side effects without explicit confirmation.

## Quick Start

### Prerequisites
- macOS 15.0+ on Apple Silicon (M1–M4)
- `mometal` built (`cmake --build build --target mometal -j`) + a local multimodal model pulled via `mometal pull`:
  - **32 GB+ Mac:** `mometal pull qwen4` (`Qwen4-35B-A3B-4bit`, ~19.3 GB; optional `mometal pull qwen4-dflash`)
  - **24 GB Mac:** `mometal pull qwen4` + `--qtip-moe fisher_c` (~14.4 GB mapped)
  - **8–16 GB Mac:** `mometal pull qwen3.5-9b` (~5.6 GB) or `mometal pull qwen3.5-4b` (~2.8 GB) — full vision + tools via `BlockGraphModel`
- Build-time tools for WebRTC AEC3: `brew install meson ninja abseil` *(runtime `.app` bundle has zero Homebrew dependencies)*
- **Optional** for Push-to-Talk, Always-Listening, & Live Captions — 1-line Homebrew install of local ANE Parakeet-TDT-v3 STT (`speech-server`):
  ```bash
  brew install speech
  speech-server --port 8091
  ```
  *(Any OpenAI-compatible `/v1/audio/transcriptions` server such as `whisper-server` or `mlx-whisper` also works via `LASTA_SPEECH_URL`. Text HUD `⌥Space`, vision, annotations, and OS tools work out of the box without STT.)*

### Build `Lasta.app` (and optional `.dmg`)

```bash
# Build portable build/Lasta.app (auto-bundles Abseil dylibs into Contents/Frameworks)
bash tools/lasta/build_app.sh

# Embed build/mometal + 7 companion .metallib shaders inside Lasta.app and package build/Lasta.dmg
bash tools/lasta/build_app.sh --bundle-mometal --dmg
```

### Verify Permissions & Services (`--doctor`)

```bash
./build/Lasta.app/Contents/MacOS/Lasta --doctor
```

You can also inspect and grant permissions directly from the menu bar via **Lasta → Setup & Permissions** (opens the exact macOS Privacy & Security panes for Screen Recording, Accessibility, Input Monitoring, and Microphone).

### macOS Gatekeeper (Prebuilt `Lasta.dmg`)

Because local / community builds of `Lasta.dmg` are not notarized with a paid Apple Developer ID certificate, macOS Gatekeeper may quarantine a downloaded `.app` on first launch. Either:

- Remove the quarantine attribute after dragging `Lasta.app` into `/Applications`:
  ```bash
  xattr -cr /Applications/Lasta.app
  ```
- Or build and locally sign directly from source (zero Gatekeeper warning, stable TCC permissions across rebuilds):
  ```bash
  bash tools/lasta/build_app.sh --bundle-mometal
  ```

### Run

```bash
# 1. Start mometal (standard Q4 ~19.3 GB, or add --qtip-moe fisher_c for ~14.4 GB)
./build/mometal serve qwen4 --host 127.0.0.1 --port 8089 --ane-unaligned \
  --vision-sock /tmp/mometal-lasta-vision-8089.sock

# 2. Launch Lasta (menu bar + silent HUD)
open build/Lasta.app

# Or run directly from terminal:
./build/Lasta.app/Contents/MacOS/Lasta --url http://127.0.0.1:8089
./build/Lasta.app/Contents/MacOS/Lasta --url http://127.0.0.1:8089 "What is on my screen?"
./build/Lasta.app/Contents/MacOS/Lasta --url http://127.0.0.1:8089 --repl
```

### Configuration (Optional Environment Variables & Custom Vocabulary)

| Variable | Description |
|---|---|
| `LASTA_URL` | Default `mometal` server URL (default `http://127.0.0.1:8089`) |
| `LASTA_MODEL` | Default model alias/path when auto-spawning `mometal` (default `qwen4`) |
| `LASTA_QTIP_MOE` | Optional `--qtip-moe` mode when auto-spawning (`off\|fisher_c\|fisher_a\|fisher_e`) |
| `LASTA_SPEECH_URL` | Local OpenAI-compatible STT endpoint (default `http://127.0.0.1:8091/v1/audio/transcriptions`) |
| `LASTA_STT_MODEL` | Model name sent in STT multipart requests (default `parakeet`) |
| `LASTA_VOCAB_FILE` | Path to optional vocabulary / phonetic ASR fix file (default `~/.config/lasta/vocab.txt`) |
| `MOMETAL_BIN` | Explicit path to `mometal` binary |

Example `~/.config/lasta/vocab.txt`:
```text
# Custom terms and phonetic speech-to-text fixes
mometal
Cue Tip -> QTIP
Pasta -> Lasta
```

## Shortcuts (Silent HUD Mode)

| Shortcut | Action |
|---|---|
| **Hold `Right ⌘`** | Push-to-Talk voice input (chord-safe: `Right ⌘ + C/V/Tab` cancels silently) |
| **Double-Tap `Right ⌘`** | Toggle continuous **Always-Listening** hands-free mode over AEC3-cleaned mic |
| **`⌥Space` (tap)** | Quick-Type HUD input (`↑`/`↓` recalls recent transcripts) |
| **`⌥Space` (hold ≥200 ms)** | Push-to-Talk (works even under Secure Keyboard Entry) |
| **`⌃⌥C`** | Toggle Bottom-Center Live Captions / Live Translation panel |
| **`Esc`** | Context-smart cancel (recording / stream / confirmation / drawings; passes through to Vim/Terminal when idle) |
| **`⌃⌥↩` / `⌃⌥⎋`** | Approve / deny an active confirmation card without stealing focus |

## Tests & Live Evals

```bash
# Native Swift offline self-test suite (178 checks)
./build/Lasta.app/Contents/MacOS/Lasta --self-test

# Zero-dependency live end-to-end eval against local mometal (:8089)
python3 tools/lasta/eval_lasta.py
```
