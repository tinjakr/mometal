# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in `mometal` (including HTTP request parsing,
tokenizer/JSON/GGUF/safetensors input handling, cache file handling, or authentication),
please report it privately by opening a GitHub Security Advisory on this repository or
contacting the maintainer directly. Please do not open a public issue with exploit details
before a fix is available.

## Threat Model & Defaults

`mometal` ships a native HTTP server (`mometal serve`) intended for local and trusted-LAN
inference on Apple Silicon:

- **Loopback by default:** `mometal serve` binds to `127.0.0.1:8089` unless `--host` is explicitly set.
- **API authentication:** Passing `--api-key <key>` (or `MOMETAL_API_KEY`) enforces
  `Authorization: Bearer <key>` or `x-api-key: <key>` on every inference route.
  Both `mometal serve` and `mometal router` refuse to bind non-loopback addresses without `--api-key`.
- **CORS:** Localhost origins are permitted by default; additional browser origins require
  explicit `--cors-origin`.
- **Local image paths:** Multimodal API requests accept inline `data:` base64 URIs by default;
  reading local filesystem image paths is disabled unless `MI_ALLOW_LOCAL_IMAGE_PATHS=1` is set
  (optionally confined to a root directory via `MI_LOCAL_IMAGE_ROOT`).
- **Public Apple frameworks & SIP-safe defaults:** The default build links only public Apple
  frameworks, contains no private framework `dlopen`/class lookups, and uses only SIP-safe CoreML
  Neural Engine APIs.
- **Untrusted checkpoints & inputs:** Memory-mapped GGUF/safetensors loaders, JSON/HTTP parsers,
  and disk prefix cache readers (`MICACHE3`) treat external files and network inputs as untrusted;
  fuzzing, fault injection, and ASan/UBSan checks run in `ctest -L host` and CI.
