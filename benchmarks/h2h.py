#!/usr/bin/env python3
"""
Head-to-head benchmark of local LLM runtimes over their OpenAI-compatible HTTP APIs.

One method for every engine:
  * a fresh server per arm, one server alive at a time, the same public weights
  * timing on the client: TTFT = first streamed delta, prefill tok/s = prompt_tokens / TTFT,
    decode tok/s = (completion_tokens - 1) / (last delta - first delta)
  * a random nonce at the start of every prompt, so no prefix cache can help
  * memory = system-wide peak of (wired + compressor) above the pre-launch baseline, sampled twice a
    second. Process footprints are not comparable across engines: mmap-ed weights are not in phys_footprint.
  * temperature 0, thinking off, every engine at its defaults unless the arm says otherwise

  h2h.py prompts --model DIR --out prompts.json     # needs `datasets` and `transformers`
  h2h.py run     --model DIR --dflash DIR --out DIR [--arms a,b] [--cells decode,4k,32k] [--reps 3]
  h2h.py report  --out DIR                           # summary.json and table.md from raw.jsonl

`run` and `report` use the standard library only.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import random
import re
import secrets
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = 8099
URL = f"http://127.0.0.1:{PORT}"
GIB = float(1024 ** 3)
SPLASH_MODEL = "mlx-community/Qwen3.8-27B-4bit"

# The same four tasks as benchmarks/harden_suite.py GREEDY_PROMPTS.
DECODE_PROMPTS = [
    ("cpp_spsc", "Write a complete, production-quality C++20 lock-free single-producer single-consumer (SPSC) ring buffer template class with cache-line padding, power-of-two capacity, acquire/release memory ordering, try_push, try_pop, and a short main() benchmark."),
    ("py_lru", "Write a clean Python 3.12 async LRU cache class with per-entry TTL expiration, asyncio.Lock safety, hit/miss statistics, max_size eviction, and 4 unit tests using asyncio.run()."),
    ("cpp_refactor", """Refactor the following C++ class to add std::shared_mutex thread safety, RAII lock guards, explicit error handling with std::expected, and a batch_insert() method while preserving the existing API style:

```cpp
class MetricsRegistry {
public:
    void increment(const std::string& name, int64_t delta = 1) {
        counters_[name] += delta;
    }
    int64_t get(const std::string& name) const {
        auto it = counters_.find(name);
        return it == counters_.end() ? 0 : it->second;
    }
    void set_gauge(const std::string& name, double value) {
        gauges_[name] = value;
    }
    double get_gauge(const std::string& name) const {
        auto it = gauges_.find(name);
        return it == gauges_.end() ? 0.0 : it->second;
    }
    void reset() {
        counters_.clear();
        gauges_.clear();
    }
private:
    std::unordered_map<std::string, int64_t> counters_;
    std::unordered_map<std::string, double> gauges_;
};
```"""),
    ("prose", "Explain in clear technical detail how Apple Silicon unified memory, Metal simdgroup_matrix AMX tiles, and KV-cache quantization interact to determine LLM prefill versus decode bottlenecks."),
]
TASK_NAMES = {"cpp_spsc": "C++ ring buffer", "py_lru": "Python LRU cache", "cpp_refactor": "C++ refactor", "prose": "Technical prose"}
ROW_ORDER = [
    "mometal-exact", "mometal-gpu-kv8", "omlx-exact", "mlx-lm-latest", "mlx-lm", "mlx-vlm-exact", "llama-cpp-f16kv",
    "mometal-matched", "omlx-matched", "mlx-vlm-dflash",
    "mometal-shipped", "mometal-coreml", "mometal-coreml-r256", "mometal-gpu-dflash",
    "mometal-split", "splash", "splash-mlx",
    "omlx-accel", "llama-cpp-kv8", "ollama",
]
TIER_LABELS = {
    "same-math": "Same math",
    "matched-drafter": "Matched drafter",
    "as-shipped": "As shipped",
    "A": "Same math",
    "B": "As shipped",
}
DECODE_TOKENS = 384
LONG_TOKENS = 64
LONG_TARGETS = {"4k": 4096, "16k": 16384, "32k": 32000, "128k": 127000}
_LAST_REQ_TS = None

ARM_WARNING_PATTERNS = [
    (re.compile(r"forced to SSD|offload(?:ed|ing)? .* to (?:disk|SSD)", re.I), "weights_offloaded_to_ssd"),
    (re.compile(r"falling back to GPU-only", re.I), "fallback_gpu_only"),
    (re.compile(r"out of memory|MTLCommandBufferStatusError", re.I), "gpu_error_or_oom"),
]


def _setup_omlx_base(out_dir, tag, model_dir, model_name, model_cfg):
    base = os.path.join(out_dir, f"_omlx_{tag}")
    shutil.rmtree(base, ignore_errors=True)
    mdir = os.path.join(base, "models")
    os.makedirs(mdir, exist_ok=True)
    if model_dir and os.path.exists(model_dir):
        os.symlink(os.path.realpath(model_dir), os.path.join(mdir, model_name))
    if model_cfg:
        with open(os.path.join(base, "model_settings.json"), "w") as f:
            json.dump({"version": 4, "models": {model_name: model_cfg}}, f, indent=2)
    return base, mdir


def _find_cached_gguf(suite):
    if suite == "qwen4":
        pat = "~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-Q4_K_M/*00001-of-*.gguf"
    else:
        pat = "~/.cache/huggingface/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots/*/Qwen3.8-27B-UD-Q4_K_M.gguf"
    pats = sorted(glob.glob(os.path.expanduser(pat)))
    return pats[-1] if pats else None


def arms(a):
    """Unified arm catalogue for qwen38 and qwen4 suites across three comparison tiers:
    same-math, matched-drafter, and as-shipped."""
    suite = getattr(a, "suite", "qwen38")
    m, d, b = a.model, a.dflash, a.bin
    max_ctx = "32768" if suite == "qwen4" else "65536"
    std = ["decode", "4k", "16k"] if suite == "qwen4" else ["decode", "4k", "32k"]
    mo = [b, "serve", "--model", m, "--host", "127.0.0.1", "--port", str(PORT), "--max-seq", max_ctx]
    gpu = ["--ane-models", "off", "--ane-split", "off"]
    nodraft = ["--dflash", "off", "--no-pld"]

    omlx_bin = os.path.join(REPO, "benchmarks", "engines", "omlx-latest", "bin", "omlx")
    mlxlm_bin = os.path.join(REPO, "benchmarks", "engines", "mlx-lm-latest", "bin", "mlx_lm.server")
    mlxvlm_bin = os.path.join(REPO, "benchmarks", "engines", "mlx-vlm-latest", "bin", "mlx_vlm.server")
    splash_bin = shutil.which("splash") or "splash"
    llama_bin = shutil.which("llama-server") or "llama-server"
    ollama_bin = "/Applications/Ollama.app/Contents/Resources/ollama"
    if not os.path.exists(ollama_bin):
        ollama_bin = shutil.which("ollama") or "ollama"
    gguf = getattr(a, "gguf", None) or _find_cached_gguf(suite)

    model_slug = "Qwen4-35B-A3B-4bit" if suite == "qwen4" else "Qwen3.8-27B-4bit"
    splash_repo = "mlx-community/Qwen4-35B-A3B-4bit" if suite == "qwen4" else SPLASH_MODEL
    out_dir = getattr(a, "out", "/tmp/mometal_h2h_tmp")
    os.makedirs(out_dir, exist_ok=True)
    omlx_exact_base, omlx_exact_mdir = _setup_omlx_base(out_dir, f"{suite}_exact", m, model_slug, {})
    omlx_matched_base, omlx_matched_mdir = _setup_omlx_base(out_dir, f"{suite}_matched", m, model_slug, {
        "dflash_enabled": True,
        "dflash_draft_model": d,
        "dflash_verify_mode": "adaptive",
        "qwen35_ane_prefill_enabled": False,
        "turboquant_kv_enabled": True,
        "turboquant_kv_scheme": "affine8",
        "turboquant_kv_bits": 8,
    })
    omlx_accel_base, omlx_accel_mdir = _setup_omlx_base(out_dir, f"{suite}_accel", m, model_slug, {
        "dflash_enabled": True,
        "dflash_draft_model": d,
        "dflash_verify_mode": "adaptive",
        "qwen35_ane_prefill_enabled": True,
        "turboquant_kv_enabled": True,
        "turboquant_kv_scheme": "affine8",
        "turboquant_kv_bits": 8,
    })

    def mlx_arm(server):
        py = os.path.join(os.path.dirname(os.path.realpath(server)), "python")
        py = py if os.path.exists(py) else os.path.join(os.path.dirname(server), "python")
        ver = sh([py if os.path.exists(py) else sys.executable, "-c",
                  "import mlx_lm, mlx.core as mx; print(mlx_lm.__version__ + ' (mlx ' + mx.__version__ + ')')"])
        return dict(tier="same-math", engine="mlx-lm", label=f"mlx-lm {ver}: defaults", model_id=m, cells=std,
                    cmd=[server, "--model", m, "--host", "127.0.0.1", "--port", str(PORT),
                         "--chat-template-args", '{"enable_thinking": false}'])

    table = {
        "mometal-exact": dict(tier="same-math", engine="mometal", label="mometal: GPU only, no drafter, 16-bit KV",
                              cmd=mo + gpu + nodraft + ["--invariant", "--kv-bits", "16"], cells=std),
        "mometal-gpu-kv8": dict(tier="same-math", engine="mometal", label="mometal: GPU only, no drafter, 8-bit KV",
                                cmd=mo + gpu + nodraft + ["--invariant", "--kv-bits", "8"], cells=["decode"]),
        "omlx-exact": dict(tier="same-math", engine="omlx", label="oMLX: custom kernels, no drafter, 16-bit KV",
                           cmd=[omlx_bin, "serve", "--base-path", omlx_exact_base, "--model-dir", omlx_exact_mdir,
                                "--no-hf-cache", "--host", "127.0.0.1", "--port", str(PORT), "--no-cache", "--headless"],
                           env={"OMLX_BASE_PATH": omlx_exact_base}, cells=std),
        "mometal-matched": dict(tier="matched-drafter", engine="mometal",
                                label="mometal: GPU only + matched DFlash 2, 8-bit KV",
                                cmd=mo + gpu + ["--dflash", d, "--kv-bits", "8"], cells=std),
        "omlx-matched": dict(tier="matched-drafter", engine="omlx",
                             label="oMLX: GPU only + matched DFlash 2, affine8 KV",
                             cmd=[omlx_bin, "serve", "--base-path", omlx_matched_base, "--model-dir", omlx_matched_mdir,
                                  "--no-hf-cache", "--host", "127.0.0.1", "--port", str(PORT), "--no-cache", "--headless"],
                             env={"OMLX_BASE_PATH": omlx_matched_base}, cells=std),
        "mometal-shipped": dict(tier="as-shipped", engine="mometal",
                                label=("mometal: default SIP-safe CoreML ANE + DFlash 2, 8-bit KV"
                                       if suite == "qwen4"
                                       else "mometal: default ANE-Split auto + DFlash 2, 8-bit KV"),
                                cmd=mo + ["--dflash", d, "--kv-bits", "8"], cells=std),
        "mometal-gpu-dflash": dict(tier="as-shipped", engine="mometal",
                                   label="mometal: GPU only + DFlash 2, 8-bit KV",
                                   cmd=mo + gpu + ["--dflash", d, "--kv-bits", "8"], cells=std),
        "splash-mlx": dict(tier="as-shipped", engine="splash", label="Splash: defaults on MLX 4-bit",
                           cmd=[splash_bin, "serve", "--model", splash_repo]
                               + (["--model-dir", m] if m and os.path.isdir(m) else [])
                               + (["--draft-model", d] if d and os.path.isdir(d) else [])
                               + ["--offline", "--language-only",
                                  "--no-webui", "--port", str(PORT), "--max-context", max_ctx,
                                  "--max-cache-disk", "0", "--idle-release", "off", "--reasoning-effort", "none"],
                           cells=std),
        "omlx-accel": dict(tier="as-shipped", engine="omlx", label="oMLX: ANE prefill + DFlash 2, affine8 KV",
                           cmd=[omlx_bin, "serve", "--base-path", omlx_accel_base, "--model-dir", omlx_accel_mdir,
                                "--no-hf-cache", "--host", "127.0.0.1", "--port", str(PORT), "--no-cache", "--headless"],
                           env={"OMLX_BASE_PATH": omlx_accel_base, "OMLX_QWEN35_ANE_COMPILE_CACHE": "1"}, cells=std),
    }
    if suite == "qwen38":
        table["mlx-lm"] = mlx_arm(shutil.which("mlx_lm.server") or "mlx_lm.server")
        if os.path.exists(mlxlm_bin):
            table["mlx-lm-latest"] = mlx_arm(mlxlm_bin)
        if os.path.exists(mlxvlm_bin):
            table["mlx-vlm-exact"] = dict(tier="same-math", engine="mlx-vlm", label="mlx-vlm: defaults (no drafter, 16-bit KV)",
                                          model_id=m, wait_health=True,
                                          cmd=[mlxvlm_bin, "--model", m, "--host", "127.0.0.1", "--port", str(PORT)], cells=std)
            table["mlx-vlm-dflash"] = dict(tier="matched-drafter", engine="mlx-vlm", label="mlx-vlm: DFlash 2 + 8-bit KV",
                                           model_id=m, wait_health=True,
                                           cmd=[mlxvlm_bin, "--model", m, "--draft-model", d, "--draft-kind", "dflash",
                                                "--kv-bits", "8", "--host", "127.0.0.1", "--port", str(PORT)], cells=std)
        table["mometal-split"] = dict(tier="as-shipped", engine="mometal",
                                      label="mometal: dynamic FWHT ANE-Split + DFlash 2, 8-bit KV",
                                      cmd=mo + ["--ane-split", "auto", "--dflash", d, "--kv-bits", "8"],
                                      cells=std + ["128k"], expect_ane_split=True)
        table["splash"] = table["splash-mlx"]
        table["ollama"] = dict(tier="as-shipped", engine="ollama", label="Ollama: defaults",
                               cmd=[ollama_bin, "serve"], env={"OLLAMA_HOST": f"127.0.0.1:{PORT}"},
                               cells=["decode", "4k"])

    if gguf and os.path.exists(gguf):
        llama_base = [llama_bin, "-m", gguf, "--host", "127.0.0.1", "--port", str(PORT),
                      "-c", max_ctx, "-np", "1", "-fa", "on", "-ngl", "99",
                      "-cram", "0", "--reasoning", "off", "--reasoning-budget", "0", "--no-webui"]
        table["llama-cpp-f16kv"] = dict(tier="same-math", engine="llama.cpp",
                                        label="llama.cpp: GGUF, Metal FA, f16 KV",
                                        cmd=llama_base + ["-ctk", "f16", "-ctv", "f16"], cells=std)
        table["llama-cpp-kv8"] = dict(tier="as-shipped", engine="llama.cpp",
                                      label="llama.cpp: GGUF, Metal FA, q8_0 KV",
                                      cmd=llama_base + ["-ctk", "q8_0", "-ctv", "q8_0"], cells=std)
    return table


# ---------------------------------------------------------------- system probes

def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:
        return f"<{e}>"


def vm_stat():
    out = sh(["vm_stat"])
    page = int(re.search(r"page size of (\d+) bytes", out).group(1))
    g = lambda name: int(re.search(rf"{name}:\s+(\d+)\.", out).group(1)) * page
    return {"wired": g("Pages wired down"), "compressor": g("Pages occupied by compressor"), "free": g("Pages free"),
            "anonymous": g("Anonymous pages"), "file_backed": g("File-backed pages")}


def swap_used_mb():
    m = re.search(r"used = ([\d.]+)M", sh(["sysctl", "-n", "vm.swapusage"]))
    return float(m.group(1)) if m else -1.0


def tree(pid):
    pids, todo = [], [str(pid)]
    while todo:
        p = todo.pop()
        pids.append(p)
        todo += sh(["pgrep", "-P", p]).split()
    return pids


def footprint(pid):
    """Process-tree phys_footprint + neural ledger (for reference; not comparable across engines)."""
    phys = neural = 0
    for p in tree(pid):
        out = sh(["footprint", "-f", "bytes", "--wired", "--swapped", "-p", p])
        m = re.search(r"phys_footprint:\s*(\d+)\s*B", out)
        n = re.search(r"neural:\s*(\d+)\s*B", out)
        phys += int(m.group(1)) if m else 0
        neural += int(n.group(1)) if n else 0
    return {"phys_footprint_gib": round(phys / GIB, 3), "neural_gib": round(neural / GIB, 3)}


class VmSampler(threading.Thread):
    """Peak of system (wired + compressor) since the last mark(), relative to the pre-launch baseline."""

    def __init__(self, baseline):
        super().__init__(daemon=True)
        self.base = baseline["wired"] + baseline["compressor"]
        self.peak = 0
        self.alive = True

    def run(self):
        while self.alive:
            try:
                v = vm_stat()
                self.peak = max(self.peak, v["wired"] + v["compressor"])
            except Exception:
                pass
            time.sleep(0.5)

    def mark(self):
        self.peak = 0

    def delta_gib(self):
        """(peak since mark, value now), both above the baseline."""
        v = vm_stat()
        now = v["wired"] + v["compressor"]
        self.peak = max(self.peak, now)
        return round((self.peak - self.base) / GIB, 3), round((now - self.base) / GIB, 3)


DEFAULT_WINDOW_DENYLIST = [
    "llama-server", "ollama", "omlx", "splash", "mlx_lm.server", "mlx_vlm.server",
    "clang", "clang++", "rustc", "xcodebuild", "metal", "metallib",
    "backupd", "mds_stores", "mdworker_shared",
]


def probe_window_validity():
    """Evaluate clean-window validity rules (AC, LPM off, thermal nominal, SIP on, uptime<60m, swap==0, denylist)."""
    reasons = []
    batt = sh(["pmset", "-g", "batt"])
    ac = "AC Power" in batt
    if not ac:
        reasons.append("not_on_ac_power")
    pm = sh(["pmset", "-g"])
    lpm = bool(re.search(r"\blowpowermode\s+1\b", pm) or re.search(r"\bpowermode\s+1\b", pm))
    if lpm:
        reasons.append("low_power_mode_on")
    therm = sh(["pmset", "-g", "therm"])
    nominal = ("CPU_Speed_Limit" not in therm) or ("CPU_Speed_Limit = 100" in therm)
    if not nominal:
        reasons.append("thermal_throttled")
    sip_out = sh(["csrutil", "status"])
    sip_on = "enabled" in sip_out.lower()
    if not sip_on:
        reasons.append("sip_disabled")
    bt = sh(["sysctl", "-n", "kern.boottime"])
    m_bt = re.search(r"sec\s*=\s*(\d+)", bt)
    uptime_min = round(max(0.0, (time.time() - int(m_bt.group(1))) / 60.0), 2) if m_bt else None
    if uptime_min is None or uptime_min >= 60.0:
        reasons.append(f"uptime_min={uptime_min}")
    sw = swap_used_mb()
    if sw > 0.0:
        reasons.append(f"swap_used_mb={sw}")
    deny = list(DEFAULT_WINDOW_DENYLIST)
    ps_out = sh(["ps", "-axo", "pcpu=,comm="])
    cpu_cores = 0.0
    hits = set()
    # Permanently-resident macOS system daemons only disqualify when actively working (>= 5% CPU).
    # Competing LLM servers and compilers disqualify whenever running at all.
    resident_daemons = {"backupd", "mds_stores", "mdworker_shared"}
    for line in ps_out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2:
            pcpu = 0.0
            try:
                pcpu = float(parts[0])
                cpu_cores += pcpu / 100.0
            except ValueError:
                pass
            c = os.path.basename(parts[1]).lower()
            for d in deny:
                if d and d in c:
                    if d in resident_daemons and pcpu < 5.0:
                        continue
                    hits.add(d)
    if hits:
        reasons.append(f"denylisted={sorted(hits)}")
    if cpu_cores >= 1.0:
        reasons.append(f"foreign_cpu_cores={round(cpu_cores, 2)}")
    return {
        "clean_window": len(reasons) == 0,
        "validity": "clean" if not reasons else "dirty",
        "reasons": reasons,
        "sip_enabled": sip_on,
        "ac_power": ac,
        "low_power_mode": lpm,
        "thermal_nominal": nominal,
        "uptime_minutes": uptime_min,
        "swap_used_mb": sw,
        "foreign_cpu_cores": round(cpu_cores, 3),
    }


def parse_arm_warnings(log_text):
    """Parse competitor/engine logs for validity-disqualifying warnings."""
    found = []
    for pat, code in ARM_WARNING_PATTERNS:
        if pat.search(log_text):
            found.append(code)
    return sorted(set(found))


def bootstrap_ratio_ci(cand_vals, base_vals, n_boot=2000, seed=42):
    """Paired geometric-mean ratio r = geomean(cand/base) with deterministic 95% bootstrap CI."""
    pairs = [(c, b) for c, b in zip(cand_vals, base_vals) if c and b and c > 0 and b > 0]
    if not pairs:
        return None
    log_ratios = [math.log(c / b) for c, b in pairs]
    n = len(log_ratios)
    r = math.exp(sum(log_ratios) / n)
    rng = random.Random(seed)
    boots = sorted(
        math.exp(sum(log_ratios[rng.randrange(n)] for _ in range(n)) / n)
        for _ in range(n_boot)
    )
    lo = boots[int(0.025 * n_boot)]
    hi = boots[min(n_boot - 1, int(0.975 * n_boot))]
    return {
        "ratio": round(r, 4),
        "ci95_lo": round(lo, 4),
        "ci95_hi": round(hi, 4),
        "half_width": round((hi - lo) / 2.0, 4),
        "n_pairs": n,
    }


def aa_spread(a1_vals, a2_vals):
    """95th percentile of |log(A/A')| from A/A calibration pairs."""
    diffs = sorted(abs(math.log(x / y)) for x, y in zip(a1_vals, a2_vals) if x > 0 and y > 0)
    if not diffs:
        return 0.0
    idx = min(len(diffs) - 1, int(math.ceil(0.95 * len(diffs))) - 1)
    return round(diffs[idx], 4)


def verdict_from_ci(ci, spread=0.0):
    """Classify paired ratio against threshold T = max(0.02, 2 * spread)."""
    if not ci:
        return "inconclusive"
    t = max(0.02, 2.0 * spread)
    if ci["half_width"] > t:
        return "inconclusive"
    if ci["ci95_lo"] >= 1.0 + t:
        return "faster"
    if ci["ci95_hi"] <= 1.0 - t:
        return "slower"
    return "within-spread"


def env_snapshot(a):
    win = probe_window_validity()
    lines = [
        ("date", time.strftime("%Y-%m-%d %H:%M:%S %z")),
        ("suite", getattr(a, "suite", "qwen38")),
        ("commit", sh(["git", "-C", REPO, "rev-parse", "HEAD"])),
        ("dirty", sh(["git", "-C", REPO, "status", "--porcelain", "--untracked-files=no"]) or "clean"),
        ("binary_sha256", sh(["shasum", "-a", "256", a.bin]).split(" ")[0]),
        ("sw_vers", sh(["sw_vers"]).replace("\n", " | ").replace("\t", "")),
        ("chip", sh(["sysctl", "-n", "machdep.cpu.brand_string"])),
        ("mem_gib", str(int(sh(["sysctl", "-n", "hw.memsize"])) // 1024 ** 3)),
        ("sip", sh(["csrutil", "status"])),
        ("power", sh(["pmset", "-g", "batt"]).splitlines()[0]),
        ("therm", sh(["pmset", "-g", "therm"]).replace("\n", " | ")),
        ("swap", sh(["sysctl", "-n", "vm.swapusage"])),
        ("window_validity", win),
        ("mlx_lm", sh([sys.executable, "-c", "import mlx_lm, mlx.core as mx; print('mlx-lm', mlx_lm.__version__, '| mlx', mx.__version__)"])),
        ("splash", sh(["splash", "--version"])),
        ("model", os.path.realpath(a.model)),
        ("dflash", os.path.realpath(a.dflash)),
        ("top_rss", sh(["sh", "-c", "ps -axo rss,comm -r | head -n 12"]).replace("\n", " | ")),
    ]
    return dict(lines)


# ---------------------------------------------------------------- server + client

def others_running():
    out = sh(["sh", "-c", "pgrep -fl 'mometal serve|mlx_lm.server|mlx_vlm.server|splash serve|llama-server|omlx serve|ollama serve' || true"])
    return [l for l in out.splitlines() if l and "pgrep" not in l]


def launch(cmd, log_path, mode="w", extra_env=None):
    log = open(log_path, mode)
    env = dict(os.environ, **(extra_env or {}))
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid), log


def kill(proc):
    if proc and proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                proc.kill()
            proc.wait(timeout=10)
    time.sleep(3)


def wait_http(proc, timeout_s, wait_health=False):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode}")
        try:
            if wait_health:
                with urllib.request.urlopen(URL + "/health", timeout=2) as hr:
                    if hr.status == 200:
                        return None
            else:
                with urllib.request.urlopen(URL + "/v1/models", timeout=2) as r:
                    ids = [m.get("id") for m in (json.loads(r.read().decode()).get("data") or [])]
                    return ids[0] if ids else None
        except Exception:
            time.sleep(0.25)
    raise RuntimeError("server not ready in time")


def chat(model_id, text, max_tokens, timeout=3600):
    global _LAST_REQ_TS
    now_start = time.perf_counter()
    idle_gap_s = round(now_start - _LAST_REQ_TS, 3) if _LAST_REQ_TS is not None else 0.0
    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_k": 0,
        "top_p": 1.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = t_last = None
    parts, usage, finish, n_reason = [], None, None, 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                d = json.loads(payload)
            except Exception:
                continue
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices") or []:
                delta = ch.get("delta") or {}
                c = delta.get("content") or ""
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                if c or rc:
                    now = time.perf_counter()
                    t_first = t_first or now
                    t_last = now
                    n_reason += 1 if rc else 0
                    parts.append(c)
    t_end = time.perf_counter()
    _LAST_REQ_TS = t_end
    if t_first is None:
        raise RuntimeError("stream ended without any token")
    text_out = "".join(parts)
    u = usage or {}
    ptok = u.get("prompt_tokens") or 0
    ctok = u.get("completion_tokens") or 0
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    ttft = t_first - t0
    gen = max(t_last - t_first, 1e-9)
    return {"ptok": ptok, "ctok": ctok, "cached_tokens": cached, "idle_gap_s": idle_gap_s,
            "ttft_s": round(ttft, 4), "gen_s": round(gen, 4),
            "e2e_s": round(t_end - t0, 4), "pf_tps": round(ptok / ttft, 2) if ptok else 0.0,
            "dec_tps": round((ctok - 1) / gen, 2) if ctok > 1 else 0.0, "finish": finish,
            "reasoning_deltas": n_reason, "has_usage": usage is not None,
            "sha": hashlib.sha256(text_out.encode()).hexdigest()[:16], "text": text_out}


def nonce():
    return f"[run {secrets.token_hex(8)}]\n\n"


def fresh_decode(a, arm_id, arm, raw_f, out_dir):
    """Headline decode cell: a freshly started server for every request and the same prompt text for every
    engine (no nonce), so no answer from an earlier request can be reused and greedy outputs are comparable."""
    log_path = os.path.join(out_dir, "logs", f"{arm_id}.decode.log")
    open(log_path, "w").close()
    for rep in range(1, a.reps + 1):
        for pid, text in DECODE_PROMPTS:
            proc, log = launch(arm["cmd"], log_path, "a", extra_env=arm.get("env"))
            try:
                wh = bool(arm.get("wait_health", False))
                listed = wait_http(proc, a.ready_timeout, wait_health=wh)
                model_id = arm.get("model_id") or listed
                chat(model_id, "Reply with the single word OK.", 4)     # touches every layer; not recorded
                r = chat(model_id, text, DECODE_TOKENS)
            finally:
                kill(proc)
                log.close()
            r.update(type="req", arm=arm_id, cell="decode", prompt=pid, rep=rep)
            raw_f.write(json.dumps(r) + "\n")
            raw_f.flush()
            print(f"  decode {pid:12s} #{rep}  ptok={r['ptok']:6d} ctok={r['ctok']:4d} dec={r['dec_tps']:6.1f} tok/s  sha={r['sha']}",
                  flush=True)


def run_arm(a, arm_id, arm, prompts, raw_f, out_dir):
    print(f"\n=== {arm_id}: {arm['label']}", flush=True)
    rec_arm = {"type": "arm", "arm": arm_id, "tier": arm["tier"], "engine": arm["engine"], "label": arm["label"],
               "cmd": arm["cmd"], "cells": arm["cells"]}
    time.sleep(a.cooldown)
    base, swap0 = vm_stat(), swap_used_mb()
    proc = None
    log = None
    session = [c for c in arm["cells"] if c != "decode" and c in a.cells]
    if "decode" in arm["cells"] and "decode_session" in a.cells:
        session.insert(0, "decode_session")
    try:
        log_path = None
        if "decode" in arm["cells"] and "decode" in a.cells:
            fresh_decode(a, arm_id, arm, raw_f, out_dir)
            log_path = os.path.join(out_dir, "logs", f"{arm_id}.decode.log")
        if session:
            for n in (1, 2):   # launch 1 pays one-time compile/calibration; launch 2 is the measured start
                log_path = os.path.join(out_dir, "logs", f"{arm_id}.launch{n}.log")
                t0 = time.perf_counter()
                proc, log = launch(arm["cmd"], log_path, extra_env=arm.get("env"))
                listed = wait_http(proc, a.ready_timeout, wait_health=bool(arm.get("wait_health", False)))
                model_id = arm.get("model_id") or listed
                r = chat(model_id, "Reply with the single word OK.", 4)
                rec_arm[f"ready{n}_s"] = round(time.perf_counter() - t0, 2)
                print(f"  launch {n}: first reply after {rec_arm[f'ready{n}_s']} s", flush=True)
                if n == 1:
                    kill(proc)
                    log.close()
                    log = None
            rec_arm["model_id"] = model_id
            rec_arm["has_usage"] = r["has_usage"]
            chat(model_id, nonce() + "Write a 3-line Python hello function.", 32)   # warm-up, not recorded
            sampler = VmSampler(base)
            sampler.start()
            plan = []
            for cell in session:
                if cell == "decode_session":   # same server, repeated prompts: shows what the suffix cache reuses
                    plan += [(cell, pid, text, DECODE_TOKENS, None) for pid, text in DECODE_PROMPTS for _ in range(a.reps)]
                else:
                    p = prompts["long"][cell]
                    plan += [(cell, cell, p["text"], LONG_TOKENS, p["needle"])] * (1 if cell == "128k" else a.reps)
            rep = {}
            for cell, pid, text, max_tok, needle in plan:
                rep[(cell, pid)] = rep.get((cell, pid), 0) + 1
                sampler.mark()
                r = chat(model_id, nonce() + text, max_tok)
                peak, end = sampler.delta_gib()
                r.update(type="req", arm=arm_id, cell=cell, prompt=pid, rep=rep[(cell, pid)], mem_peak_delta_gib=peak,
                         mem_end_delta_gib=end, swap_used_mb=swap_used_mb(), **footprint(proc.pid))
                if needle:
                    r["needle_hit"] = needle in r["text"]
                raw_f.write(json.dumps(r) + "\n")
                raw_f.flush()
                print(f"  {cell:6s} {pid:12s} #{r['rep']}  ptok={r['ptok']:6d} ttft={r['ttft_s']:8.2f}s pf={r['pf_tps']:7.1f} "
                      f"ctok={r['ctok']:4d} dec={r['dec_tps']:6.1f} tok/s  mem=+{r['mem_peak_delta_gib']:.2f} GiB"
                      + (f" needle={r['needle_hit']}" if needle else ""), flush=True)
            sampler.alive = False
        rec_arm["swap_delta_mb"] = round(swap_used_mb() - swap0, 1)
        log_text = ""
        if log_path and os.path.isfile(log_path):
            with open(log_path, errors="ignore") as lf:
                log_text = lf.read()
        warnings = parse_arm_warnings(log_text)
        rec_arm["arm_warnings"] = warnings
        rec_arm["arm_valid"] = len(warnings) == 0
        m = re.search(r"ANE-Split\([^,]+,\s*(\d+)/(\d+)\)", log_text)
        rec_arm["ane_split"] = f"{m.group(1)}/{m.group(2)}" if m else None
        ml = re.search(r"^\[mometal\] Model: (.*)$", log_text, re.M)
        rec_arm["model_line"] = ml.group(1) if ml else None      # the mode the server says it is actually in
        if arm.get("expect_ane_split"):
            rec_arm["mode_ok"] = bool(m) and int(m.group(1)) > 0 and "falling back to GPU-only" not in log_text
        rec_arm["status"] = "ok"
    except Exception as e:
        rec_arm["status"] = f"failed: {e}"
        print(f"  FAILED: {e}", flush=True)
    finally:
        kill(proc)
        if log is not None:
            log.close()
    raw_f.write(json.dumps(rec_arm) + "\n")
    raw_f.flush()


def cmd_run(a):
    if "H2H_CAFFEINATED" not in os.environ:
        os.execvpe("caffeinate", ["caffeinate", "-dims", sys.executable] + sys.argv, dict(os.environ, H2H_CAFFEINATED="1"))
    if "AC Power" not in sh(["pmset", "-g", "batt"]) and not a.allow_battery:
        raise SystemExit("Not on AC power (pass --allow-battery to override).")
    busy = others_running()
    if busy and not a.force:
        raise SystemExit("Other inference servers are running; stop them or pass --force:\n  " + "\n  ".join(busy))
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    with open(a.prompts) as f:
        prompts = json.load(f)
    table = arms(a)
    todo = [x.strip() for x in a.arms.split(",") if x.strip()] if a.arms else list(table)
    unknown_arms = [x for x in todo if x not in table]
    if unknown_arms:
        raise SystemExit(f"Unknown --arms: {', '.join(unknown_arms)} (available: {', '.join(table)})")
    a.cells = [x.strip() for x in a.cells.split(",") if x.strip()]
    env = env_snapshot(a)
    with open(os.path.join(a.out, "env.txt"), "a") as f:
        f.write("\n".join(f"{k}: {v}" for k, v in env.items()) + "\n\n")
    with open(os.path.join(a.out, "raw.jsonl"), "a") as raw_f:
        raw_f.write(json.dumps({"type": "env", **env}) + "\n")
        for arm_id in todo:
            run_arm(a, arm_id, table[arm_id], prompts, raw_f, a.out)


# ---------------------------------------------------------------- prompts

def cmd_prompts(a):
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    ids = tok.encode("\n\n".join(x["text"] for x in ds if x["text"].strip()), add_special_tokens=False)
    out = {"source": "wikitext-2-raw-v1 (train), needle at mid-context", "long": {}}
    for label, target in LONG_TARGETS.items():
        body = target - 96                      # room for the nonce, needle, question and chat template
        needle = f"NEEDLE-{label.upper()}-7391"
        text = (tok.decode(ids[: body // 2], skip_special_tokens=True)
                + f"\n\nReference code for this archive: {needle}.\n\n"
                + tok.decode(ids[body // 2: body], skip_special_tokens=True)
                + "\n\nWhat is the reference code for this archive? Reply with the code only.")
        out["long"][label] = {"needle": needle, "content_tokens": len(tok.encode(text, add_special_tokens=False)), "text": text}
        print(label, out["long"][label]["content_tokens"], "tokens")
    with open(a.out, "w") as f:
        json.dump(out, f)


# ---------------------------------------------------------------- report

def stat(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"median": round(statistics.median(xs), 2), "min": round(min(xs), 2), "max": round(max(xs), 2), "n": len(xs)}


def common_prefix(x, y):
    n = 0
    for cx, cy in zip(x, y):
        if cx != cy:
            break
        n += 1
    return n


def scrub(obj):
    """Published files carry no home directory and no process list."""
    home = os.path.expanduser("~")
    if isinstance(obj, str):
        return obj.replace(home, "~")
    if isinstance(obj, list):
        return [scrub(x) for x in obj]
    if isinstance(obj, dict):
        return {k: scrub(v) for k, v in obj.items() if k != "top_rss"}
    return obj


def cmd_report(a):
    raw_path = os.path.join(a.out, "raw.jsonl")
    with open(raw_path) as rf:
        rows = [scrub(json.loads(l)) for l in rf if l.strip()]
    with open(raw_path + ".tmp", "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
    os.replace(raw_path + ".tmp", raw_path)
    logs_dir = os.path.join(a.out, "logs")
    log_entries = os.listdir(logs_dir) if os.path.isdir(logs_dir) else []
    for name in log_entries + ["../env.txt"]:
        lp = os.path.join(logs_dir, name)
        if os.path.isfile(lp):
            with open(lp, errors="ignore") as lf:
                txt = lf.read()
            txt = "\n".join(l for l in txt.splitlines() if not l.startswith("top_rss:")) + "\n"
            with open(lp, "w") as lf:
                lf.write(scrub(txt))

    envs = [r for r in rows if r["type"] == "env"]
    if not envs:
        raise SystemExit(f"No env record found in {raw_path}")
    env = envs[0]
    arm_recs = {}
    for r in rows:                                  # later runs of an arm add to or replace earlier fields
        if r["type"] == "arm" and r.get("status") == "ok":
            arm_recs.setdefault(r["arm"], {}).update({k: v for k, v in r.items() if v is not None})
    reqs = [r for r in rows if r["type"] == "req" and r["arm"] in arm_recs]
    versions = {"mlx-lm": env.get("mlx_lm", ""), "splash": env.get("splash", "")}
    summary = {"env": env, "runs": [e["date"] for e in envs], "method": __doc__.strip().split("\n\n")[1], "arms": {}}
    for arm_id, ar in arm_recs.items():
        mine = [r for r in reqs if r["arm"] == arm_id]
        s = {k: ar.get(k) for k in ("tier", "engine", "label", "cmd", "ready1_s", "ready2_s", "swap_delta_mb",
                                    "ane_split", "mode_ok", "model_line")}
        s["label"] = s["label"].replace("KV (SIP on)", "KV (works with SIP on)").replace("KV (SIP off)", "KV (needs SIP off)")
        if s["label"].startswith("Splash:"):
            s["label"] = s["label"].replace("Splash:", versions["splash"] + ":", 1)
        if s["label"].startswith("mlx-lm:"):
            s["label"] = s["label"].replace("mlx-lm:", versions["mlx-lm"].replace(" | ", " (") + "):", 1).replace("mlx-lm mlx-lm", "mlx-lm")
        s["cells"] = {}
        for cell in ("decode", "decode_session"):
            dec = [r for r in mine if r["cell"] == cell]
            if not dec:
                continue
            per = {p: stat([r["dec_tps"] for r in dec if r["prompt"] == p]) for p, _ in DECODE_PROMPTS}
            per = {p: v for p, v in per.items() if v}
            c = {"dec_tps": {"median": round(statistics.median(v["median"] for v in per.values()), 2),
                             "mean": round(statistics.mean(v["median"] for v in per.values()), 2),
                             "min": min(v["min"] for v in per.values()), "max": max(v["max"] for v in per.values()),
                             "n": sum(v["n"] for v in per.values())},
                 "per_prompt": per, "ctok": stat([r["ctok"] for r in dec]),
                 "reasoning_deltas": sum(r["reasoning_deltas"] for r in dec)}
            if cell == "decode":
                c["same_output_every_run"] = all(len({r["sha"] for r in dec if r["prompt"] == p}) == 1 for p in per)
            else:
                by_rep = lambda n: [r["dec_tps"] for r in dec if r["rep"] == n]
                c["by_repeat_median"] = {str(n): round(statistics.median(by_rep(n)), 2) for n in (1, 2, 3) if by_rep(n)}
            s["cells"][cell] = c
        for cell in ("4k", "16k", "32k", "128k"):
            c = [r for r in mine if r["cell"] == cell]
            if c:
                s["cells"][cell] = {
                    "ptok": c[0]["ptok"], "pf_tps": stat([r["pf_tps"] for r in c]), "ttft_s": stat([r["ttft_s"] for r in c]),
                    "needle": f"{sum(bool(r.get('needle_hit')) for r in c)}/{len(c)}",
                    "cached_tokens_max": max(r["cached_tokens"] for r in c),
                    "mem_peak_delta_gib": max(r["mem_peak_delta_gib"] for r in c),
                    "phys_footprint_gib": max(r["phys_footprint_gib"] for r in c), "neural_gib": max(r["neural_gib"] for r in c),
                    "swap_used_mb": [r["swap_used_mb"] for r in c],
                }
        mem = [c["mem_peak_delta_gib"] for k, c in s["cells"].items() if k in ("4k", "16k", "32k")]
        s["mem_peak_delta_gib"] = max(mem) if mem else None
        summary["arms"][arm_id] = s

    def text_of(arm_id, p):
        t = [r["text"] for r in reqs if r["arm"] == arm_id and r["cell"] == "decode" and r["prompt"] == p and r["rep"] == 1]
        return t[0] if t else None

    parity = {}
    pairs = [("mometal-exact", "mlx-lm"), ("mometal-exact", "mlx-lm-latest"), ("mometal-exact", "mometal-gpu-kv8"),
             ("mometal-gpu-kv8", "mometal-gpu-dflash"), ("mometal-gpu-kv8", "splash"), ("mometal-exact", "splash"),
             ("mometal-exact", "mometal-split"), ("mometal-gpu-kv8", "mometal-split")]
    for ref, other in pairs:
        per = {}
        for p, _ in DECODE_PROMPTS:
            x, y = text_of(ref, p), text_of(other, p)
            if x is not None and y is not None:
                per[p] = {"identical": x == y, "common_prefix_chars": common_prefix(x, y), "chars": [len(x), len(y)]}
        if per:
            parity[f"{ref} vs {other}"] = {"identical": sum(v["identical"] for v in per.values()), "of": len(per), "per_prompt": per}
    summary["greedy_parity"] = parity

    # Drafter on vs off, same weights and KV precision: every fresh run of the drafter arm against the no-drafter text.
    ref = {p: text_of("mometal-gpu-kv8", p) for p, _ in DECODE_PROMPTS}
    runs = [r for r in reqs if r["arm"] == "mometal-gpu-dflash" and r["cell"] == "decode"]
    if runs and all(ref.values()):
        summary["drafter_on_vs_off"] = {"runs_identical": sum(r["text"] == ref[r["prompt"]] for r in runs), "runs": len(runs)}

    # Every figure quoted in prose comes from here, so the README, report, chart and post can be checked against one file.
    A = summary["arms"]
    med = lambda arm, cell, key: A[arm]["cells"][cell][key]["median"]
    pct = lambda x, y: round(100 * (x / y - 1), 1)
    times = lambda x, y: round(x / y, 2)
    d = {}
    long_cell = "16k" if env.get("suite") == "qwen4" else "32k"
    for mlx in ("mlx-lm", "mlx-lm-latest"):
        if mlx in A and "mometal-exact" in A:
            mc, xc = A["mometal-exact"]["cells"], A[mlx]["cells"]
            if all(k in mc and k in xc for k in ("decode", "4k", long_cell)):
                d[f"same_math_vs_{mlx}_pct"] = {
                    "decode": pct(med("mometal-exact", "decode", "dec_tps"), med(mlx, "decode", "dec_tps")),
                    "pf_4k": pct(med("mometal-exact", "4k", "pf_tps"), med(mlx, "4k", "pf_tps")),
                    f"pf_{long_cell}": pct(med("mometal-exact", long_cell, "pf_tps"), med(mlx, long_cell, "pf_tps")),
                }
        if mlx in A and "mometal-split" in A:
            sc, xc = A["mometal-split"]["cells"], A[mlx]["cells"]
            if all(k in sc and k in xc for k in ("decode", "4k", long_cell)):
                sm, xm = A["mometal-split"].get("mem_peak_delta_gib"), A[mlx].get("mem_peak_delta_gib")
                x = {
                    "decode": times(med("mometal-split", "decode", "dec_tps"), med(mlx, "decode", "dec_tps")),
                    "pf_4k": times(med("mometal-split", "4k", "pf_tps"), med(mlx, "4k", "pf_tps")),
                    f"pf_{long_cell}": times(med("mometal-split", long_cell, "pf_tps"), med(mlx, long_cell, "pf_tps")),
                    "ram": round(sm / xm, 2) if (sm is not None and xm is not None and xm > 0) else None,
                }
                d[f"as_shipped_vs_{mlx}_times"] = x
    if "splash" in A:
        x = {}
        for arm in ("mometal-split", "mometal-shipped", "mometal-gpu-dflash"):
            if arm in A:
                y = {}
                for cell, key in (("4k", "pf_tps"), (long_cell, "pf_tps")):
                    if cell in A[arm]["cells"] and cell in A["splash"]["cells"]:
                        y[f"pf_{cell}"] = pct(med(arm, cell, key), med("splash", cell, key))
                if "decode" in A[arm]["cells"] and "decode" in A["splash"]["cells"]:
                    y["decode_median"] = pct(med(arm, "decode", "dec_tps"), med("splash", "decode", "dec_tps"))
                    y["decode_mean"] = pct(A[arm]["cells"]["decode"]["dec_tps"]["mean"], A["splash"]["cells"]["decode"]["dec_tps"]["mean"])
                if A[arm]["mem_peak_delta_gib"] is not None and A["splash"]["mem_peak_delta_gib"] is not None:
                    y["ram_gib_less"] = round(A["splash"]["mem_peak_delta_gib"] - A[arm]["mem_peak_delta_gib"], 1)
                x[arm] = y
        d["vs_splash_pct"] = x
    if "mometal-gpu-dflash" in A and A["mometal-gpu-dflash"]["mem_peak_delta_gib"] is not None:
        base = A["mometal-gpu-dflash"]["mem_peak_delta_gib"]
        d["neural_engine_extra_ram_gib"] = {k: round(A[k]["mem_peak_delta_gib"] - base, 1)
                                            for k in ("mometal-split",)
                                            if k in A and A[k]["mem_peak_delta_gib"] is not None}
    summary["derived"] = d
    quality = os.path.join(a.out, "quality.json")
    if os.path.exists(quality):
        with open(quality) as qf:
            summary["quality_wikitext2"] = scrub(json.load(qf))
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    def cell(arm, c, key, fmt="{:.0f}"):
        v = ((arm["cells"].get(c) or {}).get(key) or {})
        return fmt.format(v["median"]) if v else "n/a"

    ranked = [(k, summary["arms"][k]) for k in ROW_ORDER if k in summary["arms"]]
    ranked += [(k, v) for k, v in summary["arms"].items() if k not in ROW_ORDER]
    tier = TIER_LABELS
    lines = [f"| Tier | Configuration | Decode tok/s | 4k prefill tok/s | {long_cell} prefill tok/s | {long_cell} time to first token | Peak RAM over idle | Start |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for arm_id, s in ranked:
        mem = f"{s['mem_peak_delta_gib']:.1f} GiB" if s["mem_peak_delta_gib"] is not None else "n/a"
        start = f"{s['ready2_s']:.1f} s" if s.get("ready2_s") is not None else "n/a"
        lines.append(f"| {tier[s['tier']]} | {s['label']} | {cell(s, 'decode', 'dec_tps', '{:.1f}')} | {cell(s, '4k', 'pf_tps')} | "
                     f"{cell(s, long_cell, 'pf_tps')} | {cell(s, long_cell, 'ttft_s', '{:.0f} s')} | {mem} | {start} |")
    lines += ["", "Decode by task, tok/s (median of 3, minimum to maximum):", "",
              "| Configuration | " + " | ".join(TASK_NAMES[p] for p, _ in DECODE_PROMPTS) + " | Mean |",
              "|---|" + "---:|" * (len(DECODE_PROMPTS) + 1)]
    for arm_id, s in ranked:
        dec = s["cells"].get("decode")
        if dec:
            per = dec["per_prompt"]
            lines.append(f"| {s['label']} | " + " | ".join(
                f"{per[p]['median']:.1f} ({per[p]['min']:.1f} to {per[p]['max']:.1f})" if p in per else "n/a"
                for p, _ in DECODE_PROMPTS)
                + f" | {dec['dec_tps']['mean']:.1f} |")
    sign = lambda v: f"{'+' if v >= 0 else '-'}{abs(v):.1f}%"
    name = lambda k: A[k]["label"].split(":")[0]
    fmt_opt = lambda v, suf="": f"{v:.1f}{suf}" if v is not None else "n/a"
    comp = []
    for mlx in ("mlx-lm-latest", "mlx-lm"):
        x = d.get(f"same_math_vs_{mlx}_pct")
        if x:
            comp.append(f"- Same math against {name(mlx)}: decode {sign(x['decode'])}, 4k prefill {sign(x['pf_4k'])}, {long_cell} prefill "
                        f"{sign(x[f'pf_{long_cell}'])}, peak RAM {fmt_opt(A['mometal-exact'].get('mem_peak_delta_gib'), ' GiB')} against "
                        f"{fmt_opt(A[mlx].get('mem_peak_delta_gib'), ' GiB')}.")
    for mlx in ("mlx-lm-latest", "mlx-lm"):
        x = d.get(f"as_shipped_vs_{mlx}_times")
        if x:
            ram_txt = f"{x['ram']:.2f} times the peak RAM" if x.get("ram") is not None else "peak RAM n/a"
            comp.append(f"- As shipped, ANE-Split mode against {name(mlx)}: {x['decode']:.1f} times the decode speed, "
                        f"{x[f'pf_{long_cell}']:.1f} times the {long_cell} prefill speed, {ram_txt}.")
    sp = d.get("vs_splash_pct", {})
    for k, what in (("mometal-split", "ANE-Split mode"), ("mometal-shipped", "default shipped mode")):
        x = sp.get(k)
        if x and "pf_4k" in x and f"pf_{long_cell}" in x:
            dec = ""
            if "decode_median" in x:
                mine, theirs = A[k]["cells"]["decode"]["per_prompt"], A["splash"]["cells"]["decode"]["per_prompt"]
                shared = [t for t in mine if t in theirs]
                lost = sum(theirs[t]["median"] > mine[t]["median"] for t in shared)
                dec = (f"decode {sign(x['decode_median'])} (mean of tasks {sign(x['decode_mean'])}; {name('splash')} faster on "
                       f"{lost} of {len(shared)} tasks), ")
            ram = x.get("ram_gib_less", 0.0)
            comp.append(f"- As shipped, {what} against {name('splash')} at defaults: {dec}4k prefill {sign(x['pf_4k'])}, {long_cell} prefill "
                        f"{sign(x[f'pf_{long_cell}'])}, peak RAM {abs(ram):.1f} GiB {'lower' if ram >= 0 else 'higher'}, start "
                        f"{fmt_opt(A[k].get('ready2_s'), ' s')} against {fmt_opt(A['splash'].get('ready2_s'), ' s')}.")
    ne = d.get("neural_engine_extra_ram_gib")
    if ne and "mometal-split" in ne:
        comp.append(f"- Adding ANE-Split prefill to GPU + DFlash 2 changes peak RAM by {ne['mometal-split']:+.1f} GiB.")
    notes = []
    big = (A.get("mometal-split") or {}).get("cells", {}).get("128k")
    if big:
        notes.append(f"- 128k context, ANE-Split mode, {big['pf_tps']['n']} run: {big['ptok']:,} prompt tokens at "
                     f"{big['pf_tps']['median']:.1f} tok/s, first token after {big['ttft_s']['median']:.0f} s, passkey recalled "
                     f"{big['needle']}, peak RAM {big['mem_peak_delta_gib']:.1f} GiB over idle, "
                     f"swap growth over the whole arm {max(0.0, A['mometal-split'].get('swap_delta_mb') or 0.0):.0f} MB.")
    needles = [s["cells"][c]["needle"] for _, s in ranked for c in ("4k", "16k", "32k") if c in s["cells"]]
    max_cached = max((s["cells"][c].get("cached_tokens_max", 0) for _, s in ranked for c in ("4k", "16k", "32k") if c in s["cells"]), default=0)
    tot_reason = sum((s["cells"][c].get("reasoning_deltas", 0) for _, s in ranked for c in ("decode", "decode_session") if c in s["cells"]), 0)
    hygiene_note = (
        "No engine reported cached prompt tokens or emitted reasoning tokens."
        if (max_cached == 0 and tot_reason == 0)
        else f"Observed max cached_tokens={max_cached}, total reasoning_deltas={tot_reason}."
    )
    if needles:
        notes.append(f"- Passkey recalled in {sum(int(n.split('/')[0]) for n in needles)} of {sum(int(n.split('/')[1]) for n in needles)} "
                     f"prefill runs at 4k and {long_cell}. {hygiene_note}")
    else:
        notes.append(f"- {hygiene_note}")
    grew = [(aid, s["label"].split(":")[0], s["swap_delta_mb"]) for aid, s in ranked if (s.get("swap_delta_mb") or 0) > 256]
    if grew:
        mo_sp_grew = any(A[aid]["engine"] in ("mometal", "splash") for aid, _, _ in grew)
        tail = "" if mo_sp_grew else " No mometal or Splash arm grew swap."
        notes.append("- Swap grew during: " + ", ".join(f"{n} (+{v / 1024:.1f} GiB)" for _, n, v in grew) + "." + tail)
    if "drafter_on_vs_off" in summary:
        dv = summary["drafter_on_vs_off"]
        notes.append(f"- mometal with the drafter on produced the same text as with the drafter off in {dv['runs_identical']} of {dv['runs']} "
                     f"runs (GPU only, 8-bit KV, temperature 0).")
    unstable = [s["label"] for _, s in ranked if "decode" in s["cells"] and not s["cells"]["decode"]["same_output_every_run"]]
    stable = [s["label"] for _, s in ranked if "decode" in s["cells"] and s["cells"]["decode"]["same_output_every_run"]]
    notes.append(f"- Same text on all 3 fresh runs of every task: {len(stable)} of {len(stable) + len(unstable)} configurations."
                 + (" Not stable: " + "; ".join(unstable) + "." if unstable else ""))
    for k in ("mometal-exact vs splash", "mometal-gpu-kv8 vs splash", "mometal-exact vs mlx-lm-latest", "mometal-exact vs mometal-split"):
        if k in parity:
            x, y = k.split(" vs ")
            notes.append(f"- Text identical, {A[x]['label']} against {A[y]['label']}: {parity[k]['identical']} of {parity[k]['of']} tasks.")
    ses = [(s["label"], s["cells"]["decode_session"]["by_repeat_median"]) for _, s in ranked if "decode_session" in s["cells"]]
    if ses:
        notes.append("- Same server, same task three times (not the headline; shows reuse of earlier output), median tok/s on repeat 1, 2, 3: "
                     + "; ".join(f"{n}: {v.get('1')}, {v.get('2')}, {v.get('3')}" for n, v in ses) + ".")
    q = summary.get("quality_wikitext2")
    if q:
        notes += quality_notes(q)
    lines += ["", "Comparisons (mometal relative to the other engine):", ""] + comp + ["", "Checks:", ""] + notes
    suite_name = env.get("suite", "qwen38")
    weights_label = "mlx-community/Qwen4-35B-A3B-4bit" if suite_name == "qwen4" else "mlx-community/Qwen3.8-27B-4bit"
    drafter_label = "RadixArk/Qwen4-35B-A3B-Dflash2" if suite_name == "qwen4" else "incoai/Qwen3.8-27B-DFlash2"
    env_line = (f"{env['chip']}, {env['mem_gib']} GiB, macOS {env['sw_vers'].split('ProductVersion:')[1].split(' ')[0]}, "
                f"{'SIP off' if 'disabled' in env['sip'] else 'SIP on'}, AC power, commit `{env['commit'][:7]}`, {env['date'][:10]}. "
                f"Weights `{weights_label}`, drafter `{drafter_label}`.")
    lines = [env_line, ""] + lines
    text = "\n".join(lines) + "\n"
    with open(os.path.join(a.out, "table.md"), "w") as f:
        f.write(text)
    print(text)
    if a.readme:
        with open(a.readme) as rf:
            doc = rf.read()
        begin, end = "<!-- h2h:begin -->\n", "<!-- h2h:end -->"
        if begin not in doc or end not in doc:
            raise SystemExit(f"Error: {a.readme} does not contain both '{begin.strip()}' and '{end}' markers.")
        i = doc.index(begin) + len(begin)
        j = doc.index(end, i)
        with open(a.readme, "w") as wf:
            wf.write(doc[:i] + text + doc[j:])
        print(f"updated {a.readme}")
    if a.check:
        with open(a.check) as cf:
            doc = cf.read()
        ok = text in doc
        print(f"{a.check}: generated block {'matches' if ok else 'DOES NOT MATCH'}")
        sys.exit(0 if ok else 1)


def quality_notes(q):
    """WikiText-2 lines from benchmarks/harden_suite.py `ppl` (exact weights against ANE-Split and 8-bit KV)."""
    names = {"exact_g64_bf16": "exact weights, 16-bit KV (reference)",
             "ane_split_auto_bf16": "dynamic ANE-Split weights, 16-bit KV",
             "ane_split_auto_kv8": "dynamic ANE-Split weights, 8-bit KV"}
    rows = q.get("wikitext2_ppl", q)
    out = []
    for key, label in names.items():
        v = rows.get(key)
        if not isinstance(v, dict) or "ppl" not in v:
            continue
        bits = [f"perplexity {v['ppl']:.3f}"]
        if v.get("mean_kl") is not None:
            bits.append(f"mean KL to the reference {v['mean_kl']:.4f}")
        if v.get("top1_agree_pct") is not None:
            bits.append(f"same top token as the reference {v['top1_agree_pct']:.1f}%")
        out.append(f"- WikiText-2 ({v.get('scored_tokens', '?')} scored tokens), {label}: " + ", ".join(bits) + ".")
    return out


def cmd_self_test(_a):
    """Offline self-test of unified h2h suites, 3 tiers, validity probe, warning parser, and bootstrap CI."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="mometal_h2h_st_") as td:
        for suite in ("qwen38", "qwen4"):
            ns = argparse.Namespace(suite=suite, model=td, dflash=td, bin=os.path.join(REPO, "build", "mometal"),
                                    out=td, gguf=None)
            tbl = arms(ns)
            tiers = {v["tier"] for v in tbl.values()}
            assert tiers == {"same-math", "matched-drafter", "as-shipped"}, f"{suite} tiers={tiers}"
        win = probe_window_validity()
        assert win["validity"] in ("clean", "dirty")
        w = parse_arm_warnings("WARNING: per-layer embedding table forced to SSD\nfalling back to GPU-only")
        assert "weights_offloaded_to_ssd" in w and "fallback_gpu_only" in w
        ci = bootstrap_ratio_ci([120.0, 121.0, 119.5, 120.5], [100.0, 100.5, 99.5, 100.0])
        assert ci is not None and ci["ci95_lo"] > 1.15 and verdict_from_ci(ci, 0.01) == "faster"
        sp = aa_spread([100.0, 100.5, 99.8, 100.2], [100.1, 99.9, 100.0, 100.1])
        assert 0.0 <= sp < 0.02
    print(json.dumps({"ok": True, "suites": ["qwen38", "qwen4"], "tiers": ["same-math", "matched-drafter", "as-shipped"], "ci_sample": ci, "aa_spread_sample": sp}, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--suite", choices=["qwen38", "qwen4"], default="qwen38")
    r.add_argument("--model", required=True)
    r.add_argument("--dflash", required=True)
    r.add_argument("--gguf", default=None)
    r.add_argument("--bin", default=os.path.join(REPO, "build", "mometal"))
    r.add_argument("--out", required=True)
    r.add_argument("--prompts", default=None)
    r.add_argument("--arms", default="")
    r.add_argument("--cells", default="decode,4k,16k,32k,128k", help="add decode_session for same-server repeats")
    r.add_argument("--reps", type=int, default=3)
    r.add_argument("--cooldown", type=float, default=15.0)
    r.add_argument("--ready-timeout", type=float, default=1200.0)
    r.add_argument("--allow-battery", action="store_true")
    r.add_argument("--force", action="store_true")
    t = sub.add_parser("report")
    t.add_argument("--out", required=True)
    t.add_argument("--readme", default=None, help="rewrite the block between the h2h markers in this file")
    t.add_argument("--check", default=None, help="exit 1 unless this file contains the generated block verbatim")
    sub.add_parser("self-test", help="Run offline self-test of suites, tiers, validity probe, and bootstrap CI")
    a = ap.parse_args()
    if a.cmd == "run" and not a.prompts:
        a.prompts = os.path.join(a.out, "prompts.json")
    {"prompts": cmd_prompts, "run": cmd_run, "report": cmd_report, "self-test": cmd_self_test}[a.cmd](a)


if __name__ == "__main__":
    main()
