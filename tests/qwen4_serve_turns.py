#!/usr/bin/env python3
"""Qwen4 server check: two-turn chats in the default setup (ANE prefill and MTP) against a GPU-only server without MTP.

Not a ctest (it starts two full-model servers, one after the other). Run it under the machine's GPU lock if it has one:

    python3 tests/qwen4_serve_turns.py --mometal build/mometal --model MODEL_DIR [--port 8118]
        [--default-flags "..."] [--ref-flags "--ane-models off --no-dflash --invariant"] [--text FILE] [--chars 3800]

For each of six short prompts it sends turn 1 (greedy, up to 100 tokens), then turn 2: that conversation plus a long
user message (the first --chars characters of --text, default this repository's README.md: about 1900 tokens) and a
question, greedy, up to 60 tokens. On the default server, turn 2 extends the live state, so its prefill (640 tokens or
more: the ANE pair path) runs right after the MTP rounds of turn 1. The reference server gets the same turn-2
messages (with the default server's turn-1 reply), so both see the same tokens.

Passes when every request returns 200, the default server is alive after the last one (GET /health), at least one
turn 2 reused the live state (cached tokens > 0), and every turn-2 reply is close to the reference server's: identical,
or the same in its first 20 characters with at least 0.6 of their words in common (Jaccard index of the lowercase word
sets). The ANE's FP16 projections and the MTP verify rows round differently from the GPU-only path, so a near tie can
change a word part-way through a reply. Prints both replies, their common prefix and word overlap.
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request

PROMPTS = [
    "Say OK.",
    "What is 2+2? Answer with the number only.",
    "Reply with the word yes.",
    "Name the capital of France in one word.",
    "Give one color.",
    "Say hello.",
]
QUESTION = "\n\nIn one sentence, what is this text about?"


def health(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def start(binary, model, port, flags, log_path):
    log = open(log_path, "w")
    try:
        cmd = [binary, "serve", "--model", model, "--host", "127.0.0.1", "--port", str(port), "--no-keep-warm"] + flags
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < 300:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited with {proc.returncode} during startup (log: {log_path})")
            if health(port):
                return proc, log
            time.sleep(0.5)
        proc.kill()
        proc.wait()
        raise RuntimeError(f"server not up after 300 s (log: {log_path})")
    except Exception:
        log.close()
        raise


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def chat(port, messages, max_tokens):
    body = json.dumps({"messages": messages, "max_tokens": max_tokens, "temperature": 0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            d = json.load(r)
            usage = d.get("usage") or {}
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            return 200, d["choices"][0]["message"]["content"], cached
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:300].decode("utf-8", "replace"), None
    except Exception as e:  # connection refused or reset: the server died
        return 0, repr(e), None


def run(binary, model, port, flags, long_text, log_path, turn1_replies=None):
    """Turn 1 and turn 2 for every prompt; turn 2 carries turn1_replies[i] when given, else the server's own reply."""
    proc, log = start(binary, model, port, flags, log_path)
    out = []
    try:
        for i, p in enumerate(PROMPTS):
            m1 = [{"role": "user", "content": p}]
            s1, r1, _ = chat(port, m1, 100)
            reply = turn1_replies[i] if turn1_replies is not None else r1
            m2 = m1 + [{"role": "assistant", "content": reply}, {"role": "user", "content": long_text + QUESTION}]
            s2, r2, c2 = chat(port, m2, 60)
            out.append({"prompt": p, "s1": s1, "r1": r1, "s2": s2, "r2": r2, "cached2": c2})
            print(f"  [{p}] turn 1 {s1} {r1[:60]!r} | turn 2 {s2} cached {c2}: {r2[:200]!r}", flush=True)
        alive = health(port) and proc.poll() is None
    finally:
        stop(proc)
        log.close()
    return out, alive


def common_prefix(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def word_overlap(a, b):
    wa, wb = (set(re.findall(r"[a-z0-9][a-z0-9\-]*", t.lower())) for t in (a, b))
    return len(wa & wb) / max(1, len(wa | wb))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mometal", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=8118)
    ap.add_argument("--default-flags", default="", help="extra flags of the default-setup server")
    ap.add_argument("--ref-flags", default="--ane-models off --no-dflash --invariant")
    ap.add_argument("--text", default=os.path.join(here, "..", "README.md"))
    ap.add_argument("--chars", type=int, default=3800)
    ap.add_argument("--logdir", default=".")
    a = ap.parse_args()
    if a.port == 8089:
        sys.exit("port 8089 is reserved")
    with open(a.text, encoding="utf-8") as f:
        long_text = f.read()[: a.chars]

    print(f"== default setup ({a.default_flags or 'no flags'})", flush=True)
    d, d_alive = run(a.mometal, a.model, a.port, shlex.split(a.default_flags), long_text,
                     os.path.join(a.logdir, "serve_default.log"))
    print(f"== reference ({a.ref_flags})", flush=True)
    r, r_alive = run(a.mometal, a.model, a.port, shlex.split(a.ref_flags), long_text,
                     os.path.join(a.logdir, "serve_ref.log"), [x["r1"] for x in d])

    fails = []
    for x, y in zip(d, r):
        if x["s1"] != 200 or x["s2"] != 200:
            fails.append(f"[{x['prompt']}] default server returned {x['s1']} / {x['s2']}")
        if y["s1"] != 200 or y["s2"] != 200:
            fails.append(f"[{y['prompt']}] reference server returned {y['s1']} / {y['s2']}")
    if not d_alive:
        fails.append("the default server is not alive after the last request")
    if not r_alive:
        fails.append("the reference server is not alive after the last request")
    if not all((x["cached2"] or 0) > 0 for x in d):
        missed = [x["prompt"] for x in d if (x["cached2"] or 0) <= 0]
        fails.append(f"turn 2 missed live state on default server for: {missed}")
    print("== turn 2, default vs reference")
    for x, y in zip(d, r):
        n = common_prefix(x["r2"], y["r2"])
        same = x["r2"] == y["r2"]
        ov = word_overlap(x["r2"], y["r2"])
        la, lb = len(x["r2"]), len(y["r2"])
        print(f"  [{x['prompt']}] " + ("identical" if same else f"common prefix {n} of {la} / {lb} characters, word overlap {ov:.2f}"))
        if not same:
            print(f"    default:   {x['r2']!r}\n    reference: {y['r2']!r}")
        if x["s2"] == 200 and y["s2"] == 200 and not same and (n < min(20, lb) or ov < 0.6):
            fails.append(f"[{x['prompt']}] turn 2 is not close to the reference (common prefix {n}, word overlap {ov:.2f})")
    for f in fails:
        print("FAIL", f)
    print("qwen4_serve_turns:", "FAILED" if fails else "passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
