#!/usr/bin/env python3
"""Deterministic oracle golden generator for TEXT-IDS tokenizer tests.

Uses HuggingFace `tokenizers` to generate:
  - tests/text/strings_4230.json      (4,230 diverse deterministic strings)
  - tests/text/synthetic_bpe/tokenizer.json (hermetic BPE + ignore_merges fixture)
  - tests/text/golden_synthetic.json  (4,230 strings + every vocab entry + ignore_merges)
  - tests/text/golden_{lfm3,qwen4,qwen38,inkling2}.json (optional local model goldens
        from --models-dir / $MOMETAL_MODELS_DIR / ~/Models)

With --verify, regenerates in memory and asserts zero diffs against committed files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import random
import struct
import sys
from typing import Any

from tokenizers import Tokenizer as HfTokenizer


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TEXT_DIR = REPO_ROOT / "tests" / "text"

REAL_MODEL_DIRS = [
    ("lfm3", "lfm3-1.7b-mlx4"),
    ("qwen4", "Qwen4-35B-A3B-4bit"),
    ("qwen38", "Qwen3.8-27B-4bit"),
    ("inkling2", "inkling-2-mini"),
]


def build_byte_level_tables() -> tuple[dict[int, str], dict[str, int]]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    u2b = {chr(c): b for b, c in zip(bs, cs)}
    return b2u, u2b


def decode_byte_level_token(tok_str: str, u2b: dict[str, int]) -> str | None:
    raw = bytearray()
    for ch in tok_str:
        b = u2b.get(ch)
        if b is None:
            return None
        raw.append(b)
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def generate_4230_strings() -> list[str]:
    rng = random.Random(20260410)
    out: list[str] = []

    # 1. Fixed corner cases (230 strings)
    corners = [
        "", " ", "  ", "   ", "\t", "\n", "\r\n", "\n\n\n", " \n ", "a", "A", "0", "9",
        "hello", "Hello, world!", "don't", "I'm", "we've", "they'll", "it's", "YOU'RE", "CAN'T",
        "123", "1234", "1234567890", "3.141592653589793", "-0.0", "1e-05", "1e+16",
        "{\"key\": \"value\", \"n\": 42, \"f\": 1.5, \"arr\": [true, false, null]}",
        "def fib(n: int) -> int:\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
        "int main() { return 0; }\n",
        "https://example.com/a/b?x=1&y=2#frag",
        "<|im_start|>user\nhi<|im_end|>\n",
        "<tool_response>\n{\"ok\": true}\n</tool_response>",
        "cafe\u0301", "caf\u00e9", "e\u0301\u0327", "\u00e9\u0327", "A\u030a", "\u00c5",
        "\u006e\u0303", "\u00f1", "a\u0308o\u0308u\u0308", "\u00e4\u00f6\u00fc",
        "日本語のテスト文字列です。", "中文测试：人工智能推理引擎", "한국어 테스트 문장입니다.",
        "Привет, мир! Проверка кириллицы.", "مرحبا بالعالم! اختبار العربية.",
        "नमस्ते दुनिया! देवनागरी परीक्षण।", "Γειά σου Κόσμε! Ελληνικά.",
        "🚀🔥🧠✨👨‍👩‍👧‍👦🏳️‍🌈", "a\u200db", "foo\u00a0bar", "\ufeffBOM_prefix",
        "   leading and trailing   ", "line1\rline2\r\nline3\n",
        "CamelCaseIdentifier_with_123_and_UPPER", "snake_case_identifier_v2_final",
        "a+b*c/d-e==f!=g<=h>=i&&j||k", "```cpp\nstd::vector<int> v{1, 2, 3};\n```",
    ]
    out.extend(corners)
    while len(out) < 230:
        idx = len(out)
        out.append(f"edge_{idx}: 's 't 're 've 'm 'll 'd  \t\n {idx * 17} café cafe\u0301 漢字")

    # 2. Structured synthetic categories to reach exactly 4,230 deterministic strings
    words_en = [
        "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "metal", "kernel",
        "shader", "tensor", "quantized", "buffer", "cache", "token", "logits", "matrix",
        "don't", "can't", "we're", "I've", "she'll", "he'd", "it's", "THEY'RE", "WON'T",
        "function", "return", "const", "struct", "template", "namespace", "nullptr", "async",
    ]
    code_frags = [
        "for (int i = 0; i < n; ++i) {", "  acc += w[i] * x[i];", "}",
        "def run(x: list[float]) -> dict[str, int]:", "    return {'a': 1, 'b': 2}",
        "SELECT id, count(*) FROM events WHERE ts >= 100 GROUP BY id;",
        "{\"tool\": \"read_file\", \"args\": {\"path\": \"src/main.cpp\", \"line\": 42}}",
    ]
    uni_chunks = [
        "日本語", "テスト", "東京", "中文", "推理", "한국어", "서울",
        "Привет", "мир", "مرحبا", "العالم", "नमस्ते", "भारत", "Ελλάδα",
        "café", "cafe\u0301", "naïve", "nai\u0308ve", "Ångström", "A\u030angstro\u0308m",
        "🚀", "🔥", "👨‍👩‍👧‍👦", "①②③", "∑∫√∞≠≤≥", "—–…«»“”‘’",
    ]
    puncts = [" ", "  ", "\n", "\t", ", ", ". ", ": ", "; ", "/", "-", "_", "()", "[]", "{}", "=="]

    for i in range(1200):
        n = rng.randint(1, 14)
        parts = [rng.choice(words_en) for _ in range(n)]
        sep = rng.choice([" ", "  ", "-", "_", "\n", ", "])
        s = sep.join(parts)
        if i % 5 == 0:
            s = rng.choice([" ", "\n", "\t", "  "]) + s + rng.choice(["", " ", "\n", " \n"])
        out.append(s)

    for i in range(1000):
        n = rng.randint(1, 5)
        s = "\n".join(rng.choice(code_frags) for _ in range(n))
        if i % 3 == 0:
            s += f" // {rng.randint(0, 9999999)}"
        out.append(s)

    for i in range(1000):
        n = rng.randint(1, 10)
        s = "".join(rng.choice(uni_chunks) + rng.choice(puncts) for _ in range(n))
        out.append(s)

    for i in range(800):
        # Numbers, mixed punctuation, JSON-like, whitespace combos
        kind = i % 4
        if kind == 0:
            s = "".join(str(rng.randint(0, 9)) for _ in range(rng.randint(1, 20)))
            s = rng.choice(["", "-", "+", "$", " "]) + s + rng.choice(["", ".0", ".125", "e-05", "%"])
        elif kind == 1:
            s = "".join(rng.choice(" \t\r\n.,;:!?()[]{}<>\"'\\/@#$%^&*+-=~`|") for _ in range(rng.randint(1, 24)))
        elif kind == 2:
            s = f"{rng.choice(words_en)} {rng.choice(uni_chunks)} {rng.randint(0, 99999)} {rng.choice(puncts)}"
        else:
            # Random printable + unicode codepoints
            chars = []
            for _ in range(rng.randint(1, 20)):
                r = rng.random()
                if r < 0.6:
                    chars.append(chr(rng.randint(32, 126)))
                elif r < 0.85:
                    chars.append(chr(rng.randint(0x00A0, 0x024F)))
                else:
                    chars.append(rng.choice(uni_chunks))
            s = "".join(chars)
        out.append(s)

    assert len(out) == 4230, f"expected 4230 strings, got {len(out)}"
    return out


def build_synthetic_bpe_tokenizer() -> dict[str, Any]:
    b2u, _ = build_byte_level_tables()
    vocab: dict[str, int] = {}
    idx = 0
    for b in range(256):
        vocab[b2u[b]] = idx
        idx += 1

    # Add normal merged tokens + special ignore_merges tokens (in vocab WITHOUT merge path!)
    merges: list[str] = []
    # Standard merges: "he", "ll", "lo", "hel", "hell", "hello", "Ġw", "Ġwo", "Ġwor", "Ġworl", "Ġworld"
    pairs = [
        ("h", "e"), ("l", "l"), ("l", "o"), ("he", "l"), ("hel", "l"), ("hell", "o"),
        (b2u[32], "w"), (b2u[32] + "w", "o"), (b2u[32] + "wo", "r"),
        (b2u[32] + "wor", "l"), (b2u[32] + "worl", "d"),
        ("c", "a"), ("ca", "f"), ("t", "h"), ("th", "e"), (b2u[32], "t"), (b2u[32] + "t", "h"),
        (b2u[32] + "th", "e"),
    ]
    for a, b in pairs:
        m = a + b
        if m not in vocab:
            vocab[m] = idx
            idx += 1
        merges.append(f"{a} {b}")

    # Tokens present directly in vocab with NO merge rules (only hit when ignore_merges=true!)
    ignore_only = [
        "mometal", "tensor", "metal", "shader", "quantum", "apple",
        b2u[32] + "mometal", b2u[32] + "tensor", b2u[32] + "metal",
        "123", "456", "789", "foo", "bar", "baz", "qux",
    ]
    for tok in ignore_only:
        if tok not in vocab:
            vocab[tok] = idx
            idx += 1

    added_tokens = [
        {"id": idx, "content": "<|im_start|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": idx + 1, "content": "<|im_end|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": idx + 2, "content": "<tool_response>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": idx + 3, "content": "</tool_response>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
    ]
    for at in added_tokens:
        vocab[at["content"]] = at["id"]

    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {
                        "Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
                    },
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": True,
            "vocab": vocab,
            "merges": merges,
        },
    }


def compute_model_golden(name: str, tok_path: pathlib.Path, strings_4230: list[str], u2b: dict[str, int]) -> dict[str, Any]:
    raw_bytes = tok_path.read_bytes()
    tok_sha = hashlib.sha256(raw_bytes).hexdigest()
    tok_json = json.loads(raw_bytes)
    ignore_merges = bool(tok_json.get("model", {}).get("ignore_merges", False))
    added_set = {a["content"] for a in tok_json.get("added_tokens", [])}

    hf = HfTokenizer.from_file(str(tok_path))

    # 1. Encode all 4,230 strings (ordinary text, add_special_tokens=False)
    # Note: HuggingFace Tokenizer.encode(s, add_special_tokens=False) STILL splits added_tokens,
    # matching mometal Tokenizer::encode(s, parse_special=true).
    s_ids: list[list[int]] = []
    s_hasher = hashlib.sha256()
    for s in strings_4230:
        ids = hf.encode(s, add_special_tokens=False).ids
        s_ids.append(ids)
        s_hasher.update(struct.pack("<I", len(ids)))
        if ids:
            s_hasher.update(struct.pack(f"<{len(ids)}i", *ids))

    # 2. Encode EVERY UTF-8-decodable non-added vocabulary entry and hash the complete sequence!
    # Also collect up to 2,997 ignore_merges vectors (entries where ignore_merges changes or directly matches vocab).
    vocab_dict = tok_json.get("model", {}).get("vocab", {})
    vocab_items = sorted(vocab_dict.items(), key=lambda kv: kv[1])
    v_hasher = hashlib.sha256()
    vocab_checked = 0
    ignore_vectors: list[list[Any]] = []  # [text, expected_ids]

    # Build a second HF tokenizer with ignore_merges=False to find exact tokens where ignore_merges matters!
    diff_candidates: list[tuple[str, list[int]]] = []
    other_candidates: list[tuple[str, list[int]]] = []

    hf_no_im = None
    if ignore_merges:
        tok_no_im = json.loads(raw_bytes)
        tok_no_im["model"]["ignore_merges"] = False
        hf_no_im = HfTokenizer.from_str(json.dumps(tok_no_im))

    for tok_str, tok_id in vocab_items:
        if tok_str in added_set:
            continue
        decoded = decode_byte_level_token(tok_str, u2b)
        if decoded is None or len(decoded) == 0:
            continue
        ids = hf.encode(decoded, add_special_tokens=False).ids
        v_hasher.update(struct.pack("<iiI", tok_id, len(decoded.encode("utf-8")), len(ids)))
        if ids:
            v_hasher.update(struct.pack(f"<{len(ids)}i", *ids))
        vocab_checked += 1

        if hf_no_im is not None and len(decoded) >= 2:
            if len(diff_candidates) < 2997:
                ids_no = hf_no_im.encode(decoded, add_special_tokens=False).ids
                if ids != ids_no:
                    diff_candidates.append((decoded, ids))
                elif len(other_candidates) < 2997 and ids == [tok_id]:
                    other_candidates.append((decoded, ids))
        elif len(other_candidates) < 2997 and len(decoded) >= 2 and ids == [tok_id]:
            other_candidates.append((decoded, ids))

    chosen = diff_candidates[:2997]
    if len(chosen) < 2997:
        need = 2997 - len(chosen)
        chosen.extend(other_candidates[:need])
    for txt, ids in chosen:
        ignore_vectors.append([txt, ids])

    return {
        "schema_version": 1,
        "name": name,
        "tokenizer_sha256": tok_sha,
        "ignore_merges": ignore_merges,
        "strings_count": len(strings_4230),
        "strings_sha256": s_hasher.hexdigest(),
        "strings_ids": s_ids,
        "vocab_checked": vocab_checked,
        "vocab_all_sha256": v_hasher.hexdigest(),
        "ignore_merges_diff_count": len(diff_candidates),
        "ignore_merges_vectors": ignore_vectors,
    }


def write_or_verify(path: pathlib.Path, payload: str, verify: bool) -> list[str]:
    if verify:
        if not path.exists():
            return [f"missing golden file: {path}"]
        existing = path.read_text(encoding="utf-8")
        if existing != payload:
            return [f"golden drift detected in {path} (expected sha256={hashlib.sha256(payload.encode()).hexdigest()[:16]}, got {hashlib.sha256(existing.encode()).hexdigest()[:16]})"]
        return []
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")
    return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="Regenerate and verify zero diffs against committed files")
    ap.add_argument("--models-dir", default=os.environ.get("MOMETAL_MODELS_DIR", str(pathlib.Path.home() / "Models")))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    _, u2b = build_byte_level_tables()
    strings_4230 = generate_4230_strings()

    violations: list[str] = []
    summary: dict[str, Any] = {"models": {}}

    violations.extend(write_or_verify(
        TEXT_DIR / "strings_4230.json",
        json.dumps(strings_4230, ensure_ascii=False, separators=(",", ":")) + "\n",
        args.verify,
    ))

    syn_tok_path = TEXT_DIR / "synthetic_bpe" / "tokenizer.json"
    syn_tok_json = build_synthetic_bpe_tokenizer()
    syn_payload = json.dumps(syn_tok_json, ensure_ascii=False, separators=(",", ":")) + "\n"
    violations.extend(write_or_verify(syn_tok_path, syn_payload, args.verify))
    if not args.verify and not syn_tok_path.exists():
        syn_tok_path.parent.mkdir(parents=True, exist_ok=True)
        syn_tok_path.write_text(syn_payload, encoding="utf-8")

    if syn_tok_path.exists():
        syn_golden = compute_model_golden("synthetic_bpe", syn_tok_path, strings_4230, u2b)
        violations.extend(write_or_verify(
            TEXT_DIR / "golden_synthetic.json",
            json.dumps(syn_golden, ensure_ascii=False, separators=(",", ":")) + "\n",
            args.verify,
        ))
        summary["models"]["synthetic_bpe"] = {
            "strings_count": syn_golden["strings_count"],
            "vocab_checked": syn_golden["vocab_checked"],
            "ignore_merges_diffs": syn_golden["ignore_merges_diff_count"],
            "ignore_vectors": len(syn_golden["ignore_merges_vectors"]),
        }

    models_root = pathlib.Path(args.models_dir).expanduser()
    for name, subdir in REAL_MODEL_DIRS:
        path = models_root / subdir / "tokenizer.json"
        if not path.exists():
            continue
        g = compute_model_golden(name, path, strings_4230, u2b)
        violations.extend(write_or_verify(
            TEXT_DIR / f"golden_{name}.json",
            json.dumps(g, ensure_ascii=False, separators=(",", ":")) + "\n",
            args.verify,
        ))
        summary["models"][name] = {
            "strings_count": g["strings_count"],
            "vocab_checked": g["vocab_checked"],
            "ignore_merges_diffs": g["ignore_merges_diff_count"],
            "ignore_vectors": len(g["ignore_merges_vectors"]),
        }

    out = {
        "gate": "TEXT-ORACLE",
        "ok": len(violations) == 0,
        "metrics": {
            "models_checked": len(summary["models"]),
            "strings_per_model": len(strings_4230),
            "violations": len(violations),
        },
        "models": summary["models"],
        "violations": violations,
    }
    print(json.dumps(out, indent=2))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
