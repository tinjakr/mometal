#!/usr/bin/env python3
"""Generator for lightweight Qwen4-35B-A3B mlx-lm end-to-end logit/argmax dumps.

Generates `refdump_f32/` (FP32 compute) and `refdump/` (BF16 compute) with `manifest.json` and
`p_chat/{prefill_tokens.i32,embed.f32,prefill_logits.f32,decode_inputs.i32,decode_logits.f32,decode_argmax.i32}`
for end-to-end logit and greedy-argmax comparison (`qwen4_e2e` / `verify_reference.py`).
Note: per-layer intermediate dumps (`L*.f32`, `dec0.*`, `p_1900/`) require mlx-lm forward hooks.

Usage:
    python3 scripts/generate_qwen4_refdumps.py --check-deps
    python3 scripts/generate_qwen4_refdumps.py --model /path/to/Qwen4-35B-A3B-4bit --out /path/to/qwen4_ref
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import sys
from typing import Any

DEFAULT_CHAT_PROMPT = (
    "<|im_start|>user\nExplain the difference between paged KV caching and contiguous KV allocation in 2 sentences.<|im_end|>\n"
    "<|im_start|>assistant\n"
)


def load_locked_versions(deps_lock: pathlib.Path) -> dict[str, str]:
    doc = json.loads(deps_lock.read_text(encoding="utf-8"))
    pins: dict[str, str] = {}
    for dep in doc.get("dependencies", []):
        if "version" in dep:
            pins[dep["name"]] = str(dep["version"])
    return pins


def check_pinned_deps(deps_lock: pathlib.Path | None, strict: bool = True) -> dict[str, Any]:
    pins = load_locked_versions(deps_lock) if (deps_lock is not None and deps_lock.is_file()) else {}
    observed: dict[str, str] = {}
    mismatches: list[str] = []

    for pkg, mod_name in (("mlx", "mlx.core"), ("mlx-lm", "mlx_lm"), ("numpy", "numpy")):
        try:
            mod = __import__(mod_name, fromlist=["__version__"])
            ver = str(getattr(mod, "__version__", "unknown"))
            observed[pkg] = ver
            expected = pins.get(pkg)
            if expected and ver != expected:
                mismatches.append(f"{pkg}: observed {ver} != pinned {expected}")
        except ImportError as exc:
            observed[pkg] = f"missing ({exc})"
            mismatches.append(f"{pkg}: not installed in {sys.executable}")

    ok = len(mismatches) == 0 or not strict
    return {"ok": ok, "pins": pins, "observed": observed, "mismatches": mismatches}


def _write_f32(path: pathlib.Path, arr: Any) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    np.asarray(arr, dtype=np.float32).tofile(path)


def _write_i32(path: pathlib.Path, arr: Any) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    np.asarray(arr, dtype=np.int32).tofile(path)


def _dump_one_precision(
    model_dir: pathlib.Path,
    out_dir: pathlib.Path,
    dtype_name: str,
    chat_tokens: list[int] | None,
    decode_steps: int,
    pinned_info: dict[str, Any],
) -> list[int]:
    import mlx.core as mx
    import numpy as np
    from mlx_lm import load as mlx_load

    target_dtype = mx.float32 if dtype_name == "float32" else mx.bfloat16
    model, tokenizer = mlx_load(str(model_dir))
    if chat_tokens is None:
        chat_tokens = list(tokenizer.encode(DEFAULT_CHAT_PROMPT))

    # Cast floating-point parameters and activations to requested precision while preserving exact quantized weights
    def _cast_float_params(tree: Any) -> Any:
        if isinstance(tree, dict):
            return {k: _cast_float_params(v) for k, v in tree.items()}
        if isinstance(tree, list):
            return [_cast_float_params(v) for v in tree]
        if isinstance(tree, mx.array) and tree.dtype in (mx.float16, mx.bfloat16, mx.float32):
            return tree.astype(target_dtype)
        return tree

    model.update(_cast_float_params(model.parameters()))
    mx.eval(model.parameters())

    p_chat_dir = out_dir / "p_chat"
    p_chat_dir.mkdir(parents=True, exist_ok=True)
    _write_i32(p_chat_dir / "prefill_tokens.i32", np.array(chat_tokens, dtype=np.int32))

    # Prefill + greedy decode_steps tokens using mlx-lm's model forward & KV cache
    cache = model.make_cache() if hasattr(model, "make_cache") else None
    x = mx.array([chat_tokens], dtype=mx.int32)
    logits = model(x, cache=cache) if cache is not None else model(x)
    mx.eval(logits)

    # Record embed output when available
    inner = getattr(model, "model", model)
    if hasattr(inner, "embed_tokens"):
        emb = inner.embed_tokens(x).astype(mx.float32)
        mx.eval(emb)
        _write_f32(p_chat_dir / "embed.f32", np.array(emb[0]))

    prefill_row = np.array(logits[0, -1, :].astype(mx.float32))
    _write_f32(p_chat_dir / "prefill_logits.f32", prefill_row)

    dec_inputs_list: list[int] = []
    dec_logits_list = []
    dec_argmax_list: list[int] = []
    next_tok = int(np.argmax(prefill_row))
    for _step in range(max(0, decode_steps)):
        dec_inputs_list.append(next_tok)
        step_x = mx.array([[next_tok]], dtype=mx.int32)
        step_logits = model(step_x, cache=cache) if cache is not None else model(step_x)
        mx.eval(step_logits)
        row_f32 = np.array(step_logits[0, -1, :].astype(mx.float32))
        dec_logits_list.append(row_f32)
        next_tok = int(np.argmax(row_f32))
        dec_argmax_list.append(next_tok)

    _write_i32(p_chat_dir / "decode_inputs.i32", np.array(dec_inputs_list, dtype=np.int32))
    if dec_logits_list:
        _write_f32(p_chat_dir / "decode_logits.f32", np.stack(dec_logits_list, axis=0))
    else:
        _write_f32(p_chat_dir / "decode_logits.f32", np.zeros((0, prefill_row.shape[0]), dtype=np.float32))
    _write_i32(p_chat_dir / "decode_argmax.i32", np.array(dec_argmax_list, dtype=np.int32))

    manifest = {
        "schema_version": 1,
        "generator": "scripts/generate_qwen4_refdumps.py",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_dir": str(model_dir.resolve()),
        "dtype": dtype_name,
        "p_chat_tokens": len(chat_tokens),
        "decode_steps": max(0, decode_steps),
        "deps": pinned_info["observed"],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return chat_tokens


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Qwen4-35B-A3B mlx-lm reference dumps.")
    parser.add_argument("--deps-lock", default="", help="Optional path to pinned deps.lock file")
    parser.add_argument("--check-deps", action="store_true", help="Verify pinned mlx/mlx-lm/numpy versions and exit")
    parser.add_argument("--model", help="Path to Qwen4-35B-A3B-4bit checkpoint directory")
    parser.add_argument("--out", help="Output directory (will create refdump_f32/ and refdump/)")
    parser.add_argument("--decode-steps", type=int, default=16, help="Number of greedy decode steps to record")
    parser.add_argument("--allow-unpinned", action="store_true", help="Warn instead of failing on deps.lock mismatch")
    args = parser.parse_args(argv)

    deps_path = pathlib.Path(args.deps_lock) if args.deps_lock else None
    dep_res = check_pinned_deps(deps_path, strict=not args.allow_unpinned)

    if args.check_deps:
        print(json.dumps(dep_res, indent=2))
        return 0 if dep_res["ok"] else 1

    if not dep_res["ok"]:
        sys.stderr.write("Pinned dependency check failed:\n")
        for m in dep_res["mismatches"]:
            sys.stderr.write(f"  - {m}\n")
        return 1

    if not args.model or not args.out:
        parser.error("--model and --out are required unless --check-deps is specified")

    model_dir = pathlib.Path(args.model).resolve()
    out_root = pathlib.Path(args.out).resolve()
    chat_tokens = _dump_one_precision(model_dir, out_root / "refdump_f32", "float32", None, args.decode_steps, dep_res)
    _dump_one_precision(model_dir, out_root / "refdump", "bfloat16", chat_tokens, args.decode_steps, dep_res)
    print(f"Wrote Qwen4 reference dumps into {out_root}/refdump_f32 and {out_root}/refdump")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
