#!/usr/bin/env python3
"""Qwen4 per-stage GPU dispatch & launch-budget timeline analyzer.

Reads a Qwen4 decode dispatch tape (captured via --dispatch-log or --live) and attributes all
single-row dispatches to architectural stages (embedding/norm, GDN linear attention,
QSA full attention, MoE routing/SwiGLU, residual/LM-head), comparing against the 524 GB/s
memory-bandwidth weight floor (1.90 GB = 3.63 ms on M4 Max).
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def classify_stage(kernel: str) -> str:
    k = kernel.lower()
    if "embed" in k or "lm_head" in k or "argmax" in k or "vocab" in k:
        return "embed_and_lm_head"
    if "gdn" in k or "conv1d" in k or "ssm" in k or "recurrent" in k:
        return "gdn_linear_attn"
    if "qsa" in k or "attn" in k or "rope" in k or "kv" in k or "softmax" in k or "sparse" in k:
        return "qsa_full_attn"
    if "moe" in k or "router" in k or "expert" in k or "swiglu" in k or "ffn" in k or "mlp" in k:
        return "moe_and_mlp"
    if "norm" in k or "rms" in k or "hc" in k or "ple" in k or "add" in k or "resid" in k:
        return "norm_hc_residual"
    return "other_linear"


def load_tape(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "dispatches" in data:
        return data["dispatches"]
    if isinstance(data, dict) and isinstance(data.get("cases"), dict):
        for k in ("qwen4_m1", "qwen4_decode_m1"):
            if k in data["cases"]:
                c = data["cases"][k]
                if "dispatches" in c:
                    return c["dispatches"]
                if "kernels" in c:
                    return [{"kernel": kn} for kn in c["kernels"]]
    raise RuntimeError(f"Could not find Qwen4 decode dispatches in {path}")


def main() -> int:
    default_models_dir = Path(os.environ.get("MOMETAL_MODELS_DIR") or (Path.home() / "Models"))
    ap = argparse.ArgumentParser(description="Analyze Qwen4 per-stage GPU dispatch timeline")
    ap.add_argument("--tape", type=Path, default=None, help="Path to dispatch tape JSON (from mometal --dispatch-log)")
    ap.add_argument("--live", action="store_true", help="Capture live Qwen4 decode tape via ./build/mometal")
    ap.add_argument("--model", type=Path, default=default_models_dir / "Qwen4-35B-A3B-4bit",
                    help="Qwen4 model directory for --live capture (default: $MOMETAL_MODELS_DIR/Qwen4-35B-A3B-4bit)")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args()

    tape_path = args.tape
    tmp_dir = None
    try:
        if args.live:
            tmp_dir = tempfile.TemporaryDirectory(prefix="q4_timeline_")
            tape_path = Path(tmp_dir.name) / "qwen4_live_tape.json"
            mometal = ROOT / "build" / "mometal"
            model_dir = args.model.expanduser()
            if not mometal.exists() or not model_dir.exists():
                print(f"ERROR: --live requires {mometal} and {model_dir}", file=sys.stderr)
                return 2
            subprocess.run(
                [str(mometal), "verify", str(model_dir), "--tokens", "1", "--dispatch-log", str(tape_path)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        elif tape_path is None:
            print("ERROR: specify --tape <path> or --live to analyze a Qwen4 dispatch tape.", file=sys.stderr)
            return 2

        dispatches = load_tape(tape_path)
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()

    stage_counts: Counter[str] = Counter()
    kernel_counts: Counter[str] = Counter()
    for d in dispatches:
        k = d.get("kernel") or d.get("pipeline") or "unknown"
        stage_counts[classify_stage(k)] += 1
        kernel_counts[k] += 1

    total = len(dispatches)
    # Calibrated launch cost estimate on M4 Max: 1.0 to 1.5 us per dispatch.
    est_launch_ms_lo = total * 0.0010
    est_launch_ms_hi = total * 0.0015
    weight_floor_ms = 3.63  # 1.90 GB / 524 GB/s

    report = {
        "source": str(tape_path),
        "total_dispatches": total,
        "unique_kernels": len(kernel_counts),
        "weight_floor_ms": weight_floor_ms,
        "est_launch_overhead_ms": [round(est_launch_ms_lo, 3), round(est_launch_ms_hi, 3)],
        "stages": {
            s: {"dispatches": c, "share_pct": round(100.0 * c / max(total, 1), 2)}
            for s, c in stage_counts.most_common()
        },
        "top_kernels": [
            {"kernel": k, "dispatches": c, "stage": classify_stage(k)}
            for k, c in kernel_counts.most_common(12)
        ],
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Qwen4 Decode Stage Timeline ({total} dispatches, {len(kernel_counts)} unique kernels):")
        for s, info in report["stages"].items():
            print(f"  {s:20s}: {info['dispatches']:4d} dispatches ({info['share_pct']:5.2f}%)")
        print(f"  Weight floor @524GB/s: {weight_floor_ms:.2f} ms | Est launch cost: {est_launch_ms_lo:.3f}-{est_launch_ms_hi:.3f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
