#!/usr/bin/env python3
"""CPU-only MLX golden verification for Caiioo dynamic/mixed-bit affine quantization.

Strictly uses `mx.set_default_device(mx.cpu)` (zero GPU usage). Generates real MLX
quantized tensors via `mx.quantize(..., mode='affine')` and reference outputs via
`mx.dequantize(..., mode='affine')` for all 15 `(bits in {3,4,5,6,8}, gs in {32,64,128})`
combinations, writes a temporary binary fixture, and verifies the compiled C++ binary
`test_dynamic_quant_cpu --verify-mlx <fixture>` achieves 0.000e+00 bit-exact error.
"""
import os
import struct
import subprocess
import sys
import tempfile

import mlx.core as mx
import numpy as np


def main() -> int:
    # Strictly force CPU device — never touch the Metal GPU.
    mx.set_default_device(mx.cpu)
    assert mx.default_device() == mx.cpu, f"Expected CPU device, got {mx.default_device()}"

    bin_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "build",
        "test_dynamic_quant_cpu",
    )
    if not os.path.isfile(bin_path):
        print(f"ERROR: test binary not found: {bin_path}", file=sys.stderr)
        return 2

    rng = np.random.default_rng(20261208)
    rows = 8
    in_dim = 256
    combos = [(b, g) for b in (3, 4, 5, 6, 8) for g in (32, 64, 128)]

    with tempfile.NamedTemporaryFile(prefix="mlx_cpu_golden_", suffix=".bin", delete=False) as tf:
        fixture_path = tf.name
        tf.write(struct.pack("<II", 0x4D4C5851, len(combos)))
        for bits, gs in combos:
            w_np = rng.standard_normal((rows, in_dim)).astype(np.float32) * 0.35
            w_mx = mx.array(w_np, dtype=mx.bfloat16)
            wq, sc, bi = mx.quantize(w_mx, group_size=gs, bits=bits, mode="affine")
            # Dequantize in FP32 using the exact BF16-rounded scales & biases (matching MoMetal's FP32 compute).
            deq = mx.dequantize(
                wq,
                sc.astype(mx.float32),
                bi.astype(mx.float32),
                group_size=gs,
                bits=bits,
                mode="affine",
                dtype=mx.float32,
            )
            mx.eval(wq, sc, bi, deq)

            wq_bytes = np.array(wq, dtype=np.uint32).tobytes()
            # Raw BF16 bit patterns for scales and biases (uint16 view)
            sc_u16 = np.array(sc.view(mx.uint16), dtype=np.uint16)
            bi_u16 = np.array(bi.view(mx.uint16), dtype=np.uint16)
            deq_f32 = np.array(deq, dtype=np.float32)

            assert len(wq_bytes) == rows * (in_dim * bits // 8)
            assert sc_u16.size == rows * (in_dim // gs)
            assert deq_f32.size == rows * in_dim

            tf.write(struct.pack(
                "<IIIIIII",
                bits, gs, rows, in_dim,
                len(wq_bytes), sc_u16.size, deq_f32.size,
            ))
            tf.write(wq_bytes)
            tf.write(sc_u16.tobytes())
            tf.write(bi_u16.tobytes())
            tf.write(deq_f32.tobytes())

    try:
        proc = subprocess.run([bin_path, "--verify-mlx", fixture_path], check=False)
        return proc.returncode
    finally:
        try:
            os.unlink(fixture_path)
        except OSError:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
