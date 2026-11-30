#!/usr/bin/env python3
"""macOS 27+ e5bundle FLAT payload e2e model builder.

Builds a full Qwen38-style 16-linear MLP (4 sub-blocks: gate/up [SUB,HID],
down_a/b [HID,DK]) with symmetric per-channel int4 weights (uniform two's-
complement LUT, same structure as mometal's ANE builder), compiles it, runs it
through the ANE so ANED materializes the per-client e5bundle weights.bin
(flat [O][K/2] row-major payload), and dumps the exact source ground truth.

Outputs (in --out dir):
  L0.mlp.mlmodelc        compiled CoreML model (MIL + weights/weight.bin)
  src_flat.bin           16 linears in li order: [O u32][K u32][payload O*K/2 B][scale f32 O]
  artifact.txt           path of the materialized e5 weights.bin

Usage:  python3 flat_e2e_model.py [--out /tmp/flat_e2e] [--runs 3]
"""
import argparse
import glob
import os
import re
import struct
import subprocess
import sys
import tempfile
import time

HID = 5120      # hidden size (qwen38)
SUB = 4352      # per-sub-block intermediate
NSB = 4
INTER = NSB * SUB  # 17408
DK = SUB // 2      # 2176
R = 8               # batch rows for ANE predict


def scan_artifacts():
    found = {}
    pats = [
        "/Library/Caches/com.apple.aned/*/ModelAssetsCache/**/model.hwx",
        os.path.expanduser("~/Library/Caches/*/com.apple.e5rt.e5bundlecache/*/**/weights/weights.bin"),
    ]
    for pat in pats:
        for p in glob.glob(pat, recursive=True):
            try:
                found[p] = os.path.getmtime(p)
            except OSError:
                pass
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/flat_e2e")
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import numpy as np
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    from coremltools.models.compute_plan import MLComputePlan

    rng = np.random.default_rng(42)
    LUT_I4 = np.array([0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1],
                      dtype=np.float16).reshape(1, 1, 16, 1)

    # 16 linears, production layout: li = 4*sb + {gate, up, down_a, down_b}
    shapes = []
    for sb in range(NSB):
        shapes.append((SUB, HID))   # gate
        shapes.append((SUB, HID))   # up
        shapes.append((HID, DK))    # down_a
        shapes.append((HID, DK))    # down_b

    idx_list, sc_list, q_list = [], [], []
    for (O, K) in shapes:
        W = (rng.standard_normal((O, K)) * 0.25).astype(np.float16)
        sc = np.maximum(np.abs(W).max(axis=1, keepdims=True).astype(np.float32) / 7.5,
                        1e-6).astype(np.float16)
        q = np.clip(np.round(W.astype(np.float32) / sc.astype(np.float32)), -8.0, 7.0).astype(np.int8)
        idx_list.append((q.astype(np.int16) & 0xF).astype(types.np_uint4_dtype))
        sc_list.append(np.asarray(sc, dtype=np.float16).reshape(1, O))
        q_list.append(q)

    @mb.program(input_specs=[mb.TensorSpec(shape=(R, HID), dtype=types.fp16)], opset_version=ct.target.iOS18)
    def prog(x):
        acc = None
        for sb in range(NSB):
            li = 4 * sb
            w_g = mb.constexpr_lut_to_dense(indices=idx_list[li],     lut=LUT_I4, name=f"linear_{li}_weight_lut4")
            w_u = mb.constexpr_lut_to_dense(indices=idx_list[li + 1], lut=LUT_I4, name=f"linear_{li + 1}_weight_lut4")
            w_d0 = mb.constexpr_lut_to_dense(indices=idx_list[li + 2], lut=LUT_I4, name=f"linear_{li + 2}_weight_lut4")
            w_d1 = mb.constexpr_lut_to_dense(indices=idx_list[li + 3], lut=LUT_I4, name=f"linear_{li + 3}_weight_lut4")
            g = mb.mul(x=mb.linear(x=x, weight=w_g, name=f"linear_{li}"),
                       y=mb.const(val=sc_list[li], name=f"linear_{li}_scale"))
            u = mb.mul(x=mb.linear(x=x, weight=w_u, name=f"linear_{li + 1}"),
                       y=mb.const(val=sc_list[li + 1], name=f"linear_{li + 1}_scale"))
            act = mb.mul(x=mb.mul(x=g, y=mb.sigmoid(x=g)), y=u)  # silu(g)*u
            a0, a1 = mb.split(x=act, axis=1, split_sizes=[DK, DK])
            y0 = mb.mul(x=mb.linear(x=a0, weight=w_d0, name=f"linear_{li + 2}"),
                        y=mb.const(val=sc_list[li + 2], name=f"linear_{li + 2}_scale"))
            y1 = mb.mul(x=mb.linear(x=a1, weight=w_d1, name=f"linear_{li + 3}"),
                        y=mb.const(val=sc_list[li + 3], name=f"linear_{li + 3}_scale"))
            y_sb = mb.add(x=y0, y=y1)
            acc = y_sb if acc is None else mb.add(x=acc, y=y_sb)
        return acc

    pkg = os.path.join(args.out, "model.mlpackage")
    m = ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                   minimum_deployment_target=ct.target.iOS18, skip_model_load=True,
                   inputs=[ct.TensorType(name="x", shape=(R, HID))])
    m.save(pkg)
    mlc = ct.models.utils.compile_model(pkg)

    # Placement report
    try:
        plan = MLComputePlan.load_from_path(mlc, ct.ComputeUnit.CPU_AND_NE)
        devs = {}
        for op in plan.model_structure.program.functions["main"].block.operations:
            u = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if u is not None:
                dn = type(u.preferred_compute_device).__name__.replace("ComputeDevice", "").replace("ML", "")
                devs[dn] = devs.get(dn, 0) + 1
        print(f"  placement: {devs}")
    except Exception as e:
        print(f"  [warn] compute plan: {e}")

    # Source ground truth file
    src_path = os.path.join(args.out, "src_flat.bin")
    with open(src_path, "wb") as f:
        for li, (O, K) in enumerate(shapes):
            f.write(struct.pack("<II", O, K))
            idx_list[li].astype(np.uint8).tobytes()
            f.write(np.asarray(idx_list[li], dtype=np.uint8).tobytes())
            f.write(np.asarray(sc_list[li].reshape(-1), dtype=np.float32).tobytes())
    print(f"  source: {src_path} ({os.path.getsize(src_path)} B)")

    # Run through ANE to materialize the per-client e5bundle artifact
    before = scan_artifacts()
    cm = ct.models.CompiledMLModel(mlc, compute_units=ct.ComputeUnit.CPU_AND_NE)
    x_in = np.zeros((R, HID), dtype=np.float16)
    for _ in range(args.runs):
        cm.predict({"x": x_in})
    time.sleep(3.0)  # ANED materializes per-client weights asynchronously
    after = scan_artifacts()
    changed = [p for p, mt in after.items() if p not in before or mt > before.get(p, 0)]
    if not changed:
        print("  [FAIL] no fresh artifact materialized")
        sys.exit(1)
    hwx = sorted(changed, key=lambda p: after[p], reverse=True)[0]
    print(f"  artifact: {hwx} ({os.path.getsize(hwx)} B)")
    with open(os.path.join(args.out, "artifact.txt"), "w") as f:
        f.write(hwx + "\n")
    print("DONE")


if __name__ == "__main__":
    main()
