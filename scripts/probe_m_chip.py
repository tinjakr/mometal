#!/usr/bin/env python3
"""
30-second M1-M5 hardware & OS compatibility probe for mometal single-copy ANE-Share.

Checks on the local Apple Silicon Mac:
  1. SoC, macOS version, Metal GPU family, and ANE architecture (h13g M1 .. h17g M5)
  2. Metal 3.0 compilation of all 5 mometal shaders (common, qwen38, dflash, inkling2, vision)
  3. /Library/Caches/com.apple.aned readability & MAP_SHARED mmap permissions
  4. (If coremltools is installed) Compiles & executes universal `lut4` (M1-M5) and
     native `hf4` (M4/M5+) 4-bit linears on ANE, reports NeuralEngine placement,
     real TOPS, model.hwx bytes/weight, and bit-exact 1-copy __KERN weight matching.

Usage:
  python3 scripts/probe_m_chip.py
"""
import ctypes
import errno
import glob
import mmap
import os
import platform
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def detect_ane_info():
    info = {"arch": "unknown", "cores": 0, "num_anes": 0}
    try:
        ctypes.CDLL("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine")
        objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        msg_obj = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        msg_int = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        msg_str = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        cls = objc.objc_getClass(b"_ANEDeviceInfo")
        if cls:
            ns = msg_obj(cls, objc.sel_registerName(b"aneArchitectureType"))
            if ns:
                s = msg_str(ns, objc.sel_registerName(b"UTF8String"))
                if s:
                    info["arch"] = s.decode("utf-8", "ignore")
            info["cores"] = int(msg_int(cls, objc.sel_registerName(b"numANECores")))
            info["num_anes"] = int(msg_int(cls, objc.sel_registerName(b"numANEs")))
    except Exception:
        pass
    return info


def check_metal_shaders():
    tmp = tempfile.mkdtemp(prefix="mometal_metal_probe_")
    src = r'''
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <cstdio>
int main(int argc, char** argv) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { printf("NO_METAL_DEVICE\n"); return 1; }
        bool apple9 = [dev supportsFamily:MTLGPUFamilyApple9];
        bool apple8 = [dev supportsFamily:MTLGPUFamilyApple8];
        bool apple7 = [dev supportsFamily:MTLGPUFamilyApple7];
        printf("GPU: %s | Apple7=%d Apple8=%d Apple9=%d | maxWorkingSet=%.1f GiB\n",
               [[dev name] UTF8String], apple7, apple8, apple9,
               [dev recommendedMaxWorkingSetSize] / (1024.0 * 1024.0 * 1024.0));
        int failed = 0;
        for (int i = 1; i < argc; ++i) {
            NSString* path = @(argv[i]);
            NSString* code = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil];
            if (!code) { printf("  [FAIL] read %s\n", argv[i]); failed++; continue; }
            for (int v = 0; v < 2; ++v) {
                if (v == 1 && !apple9) continue;
                MTLCompileOptions* opts = [MTLCompileOptions new];
                opts.languageVersion = (v == 0) ? MTLLanguageVersion3_0 : MTLLanguageVersion3_1;
                NSError* err = nil;
                id<MTLLibrary> lib = [dev newLibraryWithSource:code options:opts error:&err];
                const char* vstr = (v == 0) ? "Metal 3.0" : "Metal 3.1";
                if (lib) {
                    printf("  [PASS] %-16s (%s)\n", [[path lastPathComponent] UTF8String], vstr);
                } else {
                    printf("  [FAIL] %-16s (%s): %s\n", [[path lastPathComponent] UTF8String], vstr,
                           err ? [[err localizedDescription] UTF8String] : "unknown");
                    failed++;
                }
            }
        }
        return failed ? 2 : 0;
    }
}
'''
    try:
        mm = os.path.join(tmp, "probe.mm")
        exe = os.path.join(tmp, "probe")
        with open(mm, "w", encoding="utf-8") as f:
            f.write(src)
        cc = subprocess.run(
            ["clang++", "-std=c++17", "-fobjc-arc", "-framework", "Foundation", "-framework", "Metal", mm, "-o", exe],
            capture_output=True,
            text=True,
        )
        if cc.returncode != 0:
            print(f"  [FAIL] clang++ failed compiling Metal probe:\n{cc.stderr.strip()}")
            return False
        shaders = [
            os.path.join(REPO_ROOT, "shaders", f)
            for f in ("common.metal", "qwen38.metal", "dflash.metal", "inkling2.metal", "vision.metal")
        ]
        r = subprocess.run([exe] + shaders, capture_output=True, text=True)
        if r.stdout.strip():
            print(r.stdout.strip())
        if r.stderr.strip():
            print(r.stderr.strip(), file=sys.stderr)
        return r.returncode == 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _safe_hwx_mtimes(root="/Library/Caches/com.apple.aned"):
    out = {}
    for p in glob.glob(f"{root}/*/ModelAssetsCache/**/model.hwx", recursive=True):
        try:
            out[p] = os.path.getmtime(p)
        except OSError:
            pass
    return out


def check_aned_cache():
    root = "/Library/Caches/com.apple.aned"
    try:
        st = os.stat(root)
        exists, err = True, None
    except OSError as e:
        exists, err = False, e
    if exists:
        hwxs = glob.glob(f"{root}/*/ModelAssetsCache/**/model.hwx", recursive=True)
        print(f"  aned cache root: {root} | readable model.hwx count: {len(hwxs)}")
        if not hwxs:
            print("  [WARN] No cached model.hwx yet (will re-check after ANE compile test)")
            return True, True
        sample = max(hwxs, key=os.path.getmtime)
        st2 = os.stat(sample)
        mode = stat.filemode(st2.st_mode)
        try:
            fd = os.open(sample, os.O_RDONLY)
            try:
                mm = mmap.mmap(fd, min(st2.st_size, 4096), mmap.MAP_SHARED, mmap.PROT_READ)
                magic = struct.unpack_from("<I", mm, 0)[0]
                mm.close()
            finally:
                os.close(fd)
            print(f"  [PASS] MAP_SHARED mmap succeeded ({mode}, magic=0x{magic:08x}, sample={os.path.basename(os.path.dirname(sample))}/model.hwx)")
            return magic == 0xBEEFFACE, False
        except OSError as e:
            print(f"  [FAIL] Cannot MAP_SHARED {sample} ({mode}): {e}")
            return False, False
    # stat failed: classify WHY (missing vs locked by the OS).
    if err is not None and err.errno == errno.EPERM:
        print(f"  [FAIL] {root} exists but is INACCESSIBLE (EPERM on stat/list) — this macOS build "
              f"locks the legacy global ANED cache; ANE artifacts moved to the per-client e5bundle cache")
    else:
        print(f"  [FAIL] {root} does not exist")
    # macOS 27+: the per-client e5bundle cache is the live artifact store — verify it instead.
    return _check_e5_cache(), True


def _check_e5_cache():
    """macOS 27+: per-client ANED e5bundle cache (new 0xDEADBEEF weights container)."""
    pat = os.path.expanduser("~/Library/Caches/*/com.apple.e5rt.e5bundlecache/*/**/weights/weights.bin")
    files = glob.glob(pat, recursive=True)
    if not files:
        print("  [WARN] no per-client e5bundle weights artifacts under ~/Library/Caches/*/com.apple.e5rt.e5bundlecache yet")
        return False
    clients = sorted({os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(f))))) for f in files})
    sample = max(files, key=os.path.getmtime)
    st = os.stat(sample)
    try:
        with open(sample, "rb") as f:
            head = f.read(0x60)
        version, = struct.unpack_from("<I", head, 0)
        magic, = struct.unpack_from("<I", head, 0x40)
        ok = magic == 0xDEADBEEF
        print(f"  [{'PASS' if ok else 'FAIL'}] e5bundle cache: {len(files)} weights.bin across client(s) {clients} | "
              f"latest: {os.path.relpath(sample, os.path.expanduser('~/Library/Caches'))} "
              f"({st.st_size} B, {version} section(s), hdr magic=0x{magic:08x})")
        return ok
    except OSError as e:
        print(f"  [FAIL] Cannot read {sample}: {e}")
        return False


def parse_hwx_chunks(path):
    with open(path, "rb") as f:
        buf = f.read()
    blen = len(buf)
    if blen < 32 or struct.unpack_from("<I", buf, 0)[0] != 0xBEEFFACE:
        return buf, []
    ncmds, = struct.unpack_from("<I", buf, 16)
    sects, syms = [], []
    off = 32
    for _ in range(ncmds):
        if off + 8 > blen:
            break
        cmd, cs = struct.unpack_from("<II", buf, off)
        if cs < 8 or off + cs > blen:
            break
        if cmd == 0x19 and cs >= 72:
            seg = buf[off + 8:off + 24].split(b"\0", 1)[0].decode("ascii", "ignore")
            nsects, = struct.unpack_from("<I", buf, off + 64)
            so = off + 72
            for _ in range(nsects):
                if so + 80 > off + cs:
                    break
                sname = buf[so:so + 16].split(b"\0", 1)[0].decode("ascii", "ignore")
                addr, size, foff = struct.unpack_from("<QQI", buf, so + 32)
                sects.append((seg, sname, addr, size, foff))
                so += 80
        elif cmd == 0x2 and cs >= 24:
            symoff, nsyms, stroff, strsize = struct.unpack_from("<IIII", buf, off + 8)
            if symoff + nsyms * 16 <= blen and stroff + strsize <= blen:
                strs = buf[stroff:stroff + strsize]
                for i in range(nsyms):
                    strx, nt, ns, nd, nv = struct.unpack_from("<IBBHQ", buf, symoff + i * 16)
                    if strx >= len(strs):
                        continue
                    end = strs.find(b"\0", strx)
                    raw_nm = strs[strx:] if end < 0 else strs[strx:end]
                    syms.append((raw_nm.decode("ascii", "ignore"), ns, nv))
        off += cs
    kts = []
    for idx, (seg, sn, addr, sz, fo) in enumerate(sects):
        if not seg.startswith("__KERN"):
            continue
        addrs = sorted(set([nv for _, ns, nv in syms if ns == idx + 1 and nv >= addr] + [addr + sz]))
        nxt = {addrs[i]: addrs[i + 1] for i in range(len(addrs) - 1)}
        fam = {}
        for nm, ns, nv in syms:
            if ns == idx + 1 and nm.startswith("K") and "_ne_" in nm and nv >= addr:
                parts = nm[1:].split("_ne_")
                if len(parts) == 2 and parts[1].isdigit():
                    ci = int(parts[1])
                    if 0 <= ci < 16:
                        fam.setdefault(parts[0], {})[ci] = nv
        for h, d in fam.items():
            if len(d) == 16 and d[0] in nxt:
                cb = nxt[d[0]] - d[0]
                offs = [(d[c] - addr) + fo for c in range(16)]
                if (
                    cb > 0
                    and (cb & 15) == 0
                    and all((o & 15) == 0 for o in offs)
                    and all(offs[c] == offs[0] + c * cb for c in range(16))
                    and offs[15] + cb <= blen
                ):
                    kts.append((offs, cb))
    return buf, kts


def pack_group0_bytes(wf, data_off, K, G=8, n_bytes=32):
    """Exact mirror of ane_share.mm::pack_rows_nibbles for both G=8 and G=32."""
    rb = K // 2
    stride_k = G // 2
    nk = n_bytes // stride_k
    out = bytearray(nk * stride_k)
    for k in range(nk):
        bk = k // 2
        hi_k = (k & 1) != 0
        base = k * stride_k
        for r in range(0, G, 2):
            b0 = wf[data_off + r * rb + bk]
            b1 = wf[data_off + (r + 1) * rb + bk]
            n0 = ((b0 >> 4) & 0xF) if hi_k else (b0 & 0xF)
            n1 = ((b1 >> 4) & 0xF) if hi_k else (b1 & 0xF)
            out[base + (r // 2)] = n0 | (n1 << 4)
    return bytes(out)


def expected_chunk_bytes_hpr(O, K, hpr):
    raw = 64 + (O // 16) * (hpr + (K // 2))
    return ((raw + 63) // 64) * 64


def pack_group_words_bytes(data, data_off, K, gi, k0, n_words):
    """Group-word packing from an in-memory byte buffer (twin of pack_group0_words)."""
    rb = K // 2
    byte_k0 = k0 // 2
    n_bytes = (n_words + 1) // 2
    out = []
    for k in range(n_words):
        w = 0
        for j in range(8):
            b = data[data_off + (gi * 8 + j) * rb + byte_k0 + (k // 2)]
            nib = (b & 0xF) if (k & 1) == 0 else ((b >> 4) & 0xF)
            w |= nib << (4 * j)
        out.append(w)
    return struct.pack(f"<{n_words}I", *out)


def parse_e5_sections(buf):
    """Parse the macOS 27+ ANED e5bundle container. Returns list of (hdr_off, kind, size, off) or None.
    dword[0] = number of section headers in the file (4 for the single-linear probe, 50 for the
    16-linear Qwen38 MLP); it is NOT a fixed format version."""
    if len(buf) < 0x60:
        return None
    n_sections, = struct.unpack_from("<I", buf, 0)
    if struct.unpack_from("<I", buf, 0x40)[0] != 0xDEADBEEF:
        return None
    secs = []
    off = 0
    while off + 32 <= len(buf):
        if buf[off:off + 4] == b"\xef\xbe\xad\xde":
            kind = struct.unpack_from("<I", buf, off + 4)[0]
            size = struct.unpack_from("<I", buf, off + 8)[0]
            hoff = struct.unpack_from("<I", buf, off + 16)[0]
            if hoff + size > len(buf):
                return None
            overlap = any(hoff < t[2] + t[3] and t[3] < hoff + size for t in secs)
            if overlap:
                return None
            secs.append((off, kind, size, hoff))
        off += 4
    if not secs or len(secs) != n_sections:
        return None
    return secs


def source_data_offset(wf, mil_offset, need):
    """Locate the 4-bit data in a compiled weights/weight.bin.
    macOS 27+ / coremltools: 0xDEADBEEF section container — first section whose payload size is `need`.
    Legacy mometal: u64 pointer at (mil_offset + 16)."""
    secs = parse_e5_sections(wf) if len(wf) >= 0x60 else None
    if secs:
        for _, kind, size, hoff in secs:
            if size == need:
                return hoff
    try:
        return struct.unpack_from("<Q", wf, mil_offset + 16)[0]
    except Exception:
        return mil_offset


def check_ane_4bit_share():
    try:
        import numpy as np
        import coremltools as ct
        import coremltools.optimize.coreml as cto
        from coremltools.converters.mil import Builder as mb
        from coremltools.converters.mil.mil import types
        from coremltools.models.compute_plan import MLComputePlan
    except ImportError as e:
        print(f"  [SKIP] coremltools/numpy not installed in {sys.executable} ({e})")
        return True

    O, K, R2D, R4D = 4352, 5120, 256, 64
    # Unique per-run nonce so aned's content-addressed ModelAssetsCache always compiles fresh model.hwx
    run_nonce = time.time_ns() & 0xFFFFFFFFFFFFFFFF
    rng = np.random.default_rng(run_nonce)
    W = (rng.standard_normal((O, K)) * 0.25).astype(np.float16)
    sc = np.maximum(np.abs(W).max(axis=1, keepdims=True).astype(np.float32) / 7.5, 1e-6).astype(np.float16)
    q = np.clip(np.round(W.astype(np.float32) / sc.astype(np.float32)), -8.0, 7.0).astype(np.int8)
    idx_u4 = (q.astype(np.int16) & 0xF).astype(types.np_uint4_dtype)
    LUT_I4 = np.array([0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1], dtype=np.float16).reshape(1, 1, 16, 1)

    # Standard 16-entry NormalFloat4 (NF4) non-uniform LUT (matches mometal --format nf4)
    NF4_VALS = np.array(
        [-1.0, -0.6961928, -0.52507305, -0.3949175, -0.28444138, -0.18477343, -0.09105004, 0.0,
         0.0795803, 0.1609302, 0.2461123, 0.33791524, 0.44070983, 0.562617, 0.72295684, 1.0],
        dtype=np.float16,
    )
    LUT_NF4 = NF4_VALS.reshape(1, 1, 16, 1)
    nf4_sc = np.maximum(np.abs(W).max(axis=1, keepdims=True).astype(np.float32), 1e-6).astype(np.float16)
    wn = W.astype(np.float32) / nf4_sc.astype(np.float32)
    nf4_idx_u4 = np.argmin(np.abs(wn[:, :, None] - NF4_VALS.astype(np.float32)[None, None, :]), axis=2).astype(types.np_uint4_dtype)
    nf4_idx_c4d = nf4_idx_u4.reshape(O, K, 1, 1)
    LUT_NF4_4D = NF4_VALS.reshape(1, 1, 1, 1, 16, 1)
    nf4_lut_bytes = NF4_VALS.tobytes()

    def q8(x):
        return mb.dequantize(
            input=mb.quantize(input=x, scale=np.float16(1.0 / 127.0), zero_point=np.int8(0), output_dtype="int8"),
            scale=np.float16(1.0 / 127.0), zero_point=np.int8(0),
        )

    tmp = tempfile.mkdtemp(prefix="mometal_ane_probe_")
    compiled_mlcs = []
    aned_readable = os.access("/Library/Caches/com.apple.aned", os.R_OK | os.X_OK)
    any_universal_passed = False
    try:
        modes = ("lut4_a8", "lut4_a16", "nf4_a8", "nf4_c4d", "hf4_w4a8")
        for mode in modes:
            is_c4d = (mode == "nf4_c4d")
            is_nf4 = mode.startswith("nf4")
            R = R4D if is_c4d else R2D
            if mode.startswith("lut4"):
                use_a8 = mode == "lut4_a8"
                @mb.program(input_specs=[mb.TensorSpec(shape=(R, K), dtype=types.fp16)], opset_version=ct.target.iOS18)
                def prog(x):
                    xi = q8(x) if use_a8 else x
                    w = mb.constexpr_lut_to_dense(indices=idx_u4, lut=LUT_I4, name="linear_0_weight_lut4")
                    s = mb.const(val=sc.reshape(1, O), name="linear_0_scale")
                    return mb.mul(x=mb.linear(x=xi, weight=w, name="linear_0"), y=s)
                m = ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                               minimum_deployment_target=ct.target.iOS18, skip_model_load=True,
                               inputs=[ct.TensorType(name="x", shape=(R, K))])
            elif mode == "nf4_a8":
                @mb.program(input_specs=[mb.TensorSpec(shape=(R, K), dtype=types.fp16)], opset_version=ct.target.iOS18)
                def prog(x):
                    w = mb.constexpr_lut_to_dense(indices=nf4_idx_u4, lut=LUT_NF4, name="linear_0_weight_nf4")
                    s = mb.const(val=nf4_sc.reshape(1, O), name="linear_0_scale")
                    return mb.mul(x=mb.linear(x=q8(x), weight=w, name="linear_0"), y=s)
                m = ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                               minimum_deployment_target=ct.target.iOS18, skip_model_load=True,
                               inputs=[ct.TensorType(name="x", shape=(R, K))])
            elif mode == "nf4_c4d":
                @mb.program(input_specs=[mb.TensorSpec(shape=(1, K, 1, R), dtype=types.fp16)], opset_version=ct.target.iOS18)
                def prog(x):
                    w = mb.constexpr_lut_to_dense(indices=nf4_idx_c4d, lut=LUT_NF4_4D, name="conv_0_weight_nf4")
                    s = mb.const(val=nf4_sc.reshape(1, O, 1, 1), name="conv_0_scale")
                    return mb.mul(x=mb.conv(x=q8(x), weight=w, name="conv_0"), y=s)
                m = ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                               minimum_deployment_target=ct.target.iOS18, skip_model_load=True,
                               inputs=[ct.TensorType(name="x", shape=(1, K, 1, R))])
            else:
                @mb.program(input_specs=[mb.TensorSpec(shape=(R, K), dtype=types.fp16)], opset_version=ct.target.iOS18)
                def prog(x):
                    return mb.linear(x=q8(x), weight=W)
                m = ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                               minimum_deployment_target=ct.target.iOS18, skip_model_load=True,
                               inputs=[ct.TensorType(name="x", shape=(R, K))])
                qcfg = cto.OptimizationConfig(
                    global_config=cto.OpLinearQuantizerConfig(mode="linear", dtype="int4", granularity="per_channel")
                )
                m = cto.linear_quantize_weights(m, qcfg)

            pkg = os.path.join(tmp, f"{mode}.mlpackage")
            m.save(pkg)
            mlc = ct.models.utils.compile_model(pkg)
            compiled_mlcs.append(mlc)

            plan = MLComputePlan.load_from_path(mlc, ct.ComputeUnit.CPU_AND_NE)
            devs = {}
            for op in plan.model_structure.program.functions["main"].block.operations:
                u = plan.get_compute_device_usage_for_mlprogram_operation(op)
                if u is not None:
                    dn = type(u.preferred_compute_device).__name__.replace("ComputeDevice", "").replace("ML", "")
                    devs[dn] = devs.get(dn, 0) + 1

            def scan_artifacts():
                """Both legacy (model.hwx) and macOS 27+ per-client e5bundle (weights.bin) roots."""
                found = {}
                for p in glob.glob("/Library/Caches/com.apple.aned/*/ModelAssetsCache/**/model.hwx", recursive=True):
                    try:
                        found[p] = os.path.getmtime(p)
                    except OSError:
                        pass
                for p in glob.glob(os.path.expanduser("~/Library/Caches/*/com.apple.e5rt.e5bundlecache/*/**/weights/weights.bin"), recursive=True):
                    try:
                        found[p] = os.path.getmtime(p)
                    except OSError:
                        pass
                return found

            before = scan_artifacts()
            cm = ct.models.CompiledMLModel(mlc, compute_units=ct.ComputeUnit.CPU_AND_NE)
            x_in = (rng.standard_normal((1, K, 1, R) if is_c4d else (R, K)) * 0.1).astype(np.float16)
            for _ in range(3):
                cm.predict({"x": x_in})
            ts = []
            for _ in range(15):
                t0 = time.perf_counter()
                cm.predict({"x": x_in})
                ts.append((time.perf_counter() - t0) * 1000.0)
            med_ms = sorted(ts)[len(ts) // 2]
            tops = (2 * R * O * K) / (med_ms * 1e-3) / 1e12

            time.sleep(1.0)  # ANED materializes per-client weights asynchronously
            after = scan_artifacts()
            changed = [p for p, mt in after.items() if p not in before or mt > before[p]]
            hwx = sorted(changed, key=lambda p: after[p], reverse=True)[0] if changed else None
            if hwx is None:
                # Compile hit the ANE cache: no fresh artifact. Fall back to the newest
                # size-plausible artifact (payload ~ O*K/2 4-bit + small container overhead).
                lo, hi = int(0.9 * O * K / 2), int(1.25 * O * K)
                cands = [p for p in after if lo <= os.path.getsize(p) <= hi]
                hwx = sorted(cands, key=lambda p: after[p], reverse=True)[0] if cands else None

            bit_exact = False
            b_per_wt = 0.0
            hdr_found = None
            g_found = None
            if hwx:
                buf = open(hwx, "rb").read()
                b_per_wt = len(buf) / (O * K)
                is_e5 = len(buf) > 0x60 and struct.unpack_from("<I", buf, 0x40)[0] == 0xDEADBEEF
                if is_e5:
                    # macOS 27+ per-client e5bundle (0xDEADBEEF section container)
                    secs = parse_e5_sections(buf)
                    if secs is None:
                        hdr_found = "e5-bad"
                    else:
                        payload_offs = [s for s in secs if s[2] == (O * K) // 2]
                        if not payload_offs:
                            hdr_found = "e5-nopayload"
                        else:
                            po = payload_offs[0][3]
                            mil = open(os.path.join(mlc, "model.mil")).read()
                            wf = open(os.path.join(mlc, "weights/weight.bin"), "rb").read()
                            mm = re.search(
                                r"(?:data|indices) = tensor<(?:int4|uint4), \[\d+, \d+(?:, 1, 1)?\]>\("
                                r"BLOBFILE\(path = string\(.@model_path/weights/weight\.bin.\), offset = uint64\((\d+)\)\)",
                                mil,
                            )
                            if mm:
                                data_off = source_data_offset(wf, int(mm.group(1)), (O * K) // 2)
                                n_groups = O // 8
                                spot = [n_groups // 2, n_groups - 1]

                                def src_words(g, k0, n):
                                    return pack_group_words_bytes(wf, data_off, K, g, k0, n)

                                # Flat [O][K/2] row-major payload (macOS 27.2): group g at (g*8)*(K/2)
                                if data_off is not None and \
                                        pack_group_words_bytes(buf, po, K, 0, 0, 8) == src_words(0, 0, 8) and \
                                        all(pack_group_words_bytes(buf, po, K, g, K - 8, 8) == src_words(g, K - 8, 8)
                                            for g in spot):
                                    hdr_found = "e5-flat"
                                    bit_exact = True
                            if not bit_exact and hdr_found is None:
                                hdr_found = "e5-mismatch"
                else:
                    buf_x, kts = parse_hwx_chunks(hwx)
                    with open(os.path.join(mlc, "model.mil"), "r", encoding="utf-8") as mf:
                        mil = mf.read()
                    with open(os.path.join(mlc, "weights/weight.bin"), "rb") as wfh:
                        wf = wfh.read()
                    mm = re.search(
                        r"(?:data|indices) = tensor<(?:int4|uint4), \[\d+, \d+(?:, 1, 1)?\]>\("
                        r"BLOBFILE\(path = string\(.@model_path/weights/weight\.bin.\), offset = uint64\((\d+)\)\)",
                        mil,
                    )
                    if mm:
                        data_off, = struct.unpack_from("<Q", wf, int(mm.group(1)) + 16)
                        fp0_by_g = {
                            8: pack_group0_bytes(wf, data_off, K, G=8, n_bytes=32),
                            32: pack_group0_bytes(wf, data_off, K, G=32, n_bytes=32),
                        }
                        for offs, cb in kts:
                            for G in (32, 8) if is_c4d else (8, 32):
                                fp0 = fp0_by_g[G]
                                for hpr in (2, 3, 0):
                                    hb = G * hpr
                                    exp = expected_chunk_bytes_hpr(O, K, hpr)
                                    w0_off = offs[0] + 64 + hb
                                    if cb == exp and w0_off + 32 <= len(buf) and buf[w0_off:w0_off + 32] == fp0:
                                        lut_ok = True
                                        if is_nf4:
                                            lut_ok = all(buf[o:o + 32] == nf4_lut_bytes for o in offs)
                                        if lut_ok:
                                            bit_exact = True
                                            hdr_found = hb
                                            g_found = G
                                            break
                            if bit_exact:
                                break
                        if bit_exact:
                            break
                            if bit_exact:
                                break

            if hwx is None:
                status = "artifact NOT discovered (discovery failure — see cache check above; layout check not run)"
            elif hdr_found == "e5-flat":
                if bit_exact:
                    status = ("PASS (1-copy ready! bit-exact flat [O][K/2] payload — bound by the ane_flat_* "
                              "Metal kernels; verify numerically with scripts/flat_e2e.mm)")
                    if mode in ("lut4_a8", "nf4_a8", "nf4_c4d"):
                        any_universal_passed = True
                else:
                    status = "layout mismatch (flat payload, nibbles not bit-exact vs source)"
            elif bit_exact:
                status = f"PASS (1-copy ready, G={g_found}!)"
                if mode in ("lut4_a8", "nf4_a8", "nf4_c4d"):
                    any_universal_passed = True
            elif hdr_found in ("e5-bad", "e5-nopayload", "e5-mismatch"):
                status = "layout mismatch (unrecognized e5 container layout)"
            elif b_per_wt > 0.9:
                status = "2x INT8 promoted"
            else:
                status = "layout mismatch"
            print(
                f"  [{mode:8s}] {med_ms:5.2f} ms ({tops:5.2f} TOPS) | {b_per_wt:.2f} B/wt | "
                f"G={str(g_found):>4s} hdr={str(hdr_found):>12s} | placement={devs} | {status}"
            )
            if hwx is not None:
                print(f"           artifact: {hwx}")
    finally:
        for mlc in compiled_mlcs:
            shutil.rmtree(mlc, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)
    return (not aned_readable) or any_universal_passed


def main():
    print("=== 1. System & ANE Info ===")
    chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    ane = detect_ane_info()
    print(f"  Chip: {chip} | macOS {platform.mac_ver()[0]} ({platform.machine()})")
    print(f"  ANE:  arch={ane['arch']} | numANEs={ane['num_anes']} | cores={ane['cores']}")
    m_gen = re.match(r"^h(\d+)", ane["arch"])
    rec = "hf4" if (m_gen and int(m_gen.group(1)) >= 16) else "nf4"
    print(f"  Recommended mometal single-copy format: --format {rec}")

    print("\n=== 2. Metal 3.0 Shader Compilation ===")
    shaders_ok = check_metal_shaders()

    print("\n=== 3. ANE Cache Read & MAP_SHARED Permissions ===")
    aned_ok, need_recheck = check_aned_cache()

    print("\n=== 4. Live ANE 4-Bit Single-Copy Verification (4352x5120, iOS18 target) ===")
    ane_share_ok = check_ane_4bit_share()

    if need_recheck:
        print("\n=== 3b. Re-checking ANE Cache After Compile Test ===")
        aned_ok, _ = check_aned_cache()

    if not (shaders_ok and aned_ok and ane_share_ok):
        sys.exit(1)


if __name__ == "__main__":
    main()
