#!/usr/bin/env python3
"""Probe the local or paravirtual CI Metal device capabilities and optional GPU CTests."""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile

PROBE_OBJCXX = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <string>

static bool test_simdgroup_matmul(id<MTLDevice> dev) {
    NSString* src = @R"(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
kernel void probe_sgmm(device const half* a [[buffer(0)]],
                       device const half* b [[buffer(1)]],
                       device float* c [[buffer(2)]],
                       uint tid [[thread_position_in_threadgroup]]) {
    simdgroup_half8x8 ma, mb;
    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_load(ma, a, 8);
    simdgroup_load(mb, b, 8);
    simdgroup_multiply_accumulate(mc, ma, mb, mc);
    simdgroup_store(mc, c, 8);
    (void)tid;
}
)";
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
    if (!lib) return false;
    id<MTLFunction> fn = [lib newFunctionWithName:@"probe_sgmm"];
    if (!fn) return false;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) return false;

    id<MTLBuffer> ba = [dev newBufferWithLength:64 * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb = [dev newBufferWithLength:64 * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bc = [dev newBufferWithLength:64 * sizeof(float) options:MTLResourceStorageModeShared];
    if (!ba || !bb || !bc) return false;

    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:ba offset:0 atIndex:0];
    [enc setBuffer:bb offset:0 atIndex:1];
    [enc setBuffer:bc offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted;
}

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            std::printf("{\"available\":false}\n");
            return 0;
        }
        const bool fam_a7  = [dev supportsFamily:MTLGPUFamilyApple7];
        const bool fam_a8  = [dev supportsFamily:MTLGPUFamilyApple8];
        const bool fam_a9  = [dev supportsFamily:MTLGPUFamilyApple9];
        const bool fam_m3  = [dev supportsFamily:MTLGPUFamilyMetal3];
        bool fam_a10 = false;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) {
            fam_a10 = [dev supportsFamily:(MTLGPUFamily)1010];
        }
#endif
        const bool sgmm_ok = test_simdgroup_matmul(dev);
        std::printf(
            "{\"available\":true,\"name\":\"%s\",\"unified_memory\":%s,"
            "\"max_threadgroup_memory_bytes\":%lu,\"recommended_max_working_set_bytes\":%llu,"
            "\"families\":{\"apple7\":%s,\"apple8\":%s,\"apple9\":%s,\"apple10\":%s,\"metal3\":%s},"
            "\"simdgroup_matmul_ok\":%s}\n",
            [[dev name] UTF8String],
            [dev hasUnifiedMemory] ? "true" : "false",
            static_cast<unsigned long>([dev maxThreadgroupMemoryLength]),
            static_cast<unsigned long long>([dev recommendedMaxWorkingSetSize]),
            fam_a7 ? "true" : "false",
            fam_a8 ? "true" : "false",
            fam_a9 ? "true" : "false",
            fam_a10 ? "true" : "false",
            fam_m3 ? "true" : "false",
            sgmm_ok ? "true" : "false"
        );
    }
    return 0;
}
"""


def probe_metal() -> dict:
    with tempfile.TemporaryDirectory(prefix="mometal_metal_probe_") as td:
        src = pathlib.Path(td) / "probe.mm"
        exe = pathlib.Path(td) / "probe"
        src.write_text(PROBE_OBJCXX, encoding="utf-8")
        comp = subprocess.run(
            ["clang++", "-std=c++20", "-fobjc-arc", str(src), "-framework", "Metal", "-framework", "Foundation", "-o", str(exe)],
            capture_output=True,
            text=True,
            check=False,
        )
        if comp.returncode != 0:
            return {"available": False, "compile_error": comp.stderr}
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
        if run.returncode != 0:
            return {"available": False, "run_error": run.stderr}
        return json.loads(run.stdout)


def probe_gpu_ctests(build_dir: pathlib.Path) -> dict[str, str]:
    results: dict[str, str] = {}
    gpu_tests = [
        ("test_tfc_shaders", "test_tfc_shaders"),
        ("test_v2_gpu_gates", "test_v2_gpu_gates"),
        ("test_k_gates", "test_k_gates"),
        ("test_wave5_gates", "test_wave5_gates"),
        ("test_kernels_core", "test_kernels_core"),
        ("test_kernels_parity", "test_kernels_parity"),
        ("test_dyn_prec_moe", "test_dyn_prec_moe"),
        ("test_fast_lmhead", "test_fast_lmhead"),
        ("test_qtip_moe", "test_qtip_moe"),
        ("test_smc_controller", "test_smc_controller"),
        ("test_qwen4_moe_synthetic", "test_qwen4_moe"),
        ("test_qwen4_ane_synthetic", "test_qwen4_ane"),
        ("test_qwen4_model_synthetic", "test_qwen4_model"),
        ("test_qwen4_ple_hash", "test_qwen4_ple"),
        ("test_qwen4_qsa", "test_qwen4_qsa"),
        ("test_qwen4_loop", "test_qwen4_loop"),
        ("test_e2e_synthetic", "test_e2e_synthetic"),
        ("test_block_foundation", "test_block_foundation"),
        ("test_universal_linear", "test_universal_linear"),
        ("test_gate2_blocks", "test_gate2_blocks"),
        ("test_gate3_blocks", "test_gate3_blocks"),
        ("test_gate4_blocks", "test_gate4_blocks"),
        ("test_gate5_blocks", "test_gate5_blocks"),
        ("test_continuous_batch", "test_continuous_batch"),
        ("test_hybrid_batch", "test_hybrid_batch"),
    ]
    for ctest_name, exe_name in gpu_tests:
        if not (build_dir / exe_name).exists():
            results[ctest_name] = "not-built"
            continue
        try:
            r = subprocess.run(
                ["ctest", "--test-dir", str(build_dir), "-R", f"^{ctest_name}$", "--output-on-failure"],
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            results[ctest_name] = "pass" if r.returncode == 0 else f"fail(rc={r.returncode})"
        except subprocess.TimeoutExpired:
            results[ctest_name] = "timeout"
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Probe Metal device capabilities and optional GPU CTests.")
    parser.add_argument("--build-dir", help="Optional CMake build directory to probe non-ref GPU CTests")
    parser.add_argument("--fail-on-gpu-error", action="store_true",
                        help="Exit non-zero if simdgroup_matmul_ok is true and any GPU test fails or times out")
    args = parser.parse_args(argv)

    metal_info = probe_metal()
    out: dict = {"metal": metal_info}
    failed = False
    if args.build_dir:
        metal3_ok = bool(metal_info.get("families", {}).get("metal3"))
        if metal_info.get("available") and metal3_ok:
            gpu_res = probe_gpu_ctests(pathlib.Path(args.build_dir).resolve())
            out["gpu_tests"] = gpu_res
            if metal_info.get("simdgroup_matmul_ok") and any(
                v != "pass" and v != "not-built" for v in gpu_res.values()
            ):
                failed = True
        elif metal_info.get("available"):
            out["gpu_tests"] = {"skipped": "metal3-unavailable-paravirtual"}
        else:
            out["gpu_tests"] = {"skipped": "metal-unavailable"}
    print(json.dumps(out, indent=2))
    return 1 if (failed and args.fail_on_gpu_error) else 0


if __name__ == "__main__":
    raise SystemExit(main())
