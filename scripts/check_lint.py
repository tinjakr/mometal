#!/usr/bin/env python3
"""Repository hygiene and binary audit lint:
  - Include layering boundaries (pure C++ host dirs never import Metal/CoreML or models)
  - getenv() restricted exclusively to src/core/options.cpp
  - newCommandQueue restricted to src/hal/ and src/core/metal_ctx.mm
  - raw gpuAddress restricted to src/hal/ and the listed Metal execution files
  - release binary otool -L links only /usr/lib/ and /System/Library/Frameworks/
  - release binary strings contain zero PrivateFrameworks, private ANE class lookups,
    compile-time build/user paths, or stripped TestHook option names
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys
import tempfile
from typing import Any


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

ALLOWED_GETENV_FILES = {
    "src/core/options.cpp",
}

ALLOWED_QUEUE_FILES = {
    "src/core/metal_ctx.mm",
}

ALLOWED_GPU_ADDRESS_FILES = {
    "src/blocks/block_graph_model.mm",
    "src/blocks/moe_exec.mm",
    "src/models/qwen4/qwen4_forward.mm",
    "src/models/qwen4/qwen4_state.mm",
    "src/models/qwen4/qwen4_spec.mm",
}

HOST_ONLY_DIRS = ("src/cli", "src/text", "src/server")
FORBIDDEN_HOST_INCLUDES = (
    "<Metal/",
    "<CoreML/",
    "<Foundation/",
    "models/qwen",
    "models/inkling",
    "models/dflash",
)

FORBIDDEN_BINARY_PATTERNS = (
    "PrivateFrameworks",
    "_ANEClient",
    "_ANEDeviceInfo",
    "/Users/",
    "MOMETAL_SIMULATE_RAM_GB",
    "MOMETAL_SIMULATE_SIP",
    "MOMETAL_QWEN4_TEST_THROW",
    "MOMETAL_QWEN4_DUMP",
    "MOMETAL_QWEN4_DUMP_LAST",
    "MOMETAL_QWEN4_DUMP_LAYERS",
)

GETENV_RE = re.compile(r"\bgetenv\s*\(")
QUEUE_RE = re.compile(r"\bnewCommandQueue\b")
GPU_ADDR_RE = re.compile(r"\bgpuAddress\b")
PRIVATE_ANE_RE = re.compile(r"PrivateFrameworks|_ANEClient|_ANEDeviceInfo")


def _strip_line_comment(line: str) -> str:
    idx = line.find("//")
    return line[:idx] if idx >= 0 else line


def run_lint(root: pathlib.Path, skip_binary: bool = False) -> dict[str, Any]:
    violations: list[str] = []
    src_dir = root / "src"

    mm_outside_ane = 0
    getenv_files: list[str] = []
    files_scanned = 0

    for p in sorted(src_dir.rglob("*")):
        if not p.is_file() or p.suffix not in {".h", ".hpp", ".c", ".cpp", ".m", ".mm"}:
            continue
        rel = p.relative_to(root).as_posix()
        files_scanned += 1
        text = p.read_text(encoding="utf-8", errors="replace")

        if p.suffix == ".mm" and not rel.startswith("src/ane/"):
            mm_outside_ane += 1

        # Include layering boundary for pure C++ host directories
        if any(rel.startswith(d + "/") for d in HOST_ONLY_DIRS):
            for lno, line in enumerate(text.splitlines(), 1):
                code = _strip_line_comment(line)
                if "#include" in code or "#import" in code:
                    for bad in FORBIDDEN_HOST_INCLUDES:
                        if bad in code:
                            violations.append(f"{rel}:{lno}: forbidden include `{bad}` in host-only directory")

        for lno, line in enumerate(text.splitlines(), 1):
            code = _strip_line_comment(line)
            if GETENV_RE.search(code):
                getenv_files.append(f"{rel}:{lno}")
                if rel not in ALLOWED_GETENV_FILES:
                    violations.append(f"{rel}:{lno}: forbidden getenv() outside src/core/options.cpp (Defect #45)")
            if QUEUE_RE.search(code):
                if not rel.startswith("src/hal/") and rel not in ALLOWED_QUEUE_FILES:
                    violations.append(f"{rel}:{lno}: forbidden newCommandQueue outside src/hal/ and src/core/metal_ctx.mm")
            if GPU_ADDR_RE.search(code):
                if not rel.startswith("src/hal/") and rel not in ALLOWED_GPU_ADDRESS_FILES:
                    violations.append(f"{rel}:{lno}: forbidden raw gpuAddress outside src/hal/ and Metal execution allowlist")
            if PRIVATE_ANE_RE.search(code):
                violations.append(f"{rel}:{lno}: forbidden private framework/class reference in source")

    # Release binary checks (otool -L and strings) on macOS
    binary_checked = False
    linked_libs: list[str] = []
    if not skip_binary and sys.platform == "darwin":
        tmp_td = None
        bin_path = root / "build" / "mometal"
        if not (bin_path.exists() and bin_path.is_file()):
            tmp_td = tempfile.TemporaryDirectory(prefix="mometal_lint_bld_")
            bdir = pathlib.Path(tmp_td.name) / "build"
            cfg = subprocess.run(
                ["cmake", "-S", str(root), "-B", str(bdir), "-DCMAKE_BUILD_TYPE=Release", "-DMOMETAL_ENABLE_LTO=OFF"],
                capture_output=True, text=True, check=False,
            )
            if cfg.returncode != 0:
                violations.append(f"cmake configure for LINT binary failed: {cfg.stderr[-300:]}")
                bin_path = None
            else:
                bld = subprocess.run(
                    ["cmake", "--build", str(bdir), "--target", "mometal", "-j"],
                    capture_output=True, text=True, check=False,
                )
                if bld.returncode != 0:
                    violations.append(f"cmake build mometal for LINT failed: {bld.stderr[-300:]}")
                    bin_path = None
                else:
                    bin_path = bdir / "mometal"
        try:
            if bin_path is None or not bin_path.exists():
                violations.append("release binary build/mometal not found for otool/strings audit")
            else:
                binary_checked = True
                ot = subprocess.run(["otool", "-L", str(bin_path)], capture_output=True, text=True, check=False)
                if ot.returncode != 0:
                    violations.append(f"otool -L failed on {bin_path}: {ot.stderr.strip()}")
                else:
                    for line in ot.stdout.splitlines()[1:]:
                        lib = line.strip().split(" (", 1)[0].strip()
                        if not lib:
                            continue
                        linked_libs.append(lib)
                        if not (lib.startswith("/usr/lib/") or lib.startswith("/System/Library/Frameworks/")):
                            violations.append(f"release binary links non-system/non-public library: {lib}")

                st = subprocess.run(["strings", str(bin_path)], capture_output=True, text=True, check=False)
                if st.returncode != 0:
                    violations.append(f"strings failed on {bin_path}: {st.stderr.strip()}")
                else:
                    for sline in st.stdout.splitlines():
                        for pat in FORBIDDEN_BINARY_PATTERNS:
                            if pat in sline:
                                violations.append(f"release binary contains forbidden string `{pat}`: {sline[:120]}")
                                break
        finally:
            if tmp_td is not None:
                tmp_td.cleanup()

    return {
        "gate": "LINT",
        "ok": len(violations) == 0,
        "metrics": {
            "files_scanned": files_scanned,
            "getenv_sites": len(getenv_files),
            "mm_files_outside_ane": mm_outside_ane,
            "binary_checked": binary_checked,
            "linked_libs": len(linked_libs),
            "violations": len(violations),
        },
        "violations": violations,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--skip-binary", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    res = run_lint(pathlib.Path(args.root).resolve(), skip_binary=args.skip_binary)
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
