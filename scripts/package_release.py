#!/usr/bin/env python3
"""Builds a self-contained macOS arm64 release tarball and rendered Homebrew formula for mometal."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import tarfile

REQUIRED_COMPANION_METALLIBS = (
    "universal_linear_m30.metallib",
    "universal_moe_m30.metallib",
    "block_gate2_m30.metallib",
    "ane_dyn_split_m30.metallib",
    "fast_lmhead_m30.metallib",
    "qtip_moe_m30.metallib",
    "smc_twist_m30.metallib",
    "cohere_asr_m30.metallib",
)


def _normalize_tarinfo(ti: tarfile.TarInfo, min_mtime: int | None = None) -> tarfile.TarInfo:
    ti.uid = 0
    ti.gid = 0
    ti.uname = "root"
    ti.gname = "wheel"
    ti.pax_headers.clear()
    ti.mtime = int(ti.mtime)
    if min_mtime is not None and ti.mtime < min_mtime:
        ti.mtime = int(min_mtime)
    return ti


def build_tarball(root: pathlib.Path, bin_path: pathlib.Path, out_dir: pathlib.Path) -> dict[str, str]:
    lipo_proc = subprocess.run(["lipo", "-archs", str(bin_path)], capture_output=True, text=True, check=True)
    archs = lipo_proc.stdout.strip().split()
    if "arm64" not in archs:
        raise RuntimeError(
            f"Release binary {bin_path} is not arm64 (lipo -archs: {' '.join(archs) or 'none'})"
        )

    ver_proc = subprocess.run([str(bin_path), "--version"], capture_output=True, text=True, check=True)
    ver_tok = ver_proc.stdout.strip().split()[1] if len(ver_proc.stdout.strip().split()) >= 2 else "0.0.0"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"mometal-{ver_tok}-macos-arm64"
    tar_path = out_dir / f"{stem}.tar.gz"

    build_dir = bin_path.parent
    missing_libs = [name for name in REQUIRED_COMPANION_METALLIBS if not (build_dir / name).is_file()]
    if missing_libs:
        raise FileNotFoundError(
            f"Missing required companion .metallib files in {build_dir}: {', '.join(missing_libs)}"
        )

    shaders_src = root / "shaders"
    shader_sources: list[pathlib.Path] = []
    max_src_mtime = 0
    if shaders_src.is_dir():
        for p in sorted(shaders_src.rglob("*")):
            if p.is_file() and p.suffix in {".metal", ".h"}:
                shader_sources.append(p)
                max_src_mtime = max(max_src_mtime, int(p.stat().st_mtime))

    with tarfile.open(tar_path, "w:gz", format=tarfile.GNU_FORMAT) as tf:
        tf.add(bin_path, arcname=f"{stem}/bin/mometal", filter=_normalize_tarinfo)
        # Include shader sources/headers first, then the companion precompiled .metallib files with
        # integer tarinfo.mtime >= max_src_mtime (and zero float PAX mtimes) so extracted companions
        # stay strictly fresh on APFS without triggering JIT fallback.
        for p in shader_sources:
            rel_s = p.relative_to(shaders_src).as_posix()
            tf.add(p, arcname=f"{stem}/share/mometal/shaders/{rel_s}", filter=_normalize_tarinfo)
        for name in REQUIRED_COMPANION_METALLIBS:
            lib = build_dir / name
            ti = tf.gettarinfo(str(lib), arcname=f"{stem}/share/mometal/shaders/{name}")
            _normalize_tarinfo(ti, min_mtime=max_src_mtime)
            with lib.open("rb") as lf:
                tf.addfile(ti, lf)
        for rel, arc in (
            ("LICENSE", f"{stem}/LICENSE"),
            ("README.md", f"{stem}/README.md"),
            ("docs/GUARANTEES.md", f"{stem}/docs/GUARANTEES.md"),
        ):
            p = root / rel
            if p.exists():
                tf.add(p, arcname=arc, filter=_normalize_tarinfo)

    h = hashlib.sha256(tar_path.read_bytes()).hexdigest()

    # Emit a release-ready Homebrew formula alongside the tarball with the real version, URL, and sha256.
    formula_src = root / "packaging" / "homebrew" / "mometal.rb"
    formula_out = out_dir / "mometal.rb"
    if formula_src.is_file():
        ftxt = formula_src.read_text(encoding="utf-8")
        url = f"https://github.com/tinjakr/mometal/releases/download/v{ver_tok}/{stem}.tar.gz"
        ftxt = re.sub(r'^\s*url\s+"[^"]*"', f'  url "{url}"', ftxt, flags=re.M)
        ftxt = re.sub(r'^\s*version\s+"[^"]*"', f'  version "{ver_tok}"', ftxt, flags=re.M)
        ftxt = re.sub(r'^\s*sha256\s+"[^"]*"', f'  sha256 "{h}"', ftxt, flags=re.M)
        formula_out.write_text(ftxt, encoding="utf-8")

    return {
        "version": ver_tok,
        "stem": stem,
        "tarball": str(tar_path),
        "formula": str(formula_out) if formula_out.is_file() else "",
        "sha256": h,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Package mometal release tarball.")
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parents[1]))
    ap.add_argument("--bin", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    root = pathlib.Path(args.root).resolve()
    bin_p = pathlib.Path(args.bin).resolve() if args.bin else (root / "build" / "mometal")
    info = build_tarball(root, bin_p, pathlib.Path(args.out_dir).resolve())
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        print(f"Packaged {info['tarball']} (sha256={info['sha256'][:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
