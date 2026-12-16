#!/usr/bin/env python3
"""Export a self-contained, HuggingFace-ready standalone QTIP-256st Qwen4 checkpoint.

Combines:
  - Non-bulk weights from a base MLX Q4 Qwen4 checkpoint (PLE, shared experts, vision tower,
    norms, and any NativeQ4 endpoint MoE layers)
  - Optional Q8_G64 spine upgrade (`--bf16-src` + `--q8-level {hc,dense,spine}`) quantized
    directly from the original BF16 Qwen4 weights:
      * `hc`    : 81 Hyper-Connection mix_down/mix_up/block_inject matrices (+0.17 GB)
      * `dense` : `hc` + all GDN & FullAttn projections (+0.90 GB)
      * `spine` : `dense` + `embed_tokens` + `lm_head` (+1.45 GB; near-BF16 accuracy, full DFlash 2 + FastLmHead + 3-slot ANE support)
  - A pre-encoded QTIP-256st binary (`qtip_moe.bin`, ideally encoded natively from BF16 + LDLQ)

Drops all redundant Q4 `switch_mlp` weights on QTIP-covered layers (-16.76 GB on disk),
re-shards kept tensors into clean <=4.5 GB `.safetensors` shards (separating immutable PLE
shards for clean HF caching / optional local reuse), updates `config.json` quantization
metadata for standard MLX compatibility, and writes a portable `qtip_moe.bin` (zeroed
local-cache fingerprint) that `mometal` auto-detects and maps in <1 ms.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
from pathlib import Path
from typing import Callable

import numpy as np

QTIP_MAGIC = b"MOMETAL_QTIPMOE1"
HDR_FMT = "<16sQQQIIQII"  # 64 bytes (QtipMoeHeader)
REC_FMT = "<9Q8I"         # 104 bytes (QtipMoeLayerRecord)
assert struct.calcsize(HDR_FMT) == 64
assert struct.calcsize(REC_FMT) == 104

MODE_NAMES = {
    0: "off",
    1: "fisher_c",
    2: "fisher_a",
    3: "fisher_e",
    4: "r20",
    5: "r25",
    6: "r30",
    7: "r35",
    8: "fisher_2",
    9: "fisher_16g",
    10: "fisher_w3",
    11: "fisher_hq",
}

CONFIG_FILES = (
    "config.json",
    "configuration.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "chat_template.jinja",
    "added_tokens.json",
)


def parse_qtip_bin(path: Path) -> tuple[int, set[int], int]:
    """Return (mode_u32, set_of_qtip_covered_layer_indices, num_layers)."""
    with path.open("rb") as f:
        hdr_raw = f.read(64)
        if len(hdr_raw) != 64:
            raise ValueError(f"{path}: truncated QtipMoeHeader")
        magic, version, _fp_lo, _fp_hi, num_layers, _data_start, total_bytes, mode_u32, _res = struct.unpack(HDR_FMT, hdr_raw)
        if magic != QTIP_MAGIC or version != 1:
            raise ValueError(f"{path}: invalid magic/version ({magic!r}, v{version})")
        if path.stat().st_size != total_bytes:
            raise ValueError(f"{path}: file size mismatch ({path.stat().st_size} != {total_bytes})")
        covered: set[int] = set()
        for _ in range(num_layers):
            rec_raw = f.read(104)
            if len(rec_raw) != 104:
                raise ValueError(f"{path}: truncated QtipMoeLayerRecord")
            fields = struct.unpack(REC_FMT, rec_raw)
            layer_idx = fields[9]
            rate_u32 = fields[13]
            if rate_u32 != 0:  # != NativeQ4
                covered.add(layer_idx)
    return mode_u32, covered, num_layers


def copy_portable_qtip_bin(src: Path, dst: Path) -> None:
    """Copy `src` to `dst` and zero fp_lo/fp_hi so the file is marked portable standalone."""
    shutil.copyfile(src, dst)
    with dst.open("r+b") as f:
        f.seek(24)  # after magic(16) + version(8)
        f.write(struct.pack("<QQ", 0, 0))


def is_dropped_switch_mlp(tensor_name: str, covered_layers: set[int]) -> bool:
    if ".mlp.switch_mlp." not in tensor_name:
        return False
    marker = "layers."
    idx = tensor_name.find(marker)
    if idx < 0:
        return False
    rest = tensor_name[idx + len(marker):]
    dot = rest.find(".")
    if dot <= 0:
        return False
    try:
        layer_idx = int(rest[:dot])
    except ValueError:
        return False
    return layer_idx in covered_layers


def is_ple_table_tensor(tensor_name: str) -> bool:
    return ".ple.ple_embedding.ngram_embedding." in tensor_name


def read_safetensors_header(path: Path) -> tuple[int, dict]:
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return 8 + hdr_len, hdr


def copy_range(src_f, src_off: int, nbytes: int, dst_f, buf_size: int = 8 * 1024 * 1024) -> None:
    src_f.seek(src_off)
    remaining = nbytes
    while remaining > 0:
        chunk = src_f.read(min(remaining, buf_size))
        if not chunk:
            raise EOFError("Unexpected EOF while copying safetensors payload")
        dst_f.write(chunk)
        remaining -= len(chunk)


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """IEEE-754 round-to-nearest-even float32 -> uint16 BF16."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    nan_mask = ((u & 0x7F800000) == 0x7F800000) & ((u & 0x007FFFFF) != 0)
    rounded = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)
    nan_val = (u >> np.uint32(16)) | np.uint32(0x0040)
    return np.where(nan_mask, nan_val, rounded).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def quantize_affine_q8_g64(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize 2D float32 [N, K] (K % 64 == 0) to MLX affine Q8_G64 (U32, BF16 scales, BF16 biases).

    Processes in row chunks so huge matrices (248320 x 2048 embed/lm_head) stay low-RAM.
    """
    assert w_f32.ndim == 2
    N, K = w_f32.shape
    assert K % 64 == 0, f"K={K} must be divisible by 64"
    G = K // 64
    w_u32 = np.empty((N, K // 4), dtype=np.uint32)
    s_u16 = np.empty((N, G), dtype=np.uint16)
    b_u16 = np.empty((N, G), dtype=np.uint16)
    chunk_rows = 4096
    for r0 in range(0, N, chunk_rows):
        r1 = min(N, r0 + chunk_rows)
        grp = w_f32[r0:r1].reshape(r1 - r0, G, 64)
        lo = grp.min(axis=-1)
        hi = grp.max(axis=-1)
        sc = (hi - lo) / 255.0
        sc_bf = f32_to_bf16_u16(sc)
        bi_bf = f32_to_bf16_u16(lo)
        s_u16[r0:r1] = sc_bf
        b_u16[r0:r1] = bi_bf
        sc_q = bf16_u16_to_f32(sc_bf)[..., None]
        bi_q = bf16_u16_to_f32(bi_bf)[..., None]
        inv = np.where(sc_q > 0.0, 1.0 / np.where(sc_q > 0.0, sc_q, 1.0), 0.0)
        q = np.clip(np.rint((grp - bi_q) * inv), 0.0, 255.0).astype(np.uint8)
        w_u32[r0:r1] = np.ascontiguousarray(q.reshape(r1 - r0, K)).view(np.uint32)
    return w_u32, s_u16, b_u16


class Bf16Reader:
    def __init__(self, bf16_dir: Path):
        self.bf16_dir = bf16_dir
        idx = json.loads((bf16_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        self.weight_map: dict[str, str] = idx["weight_map"]
        self._headers: dict[str, tuple[int, dict]] = {}

    def _hdr(self, fname: str) -> tuple[int, dict]:
        if fname not in self._headers:
            self._headers[fname] = read_safetensors_header(self.bf16_dir / fname)
        return self._headers[fname]

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def shape(self, key: str) -> list[int]:
        _, hdr = self._hdr(self.weight_map[key])
        return list(hdr[key]["shape"])

    def read_f32(self, key: str) -> np.ndarray:
        fname = self.weight_map[key]
        base, hdr = self._hdr(fname)
        meta = hdr[key]
        beg, end = meta["data_offsets"]
        shape = tuple(meta["shape"])
        dt = meta["dtype"]
        with (self.bf16_dir / fname).open("rb") as f:
            f.seek(base + beg)
            raw = f.read(end - beg)
        if dt == "BF16":
            return bf16_u16_to_f32(np.frombuffer(raw, dtype=np.uint16).reshape(shape))
        if dt == "F16":
            return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
        if dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        raise ValueError(f"Unsupported BF16 source dtype {dt} for {key}")


def build_q8_upgrade_plan(
    q8_level: str,
    base_weight_map: dict[str, str],
    bf16: Bf16Reader,
) -> dict[str, tuple[list[int], Callable[[], np.ndarray]]]:
    """Return map from base Q4 module prefix -> (shape [N, K], loader_f32_fn) for modules to upgrade to Q8_G64."""
    if q8_level == "none":
        return {}
    bf_root = "model.language_model." if bf16.has("model.language_model.embed_tokens.weight") else "model."
    base_root = "language_model.model." if any(k.startswith("language_model.model.") for k in base_weight_map) else "model."
    base_lm_head = "language_model.lm_head" if "language_model.lm_head.weight" in base_weight_map else "lm_head"

    # Discover layer indices from base_weight_map
    layer_ids = sorted({
        int(k.split("layers.")[1].split(".")[0])
        for k in base_weight_map
        if "layers." in k and k.split("layers.")[1].split(".")[0].isdigit()
    })

    plan: dict[str, tuple[list[int], Callable[[], np.ndarray]]] = {}

    def add_simple(base_mod: str, bf_key: str) -> None:
        if f"{base_mod}.weight" not in base_weight_map:
            return
        if not bf16.has(bf_key):
            raise KeyError(f"BF16 source missing {bf_key} for {base_mod}")
        plan[base_mod] = (bf16.shape(bf_key), lambda k=bf_key: bf16.read_f32(k))

    # 1. HC matrices (hc / dense / spine)
    add_simple(f"{base_root}hyper_connection_mixer.input_mix_weight_down", f"{bf_root}hyper_connection_mixer.input_mix_weight_down.weight")
    add_simple(f"{base_root}hyper_connection_mixer.input_mix_weight_up",   f"{bf_root}hyper_connection_mixer.input_mix_weight_up.weight")
    for li in layer_ids:
        for sub in ("attn_hyper_connection", "mlp_hyper_connection"):
            base_dn = f"{base_root}layers.{li}.{sub}.input_mix_weight_down"
            bf_dn = f"{bf_root}layers.{li}.{sub}.input_mix_weight_down.weight"
            bf_inj = f"{bf_root}layers.{li}.{sub}.block_inject_weight.weight"
            if f"{base_dn}.weight" in base_weight_map:
                sh_dn = bf16.shape(bf_dn)
                if f"{base_root}layers.{li}.{sub}.block_inject_weight.weight" in base_weight_map:
                    add_simple(base_dn, bf_dn)
                    add_simple(f"{base_root}layers.{li}.{sub}.block_inject_weight", bf_inj)
                else:
                    sh_inj = bf16.shape(bf_inj)
                    fused_sh = [sh_dn[0] + sh_inj[0], sh_dn[1]]
                    plan[base_dn] = (
                        fused_sh,
                        lambda kd=bf_dn, ki=bf_inj: np.concatenate([bf16.read_f32(kd), bf16.read_f32(ki)], axis=0),
                    )
            add_simple(f"{base_root}layers.{li}.{sub}.input_mix_weight_up", f"{bf_root}layers.{li}.{sub}.input_mix_weight_up.weight")

    # 2. GDN + FullAttn dense projections (dense / spine)
    if q8_level in ("dense", "spine"):
        for li in layer_ids:
            for proj in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
                add_simple(f"{base_root}layers.{li}.linear_attn.{proj}", f"{bf_root}layers.{li}.linear_attn.{proj}.weight")
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                add_simple(f"{base_root}layers.{li}.self_attn.{proj}", f"{bf_root}layers.{li}.self_attn.{proj}.weight")

    # 3. embed_tokens + lm_head (spine)
    if q8_level == "spine":
        add_simple(f"{base_root}embed_tokens", f"{bf_root}embed_tokens.weight")
        add_simple(base_lm_head, "lm_head.weight")

    return plan


def write_shard_group(
    shard_out: Path,
    shard_name: str,
    entries: list[dict],
    mode_name: str,
    q8_level: str,
    open_src: dict[Path, object],
    q8_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    new_weight_map: dict[str, str],
) -> None:
    header: dict[str, object] = {
        "__metadata__": {"format": "mlx", "qtip_moe": mode_name, "q8_level": q8_level}
    }
    rel_off = 0
    for ent in entries:
        nb = ent["nbytes"]
        header[ent["name"]] = {
            "dtype": ent["dtype"],
            "shape": ent["shape"],
            "data_offsets": [rel_off, rel_off + nb],
        }
        new_weight_map[ent["name"]] = shard_name
        rel_off += nb

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header with trailing spaces so data section starts on a 16-byte boundary (8B length prefix + hdr_bytes)
    pad = (16 - ((8 + len(hdr_bytes)) % 16)) % 16
    if pad:
        hdr_bytes += b" " * pad

    with shard_out.open("wb") as dst_f:
        dst_f.write(struct.pack("<Q", len(hdr_bytes)))
        dst_f.write(hdr_bytes)
        for ent in entries:
            if ent["kind"] == "copy":
                sp = ent["src_path"]
                sf = open_src.get(sp)
                if sf is None:
                    sf = sp.open("rb")
                    open_src[sp] = sf
                copy_range(sf, ent["abs_off"], ent["nbytes"], dst_f)
            else:
                mod = ent["q8_mod"]
                part = ent["q8_part"]
                if mod not in q8_cache:
                    w_f32 = ent["loader"]()
                    q8_cache[mod] = quantize_affine_q8_g64(w_f32)
                    del w_f32
                arr = q8_cache[mod][part]
                dst_f.write(np.ascontiguousarray(arr).tobytes())
                if part == 2:
                    del q8_cache[mod]


def pack_groups(entries: list[dict], max_shard_bytes: int) -> list[list[dict]]:
    groups: list[list[dict]] = []
    cur: list[dict] = []
    cur_sz = 0
    for ent in entries:
        nb = ent["nbytes"]
        if cur and cur_sz + nb > max_shard_bytes:
            groups.append(cur)
            cur = []
            cur_sz = 0
        cur.append(ent)
        cur_sz += nb
    if cur:
        groups.append(cur)
    return groups


def export_checkpoint(
    base_q4_dir: Path,
    qtip_bin: Path | None,
    out_dir: Path,
    max_shard_gb: float = 4.5,
    bf16_src: Path | None = None,
    q8_level: str = "none",
    reuse_ple_from: Path | None = None,
) -> None:
    if q8_level != "none" and bf16_src is None:
        raise ValueError(f"--q8-level {q8_level} requires --bf16-src")

    if qtip_bin is not None:
        mode_u32, covered_layers, num_layers = parse_qtip_bin(qtip_bin)
        mode_name = MODE_NAMES.get(mode_u32, f"mode_{mode_u32}")
        print(
            f"[export-qtip] Source QTIP bin: {qtip_bin} "
            f"(mode={mode_name}, {len(covered_layers)}/{num_layers} QTIP layers, {qtip_bin.stat().st_size / (1024**3):.2f} GiB)"
        )
    else:
        mode_name = "none"
        covered_layers = set()
        print("[export-qtip] No --qtip-bin specified; keeping Q4 MoE weights")

    index_path = base_q4_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Expected {index_path}")
    idx_json = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx_json["weight_map"]
    src_shards = sorted(set(weight_map.values()))

    shard_headers: dict[str, tuple[int, dict]] = {}
    for s in src_shards:
        shard_headers[s] = read_safetensors_header(base_q4_dir / s)

    q8_plan: dict[str, tuple[list[int], Callable[[], np.ndarray]]] = {}
    if q8_level != "none":
        assert bf16_src is not None
        bf16 = Bf16Reader(bf16_src)
        q8_plan = build_q8_upgrade_plan(q8_level, weight_map, bf16)
        print(f"[export-qtip] Q8 upgrade level={q8_level}: upgrading {len(q8_plan)} modules from {bf16_src}")

    main_entries: list[dict] = []
    ple_entries: list[dict] = []
    dropped_bytes = 0
    kept_bytes = 0
    q8_bytes = 0
    replaced_q4_bytes = 0

    emitted_q8_mods: set[str] = set()
    for name in sorted(weight_map.keys()):
        s = weight_map[name]
        data_base, hdr = shard_headers[s]
        meta = hdr[name]
        beg, end = meta["data_offsets"]
        nbytes = end - beg
        if is_dropped_switch_mlp(name, covered_layers):
            dropped_bytes += nbytes
            continue

        # Check if this tensor belongs to an upgraded Q8 module
        mod_prefix = name.rsplit(".", 1)[0] if "." in name else ""
        sfx = name.rsplit(".", 1)[1] if "." in name else ""
        if mod_prefix in q8_plan and sfx in ("weight", "scales", "biases"):
            replaced_q4_bytes += nbytes
            if mod_prefix not in emitted_q8_mods:
                emitted_q8_mods.add(mod_prefix)
                shape_nk, loader = q8_plan[mod_prefix]
                N, K = shape_nk
                G = K // 64
                w_nb = N * (K // 4) * 4
                sb_nb = N * G * 2
                main_entries.append({
                    "kind": "q8", "name": f"{mod_prefix}.weight", "dtype": "U32", "shape": [N, K // 4],
                    "nbytes": w_nb, "q8_mod": mod_prefix, "q8_part": 0, "loader": loader,
                })
                main_entries.append({
                    "kind": "q8", "name": f"{mod_prefix}.scales", "dtype": "BF16", "shape": [N, G],
                    "nbytes": sb_nb, "q8_mod": mod_prefix, "q8_part": 1, "loader": loader,
                })
                main_entries.append({
                    "kind": "q8", "name": f"{mod_prefix}.biases", "dtype": "BF16", "shape": [N, G],
                    "nbytes": sb_nb, "q8_mod": mod_prefix, "q8_part": 2, "loader": loader,
                })
                q8_bytes += w_nb + 2 * sb_nb
                kept_bytes += w_nb + 2 * sb_nb
            continue

        ent = {
            "kind": "copy", "name": name, "src_path": base_q4_dir / s,
            "abs_off": data_base + beg, "nbytes": nbytes,
            "dtype": meta["dtype"], "shape": meta["shape"],
        }
        kept_bytes += nbytes
        if is_ple_table_tensor(name):
            ple_entries.append(ent)
        else:
            main_entries.append(ent)

    print(
        f"[export-qtip] Main tensors: {len(main_entries)}, PLE tensors: {len(ple_entries)}, "
        f"dropped Q4 switch_mlp: {dropped_bytes / 1e9:.2f} GB, "
        f"Q8 upgrade delta: +{(q8_bytes - replaced_q4_bytes) / 1e9:.2f} GB "
        f"({replaced_q4_bytes / 1e9:.2f} GB Q4 -> {q8_bytes / 1e9:.2f} GB Q8)"
    )

    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy config & tokenizer files, updating config.json quantization metadata for Q8 modules.
    copied_cfg = 0
    for fn in CONFIG_FILES:
        src_p = base_q4_dir / fn
        if not src_p.is_file():
            continue
        if fn == "config.json" and q8_plan:
            cfg = json.loads(src_p.read_text(encoding="utf-8"))
            for qk in ("quantization", "quantization_config"):
                if isinstance(cfg.get(qk), dict):
                    qcfg = dict(cfg[qk])
                    for mod in sorted(q8_plan.keys()):
                        qcfg[mod] = {"bits": 8, "group_size": 64, "mode": "affine"}
                    cfg[qk] = qcfg
            (out_dir / fn).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        else:
            shutil.copy2(src_p, out_dir / fn)
        copied_cfg += 1
    print(f"[export-qtip] Copied {copied_cfg} config/tokenizer files")

    max_shard_bytes = int(max_shard_gb * (1024 ** 3))
    main_groups = pack_groups(main_entries, max_shard_bytes)
    ple_groups = pack_groups(ple_entries, max_shard_bytes)

    new_weight_map: dict[str, str] = {}
    open_src: dict[Path, object] = {}
    q8_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    try:
        # 1. Write main shards (dense/Q8 spine + norms + non-QTIP layers)
        n_main = len(main_groups)
        for si, grp in enumerate(main_groups, 1):
            shard_name = f"model-{si:05d}-of-{n_main:05d}.safetensors"
            shard_out = out_dir / shard_name
            write_shard_group(shard_out, shard_name, grp, mode_name, q8_level, open_src, q8_cache, new_weight_map)
            print(f"[export-qtip] Wrote {shard_name} ({shard_out.stat().st_size / 1e9:.2f} GB, {len(grp)} tensors)", flush=True)

        # 2. Write or hardlink immutable PLE shards
        n_ple = len(ple_groups)
        reused_ple = False
        if reuse_ple_from is not None and n_ple > 0:
            prev_idx_p = reuse_ple_from / "model.safetensors.index.json"
            if prev_idx_p.is_file():
                prev_wm = json.loads(prev_idx_p.read_text(encoding="utf-8")).get("weight_map", {})
                ple_names = {e["name"] for e in ple_entries}
                if ple_names.issubset(prev_wm.keys()):
                    prev_shards = sorted({prev_wm[k] for k in ple_names})
                    if all(s.startswith("ple-") and (reuse_ple_from / s).is_file() for s in prev_shards):
                        for s in prev_shards:
                            dst_s = out_dir / s
                            if dst_s.exists():
                                dst_s.unlink()
                            os.link(reuse_ple_from / s, dst_s)
                        for k in ple_names:
                            new_weight_map[k] = prev_wm[k]
                        reused_ple = True
                        print(f"[export-qtip] Hardlinked {len(prev_shards)} immutable PLE shards from {reuse_ple_from}", flush=True)

        if not reused_ple:
            for si, grp in enumerate(ple_groups, 1):
                shard_name = f"ple-{si:05d}-of-{n_ple:05d}.safetensors"
                shard_out = out_dir / shard_name
                write_shard_group(shard_out, shard_name, grp, mode_name, q8_level, open_src, q8_cache, new_weight_map)
                print(f"[export-qtip] Wrote {shard_name} ({shard_out.stat().st_size / 1e9:.2f} GB, {len(grp)} tensors)", flush=True)
    finally:
        for sf in open_src.values():
            sf.close()

    qtip_sz = qtip_bin.stat().st_size if qtip_bin is not None else 0
    new_index = {
        "metadata": {"total_size": kept_bytes + qtip_sz, "qtip_moe_mode": mode_name, "q8_level": q8_level},
        "weight_map": new_weight_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(new_index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    if qtip_bin is not None:
        dst_qtip = out_dir / "qtip_moe.bin"
        print(f"[export-qtip] Writing portable {dst_qtip} ({qtip_sz / (1024**3):.2f} GiB)...", flush=True)
        copy_portable_qtip_bin(qtip_bin, dst_qtip)

    tot_disk = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file())
    print(f"[export-qtip] Done! Standalone checkpoint at {out_dir} ({tot_disk / 1e9:.2f} GB total on disk)")
    print(f"[export-qtip] Run directly: ./build/mometal serve {out_dir}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Export standalone QTIP-256st Qwen4 checkpoint with optional Q8 spine")
    ap.add_argument("--base-q4", required=True, help="Base MLX Q4 Qwen4 checkpoint directory")
    ap.add_argument("--qtip-bin", default="", help="Optional pre-encoded QTIP-256st .bin cache file")
    ap.add_argument("--bf16-src", default="", help="Original BF16 Qwen4 checkpoint directory (required for --q8-level != none)")
    ap.add_argument(
        "--q8-level",
        choices=["none", "hc", "dense", "spine"],
        default="none",
        help="Spine Q8_G64 upgrade level from BF16: none | hc (+0.17 GB) | dense (+0.90 GB) | spine (+1.45 GB)",
    )
    ap.add_argument("--reuse-ple-from", default="", help="Optional prior export dir to hardlink immutable PLE shards from")
    ap.add_argument("--out", required=True, help="Output directory for standalone checkpoint")
    ap.add_argument("--max-shard-gb", type=float, default=4.5, help="Max safetensors shard size in GiB (default: 4.5)")
    args = ap.parse_args()
    export_checkpoint(
        Path(args.base_q4),
        Path(args.qtip_bin) if args.qtip_bin else None,
        Path(args.out),
        args.max_shard_gb,
        bf16_src=Path(args.bf16_src) if args.bf16_src else None,
        q8_level=args.q8_level,
        reuse_ple_from=Path(args.reuse_ple_from) if args.reuse_ple_from else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
