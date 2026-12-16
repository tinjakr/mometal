// Canonical 32-slab RadixKvPool GPU pointer tables & unpack helpers (lockstep with RadixKvPool::MAX_SLABS = 32).
#pragma once

#include <metal_stdlib>
using namespace metal;

constant constexpr uint MOMETAL_KV_MAX_SLABS = 32u;
constant constexpr uint MOMETAL_KV_SLAB_MASK = MOMETAL_KV_MAX_SLABS - 1u;
constant constexpr uint MOMETAL_KV_PAGE_SHIFT = 5u;
constant constexpr uint MOMETAL_KV_PAGE_MASK  = 31u;

inline uint kv_slab_idx(uint entry) {
    return (entry >> 16u) & MOMETAL_KV_SLAB_MASK;
}

inline uint kv_slot_idx(uint entry) {
    return entry & 0xFFFFu;
}

struct KvSlabTableRO {
    const device uchar* k_slab[MOMETAL_KV_MAX_SLABS];
    const device uchar* v_slab[MOMETAL_KV_MAX_SLABS];
    const device half2* ks_slab[MOMETAL_KV_MAX_SLABS];
    const device half2* vs_slab[MOMETAL_KV_MAX_SLABS];
};

struct KvSlabTableRW {
    device uchar* k_slab[MOMETAL_KV_MAX_SLABS];
    device uchar* v_slab[MOMETAL_KV_MAX_SLABS];
    device half2* ks_slab[MOMETAL_KV_MAX_SLABS];
    device half2* vs_slab[MOMETAL_KV_MAX_SLABS];
};

using TfcKvSlabTableRO = KvSlabTableRO;
using TfcKvSlabTableRW = KvSlabTableRW;

struct TfcQ4KvSlabTableRO {
    const device uchar* k_slab[MOMETAL_KV_MAX_SLABS];
    const device uchar* v_slab[MOMETAL_KV_MAX_SLABS];
    const device half2* ks_slab[MOMETAL_KV_MAX_SLABS];
    const device half2* vs_slab[MOMETAL_KV_MAX_SLABS];
    const device uchar* bk_slab[MOMETAL_KV_MAX_SLABS];
};

struct TfcQ4KvSlabTableRW {
    device uchar* k_slab[MOMETAL_KV_MAX_SLABS];
    device uchar* v_slab[MOMETAL_KV_MAX_SLABS];
    device half2* ks_slab[MOMETAL_KV_MAX_SLABS];
    device half2* vs_slab[MOMETAL_KV_MAX_SLABS];
    device uchar* bk_slab[MOMETAL_KV_MAX_SLABS];
};

inline uint kv_row_bytes(uint D, uint kv_bits) {
    return (kv_bits == 16u) ? (D * 2u) : ((kv_bits == 8u) ? D : (D >> 1u));
}

// Shared COW page copy core for one (hkv, tok) row across any 32-slab RW table (KvSlabTableRW / TfcQ4KvSlabTableRW).
template <typename SlabTableRW>
inline void kv_copy_page_core(
    constant SlabTableRW& slabs,
    uint src_entry, uint dst_entry,
    uint Hkv, uint D, uint kv_bits,
    uint hkv, uint tok, uint tid, uint tgs
) {
    const uint src_sidx = kv_slab_idx(src_entry);
    const uint src_pg   = kv_slot_idx(src_entry);
    const uint dst_sidx = kv_slab_idx(dst_entry);
    const uint dst_pg   = kv_slot_idx(dst_entry);

    const ulong src_row = ((ulong)src_pg * Hkv + hkv) * 32ul + tok;
    const ulong dst_row = ((ulong)dst_pg * Hkv + hkv) * 32ul + tok;
    const uint rb = kv_row_bytes(D, kv_bits);
    const device uchar* sk_b = slabs.k_slab[src_sidx] + src_row * rb;
    const device uchar* sv_b = slabs.v_slab[src_sidx] + src_row * rb;
    device uchar*       dk_b = slabs.k_slab[dst_sidx] + dst_row * rb;
    device uchar*       dv_b = slabs.v_slab[dst_sidx] + dst_row * rb;
    const ulong align_bits = (ulong)sk_b | (ulong)sv_b | (ulong)dk_b | (ulong)dv_b | (ulong)rb;
    if ((align_bits & 15ul) == 0ul) {
        const uint n_u4 = rb >> 4u;
        const device uint4* sk = (const device uint4*)sk_b;
        const device uint4* sv = (const device uint4*)sv_b;
        device uint4*       dk = (device uint4*)dk_b;
        device uint4*       dv = (device uint4*)dv_b;
        for (uint i = tid; i < n_u4; i += tgs) {
            dk[i] = sk[i];
            dv[i] = sv[i];
        }
    } else if ((align_bits & 3ul) == 0ul) {
        const uint n_u1 = rb >> 2u;
        const device uint* sk = (const device uint*)sk_b;
        const device uint* sv = (const device uint*)sv_b;
        device uint*       dk = (device uint*)dk_b;
        device uint*       dv = (device uint*)dv_b;
        for (uint i = tid; i < n_u1; i += tgs) {
            dk[i] = sk[i];
            dv[i] = sv[i];
        }
    } else {
        for (uint i = tid; i < rb; i += tgs) {
            dk_b[i] = sk_b[i];
            dv_b[i] = sv_b[i];
        }
    }
    if (kv_bits != 16u) {
        const uint n_sb = (D + 63u) >> 6u;
        const device half2* sks = slabs.ks_slab[src_sidx] + src_row * n_sb;
        const device half2* svs = slabs.vs_slab[src_sidx] + src_row * n_sb;
        device half2*       dks = slabs.ks_slab[dst_sidx] + dst_row * n_sb;
        device half2*       dvs = slabs.vs_slab[dst_sidx] + dst_row * n_sb;
        for (uint i = tid; i < n_sb; i += tgs) {
            dks[i] = sks[i];
            dvs[i] = svs[i];
        }
    }
}

// Shared paged <-> flat staging transfer core (dir == 0: paged -> flat, dir != 0: flat -> paged).
template <typename SlabTableRW>
inline void kv_paged_transfer_core(
    constant SlabTableRW& slabs,
    const device uint* phys_page_table,
    device uchar* flat_k, device uchar* flat_v,
    device half2* flat_ksb, device half2* flat_vsb,
    uint start_tok, uint flat_offset,
    uint Hkv, uint D, uint kv_bits, uint dir,
    uint hkv, uint t, uint tid, uint tgs
) {
    const uint log_tok = start_tok + t;
    const uint entry   = phys_page_table[log_tok >> MOMETAL_KV_PAGE_SHIFT];
    const uint sidx    = kv_slab_idx(entry);
    const uint pg_s    = kv_slot_idx(entry);
    const uint tok_pg  = log_tok & MOMETAL_KV_PAGE_MASK;

    const ulong p_row  = ((ulong)pg_s * Hkv + hkv) * 32ul + tok_pg;
    const ulong f_row  = (ulong)(flat_offset + t) * Hkv + hkv;
    const uint rb = kv_row_bytes(D, kv_bits);
    device uchar* pk_b = slabs.k_slab[sidx] + p_row * rb;
    device uchar* pv_b = slabs.v_slab[sidx] + p_row * rb;
    device uchar* fk_b = flat_k + f_row * rb;
    device uchar* fv_b = flat_v + f_row * rb;
    const device uchar* sk_b = (dir == 0u) ? pk_b : fk_b;
    const device uchar* sv_b = (dir == 0u) ? pv_b : fv_b;
    device uchar*       dk_b = (dir == 0u) ? fk_b : pk_b;
    device uchar*       dv_b = (dir == 0u) ? fv_b : pv_b;
    const ulong align_bits = (ulong)sk_b | (ulong)sv_b | (ulong)dk_b | (ulong)dv_b | (ulong)rb;
    if ((align_bits & 15ul) == 0ul) {
        const uint n_u4 = rb >> 4u;
        const device uint4* sk = (const device uint4*)sk_b;
        const device uint4* sv = (const device uint4*)sv_b;
        device uint4*       dk = (device uint4*)dk_b;
        device uint4*       dv = (device uint4*)dv_b;
        for (uint i = tid; i < n_u4; i += tgs) {
            dk[i] = sk[i];
            dv[i] = sv[i];
        }
    } else if ((align_bits & 3ul) == 0ul) {
        const uint n_u1 = rb >> 2u;
        const device uint* sk = (const device uint*)sk_b;
        const device uint* sv = (const device uint*)sv_b;
        device uint*       dk = (device uint*)dk_b;
        device uint*       dv = (device uint*)dv_b;
        for (uint i = tid; i < n_u1; i += tgs) {
            dk[i] = sk[i];
            dv[i] = sv[i];
        }
    } else {
        for (uint i = tid; i < rb; i += tgs) {
            dk_b[i] = sk_b[i];
            dv_b[i] = sv_b[i];
        }
    }
    if (kv_bits != 16u) {
        const uint n_sb = (D + 63u) >> 6u;
        device half2* pks = slabs.ks_slab[sidx] + p_row * n_sb;
        device half2* pvs = slabs.vs_slab[sidx] + p_row * n_sb;
        device half2* fks = flat_ksb + f_row * n_sb;
        device half2* fvs = flat_vsb + f_row * n_sb;
        const device half2* sks = (dir == 0u) ? pks : fks;
        const device half2* svs = (dir == 0u) ? pvs : fvs;
        device half2*       dks = (dir == 0u) ? fks : pks;
        device half2*       dvs = (dir == 0u) ? fvs : pvs;
        for (uint i = tid; i < n_sb; i += tgs) {
            dks[i] = sks[i];
            dvs[i] = svs[i];
        }
    }
}
