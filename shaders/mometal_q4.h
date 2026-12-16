// Q4 weight, scale and bias loaders shared by common.metal and m4_matmul.metal.
#pragma once

#include <metal_stdlib>
using namespace metal;

// The host sets FC_Q4_ALIGNED16 only when the weight offset is a multiple of 16, the scale and bias
// offsets are even, and K is a multiple of 32 (q4_is_aligned16 in src/qwen38.mm). Loads may then be
// aligned and need no tail handling.
constant bool FC_Q4_ALIGNED16 [[function_constant(30)]];

// The loaders accept any byte offset of a mapped safetensors file: packed_uchar4 and packed_uchar2 have
// 1-byte alignment in MSL. Each file defines its own q4_load_u32x4, because the two files choose differently
// between one aligned uint4 load and four 32-bit loads.
inline ushort q4_load_u16(const device uchar* base, ulong elem_idx) {
    return as_type<ushort>(uchar2(*(const device packed_uchar2*)(base + (elem_idx << 1))));
}

inline uint q4_load_u32(const device uchar* base, ulong word_idx) {
    if (is_function_constant_defined(FC_Q4_ALIGNED16) && FC_Q4_ALIGNED16) {
        return *(const device uint*)(base + (word_idx << 2));
    }
    return as_type<uint>(uchar4(*(const device packed_uchar4*)(base + (word_idx << 2))));
}

inline uint2 q4_load_u32x2(const device uchar* base, ulong word_idx) {
    const device uchar* p = base + (word_idx << 2);
    if (is_function_constant_defined(FC_Q4_ALIGNED16) && FC_Q4_ALIGNED16) {
        return *(const device uint2*)p;
    }
    uint w0 = as_type<uint>(uchar4(*(const device packed_uchar4*)p));
    uint w1 = as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4)));
    return uint2(w0, w1);
}

// Loads 4 words of row w_row starting at word wi; words at or past KW read as 0.
inline uint4 q4_load_u32x4_tail(const device uchar* base, ulong w_row, uint wi, uint KW) {
    return uint4(
        (wi + 0u < KW) ? q4_load_u32(base, w_row + wi + 0u) : 0u,
        (wi + 1u < KW) ? q4_load_u32(base, w_row + wi + 1u) : 0u,
        (wi + 2u < KW) ? q4_load_u32(base, w_row + wi + 2u) : 0u,
        (wi + 3u < KW) ? q4_load_u32(base, w_row + wi + 3u) : 0u);
}
