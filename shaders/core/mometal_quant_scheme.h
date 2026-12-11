// Shared quantization scheme encoding for host C++20 and offline Metal TFC shaders.
// Packed into global FC_QUANT_SCHEME (slot 0 in shaders/mometal_fc.h): up to four independent
// 8-bit matrix quantization codes (bytes 0..3). Invariant: 0u == uniform Q4_G64 everywhere,
// preserving 100% backwards compatibility with all existing kernels and callers.
#pragma once

#ifdef __METAL_VERSION__
    #define MMQ_CONST constant constexpr uint
    #define MMQ_INLINE inline
    #define MMQ_U32 uint
    #define MMQ_U64 ulong
#else
    #include <cstdint>
    #define MMQ_CONST inline constexpr uint32_t
    #define MMQ_INLINE inline constexpr
    #define MMQ_U32 uint32_t
    #define MMQ_U64 uint64_t
    namespace mi::qscheme {
#endif

MMQ_CONST QSCHEME_BITS_Q4   = 0u; // 4-bit MLX affine (default)
MMQ_CONST QSCHEME_BITS_Q8   = 1u; // 8-bit MLX affine
MMQ_CONST QSCHEME_BITS_Q6   = 2u; // 6-bit MLX affine
MMQ_CONST QSCHEME_BITS_Q5   = 3u; // 5-bit MLX affine
MMQ_CONST QSCHEME_BITS_Q3   = 4u; // 3-bit MLX affine
MMQ_CONST QSCHEME_BITS_BF16 = 5u; // unquantized BF16
MMQ_CONST QSCHEME_BITS_F16  = 6u; // unquantized F16

MMQ_CONST QSCHEME_GS_64     = 0u; // group_size = 64 (default)
MMQ_CONST QSCHEME_GS_32     = 1u; // group_size = 32
MMQ_CONST QSCHEME_GS_128    = 2u; // group_size = 128

MMQ_CONST QSCHEME_Q4_G64    = 0u;
MMQ_CONST QSCHEME_Q8_G64    = QSCHEME_BITS_Q8   | (QSCHEME_GS_64  << 3u);
MMQ_CONST QSCHEME_Q6_G64    = QSCHEME_BITS_Q6   | (QSCHEME_GS_64  << 3u);
MMQ_CONST QSCHEME_Q5_G64    = QSCHEME_BITS_Q5   | (QSCHEME_GS_64  << 3u);
MMQ_CONST QSCHEME_Q3_G64    = QSCHEME_BITS_Q3   | (QSCHEME_GS_64  << 3u);
MMQ_CONST QSCHEME_Q4_G32    = QSCHEME_BITS_Q4   | (QSCHEME_GS_32  << 3u);
MMQ_CONST QSCHEME_Q8_G128   = QSCHEME_BITS_Q8   | (QSCHEME_GS_128 << 3u);
MMQ_CONST QSCHEME_BF16      = QSCHEME_BITS_BF16;
MMQ_CONST QSCHEME_F16       = QSCHEME_BITS_F16;

MMQ_INLINE MMQ_U32 qscheme_make(MMQ_U32 bits_code, MMQ_U32 gs_code) {
    return (bits_code & 0x7u) | ((gs_code & 0x3u) << 3u);
}

MMQ_INLINE MMQ_U32 qscheme_pack(MMQ_U32 s0, MMQ_U32 s1 = 0u, MMQ_U32 s2 = 0u, MMQ_U32 s3 = 0u) {
    return (s0 & 0xFFu) | ((s1 & 0xFFu) << 8u) | ((s2 & 0xFFu) << 16u) | ((s3 & 0xFFu) << 24u);
}

MMQ_INLINE MMQ_U32 qscheme_lane(MMQ_U32 packed, MMQ_U32 lane) {
    return (packed >> (8u * lane)) & 0xFFu;
}

MMQ_INLINE MMQ_U32 qscheme_bits_code(MMQ_U32 code) { return code & 0x7u; }
MMQ_INLINE MMQ_U32 qscheme_gs_code(MMQ_U32 code)   { return (code >> 3u) & 0x3u; }

MMQ_INLINE MMQ_U32 qscheme_bits(MMQ_U32 code) {
    const MMQ_U32 bc = qscheme_bits_code(code);
    return (bc == QSCHEME_BITS_Q4) ? 4u :
           (bc == QSCHEME_BITS_Q8) ? 8u :
           (bc == QSCHEME_BITS_Q6) ? 6u :
           (bc == QSCHEME_BITS_Q5) ? 5u :
           (bc == QSCHEME_BITS_Q3) ? 3u : 16u;
}

MMQ_INLINE MMQ_U32 qscheme_gs(MMQ_U32 code) {
    const MMQ_U32 gc = qscheme_gs_code(code);
    return (gc == QSCHEME_GS_32) ? 32u : ((gc == QSCHEME_GS_128) ? 128u : 64u);
}

MMQ_INLINE bool qscheme_is_unquant(MMQ_U32 code) { return qscheme_bits_code(code) >= QSCHEME_BITS_BF16; }
MMQ_INLINE bool qscheme_is_bf16(MMQ_U32 code)    { return qscheme_bits_code(code) == QSCHEME_BITS_BF16; }
MMQ_INLINE bool qscheme_is_f16(MMQ_U32 code)     { return qscheme_bits_code(code) == QSCHEME_BITS_F16; }
MMQ_INLINE bool qscheme_is_q4_g64(MMQ_U32 code)  { return (code & 0xFFu) == QSCHEME_Q4_G64; }

MMQ_INLINE MMQ_U64 qscheme_row_bytes(MMQ_U32 K, MMQ_U32 code) {
    return qscheme_is_unquant(code)
        ? (MMQ_U64(K) * 2ul)
        : ((MMQ_U64(K) * MMQ_U64(qscheme_bits(code))) >> 3u);
}

MMQ_INLINE MMQ_U32 qscheme_groups(MMQ_U32 K, MMQ_U32 code) {
    if (qscheme_is_unquant(code)) return 0u;
    const MMQ_U32 gc = qscheme_gs_code(code);
    return (gc == QSCHEME_GS_32) ? (K >> 5u) : ((gc == QSCHEME_GS_128) ? (K >> 7u) : (K >> 6u));
}

MMQ_INLINE MMQ_U64 qscheme_scale_row_bytes(MMQ_U32 K, MMQ_U32 code) {
    return MMQ_U64(qscheme_groups(K, code)) * 2ul;
}

MMQ_INLINE MMQ_U32 qscheme_group_idx(MMQ_U32 k_elem, MMQ_U32 code) {
    const MMQ_U32 gc = qscheme_gs_code(code);
    return (gc == QSCHEME_GS_32) ? (k_elem >> 5u) : ((gc == QSCHEME_GS_128) ? (k_elem >> 7u) : (k_elem >> 6u));
}

#ifndef __METAL_VERSION__
} // namespace mi::qscheme
#endif

#undef MMQ_CONST
#undef MMQ_INLINE
#undef MMQ_U32
#undef MMQ_U64
