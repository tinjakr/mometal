// Global non-overlapping [[function_constant(id)]] registry shared by host C++20 and Metal shaders.
// Partitioned into [0..47] so domains never collide when composed inside shared headers.
#pragma once

#ifdef __METAL_VERSION__
    #define MOMETAL_FC_CONST constant constexpr uint
#else
    #include <cstdint>
    #define MOMETAL_FC_CONST inline constexpr uint32_t
    namespace mi::fc {
#endif

// ----------------------------------------------------------------------------
// 0..7: Universal Layout, Quantization & Epilogue Toggles
// ----------------------------------------------------------------------------
MOMETAL_FC_CONST FC_QUANT_SCHEME     = 0u;   // QuantScheme enum (Q4/Q8/BF16/F16/NVFP4/MXFP8)
MOMETAL_FC_CONST FC_ALIGNED16        = 1u;   // bool: 16B-aligned row & offset fast path
MOMETAL_FC_CONST FC_EPILOGUE         = 2u;   // Epilogue kind (Linear/SwiGLU/GeLU/HcInject/Argmax/TopK)
MOMETAL_FC_CONST FC_ADD_RESIDUAL     = 3u;   // bool: fuse residual add into epilogue
MOMETAL_FC_CONST FC_OUT_F16          = 4u;   // bool: FP16 output (vs FP32)
MOMETAL_FC_CONST FC_ACT_F16          = 5u;   // bool: FP16 input activation (vs FP32/BF16)
MOMETAL_FC_CONST FC_HAS_BIAS         = 6u;   // bool: fuse additive bias vector
MOMETAL_FC_CONST FC_NORM_PLUS_ONE    = 7u;   // bool: (1 + w) RMSNorm weight convention (Qwen3.5/3.8/4)

// ----------------------------------------------------------------------------
// 8..19: Unbounded Model Shape Constants (AIR constant-folded at specialization)
// ----------------------------------------------------------------------------
MOMETAL_FC_CONST FC_DIM_D            = 8u;   // hidden_size
MOMETAL_FC_CONST FC_DIM_N            = 9u;   // output dim / N
MOMETAL_FC_CONST FC_DIM_K            = 10u;  // inner dim / K
MOMETAL_FC_CONST FC_DIM_INTER        = 11u;  // MLP / MoE intermediate size
MOMETAL_FC_CONST FC_DIM_SHARED_INTER = 12u;  // MoE shared-expert intermediate size
MOMETAL_FC_CONST FC_DIM_VOCAB        = 13u;  // vocab_size
MOMETAL_FC_CONST FC_NUM_EXPERTS      = 14u;  // routed expert count E
MOMETAL_FC_CONST FC_TOP_K            = 15u;  // active experts per token K
MOMETAL_FC_CONST FC_NUM_Q_HEADS      = 16u;  // Hq
MOMETAL_FC_CONST FC_NUM_KV_HEADS     = 17u;  // Hkv
MOMETAL_FC_CONST FC_HEAD_DIM         = 18u;  // D (64, 128, 256)
MOMETAL_FC_CONST FC_ROTARY_DIM       = 19u;  // partial RoPE dim

// ----------------------------------------------------------------------------
// 20..29: Attention, KV Cache & Sparse Selection (compatible with unified_attn.metal)
// ----------------------------------------------------------------------------
MOMETAL_FC_CONST FC_ATTN_HEAD_DIM    = 20u;  // unified_attn.metal legacy slot: head_dim
MOMETAL_FC_CONST FC_ATTN_GQA         = 21u;  // unified_attn.metal legacy slot: Hq / Hkv
MOMETAL_FC_CONST FC_KV_BITS          = 22u;  // unified_attn.metal legacy slot: 16 / 8 / 4
MOMETAL_FC_CONST FC_KV_PAGED         = 23u;  // bool: 32-token CoW Radix slab table
MOMETAL_FC_CONST FC_SPARSE_MODE      = 24u;  // 0=dense, 1=Quest, 2=QSA
MOMETAL_FC_CONST FC_GATE_SIGMOID     = 25u;  // bool: sigmoid output gate on attention
MOMETAL_FC_CONST FC_REL_BASIS_SINK   = 26u;  // bool: Inkling2 relative-basis + sink attention
MOMETAL_FC_CONST FC_M_ROPE           = 27u;  // bool: 3D M-RoPE / multimodal position deltas
MOMETAL_FC_CONST FC_BKEYS_F16        = 28u;  // bool: FP16 QSA block keys
MOMETAL_FC_CONST FC_MASK_MODE        = 29u;  // 0=causal, 1=DAG-192, 2=ring-window

// ----------------------------------------------------------------------------
// 30..37: GDN, Recurrent, MoE, HyperConn, PLE & Loop
// ----------------------------------------------------------------------------
MOMETAL_FC_CONST FC_GDN_STATE_BF16   = 30u;  // bool: BF16 recurrent state (vs FP32)
MOMETAL_FC_CONST FC_GDN_HK           = 31u;  // GDN key heads
MOMETAL_FC_CONST FC_GDN_HV           = 32u;  // GDN value heads
MOMETAL_FC_CONST FC_HC_BRANCHES      = 33u;  // HyperConnections branch count (4)
MOMETAL_FC_CONST FC_MOE_ROUTER_Q8    = 34u;  // bool: 8-bit quantized router weights
MOMETAL_FC_CONST FC_MOE_HAS_SHARED   = 35u;  // bool: fuse shared expert
MOMETAL_FC_CONST FC_LOOP_PASSES      = 36u;  // recurrent-depth loop pass count
MOMETAL_FC_CONST FC_CONV_WIDTH       = 37u;  // causal depthwise conv kernel width

// ----------------------------------------------------------------------------
// 38..47: Speculation, Logit Compaction, BitScreen & ANE-Share
// ----------------------------------------------------------------------------
MOMETAL_FC_CONST FC_HAS_PENALTIES    = 38u;  // bool: enable SeenBitset + ancestor delta penalties
MOMETAL_FC_CONST FC_SKIP_LOGITS      = 39u;  // bool: greedy argmax only (skip full logit write)
MOMETAL_FC_CONST FC_HAS_LOGIT_MASK   = 40u;  // bool: optional bitmask hook for constrained decoding
MOMETAL_FC_CONST FC_ANE_GROUP_ROWS   = 41u;  // ANE-Share G (8 or 32)
MOMETAL_FC_CONST FC_ANE_IS_LUT4      = 42u;  // bool: ANE-Share 16-entry FP16 LUT (lut4/nf4)
MOMETAL_FC_CONST FC_BITSCREEN_B      = 43u;  // BitScreen batch size P in [1..8]
MOMETAL_FC_CONST FC_SPLIT_K          = 44u;  // Split-K factor (0 = single buffer, >=1 = SK partials)
MOMETAL_FC_CONST FC_RING_WINDOW      = 45u;  // Sliding-window ring capacity (e.g. DFlash window)
MOMETAL_FC_CONST FC_DF_TARGETS       = 46u;  // DFlash captured target layer count
MOMETAL_FC_CONST FC_SEG_N0           = 47u;  // Fused multi-segment projection segment 0 out_dim
MOMETAL_FC_CONST FC_SEG_N1           = 48u;  // Fused multi-segment projection segment 1 out_dim
MOMETAL_FC_CONST FC_SEG_N2           = 49u;  // Fused multi-segment projection segment 2 out_dim
MOMETAL_FC_CONST FC_SEG_N3           = 50u;  // Fused multi-segment projection segment 3 out_dim
MOMETAL_FC_CONST FC_IDX_HEADS        = 51u;  // QSA indexer head count (0 if QSA disabled)
MOMETAL_FC_CONST FC_IDX_COMPRESS     = 52u;  // QSA block compression ratio (0 if QSA disabled)
MOMETAL_FC_CONST FC_HAS_SCALE_OVF    = 53u;  // bool: BF16 scale overflow guard in 64-row tiled GEMMs
MOMETAL_FC_CONST FC_MAX_ID           = 54u;

#ifndef __METAL_VERSION__
} // namespace mi::fc
#endif

#undef MOMETAL_FC_CONST
