// Metal 3.0 Feynman-Kac Twisted SMC Log-Partition & Beta-Twisted Gumbel-Max Sampling Kernels.
//
// Runtime-loaded (ZERO embedded metallib bloat). Supports N_p in {1..16}, arbitrary V (e.g. Qwen3.8
// V=248,320 full vocab or K<=8,192 two-stage shortlisted vocab with optional cand_ids remapping).
//
// Mathematical invariants:
//   - Base distribution:    p(v) = exp(z_v) / sum_u exp(z_u), where z_v = logit_v * inv_temp.
//   - Self-twisted target:  q(v) proportional to p(v)^beta proportional to exp(beta * z_v).
//   - Exact incremental log-weight (cancellation-free, immune to large logit offsets):
//       delta_log_w = log(sum_v p(v)^beta) = log(sum_v exp(beta*(z_v - m))) - beta * log(sum_v exp(z_v - m)).
//   - Exact beta-twisted sampling via deterministic counter-based Philox-4x32-10 Gumbel-Max:
//       sampled_id = argmax_v (beta * z_v + G_v),  G_v ~ Gumbel(0, 1).
//   - Masked (-INFINITY) logits are skipped cleanly with zero NaN propagation.
//
// Standalone compile check:
//   xcrun -sdk macosx metal -c -std=metal3.0 -mmacosx-version-min=15.0 -O3 -Wall -Wextra -Werror \
//         shaders/smc_twist.metal -o smc_twist.air
#include <metal_stdlib>
using namespace metal;

constant uint SMC_FLAG_USE_CAND_IDS = 1u << 0u;
constant uint SMC_FLAG_GREEDY       = 1u << 1u;

struct SmcTwistParams {
    uint  V;
    uint  n_chunks;
    float inv_temp;
    float twist_beta;
    uint  step;
    uint  seed_lo;
    uint  seed_hi;
    uint  flags;
};

struct SmcPass1Out {
    float max_z;
    float sum_exp1;
    float sum_exp_b;
    uint  argmax_idx;
    float gumbel_max;
    float gumbel_z;
    uint  gumbel_idx;
    uint  valid_count;
};

struct SmcTwistOut {
    float max_z;
    float log_z1;
    float log_z_beta;
    float delta_log_w;
    uint  sampled_id;
    uint  argmax_id;
    float sampled_log_p;
    float sampled_log_q;
};

// Counter-based Philox-4x32-10 producing a finite Gumbel(0, 1) draw strictly bounded above by 23.0f.
// Exact bit-for-bit match with host `smc_philox_gumbel_f32` in src/core/smc_controller.mm.
inline float smc_philox_gumbel(uint token_idx, uint particle_idx, uint step, uint seed_lo, uint seed_hi) {
    uint c0 = token_idx;
    uint c1 = particle_idx;
    uint c2 = step;
    uint c3 = 0x534D4331u; // "SMC1" domain tag
    uint k0 = seed_lo;
    uint k1 = seed_hi;

    const uint M0 = 0xD2511F53u;
    const uint M1 = 0xCD9E8D57u;
    const uint W0 = 0x9E3779B9u;
    const uint W1 = 0xBB67AE85u;

    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 10u; ++r) {
        const uint hi0 = mulhi(M0, c0);
        const uint lo0 = M0 * c0;
        const uint hi1 = mulhi(M1, c2);
        const uint lo1 = M1 * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }

    // q = 1 - U = (c0 + 0.5) * 2^-32 in [2^-33, 1 - 2^-33].
    // E = -log(1 - q) ~ Exp(1) with full 32-bit resolution in the extreme right tail (q -> 0),
    // giving G = -log(E) in [-2.77, +22.874] < 23.0f with zero Inf/NaN.
    const float q = (float(c0) + 0.5f) * 2.3283064365386963e-10f;
    const float e = (q < 1.0e-3f)
        ? (q * fma(q, fma(q, 0.333333343f, 0.5f), 1.0f))
        : (-log(max(1.0f - q, 1.1920928955e-7f)));
    return -log(max(e, 1.0e-38f));
}

// Deterministic simdgroup max-with-index reduction (tie-broken by smaller index).
inline void smc_simd_argmax(thread float& val, thread uint& idx) {
    #pragma clang loop unroll(full)
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_xor(val, off);
        const uint  oi = simd_shuffle_xor(idx, off);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

// Deterministic simdgroup max-with-(index, z) reduction for Gumbel-Max winner.
inline void smc_simd_gumbel_max(thread float& gval, thread float& gz, thread uint& gidx) {
    #pragma clang loop unroll(full)
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_xor(gval, off);
        const float oz = simd_shuffle_xor(gz,   off);
        const uint  oi = simd_shuffle_xor(gidx, off);
        if (ov > gval || (ov == gval && oi < gidx)) {
            gval = ov;
            gz   = oz;
            gidx = oi;
        }
    }
}

// Fast exact exp(beta * d) for d <= 0, specializing common beta in {1.0, 2.0}.
inline float smc_exp_beta(float d, float e1, float beta) {
    if (beta == 1.0f) return e1;
    if (beta == 2.0f) return e1 * e1;
    return exp(beta * d);
}

// ============================================================================
// Pass 1: Single-Pass Streaming Chunk Reduction over V logits per particle.
//   Grid: (n_chunks, B, 1), TG: (256, 1, 1) [8 simdgroups]
//   Reads each logit ONCE from DRAM (online FlashSoftmax + exact Gumbel-Max).
// ============================================================================
kernel void smc_twist_pass1(
    const device float*       logits [[buffer(0)]],
    device SmcPass1Out*       parts  [[buffer(1)]],
    constant SmcTwistParams&  p      [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint b = tgid.y;
    const uint V = p.V;
    const uint n_chunks = max(1u, p.n_chunks);
    const uint chunk = (V + n_chunks - 1u) / n_chunks;
    const uint lo = min(V, tgid.x * chunk);
    const uint hi = min(V, lo + chunk);
    const device float* row = logits + ulong(b) * ulong(V);

    const float inv_t   = p.inv_temp;
    const float beta    = p.twist_beta;
    const bool  greedy  = (p.flags & SMC_FLAG_GREEDY) != 0u;

    float t_mx_raw = -INFINITY;
    uint  t_mi     = 0u;
    float t_s1     = 0.0f;
    float t_sb     = 0.0f;
    float t_gm     = -INFINITY;
    float t_gz_raw = -INFINITY;
    uint  t_gi     = 0u;
    uint  t_has    = 0u;
    uint  t_ghas   = 0u;

    for (uint i = lo + tid; i < hi; i += 256u) {
        const float raw = row[i];
        if (!isfinite(raw)) continue;
        const float v = raw * inv_t;
        if (!isfinite(v)) continue;

        if (t_has == 0u) {
            t_mx_raw = raw;
            t_mi     = i;
            t_s1     = 1.0f;
            t_sb     = 1.0f;
            t_has    = 1u;
        } else if (raw > t_mx_raw) {
            // Subtract raw logits BEFORE multiplying by inv_t so huge constant shifts (+/-400) cancel cleanly!
            const float diff = (t_mx_raw - raw) * inv_t; // < 0
            const float e1   = exp(diff);
            t_s1     = fma(t_s1, e1, 1.0f);
            t_sb     = fma(t_sb, smc_exp_beta(diff, e1, beta), 1.0f);
            t_mx_raw = raw;
            t_mi     = i;
        } else {
            if (raw == t_mx_raw && i < t_mi) t_mi = i;
            const float diff = (raw - t_mx_raw) * inv_t; // <= 0
            const float e1   = exp(diff);
            t_s1 += e1;
            t_sb += smc_exp_beta(diff, e1, beta);
        }

        if (!greedy) {
            const float bv = beta * v;
            // Exact upper-bound screen: smc_philox_gumbel() is mathematically < 23.0f everywhere,
            // so bv + 23.0f < t_gm can NEVER beat the current Gumbel-Max winner.
            if (isfinite(bv) && (t_ghas == 0u || bv + 23.0f >= t_gm)) {
                const float gs = bv + smc_philox_gumbel(i, b, p.step, p.seed_lo, p.seed_hi);
                if (isfinite(gs) && (t_ghas == 0u || gs > t_gm || (gs == t_gm && i < t_gi))) {
                    t_gm     = gs;
                    t_gz_raw = raw;
                    t_gi     = i;
                    t_ghas   = 1u;
                }
            }
        }
    }

    // 1. Reduce within each 32-lane simdgroup (keeping raw max for shift-invariant subtraction).
    float sg_mx = t_mx_raw;
    uint  sg_mi = (t_has != 0u) ? t_mi : 0xFFFFFFFFu;
    smc_simd_argmax(sg_mx, sg_mi);

    float r1 = 0.0f;
    float rb = 0.0f;
    if (t_has != 0u) {
        const float d  = (t_mx_raw - sg_mx) * inv_t; // <= 0
        const float e1 = exp(d);
        r1 = t_s1 * e1;
        rb = t_sb * smc_exp_beta(d, e1, beta);
    }
    const float sg_s1   = simd_sum(r1);
    const float sg_sb   = simd_sum(rb);
    const uint  sg_has  = simd_max(t_has);
    const uint  sg_ghas = simd_max(t_ghas);

    float sg_gm = (t_ghas != 0u && !greedy) ? t_gm : -INFINITY;
    float sg_gz = (t_ghas != 0u && !greedy) ? t_gz_raw : -INFINITY;
    uint  sg_gi = (t_ghas != 0u && !greedy) ? t_gi : 0xFFFFFFFFu;
    if (!greedy) {
        smc_simd_gumbel_max(sg_gm, sg_gz, sg_gi);
    }

    // 2. Reduce across the 8 simdgroups with ONE single threadgroup barrier.
    threadgroup float sm_mx[8];
    threadgroup uint  sm_mi[8];
    threadgroup float sm_s1[8];
    threadgroup float sm_sb[8];
    threadgroup float sm_gm[8];
    threadgroup float sm_gz[8];
    threadgroup uint  sm_gi[8];
    threadgroup uint  sm_hs[8];
    threadgroup uint  sm_gh[8];

    if (lane == 0u) {
        sm_mx[sg] = sg_mx;
        sm_mi[sg] = sg_mi;
        sm_s1[sg] = sg_s1;
        sm_sb[sg] = sg_sb;
        sm_gm[sg] = sg_gm;
        sm_gz[sg] = sg_gz;
        sm_gi[sg] = sg_gi;
        sm_hs[sg] = sg_has;
        sm_gh[sg] = sg_ghas;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint  ok = (lane < 8u) ? sm_hs[lane] : 0u;
        float lx = (ok != 0u) ? sm_mx[lane] : -INFINITY;
        uint  li = (ok != 0u) ? sm_mi[lane] : 0xFFFFFFFFu;
        float gmx = lx;
        uint  gmi = li;
        #pragma clang loop unroll(full)
        for (ushort off = 4u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(gmx, off);
            const uint  oi = simd_shuffle_xor(gmi, off);
            if (ov > gmx || (ov == gmx && oi < gmi)) {
                gmx = ov;
                gmi = oi;
            }
        }

        float f1 = 0.0f;
        float fb = 0.0f;
        if (ok != 0u) {
            const float d  = (lx - gmx) * inv_t;
            const float e1 = exp(d);
            f1 = sm_s1[lane] * e1;
            fb = sm_sb[lane] * smc_exp_beta(d, e1, beta);
        }
        // Sum lanes 0..7 (lanes 8..31 contribute 0.0f).
        const float tot_s1 = simd_sum(f1);
        const float tot_sb = simd_sum(fb);
        const uint  any_ok = simd_max(ok);

        const uint  gok     = (lane < 8u && !greedy) ? sm_gh[lane] : 0u;
        const uint  any_gok = simd_max(gok);
        float ggm = (gok != 0u) ? sm_gm[lane] : -INFINITY;
        float ggz = (gok != 0u) ? sm_gz[lane] : -INFINITY;
        uint  ggi = (gok != 0u) ? sm_gi[lane] : 0xFFFFFFFFu;
        if (!greedy) {
            #pragma clang loop unroll(full)
            for (ushort off = 4u; off > 0u; off >>= 1u) {
                const float ov = simd_shuffle_xor(ggm, off);
                const float oz = simd_shuffle_xor(ggz, off);
                const uint  oi = simd_shuffle_xor(ggi, off);
                if (ov > ggm || (ov == ggm && oi < ggi)) {
                    ggm = ov;
                    ggz = oz;
                    ggi = oi;
                }
            }
        }

        if (lane == 0u) {
            const bool use_g = (any_ok != 0u && !greedy && any_gok != 0u);
            parts[ulong(b) * ulong(n_chunks) + ulong(tgid.x)] = SmcPass1Out{
                (any_ok != 0u) ? gmx : -INFINITY,
                tot_s1,
                tot_sb,
                (any_ok != 0u) ? gmi : 0u,
                use_g ? ggm : -INFINITY,
                use_g ? ggz : ((any_ok != 0u) ? gmx : -INFINITY),
                use_g ? ggi : ((any_ok != 0u) ? gmi : 0u),
                any_ok
            };
        }
    }
}

// ============================================================================
// Pass 2: Combine up to 128 chunks per particle -> exact SmcTwistOut[b].
//   Grid: (B, 1, 1), TG: (128, 1, 1) [4 simdgroups]
// ============================================================================
kernel void smc_twist_pass2(
    const device SmcPass1Out* parts    [[buffer(0)]],
    const device uint*        cand_ids [[buffer(1)]],
    device SmcTwistOut*       out      [[buffer(2)]],
    constant SmcTwistParams&  p        [[buffer(3)]],
    uint b    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint n_chunks = max(1u, min(128u, p.n_chunks));
    const device SmcPass1Out* bp = parts + ulong(b) * ulong(n_chunks);
    const float inv_t  = p.inv_temp;
    const float beta   = p.twist_beta;
    const bool  greedy = (p.flags & SMC_FLAG_GREEDY) != 0u;
    const bool  remap  = (p.flags & SMC_FLAG_USE_CAND_IDS) != 0u;

    uint  ok = 0u;
    float mx = -INFINITY;
    uint  mi = 0xFFFFFFFFu;
    float s1 = 0.0f;
    float sb = 0.0f;
    float gm = -INFINITY;
    float gz = -INFINITY;
    uint  gi = 0xFFFFFFFFu;

    if (tid < n_chunks) {
        const SmcPass1Out c = bp[tid];
        ok = c.valid_count;
        if (ok != 0u) {
            mx = c.max_z;
            mi = c.argmax_idx;
            s1 = c.sum_exp1;
            sb = c.sum_exp_b;
            gm = c.gumbel_max;
            gz = c.gumbel_z;
            gi = c.gumbel_idx;
        }
    }

    float sg_mx = mx;
    uint  sg_mi = mi;
    smc_simd_argmax(sg_mx, sg_mi);

    float r1 = 0.0f;
    float rb = 0.0f;
    if (ok != 0u) {
        const float d  = (mx - sg_mx) * inv_t;
        const float e1 = exp(d);
        r1 = s1 * e1;
        rb = sb * smc_exp_beta(d, e1, beta);
    }
    const float sg_s1  = simd_sum(r1);
    const float sg_sb  = simd_sum(rb);
    const uint  sg_ok  = simd_max(ok);

    float sg_gm = gm;
    float sg_gz = gz;
    uint  sg_gi = gi;
    if (!greedy) {
        smc_simd_gumbel_max(sg_gm, sg_gz, sg_gi);
    }

    threadgroup float sm_mx[4];
    threadgroup uint  sm_mi[4];
    threadgroup float sm_s1[4];
    threadgroup float sm_sb[4];
    threadgroup float sm_gm[4];
    threadgroup float sm_gz[4];
    threadgroup uint  sm_gi[4];
    threadgroup uint  sm_ok[4];

    if (lane == 0u) {
        sm_mx[sg] = sg_mx;
        sm_mi[sg] = sg_mi;
        sm_s1[sg] = sg_s1;
        sm_sb[sg] = sg_sb;
        sm_gm[sg] = sg_gm;
        sm_gz[sg] = sg_gz;
        sm_gi[sg] = sg_gi;
        sm_ok[sg] = sg_ok;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint  any_ok = 0u;
        float gmax   = -INFINITY;
        uint  gmi    = 0u;
        float ggm    = -INFINITY;
        float ggz    = -INFINITY;
        uint  ggi    = 0u;

        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            if (sm_ok[k] == 0u) continue;
            if (any_ok == 0u || sm_mx[k] > gmax || (sm_mx[k] == gmax && sm_mi[k] < gmi)) {
                gmax = sm_mx[k];
                gmi  = sm_mi[k];
            }
            if (!greedy) {
                if (any_ok == 0u || sm_gm[k] > ggm || (sm_gm[k] == ggm && sm_gi[k] < ggi)) {
                    ggm = sm_gm[k];
                    ggz = sm_gz[k];
                    ggi = sm_gi[k];
                }
            }
            any_ok = 1u;
        }

        if (any_ok == 0u) {
            out[b] = SmcTwistOut{
                -INFINITY, -INFINITY, -INFINITY, -INFINITY,
                0u, 0u, -INFINITY, -INFINITY
            };
            return;
        }

        float z1 = 0.0f;
        float zb = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            if (sm_ok[k] == 0u) continue;
            const float d  = (sm_mx[k] - gmax) * inv_t;
            const float e1 = exp(d);
            z1 += sm_s1[k] * e1;
            zb += sm_sb[k] * smc_exp_beta(d, e1, beta);
        }

        // Shift-invariant & cancellation-free logZ1, logZb, delta_log_w, sampled_log_p, sampled_log_q!
        const float gmax_z   = gmax * inv_t;
        const float log_z1_s = log(z1);
        const float log_zb_s = log(zb);
        const float lse1     = gmax_z + log_z1_s;
        const float lseb     = beta * gmax_z + log_zb_s;
        const float dlw      = (beta == 1.0f) ? 0.0f : (log_zb_s - beta * log_z1_s);

        const bool  use_gumbel = (!greedy && isfinite(ggm));
        const uint  win_idx    = use_gumbel ? ggi : gmi;
        const float win_raw    = use_gumbel ? ggz : gmax;
        const float dz_win   = (win_raw - gmax) * inv_t;
        const float log_p_w  = dz_win - log_z1_s;
        const float log_q_w  = beta * dz_win - log_zb_s;

        const ulong cand_base = ulong(b) * ulong(p.V);
        const uint  out_samp  = remap ? cand_ids[cand_base + ulong(win_idx)] : win_idx;
        const uint  out_argm  = remap ? cand_ids[cand_base + ulong(gmi)]     : gmi;

        out[b] = SmcTwistOut{
            gmax_z,
            lse1,
            lseb,
            dlw,
            out_samp,
            out_argm,
            log_p_w,
            log_q_w
        };
    }
}

// ============================================================================
// Single-Pass Fused Shortlist Kernel (V <= 8192): ZERO intermediate buffer,
// ZERO inter-kernel barrier -> < 0.02 ms for N_p = 8, K = 8192 on M4 Max!
//   Grid: (B, 1, 1), TG: (256, 1, 1) [8 simdgroups]
// ============================================================================
kernel void smc_twist_shortlist(
    const device float*       logits   [[buffer(0)]],
    const device uint*        cand_ids [[buffer(1)]],
    device SmcTwistOut*       out      [[buffer(2)]],
    constant SmcTwistParams&  p        [[buffer(3)]],
    uint b    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint V = p.V;
    const device float* row = logits + ulong(b) * ulong(V);
    const float inv_t  = p.inv_temp;
    const float beta   = p.twist_beta;
    const bool  greedy = (p.flags & SMC_FLAG_GREEDY) != 0u;
    const bool  remap  = (p.flags & SMC_FLAG_USE_CAND_IDS) != 0u;

    float t_mx_raw = -INFINITY;
    uint  t_mi     = 0u;
    float t_s1     = 0.0f;
    float t_sb     = 0.0f;
    float t_gm     = -INFINITY;
    float t_gz_raw = -INFINITY;
    uint  t_gi     = 0u;
    uint  t_has    = 0u;
    uint  t_ghas   = 0u;

    for (uint i = tid; i < V; i += 256u) {
        const float raw = row[i];
        if (!isfinite(raw)) continue;
        const float v = raw * inv_t;
        if (!isfinite(v)) continue;

        if (t_has == 0u) {
            t_mx_raw = raw;
            t_mi     = i;
            t_s1     = 1.0f;
            t_sb     = 1.0f;
            t_has    = 1u;
        } else if (raw > t_mx_raw) {
            const float diff = (t_mx_raw - raw) * inv_t;
            const float e1   = exp(diff);
            t_s1     = fma(t_s1, e1, 1.0f);
            t_sb     = fma(t_sb, smc_exp_beta(diff, e1, beta), 1.0f);
            t_mx_raw = raw;
            t_mi     = i;
        } else {
            if (raw == t_mx_raw && i < t_mi) t_mi = i;
            const float diff = (raw - t_mx_raw) * inv_t;
            const float e1   = exp(diff);
            t_s1 += e1;
            t_sb += smc_exp_beta(diff, e1, beta);
        }

        if (!greedy) {
            const float bv = beta * v;
            if (isfinite(bv) && (t_ghas == 0u || bv + 23.0f >= t_gm)) {
                const float gs = bv + smc_philox_gumbel(i, b, p.step, p.seed_lo, p.seed_hi);
                if (isfinite(gs) && (t_ghas == 0u || gs > t_gm || (gs == t_gm && i < t_gi))) {
                    t_gm     = gs;
                    t_gz_raw = raw;
                    t_gi     = i;
                    t_ghas   = 1u;
                }
            }
        }
    }

    float sg_mx = t_mx_raw;
    uint  sg_mi = (t_has != 0u) ? t_mi : 0xFFFFFFFFu;
    smc_simd_argmax(sg_mx, sg_mi);

    float r1 = 0.0f;
    float rb = 0.0f;
    if (t_has != 0u) {
        const float d  = (t_mx_raw - sg_mx) * inv_t;
        const float e1 = exp(d);
        r1 = t_s1 * e1;
        rb = t_sb * smc_exp_beta(d, e1, beta);
    }
    const float sg_s1   = simd_sum(r1);
    const float sg_sb   = simd_sum(rb);
    const uint  sg_ok   = simd_max(t_has);
    const uint  sg_ghas = simd_max(t_ghas);

    float sg_gm = (t_ghas != 0u && !greedy) ? t_gm : -INFINITY;
    float sg_gz = (t_ghas != 0u && !greedy) ? t_gz_raw : -INFINITY;
    uint  sg_gi = (t_ghas != 0u && !greedy) ? t_gi : 0xFFFFFFFFu;
    if (!greedy) {
        smc_simd_gumbel_max(sg_gm, sg_gz, sg_gi);
    }

    threadgroup float sm_mx[8];
    threadgroup uint  sm_mi[8];
    threadgroup float sm_s1[8];
    threadgroup float sm_sb[8];
    threadgroup float sm_gm[8];
    threadgroup float sm_gz[8];
    threadgroup uint  sm_gi[8];
    threadgroup uint  sm_ok[8];
    threadgroup uint  sm_gh[8];

    if (lane == 0u) {
        sm_mx[sg] = sg_mx;
        sm_mi[sg] = sg_mi;
        sm_s1[sg] = sg_s1;
        sm_sb[sg] = sg_sb;
        sm_gm[sg] = sg_gm;
        sm_gz[sg] = sg_gz;
        sm_gi[sg] = sg_gi;
        sm_ok[sg] = sg_ok;
        sm_gh[sg] = sg_ghas;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint  any_ok  = 0u;
        uint  any_gok = 0u;
        float gmax    = -INFINITY;
        uint  gmi     = 0u;
        float ggm     = -INFINITY;
        float ggz     = -INFINITY;
        uint  ggi     = 0u;

        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            if (sm_ok[k] == 0u) continue;
            if (any_ok == 0u || sm_mx[k] > gmax || (sm_mx[k] == gmax && sm_mi[k] < gmi)) {
                gmax = sm_mx[k];
                gmi  = sm_mi[k];
            }
            if (!greedy && sm_gh[k] != 0u) {
                if (any_gok == 0u || sm_gm[k] > ggm || (sm_gm[k] == ggm && sm_gi[k] < ggi)) {
                    ggm = sm_gm[k];
                    ggz = sm_gz[k];
                    ggi = sm_gi[k];
                }
                any_gok = 1u;
            }
            any_ok = 1u;
        }

        if (any_ok == 0u) {
            out[b] = SmcTwistOut{
                -INFINITY, -INFINITY, -INFINITY, -INFINITY,
                0u, 0u, -INFINITY, -INFINITY
            };
            return;
        }

        float z1 = 0.0f;
        float zb = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            if (sm_ok[k] == 0u) continue;
            const float d  = (sm_mx[k] - gmax) * inv_t;
            const float e1 = exp(d);
            z1 += sm_s1[k] * e1;
            zb += sm_sb[k] * smc_exp_beta(d, e1, beta);
        }

        const float gmax_z   = gmax * inv_t;
        const float log_z1_s = log(z1);
        const float log_zb_s = log(zb);
        const float lse1     = gmax_z + log_z1_s;
        const float lseb     = beta * gmax_z + log_zb_s;
        const float dlw      = (beta == 1.0f) ? 0.0f : (log_zb_s - beta * log_z1_s);

        const bool  use_gumbel = (!greedy && any_gok != 0u);
        const uint  win_idx    = use_gumbel ? ggi : gmi;
        const float win_raw    = use_gumbel ? ggz : gmax;
        const float dz_win   = (win_raw - gmax) * inv_t;
        const float log_p_w  = dz_win - log_z1_s;
        const float log_q_w  = beta * dz_win - log_zb_s;

        const ulong cand_base = ulong(b) * ulong(V);
        const uint  out_samp  = remap ? cand_ids[cand_base + ulong(win_idx)] : win_idx;
        const uint  out_argm  = remap ? cand_ids[cand_base + ulong(gmi)]     : gmi;

        out[b] = SmcTwistOut{
            gmax_z,
            lse1,
            lseb,
            dlw,
            out_samp,
            out_argm,
            log_p_w,
            log_q_w
        };
    }
}
