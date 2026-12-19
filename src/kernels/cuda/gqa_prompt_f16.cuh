// src/kernels/cuda/gqa_prompt_f16.cuh - the prompt attention of gqa_attn.cu over the fp16 cache.
#pragma once

#include "gqa_decode.cuh"
#include "gqa_mma.cuh"
#include "gqa_prompt_common.cuh"

#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/kv_cells.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {

// ---------------------------------------------------------------- prompt, fp16 cache
// Block (query tile, KV head): its 96 rows are the tile's positions times the KV group's query heads (head fastest), so
// a K/V tile is read once for every head of the group.  Warp w owns rows 16 w .. 16 w + 15.  Cells stream in tiles of
// 32.  QK^T on fp16 tensor cores with fp32 accumulation; P V on fp16 tensor cores accumulating each 32-cell tile in
// fp16, added to the fp32 output.  Online softmax in fp32.
constexpr int PNW = 6, PROWS = 16 * PNW, PBN = 32;

template <int HD, int Pnw = PNW>
struct PromptSmem16T {
    static constexpr int LDH = HD + 8;    // padded fp16 row (halves)
    __half q[16 * Pnw][LDH];
    __half k[PBN][LDH];
    __half v[PBN][LDH];
};
using PromptSmem16 = PromptSmem16T<256>;
// SOFTMAX scale in log2: 1/sqrt(HD) * log2(e)
template <int HD>
struct PromptScaleLog2 {
    static constexpr float value = HD == 256 ? kScaleLog2 : 0.08838834764831845f * 1.4426950408889634f;
};

template <int HD, bool Q8 = false, int Pnw = PNW>
__global__ void __launch_bounds__(Pnw * 32) prompt_f16_kernel(const float* __restrict__ q, const __half* __restrict__ kc,
                                                              const __half* __restrict__ vc, int n_head, int n_kv,
                                                              int64_t pos0, int64_t T, float* __restrict__ out, KvFar far_kv,
                                                              int64_t cs, int64_t window, int64_t cap, KvInt8 q8 = {}) {
    constexpr int PROWS = 16 * Pnw;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    constexpr float kScale = PromptScaleLog2<HD>::value;
    PromptSmem16T<HD, Pnw>& sm = *reinterpret_cast<PromptSmem16T<HD, Pnw>*>(smem_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int G = n_head / n_kv, PB = PROWS / G;   // query heads per KV head, positions per tile
    const int kvh = blockIdx.y;
    const int64_t q0 = (int64_t) (gridDim.x - 1 - blockIdx.x) * PB;   // the longest tiles first
    const int64_t last_pos = min(T, q0 + PB) - 1;
    const int64_t hi_pos = pos0 + last_pos + 1;   // exclusive last key position
    // a ring's window: only the positions a tile can see are streamed; without a cap the old 0-based sweep stays
    const int64_t lo_pos = window > 0 && cap > 0 ? max((int64_t) 0, pos0 + q0 - window + 1) : 0;
    const int64_t span = hi_pos - lo_pos;
    const int g = lane >> 2, tq = lane & 3;
    const int ra = warp * 16 + g, rb = ra + 8;                         // this thread's two rows
    const int64_t pos_a = q0 + ra / G, pos_b = q0 + rb / G;
    const int head_a = kvh * G + ra % G, head_b = kvh * G + rb % G;

    for (int i = tid; i < PROWS * HD / 4; i += Pnw * 32) {
        const int r = i / (HD / 4), c = (i % (HD / 4)) * 4;
        const int64_t pos = q0 + r / G;
        const int head = kvh * G + r % G;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (pos < T) v = *reinterpret_cast<const float4*>(q + (pos * n_head + head) * HD + c);
        *reinterpret_cast<__half2*>(&sm.q[r][c]) = __floats2half2_rn(v.x, v.y);
        *reinterpret_cast<__half2*>(&sm.q[r][c + 2]) = __floats2half2_rn(v.z, v.w);
    }

    float o[HD / 8][4];
#pragma unroll
    for (int n = 0; n < HD / 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float m_a = kNeg, m_b = kNeg, l_a = 0.0f, l_b = 0.0f;
    const int n_tiles = (int) ((span + PBN - 1) / PBN);

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int64_t c0 = lo_pos + (int64_t) ti * PBN;
        __syncthreads();   // the previous tile is consumed (and the query tile is written)
        for (int i = tid; i < PBN * HD / 8; i += Pnw * 32) {
            const int r = i / (HD / 8), c = (i % (HD / 8)) * 8;
            const int64_t pp = c0 + r;
            const bool ok = pp < hi_pos;
            int64_t cell = ok ? pp : 0;
            if (cap > 0) cell %= cap;
            const bool fa = kv_far(far_kv, cell);
            if constexpr (!Q8) {
                cp16(&sm.k[r][c], kv_head(fa ? (const __half*) far_kv.k : kc, fa ? 0 : cs, cell, n_kv, kvh, HD) + c, ok);
                cp16(&sm.v[r][c], kv_head(fa ? (const __half*) far_kv.v : vc, fa ? 0 : cs, cell, n_kv, kvh, HD) + c, ok);
            } else {
                const KvInt8& c8 = fa ? far_kv.q8 : q8;
                const int64_t stride = fa ? 0 : q8.cs;
                const uint4 zero = make_uint4(0, 0, 0, 0);
                uint4 kw = zero, vw = zero;
                if (ok) {
                    if (c8.fp4) {
                        const uint32_t kc_word = *reinterpret_cast<const uint32_t*>(
                            kv_head((const uint8_t*) c8.k, stride, cell, n_kv, kvh, HD / 2) + c / 2);
                        const uint32_t vc_word = *reinterpret_cast<const uint32_t*>(
                            kv_head((const uint8_t*) c8.v, stride, cell, n_kv, kvh, HD / 2) + c / 2);
                        const uint32_t ksc = kv_head((const uint8_t*) c8.ks, stride, cell, n_kv, kvh, HD / 16)[c / 16];
                        const uint32_t vsc = kv_head((const uint8_t*) c8.vs, stride, cell, n_kv, kvh, HD / 16)[c / 16];
                        kw = kv4_decode8(kc_word, ksc);
                        vw = kv4_decode8(vc_word, vsc);
                    } else {
                        const int8_t* kp = kv_head((const int8_t*) c8.k, stride, cell, n_kv, kvh, HD) + c;
                        const int8_t* vp = kv_head((const int8_t*) c8.v, stride, cell, n_kv, kvh, HD) + c;
                        const float ks = __half2float(__ushort_as_half(
                            kv_head((const uint16_t*) c8.ks, stride, cell, n_kv, kvh, HD / 64)[c / 64]));
                        const float vs = __half2float(__ushort_as_half(
                            kv_head((const uint16_t*) c8.vs, stride, cell, n_kv, kvh, HD / 64)[c / 64]));
                        __half2 kh[4], vh[4];
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            kh[e] = __floats2half2_rn((float) kp[2 * e] * ks, (float) kp[2 * e + 1] * ks);
                            vh[e] = __floats2half2_rn((float) vp[2 * e] * vs, (float) vp[2 * e + 1] * vs);
                        }
                        kw = *reinterpret_cast<const uint4*>(kh);
                        vw = *reinterpret_cast<const uint4*>(vh);
                    }
                }
                *reinterpret_cast<uint4*>(&sm.k[r][c]) = kw;
                *reinterpret_cast<uint4*>(&sm.v[r][c]) = vw;
            }
        }
        asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        // S = Q K^T for the warp's 16 rows and the tile's 32 cells (four 8-cell tiles)
        float s[PBN / 8][4];
#pragma unroll
        for (int n = 0; n < PBN / 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
        for (int k = 0; k < HD; k += 16) {
            unsigned a0, a1, a2, a3;
            ldsm_x4(a0, a1, a2, a3, &sm.q[warp * 16 + (lane & 15)][k + (lane >> 4) * 8]);
#pragma unroll
            for (int n = 0; n < PBN / 8; n += 2) {
                unsigned b0, b1, b2, b3;
                ldsm_x4(b0, b1, b2, b3, &sm.k[n * 8 + (lane & 7) + ((lane >> 4) << 3)][k + ((lane >> 3) & 1) * 8]);
                mma16816(s[n], a0, a1, a2, a3, b0, b1);
                mma16816(s[n + 1], a0, a1, a2, a3, b2, b3);
            }
        }
        // mask and online softmax: thread holds rows ra (s[n][0..1]) and rb (s[n][2..3])
        float mx_a = m_a, mx_b = m_b;
#pragma unroll
        for (int n = 0; n < PBN / 8; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int64_t pp = c0 + n * 8 + tq * 2 + (i & 1);
                const int64_t pos = i < 2 ? pos_a : pos_b;
                const int64_t pos_abs = pos0 + pos;
                const bool vis = pp < hi_pos && pp <= pos_abs && (window <= 0 || pp > pos_abs - window);
                s[n][i] = vis ? s[n][i] * kScale : kNeg;
                if (i < 2) mx_a = fmaxf(mx_a, s[n][i]);
                else mx_b = fmaxf(mx_b, s[n][i]);
            }
        mx_a = quad_max(mx_a);
        mx_b = quad_max(mx_b);
        const float sc_a = exp2f(m_a - mx_a), sc_b = exp2f(m_b - mx_b);
        m_a = mx_a;
        m_b = mx_b;
        float ps_a = 0.0f, ps_b = 0.0f;
#pragma unroll
        for (int n = 0; n < PBN / 8; ++n) {
            s[n][0] = s[n][0] <= kNeg ? 0.0f : exp2f(s[n][0] - m_a);
            s[n][1] = s[n][1] <= kNeg ? 0.0f : exp2f(s[n][1] - m_a);
            s[n][2] = s[n][2] <= kNeg ? 0.0f : exp2f(s[n][2] - m_b);
            s[n][3] = s[n][3] <= kNeg ? 0.0f : exp2f(s[n][3] - m_b);
            ps_a += s[n][0] + s[n][1];
            ps_b += s[n][2] + s[n][3];
        }
        l_a = l_a * sc_a + ps_a;
        l_b = l_b * sc_b + ps_b;
        // O = O * scale + P V, the tile's P V summed in fp16 on the tensor cores
        unsigned pa[PBN / 16][4];
#pragma unroll
        for (int j = 0; j < PBN / 16; ++j) {
            pa[j][0] = pack_h2(s[2 * j][0], s[2 * j][1]);
            pa[j][1] = pack_h2(s[2 * j][2], s[2 * j][3]);
            pa[j][2] = pack_h2(s[2 * j + 1][0], s[2 * j + 1][1]);
            pa[j][3] = pack_h2(s[2 * j + 1][2], s[2 * j + 1][3]);
        }
#pragma unroll
        for (int n = 0; n < HD / 8; n += 2) {
            unsigned d0[2] = {0u, 0u}, d1[2] = {0u, 0u};
#pragma unroll
            for (int j = 0; j < PBN / 16; ++j) {
                unsigned b0, b1, b2, b3;
                // V rows are cells (k), columns dims (n): transposed loads give the col-major B of dims n*8.., n*8+8..
                ldsm_x4_t(b0, b1, b2, b3, &sm.v[j * 16 + (lane & 15)][n * 8 + (lane >> 4) * 8]);
                mma16816_h(d0, pa[j][0], pa[j][1], pa[j][2], pa[j][3], b0, b1);
                mma16816_h(d1, pa[j][0], pa[j][1], pa[j][2], pa[j][3], b2, b3);
            }
            const float2 e0 = __half22float2(*reinterpret_cast<const __half2*>(&d0[0]));
            const float2 e1 = __half22float2(*reinterpret_cast<const __half2*>(&d0[1]));
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d1[0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d1[1]));
            o[n][0] = fmaf(o[n][0], sc_a, e0.x); o[n][1] = fmaf(o[n][1], sc_a, e0.y);
            o[n][2] = fmaf(o[n][2], sc_b, e1.x); o[n][3] = fmaf(o[n][3], sc_b, e1.y);
            o[n + 1][0] = fmaf(o[n + 1][0], sc_a, f0.x); o[n + 1][1] = fmaf(o[n + 1][1], sc_a, f0.y);
            o[n + 1][2] = fmaf(o[n + 1][2], sc_b, f1.x); o[n + 1][3] = fmaf(o[n + 1][3], sc_b, f1.y);
        }
    }
    l_a = quad_sum(l_a);
    l_b = quad_sum(l_b);
    const float ia = l_a > 0.0f ? 1.0f / l_a : 0.0f, ib = l_b > 0.0f ? 1.0f / l_b : 0.0f;
#pragma unroll
    for (int n = 0; n < HD / 8; ++n) {
        const int col = n * 8 + tq * 2;
        if (pos_a < T) *reinterpret_cast<float2*>(out + (pos_a * n_head + head_a) * HD + col) = make_float2(o[n][0] * ia, o[n][1] * ia);
        if (pos_b < T) *reinterpret_cast<float2*>(out + (pos_b * n_head + head_b) * HD + col) = make_float2(o[n][2] * ib, o[n][3] * ib);
    }
}

}  // namespace
}  // namespace basalt::kernels
