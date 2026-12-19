// src/kernels/cuda/dense_ops.cu - see include/basalt/kernels/dense_ops.hpp.
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/kv_cells.cuh"
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"
#define GGML_COMMON_DECL_CUDA
#include "basalt/ggml/ggml_common.h"
#include "philox.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <type_traits>

#include <algorithm>
#include <cmath>

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

#include "dense_ops_common.cuh"
#include "dense_ops_rows.cuh"
#include "dense_ops_attn_prep.cuh"
#include "dense_ops_candidates.cuh"
#include "dense_ops_attn_gate.cuh"

namespace basalt::kernels {

void rms_norm_rows(const float* x, const float* w, float* out, int64_t rows, int64_t cols, float eps, void* stream,
                   int64_t ld_out) {
    if (rows <= 0) return;
    rms_norm_rows_kernel<<<(unsigned) rows, 512, 0, (cudaStream_t) stream>>>(x, w, out, cols, ld_out > 0 ? ld_out : cols, eps);
    check("rms_norm_rows");
}

void add_scaled(float* x, const float* y, const float* scale, int64_t n, void* stream) {
    if (n <= 0) return;
    launch_pdl(add_scaled_kernel, blocks_for(n), dim3(256), 0, (cudaStream_t) stream, x, y, scale, n);
    check("add_scaled");
}

void rms_norm_rows(const uint16_t* x, const float* w, float* out, int64_t rows, int64_t cols, float eps, void* stream) {
    if (rows <= 0) return;
    rms_norm_rows_bf16_kernel<<<(unsigned) rows, 512, 0, (cudaStream_t) stream>>>(reinterpret_cast<const __nv_bfloat16*>(x), w, out,
                                                                                  cols, eps);
    check("rms_norm_rows");
}
void rms_norm_rows_add_f32(const float* x, const float* w, float eps, uint16_t* out, int64_t rows, int64_t cols,
                           void* stream) {
    if (rows <= 0) return;
    rms_norm_add_f32_kernel<<<(unsigned) rows, 512, 0, (cudaStream_t) stream>>>(x, w, eps,
                                                                               reinterpret_cast<__nv_bfloat16*>(out), cols);
    check("rms_norm_rows_add_f32");
}
void rms_norm_rows_add_bf16(const uint16_t* x, const float* w, float eps, uint16_t* out, int64_t rows, int64_t cols,
                            void* stream) {
    if (rows <= 0) return;
    rms_norm_add_bf16_kernel<<<(unsigned) rows, 512, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), w, eps, reinterpret_cast<__nv_bfloat16*>(out), cols);
    check("rms_norm_rows_add_bf16");
}
void add_scaled(uint16_t* x, const float* y, const float* scale, int64_t n, void* stream) {
    if (n <= 0) return;
    launch_pdl(add_scaled_bf16_kernel, blocks_for(n), dim3(256), 0, (cudaStream_t) stream, reinterpret_cast<__nv_bfloat16*>(x), y,
               scale, n);
    check("add_scaled");
}
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_bf16_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(x, reinterpret_cast<__nv_bfloat16*>(y), n);
    check("to_bf16");
}
void to_f32(const uint16_t* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_f32_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<const __nv_bfloat16*>(x), y, n);
    check("to_f32");
}

void scale_values(float* y, const float* scale, int64_t n, void* stream) {
    if (n <= 0 || scale == nullptr) return;
    scale_values_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(y, scale, n);
    check("scale_values");
}

void swiglu_scaled(const float* g, const float* u, const float* sg, const float* su, float* h, int64_t rows,
                   int64_t width, int64_t ld_gu, void* stream) {
    if (rows <= 0) return;
    launch_pdl(swiglu_scaled_kernel, blocks_for(rows * width), dim3(256), 0, (cudaStream_t) stream, g, u, sg, su, h, rows, width,
               ld_gu);
    check("swiglu_scaled");
}

void swiglu_bf16(const float* g, const float* u, void* h, int64_t rows, int64_t width, int64_t ld_gu, void* stream) {
    if (rows <= 0) return;
    launch_pdl(swiglu_bf16_kernel, blocks_for(rows * width), dim3(256), 0, (cudaStream_t) stream, g, u, (uint16_t*) h, rows,
               width, ld_gu);
    check("swiglu_bf16");
}

void swiglu_clamped(const float* g, const float* u, float limit, float* h, int64_t rows, int64_t width, int64_t ld_gu,
                    void* stream) {
    if (rows <= 0) return;
    launch_pdl(swiglu_clamped_kernel, blocks_for(rows * width), dim3(256), 0, (cudaStream_t) stream, g, u, limit, h, rows,
               width, ld_gu);
    check("swiglu_clamped");
}

void bf16_rows_dot(const float* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K, void* stream, bool tiles) {
    if (T <= 0) return;
    if (K % 8 != 0) { basalt::log::error("basalt", "bf16_rows_dot: K %lld", (long long) K); std::exit(1); }
    if (tiles && N <= 64 && K >= 1024 && K % RT_KC == 0) {   // few outputs over a long K: a warp per 8 outputs, x staged once
        bf16_rows_dot_tiles_kernel<<<dim3((unsigned) ((T + RD_T - 1) / RD_T), (unsigned) ((N + 8 * RT_W - 1) / (8 * RT_W))), 32 * RT_W, 0,
                                     (cudaStream_t) stream>>>(x, w, y, T, N, K);
        check("bf16_rows_dot");
        return;
    }
    bf16_rows_dot_kernel<<<dim3((unsigned) ((T + RD_T - 1) / RD_T), (unsigned) ((N + RD_N - 1) / RD_N)), 32, 0,
                           (cudaStream_t) stream>>>(x, w, y, T, N, K);
    check("bf16_rows_dot");
}

void f32_rows_dot(const float* x, const float* w, float* y, int64_t T, int64_t N, int64_t K, void* stream) {
    if (T <= 0) return;
    if (K % FD_K != 0) { basalt::log::error("basalt", "f32_rows_dot: K %lld", (long long) K); std::exit(1); }
    if (K % 32 == 0 && (((uintptr_t) x | (uintptr_t) w) & 15) == 0) {
        if (T < 1024) {
            f32_rows_dot_cpasync_kernel<16, 32, 32, 3, 8, 8, 6>
                <<<dim3((unsigned) ((T + 15) / 16), (unsigned) ((N + 31) / 32)), 64, 0, (cudaStream_t) stream>>>(x, w, y, T, N, K);
        } else if (T < 3072) {
            f32_rows_dot_cpasync_kernel<32, 64, 32, 3, 8, 16, 3>
                <<<dim3((unsigned) ((T + 31) / 32), (unsigned) ((N + 63) / 64)), 128, 0, (cudaStream_t) stream>>>(x, w, y, T, N, K);
        } else {
            f32_rows_dot_cpasync_kernel<48, 64, 16, 4, 8, 16, 3>
                <<<dim3((unsigned) ((T + 47) / 48), (unsigned) ((N + 63) / 64)), 128, 0, (cudaStream_t) stream>>>(x, w, y, T, N, K);
        }
    } else {
        f32_rows_dot_kernel<<<dim3((unsigned) ((T + FD_T - 1) / FD_T), (unsigned) ((N + FD_N - 1) / FD_N)), 128, 0,
                              (cudaStream_t) stream>>>(x, w, y, T, N, K);
    }
    check("f32_rows_dot");
}

void gdn_gating_proj(const float* x, const uint16_t* w_ab, const float* dt, const float* ssm_a, float* gate, float* beta,
                     int64_t T, int64_t HV, int64_t K, void* stream) {
    if (T <= 0) return;
    if ((HV != 48 && HV != 32) || K % (32 * GP_AHEAD * GP_S) != 0) {
        basalt::log::error("basalt", "gdn_gating_proj: HV %lld K %lld", (long long) HV, (long long) K);
        std::exit(1);
    }
    const dim3 grid((unsigned) ((T + GP_TT - 1) / GP_TT), 1, GP_S);
    if (HV == 32) gdn_gating_proj_kernel<float, 32><<<grid, 128, 0, (cudaStream_t) stream>>>(x, w_ab, dt, ssm_a, gate, beta, T, K);
    else gdn_gating_proj_kernel<float, 48><<<grid, 128, 0, (cudaStream_t) stream>>>(x, w_ab, dt, ssm_a, gate, beta, T, K);
    check("gdn_gating_proj");
}
void gdn_gating_proj(const uint16_t* x, const uint16_t* w_ab, const float* dt, const float* ssm_a, float* gate, float* beta,
                     int64_t T, int64_t HV, int64_t K, void* stream) {
    if (T <= 0) return;
    if ((HV != 48 && HV != 32) || K % (32 * GP_AHEAD * GP_S) != 0) {
        basalt::log::error("basalt", "gdn_gating_proj: HV %lld K %lld", (long long) HV, (long long) K);
        std::exit(1);
    }
    const dim3 grid((unsigned) ((T + GP_TT - 1) / GP_TT), 1, GP_S);
    const auto* xb = reinterpret_cast<const __nv_bfloat16*>(x);
    if (HV == 32) gdn_gating_proj_kernel<__nv_bfloat16, 32><<<grid, 128, 0, (cudaStream_t) stream>>>(xb, w_ab, dt, ssm_a, gate, beta, T, K);
    else gdn_gating_proj_kernel<__nv_bfloat16, 48><<<grid, 128, 0, (cudaStream_t) stream>>>(xb, w_ab, dt, ssm_a, gate, beta, T, K);
    check("gdn_gating_proj");
}

}  // namespace basalt::kernels

#include "dense_ops_attn_prep_entry.cuh"
#include "dense_ops_candidates_entry.cuh"

namespace basalt::kernels {

void attn_gate(const float* attn, const float* q_full, float* out, int64_t T, int n_head, void* stream) {
    const int64_t n = T * n_head * HD;
    if (n <= 0) return;
    attn_gate_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(attn, q_full, out, n, n_head);
    check("attn_gate");
}

void attn_gate_e4m3(const float* attn, const float* q_full, int64_t T, int n_head, uint8_t* codes, float* scales, void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        basalt::log::error("basalt", "attn_gate_e4m3: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<float><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(attn, q_full, n_head, codes, scales);
    check("attn_gate_e4m3");
}
void attn_gate_e4m3(const uint16_t* attn, const uint16_t* q_full, int64_t T, int n_head, uint8_t* codes, float* scales,
                    void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        basalt::log::error("basalt", "attn_gate_e4m3: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<__nv_bfloat16, __nv_bfloat16><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(attn), reinterpret_cast<const __nv_bfloat16*>(q_full), n_head, codes, scales);
    check("attn_gate_e4m3");
}
void attn_gate_e4m3(const float* attn, const uint16_t* q_full, int64_t T, int n_head, uint8_t* codes, float* scales, void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        basalt::log::error("basalt", "attn_gate_e4m3: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<__nv_bfloat16><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        attn, reinterpret_cast<const __nv_bfloat16*>(q_full), n_head, codes, scales);
    check("attn_gate_e4m3");
}
void attn_gate_bf16(const uint16_t* attn, const uint16_t* q_full, int64_t T, int n_head, uint16_t* out, float* rowmax,
                    void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        basalt::log::error("basalt", "attn_gate_bf16: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<__nv_bfloat16, __nv_bfloat16, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(attn), reinterpret_cast<const __nv_bfloat16*>(q_full), n_head, nullptr,
        nullptr, reinterpret_cast<__nv_bfloat16*>(out), rowmax);
    check("attn_gate_bf16");
}
void attn_gate_bf16(const float* attn, const uint16_t* q_full, int64_t T, int n_head, uint16_t* out, float* rowmax,
                    void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        basalt::log::error("basalt", "attn_gate_bf16: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<__nv_bfloat16, float, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        attn, reinterpret_cast<const __nv_bfloat16*>(q_full), n_head, nullptr, nullptr,
        reinterpret_cast<__nv_bfloat16*>(out), rowmax);
    check("attn_gate_bf16");
}

// ---- the attention gate on its own projection ------------------------------------------------
void attn_gate_sep(const float* attn, const float* gate, float* out, int64_t n, void* stream) {
    if (n <= 0) return;
    attn_gate_sep_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(attn, gate, out, n);
    check("attn_gate_sep");
}
void attn_gate_sep_pack(const float* attn, const float* gate, uint16_t* out, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t n4 = n / 4;
    launch_pdl(attn_gate_sep_pack_kernel, dim3((unsigned) ((n4 + 255) / 256)), dim3(256), 0, (cudaStream_t) stream, attn, gate,
               reinterpret_cast<uint2*>(out), n4);
    check("attn_gate_sep_pack");
}
void attn_gate_sep_bf16(const float* attn, const uint16_t* gate, int64_t rows, int64_t cols, uint16_t* out, float* rowmax,
                        void* stream) {
    if (rows <= 0) return;
    attn_gate_sep_bf16_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        attn, reinterpret_cast<const __nv_bfloat16*>(gate), cols, reinterpret_cast<__nv_bfloat16*>(out), rowmax);
    check("attn_gate_sep_bf16");
}

// ---- logits: the output multiplier then the tanh softcap --------------------------------------
__global__ void logit_softcap_scale_kernel(float* __restrict__ y, int64_t n, float mult, float cap) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = y[i] * mult;
    y[i] = cap > 0.0f ? cap * tanhf(v / cap) : v;
}
void logit_softcap_scale(float* y, int64_t n, float mult, float cap, void* stream) {
    if (n <= 0) return;
    logit_softcap_scale_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(y, n, mult, cap);
    check("logit_softcap_scale");
}

// ---- NVFP4 token embedding rows ----------------------------------------------------------------
// `codes` [total_rows][H / 2] and `scales` in the tiled layout of nvfp4_planes.hpp; a row of token `tok[t]` as fp32:
// E2M1 code times its UE4M3 group scale (per 16 values) times the tensor scale.
__global__ void nvfp4_embed_rows_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                        const float* __restrict__ tensor_scale, const int32_t* __restrict__ tok, int64_t T,
                                        int64_t H, float* __restrict__ out) {
    const int64_t t = blockIdx.x;
    if (t >= T) return;
    const int64_t row = tok[t], groups = H / 16;
    const uint8_t* cr = codes + row * (H / 2);
    float* o = out + t * H;
    const float ts = *tensor_scale;
    for (int64_t g = threadIdx.x; g < groups; g += blockDim.x) {
        const float s = kv4_e4m3_value(scales[nvfp4p::scale_index(row, g, H)]) * ts;
        const uint8_t* c8 = cr + g * 8;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t b = c8[e];
            o[g * 16 + 2 * e] = kv4_e2m1_value14(b & 15u) * 16384.0f * s;
            o[g * 16 + 2 * e + 1] = kv4_e2m1_value14(b >> 4) * 16384.0f * s;
        }
    }
}
void embed_nvfp4_rows(const uint8_t* codes, const uint8_t* scales, const float* tensor_scale, const int32_t* tok,
                      int64_t T, int64_t H, float* out, void* stream) {
    if (T <= 0) return;
    if (H % 64 != 0 || H <= 0) {
        basalt::log::error("basalt", "embed_nvfp4_rows: width %lld", (long long) H);
        std::exit(1);
    }
    nvfp4_embed_rows_kernel<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(codes, scales, tensor_scale, tok, T, H, out);
    check("embed_nvfp4_rows");
}

// ---- q8_1 activations back to fp32 ------------------------------------------------------------------------------
// A projection that multiplies fp32 activations by BF16 rows needs the values the q8_1 paths multiply, not the mix's
// own fp32 output: dequantizing the blocks keeps a BF16-weight path comparable with a Q8_0 one bit for bit, at the
// cost of one pass over the rows.
__global__ void dequant_q8_1_rows_kernel(const block_q8_1* __restrict__ xq, float* __restrict__ out, long long n) {
    const long long i = (long long) blockIdx.x * (long long) blockDim.x + threadIdx.x;
    if (i >= n) return;
    const block_q8_1* b = xq + (i >> 5);
    out[i] = __half2float(b->data.d) * (float) b->qs[i & 31];
}

void dequant_q8_1_rows(const void* xq, float* out, int64_t n, void* stream) {
    if (xq == nullptr || out == nullptr || n <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    dequant_q8_1_rows_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const block_q8_1*>(xq), out, (long long) n);
    check("dequant_q8_1_rows");
}


}  // namespace basalt::kernels
