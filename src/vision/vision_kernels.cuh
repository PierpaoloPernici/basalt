// src/vision/vision_kernels.cuh - the encoder's device kernels (launchers on a stream).
//
// Activations: x is the fp32 residual stream [n][width]; `act` is bf16, the input of the next product; `g` is the fp32
// output of a product.  q, k, v are fp16 [16 heads][n][padded head width]: [n][80] with columns 72..79 zero for the
// 72-wide heads, [n][64] for the 64-wide ones.
#pragma once

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::vision {

/// x[t] += patch bias + bilinear position embedding (48x48 table) for the patch at merge-order row t.
void launch_embed_finish(float* x, const float* bias, const float* pos_table, int n, int gx, int gy, cudaStream_t s);
/// tab[t][j] = (cos, sin) of the rotation of pair j (0..35) for merge-order row t.
void launch_rope_table(float* tab, int n, int gx, cudaStream_t s);
/// y[t] = (x[t] - mean) / sqrt(var + eps) * w + b, as bf16; rows of `cols` (1152 or 1024).
void launch_layernorm(const float* x, const float* w, const float* b, __nv_bfloat16* y, int n, int cols, float eps,
                      cudaStream_t s);
/// g [n][3456] + bias, rotary on q and k, split into the fp16 head-major q, k, v.
void launch_qkv_epilogue(const float* g, const float* bias, const float* rope, __half* q, __half* k, __half* v, int n,
                         cudaStream_t s);
/// Full attention of the queries [q_begin, q_end) over all n tokens, 16 heads of `head_dim` (72 or 64): out
/// [q_end - q_begin][16 * head_dim] bf16 (head h at columns h * head_dim).
void launch_attention(const __half* q, const __half* k, const __half* v, __nv_bfloat16* out, int n, int q_begin, int q_end,
                      int head_dim, float scale_log2, cudaStream_t s);
/// x[t][c] += g[t][c] + bias[c]
void launch_bias_residual(float* x, const float* g, const float* bias, int n, int cols, cudaStream_t s);
/// y[t][c] = bf16(gelu(g[t][c] + bias[c]))
void launch_bias_gelu(const float* g, const float* bias, __nv_bfloat16* y, int n, int cols, cudaStream_t s);
/// y[t][c] = g[t][c] + bias[c]
void launch_bias_copy(const float* g, const float* bias, float* y, int n, int cols, cudaStream_t s);

// The SigLIP2-derived ViT (SigLIP2-derived: a learned position table, no rotation, an RMS norm and an erf-GELU projector).
/// x[t] += patch bias + the position table (table_edge x table_edge entries of 1152) bilinearly resampled to the gx x gy
/// grid with the reference's scale factor (size + 0.1) / table_edge, for the patch at merge-order row t.
void launch_embed_finish_interp(float* x, const float* bias, const float* pos_table, int n, int gx, int gy, int table_edge,
                                cudaStream_t s);
/// g [n][3456] + bias split into the fp16 head-major q, k, v (no rotation).
void launch_qkv_plain(const float* g, const float* bias, __half* q, __half* k, __half* v, int n, cudaStream_t s);
/// y[t] = x[t] / sqrt(mean(x[t]^2) + eps) * w, as bf16; rows of 1152.
void launch_rmsnorm(const float* x, const float* w, __nv_bfloat16* y, int n, float eps, cudaStream_t s);
/// y[t][c] = bf16(gelu_erf(g[t][c] + bias[c]))
void launch_bias_gelu_erf(const float* g, const float* bias, __nv_bfloat16* y, int n, int cols, cudaStream_t s);
/// The m merged rows g[m][cols] + bias as lines of `ow` rows, each followed by `newline`: y[m + m / ow][cols].
void launch_bias_copy_lines(const float* g, const float* bias, const float* newline, float* y, int m, int cols, int ow,
                            cudaStream_t s);

// The ViT with a class token: 20-pixel patches of a picture on whole 40-pixel cells, a learned
// position table resampled per grid, a class token in front, 2D rotary positions on interleaved pairs, layer scale.
/// The picture's per-channel normalisation as the reference makes its bf16 pixels: CLIP-normalised and rounded to bf16,
/// x = bf16((v / 255 - clip_mean) / clip_std), then back to the 0-1 scale with the bf16 CLIP mean and std and normalised
/// again, v' = bf16((x bf16(clip_std) + bf16(clip_mean) - mean) / std). One affine step from v cannot give its roundings.
struct PixelNorm {
    float clip_mean[3], clip_std[3];   // the processor's CLIP mean and std, 0-1 scale
    float mean[3], std[3];             // the encoder's own, 0-1 scale
};
/// rows[r] (bf16 [count][3 * patch * patch]: channel, row, column) for the patches r0 .. r0 + count of a gx-wide grid in merge
/// order, from the w x h picture `rgb` (interleaved u8) at the canvas' top left; a pixel past it is -1 before normalising.
void launch_patch_rows(const uint8_t* rgb, int w, int h, int gx, int patch, PixelNorm norm, __nv_bfloat16* rows, int r0,
                       int count, cudaStream_t s);
/// x[0] = cls; x[1 + t] += the position table (edge x edge rows of `cols`) resampled bilinearly to the gx x gy grid
/// (align_corners false, taps clamped) for the patch at merge-order row t (0 <= t < gx * gy).
void launch_embed_cls(float* x, const float* cls, const float* pos_table, int gx, int gy, int edge, int cols, cudaStream_t s);
/// x[t] = (x[t] - mean) / sqrt(var + eps) * w + b in place; rows of 1024.
void launch_layernorm_inplace(float* x, const float* w, const float* b, int n, float eps, cudaStream_t s);
/// tab[t][j] = (cos, sin) for row t of the sequence (the class token, then the patches in merge order) and pair j of 32:
/// pairs 0..15 turn by the patch's column + 1, pairs 16..31 by its row + 1, each pair j by 10000^(-(j % 16) / 16); the class
/// token sits at (0, 0).
void launch_rope_axial(float* tab, int n, int gx, cudaStream_t s);
/// g [count][3072] (rows r0 .. r0 + count of the sequence) + bias, the interleaved pairs of q and k turned by `rope`, into the
/// fp16 head-major q, k, v of 16 heads x 64 for a sequence of n rows.
void launch_qkv_axial(const float* g, const float* bias, const float* rope, __half* q, __half* k, __half* v, int n, int r0,
                      int count, cudaStream_t s);
/// x[t][c] += scale[c] * (g[t][c] + bias[c])
void launch_bias_scale_residual(float* x, const float* g, const float* bias, const float* scale, int n, int cols, cudaStream_t s);
/// y[i] = bf16(x[i]) for i < count
void launch_to_bf16(const float* x, __nv_bfloat16* y, size_t count, cudaStream_t s);

// The pooled tower: 16-pixel patches of a picture on whole cells of k x k patches, the sequence in pool order (the cells in
// raster order, a cell's k * k patches in raster order inside it), separate column and row position tables, RMS norms around
// attention and the gated MLP, q and k normed per head and turned by 2D rotary positions (NeoX halves), v normed without a
// weight, unscaled scores, and each cell's patches averaged into one row.
/// rows[t] (bf16 [n][3 * 16 * 16]: channel, row, column) for the n patches of the picture `rgb` (interleaved u8, w = gx * 16
/// pixels wide) in pool order of k x k cells: bf16(2 (v / 255 - 0.5)).
void launch_pool_patch_rows(const uint8_t* rgb, int w, int gx, int k, __nv_bfloat16* rows, int n, cudaStream_t s);
/// x[t] += col_table[px] + row_table[py] for the patch at pool-order row t: `tables` holds the column table, then the row
/// table, `size` rows of 1152 each.
void launch_pool_embed(float* x, const float* tables, int n, int gx, int k, int size, cudaStream_t s);
/// tab[t][j] = (cos, sin) for pool-order row t and pair j of 36: pairs 0..17 turn by the patch's column, pairs 18..35 by its
/// row, pair j by theta^(-2 (j % 18) / 36).
void launch_rope_pool(float* tab, int n, int gx, int k, float theta, cudaStream_t s);
/// g [n][3456] (q, k, v of 16 heads of 72) into the fp16 head-major q, k, v: each head of q and k RMS-normed with its weight
/// (`q_norm`, `k_norm`, 72 each) and turned by `rope` (within each half of 36 dims, dim i with dim i + 18), each head of v
/// RMS-normed without one.
void launch_qkv_normed(const float* g, const float* q_norm, const float* k_norm, const float* rope, __half* q, __half* k,
                       __half* v, int n, float eps, cudaStream_t s);
/// x[t] += rms(g[t]) * w; rows of 1152.
void launch_norm_residual(float* x, const float* g, const float* w, int n, float eps, cudaStream_t s);
/// y[t][c] = bf16(gelu_tanh(g[t][c]) * g[t][f + c]) for c < f: the gate's and the up product's outputs side by side in g [n][2f].
void launch_gelu_gate(const float* g, __nv_bfloat16* y, int n, int f, cudaStream_t s);
/// y[i] = bf16(rms(((mean of rows i k^2 .. i k^2 + k^2 - 1 of x) sqrt(1152) - bias) * scale)): each cell's patches pooled,
/// scaled, standardised and RMS-normed without a weight; m rows of 1152.
void launch_pool_finish(const float* x, const float* bias, const float* scale, __nv_bfloat16* y, int m, int k, float eps,
                        cudaStream_t s);

// The Muse Glimmer vision tower (muse_glimmerv): 14-pixel patches, two temporal taps (a still repeats its one frame),
// 1536 wide, 16 heads of 96, window attention over 32 x 32 patches, axial 2D RoPE on the halves, bilinear 32 x 32
// position table with zero padding, 2x2 pixel shuffle into a 2-layer erf-GELU adapter and a weightless RMS norm.
/// rows[w] (bf16 [n][2 * 3 * 14 * 14], temporal then channel, row, column) for the window-order row w whose original
/// raster patch is `idx[w]` (py * gx + px), from the w-pixel-wide picture `rgb`; both temporal taps are the still frame.
void launch_muse_patch_rows(const uint8_t* rgb, int w, int gx, int gy, int patch, const int32_t* idx, __nv_bfloat16* rows,
                            int r0, int count, cudaStream_t s);
/// rows[w] (bf16) for window-order row w = r0 + blockIdx.x from the pre-normalised float patch rows [n][1176] in raster
/// order `src` (idx[w] selects the source row).
void launch_muse_patch_rows_f32(const float* src, const int32_t* idx, __nv_bfloat16* rows, int r0, int count, cudaStream_t s);
/// x[w] += the 32 x 32 position table bilinearly resampled (align_corners false, zero padding) at the reference's
/// coordinate on the gx x gy grid: use_ij = true samples (row, col) = (idx row, idx column) directly (1.5), false
/// swaps the axes (1.0); n rows of 1536.
void launch_muse_embed(float* x, const float* pos_table, int n, int gx, int gy, const int32_t* idx, bool use_ij, cudaStream_t s);
/// Averages pool x pool spatial blocks of bf16 rows [n][1536] (raster order, gx by gy patches) into bf16 rows
/// [n / (pool * pool)][1536].
void launch_muse_pool(const __nv_bfloat16* in, __nv_bfloat16* out, int gx, int gy, int pool, int count, cudaStream_t s);
/// tab[w][d] = (cos, sin) for window-order row w and rotated half-pair d (0..47): d < 24 the patch's column + 1,
/// d >= 24 its row + 1, each by 10000^(-(d % 24) / 24); n rows.
void launch_muse_rope(float* tab, int n, int gx, const int32_t* idx, cudaStream_t s);
/// g[c][3 * 1536] + bias, RoPE on the halves (dim d with d + 48), into fp16 head-major q, k, v [16][n][96] at rows
/// r0 .. r0 + count.
void launch_muse_qkv(const float* g, const float* bias, const float* rope, __half* q, __half* k, __half* v, int n, int r0,
                     int count, cudaStream_t s);
/// Non-causal full attention of queries [q_start, q_end) over keys [q_start, q_end) (one segment), 16 heads of 96;
/// out [n][1536] bf16 at the absolute query rows.
void launch_muse_attention(const __half* q, const __half* k, const __half* v, __nv_bfloat16* out, int n, int q_start,
                           int q_end, float scale_log2, cudaStream_t s);
/// Reverse the window order: out[idx[w]] = x[w], rows of 1536.
void launch_muse_scatter(const float* x, float* out, const int32_t* idx, int n, int cols, cudaStream_t s);
/// y = bf16(gelu_erf(x)) for count values.
void launch_gelu_erf(const float* x, __nv_bfloat16* y, size_t count, cudaStream_t s);
/// y[i] = float(x[i]) for count bf16 values.
void launch_bf16_to_f32(const __nv_bfloat16* x, float* y, size_t count, cudaStream_t s);
/// Pixel shuffle 2x2 for merged rows r0 .. r0 + count: rows[r][e * 4 + q] = hidden[((2*by+dy)*gw + 2*bx+dx)][e] with
/// r = by * (gw / 2) + bx and q = dy * 2 + dx; hidden rows [gh * gw][1536] bf16 -> rows [count][6144] bf16.
void launch_muse_pixel_shuffle(const __nv_bfloat16* hidden, __nv_bfloat16* rows, int gx, int gy, int r0, int count,
                               cudaStream_t s);
/// Weightless RMS norm of each row of x [n][cols] with eps, the input rounded to bf16 first as the reference's
/// projection output is; y float.
void launch_muse_perception_norm(const float* x, float* y, int n, int cols, float eps, cudaStream_t s);

}  // namespace basalt::vision
