// tests/vision/muse_vision_kernels_test.cpp - Muse Glimmer's vision position resampling and video compression pool
// against host references: the 1.5 ij row/column order on a non-square patch grid (and that the old swapped order differs),
// and the 2x2 spatial average before pixel shuffle, bit for bit. Exit 77 without a GPU.
#include "vision_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::vision;

namespace {
constexpr int E = 1536;
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
void taps_of(int side, int size, int i, int& i0, int& i1, float& w0, float& w1) {
    const float src = ((float) i + 0.5f) * (float) side / (float) size - 0.5f;
    const float fl = std::floor(src);
    const int a = (int) fl;
    float a0 = std::max(1.0f - std::fabs(src - fl), 0.0f);
    float a1 = std::max(1.0f - std::fabs(src - fl - 1.0f), 0.0f);
    if (a < 0 || a >= side) a0 = 0.0f;
    if (a + 1 < 0 || a + 1 >= side) a1 = 0.0f;
    i0 = std::min(std::max(a, 0), side - 1);
    i1 = std::min(std::max(a + 1, 0), side - 1);
    w0 = a0;
    w1 = a1;
}

// One position row for original raster patch `orig` of a gx x gy grid: ij=true row=py on gy, col=px on gx (1.5);
// ij=false the old swapped helper order (row=orig/gy on gx, col=orig%gy on gy).
void host_pos(const std::vector<float>& table, int gx, int gy, int orig, bool ij, float* out) {
    int row_c, col_c, ny, nx;
    if (ij) {
        row_c = orig / gx;
        col_c = orig % gx;
        ny = gy;
        nx = gx;
    } else {
        row_c = orig / gy;
        col_c = orig % gy;
        ny = gx;
        nx = gy;
    }
    int y0, y1, x0, x1;
    float wy0, wy1, wx0, wx1;
    taps_of(32, ny, row_c, y0, y1, wy0, wy1);
    taps_of(32, nx, col_c, x0, x1, wx0, wx1);
    const float w00 = wy0 * wx0, w01 = wy0 * wx1, w10 = wy1 * wx0, w11 = wy1 * wx1;
    for (int c = 0; c < E; ++c)
        out[c] = table[((size_t) y0 * 32 + x0) * E + c] * w00 + table[((size_t) y0 * 32 + x1) * E + c] * w01 +
                 table[((size_t) y1 * 32 + x0) * E + c] * w10 + table[((size_t) y1 * 32 + x1) * E + c] * w11;
}
}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    std::mt19937 rng(17);
    std::normal_distribution<float> nd;
    // --- position embedding on a non-square grid, with a window-order permutation of the patch rows
    {
        const int gx = 8, gy = 4, n = gx * gy;
        std::vector<float> table((size_t) 32 * 32 * E);
        for (auto& v : table) v = nd(rng);
        std::vector<float> x ((size_t) n * E, 0.25f), want_ij((size_t) n * E), want_old((size_t) n * E);
        std::vector<int32_t> idx(n);
        for (int i = 0; i < n; ++i) idx[(size_t) i] = i;
        // a deterministic permutation (window order): rows of x are window rows, idx[w] is the original raster patch
        for (int i = n - 1; i > 0; --i) std::swap(idx[(size_t) i], idx[(size_t) (rng() % (i + 1))]);
        std::vector<float> row_ij(E), row_old(E);
        for (int w = 0; w < n; ++w) {
            host_pos(table, gx, gy, idx[(size_t) w], true, row_ij.data());
            host_pos(table, gx, gy, idx[(size_t) w], false, row_old.data());
            for (int c = 0; c < E; ++c) {
                want_ij[(size_t) w * E + c] = x[(size_t) w * E + c] + row_ij[(size_t) c];
                want_old[(size_t) w * E + c] = x[(size_t) w * E + c] + row_old[(size_t) c];
            }
        }
        float *dx = nullptr, *dp = nullptr, *dx_old = nullptr;
        int32_t* didx = nullptr;
        cudaMalloc(&dx, x.size() * 4); cudaMalloc(&dx_old, x.size() * 4);
        cudaMalloc(&dp, table.size() * 4); cudaMalloc(&didx, idx.size() * 4);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dx_old, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dp, table.data(), table.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(didx, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice);
        launch_muse_embed(dx, dp, n, gx, gy, didx, true, nullptr);
        launch_muse_embed(dx_old, dp, n, gx, gy, didx, false, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> got((size_t) n * E), got_old((size_t) n * E);
        cudaMemcpy(got.data(), dx, got.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(got_old.data(), dx_old, got_old.size() * 4, cudaMemcpyDeviceToHost);
        double err = 0, diff_old = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            err = std::max(err, std::fabs((double) got[i] - want_ij[i]));
            diff_old = std::max(diff_old, std::fabs((double) got[i] - want_old[i]));
        }
        std::printf("muse_embed ij 8x4: max abs %.3g\n", err);
        check(err < 2e-4, "ij position resampling matches the 1.5 row/column formula on a non-square grid");
        check(diff_old > 0.1, "the swapped 1.0 formula differs on a non-square grid");
        cudaFree(dx); cudaFree(dx_old); cudaFree(dp); cudaFree(didx);
    }
    // --- 2x2 spatial pool (video compression ratio 4): non-square grid, bitwise BF16 average
    {
        const int gx = 8, gy = 4, pool = 2, n = gx * gy, nout = (gx / pool) * (gy / pool);
        std::vector<float> in_f((size_t) n * E);
        for (auto& v : in_f) v = 1.5f * nd(rng);
        std::vector<uint16_t> in((size_t) n * E), want((size_t) nout * E), got((size_t) nout * E);
        for (size_t i = 0; i < in.size(); ++i) { in[i] = f32_to_bf16(in_f[i]); in_f[i] = bf16_to_f32(in[i]); }
        const int gxo = gx / pool;
        for (int r = 0; r < nout; ++r) {
            const int by = r / gxo, bx = r % gxo;
            for (int c = 0; c < E; ++c) {
                float s = 0.0f;
                for (int dy = 0; dy < pool; ++dy)
                    for (int dx = 0; dx < pool; ++dx)
                        s += in_f[(size_t) ((by * pool + dy) * gx + bx * pool + dx) * E + c];
                want[(size_t) r * E + c] = f32_to_bf16(s / (float) (pool * pool));
            }
        }
        uint16_t *din = nullptr, *dout = nullptr;
        cudaMalloc(&din, in.size() * 2); cudaMalloc(&dout, got.size() * 2);
        cudaMemcpy(din, in.data(), in.size() * 2, cudaMemcpyHostToDevice);
        launch_muse_pool(reinterpret_cast<const __nv_bfloat16*>(din), reinterpret_cast<__nv_bfloat16*>(dout), gx, gy, pool, nout,
                         nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(got.data(), dout, got.size() * 2, cudaMemcpyDeviceToHost);
        const bool same = std::memcmp(got.data(), want.data(), want.size() * 2) == 0;
        check(same, "2x2 pool of an 8x4 grid is bitwise the host BF16 average on the compressed 4x2 grid");
        cudaFree(din); cudaFree(dout);
    }
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
