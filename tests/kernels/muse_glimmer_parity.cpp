// tests/kernels/muse_glimmer_parity.cpp - the muse_glimmer kernel geometry and operations against a CPU reference in double
// precision: attention heads 128 wide over 32 query and 2 KV heads, RoPE over the whole head and NoPE layers, the sliding
// window (2048) on both the decode and the prompt fp16 paths, the attention gate on its own projection, the logits'
// output multiplier and tanh softcap, the weightless RMS norm and the NVFP4 embedding rows.
// Exit 77 without a GPU. Prints max absolute and relative errors and one microbench line per kernel.
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::kernels;

namespace {

constexpr int NH = 32, NKV = 2, HD = 128, WINDOW = 2048;
constexpr double kPi = 3.14159265358979323846;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
template <class T> T* dev(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    return (T*) p;
}
template <class T> void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); }
template <class T> void down(const T* d, std::vector<T>& h) { ck(cudaMemcpy(h.data(), d, h.size() * sizeof(T), cudaMemcpyDeviceToHost), "down"); }
float h2f(uint16_t h) { return basalt::kernels::f32_from_f16(h); }
float inv_freq_of(float theta, int pair, int hd) { return (float) std::pow((double) theta, -2.0 * pair / hd); }
float bf16_bits_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

struct Err {
    double abs = 0, rel = 0;
    void add(double got, double want) {
        abs = std::max(abs, std::fabs(got - want));
        rel = std::max(rel, std::fabs(got - want) / std::max(std::fabs(want), 1e-2));
    }
};

// out[h][d] = softmax over the row's visible cells of (q . k) / sqrt(HD) times v
void ref_attn(const float* q, const std::vector<uint16_t>& kc, const std::vector<uint16_t>& vc, int64_t pos0, int T,
              int64_t window, double* out) {
    for (int t = 0; t < T; ++t) {
        const int64_t p = pos0 + t, lo = window > 0 ? std::max<int64_t>(0, p - window + 1) : 0;
        for (int h = 0; h < NH; ++h) {
            const int kvh = h / (NH / NKV);
            const int64_t n = p - lo + 1;
            std::vector<double> s((size_t) n);
            double mx = -1e300;
            for (int64_t i = 0; i < n; ++i) {
                const int64_t c = lo + i;
                double d = 0;
                for (int j = 0; j < HD; ++j)
                    d += (double) q[((size_t) t * NH + h) * HD + j] * h2f(kc[(c * NKV + kvh) * HD + j]);
                s[(size_t) i] = d / std::sqrt((double) HD);
                mx = std::max(mx, s[(size_t) i]);
            }
            double l = 0;
            for (auto& x : s) { x = std::exp(x - mx); l += x; }
            for (int j = 0; j < HD; ++j) {
                double a = 0;
                for (int64_t i = 0; i < n; ++i) a += s[(size_t) i] * h2f(vc[((lo + i) * NKV + kvh) * HD + j]);
                out[((size_t) t * NH + h) * HD + j] = a / l;
            }
        }
    }
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    int fails = 0;

    // ---- attn_qk_prepare at head width 128: partial-none rope over the whole head, and a NoPE layer (rot 0)
    {
        const int T = 4;
        std::vector<float> qf((size_t) T * NH * HD), k((size_t) T * NKV * HD), v(k.size()), qn(HD, 3.87f), kn(HD, 1.0f);
        for (auto& x : qf) x = nd(rng);
        for (auto& x : k) x = nd(rng);
        for (auto& x : v) x = nd(rng);
        std::vector<int32_t> pos((size_t) T * 3);
        for (int t = 0; t < T; ++t) pos[(size_t) t * 3] = pos[(size_t) t * 3 + 1] = pos[(size_t) t * 3 + 2] = 100 + t * 7;
        for (const bool rope_on : {true, false}) {
            RopeSpec rope;
            rope.rot = rope_on ? HD : 0;
            rope.theta = 500000.0f;
            std::vector<float> inv(HD / 2);
            for (int i = 0; i < HD / 2 && rope_on; ++i) inv[(size_t) i] = (float) std::pow(500000.0, -2.0 * i / HD);
            std::vector<float> qo((size_t) T * NH * HD);
            std::vector<uint16_t> kc((size_t) 512 * NKV * HD, 0), vc(kc.size(), 0);
            float *dqf = dev<float>(qf.size()), *dk = dev<float>(k.size()), *dv = dev<float>(v.size());
            float *dqn = dev<float>(qn.size()), *dkn = dev<float>(kn.size()), *dqo = dev<float>(qo.size());
            int32_t* dpos = dev<int32_t>(pos.size());
            uint16_t *dkc = dev<uint16_t>(kc.size()), *dvc = dev<uint16_t>(vc.size());
            up(dqf, qf); up(dk, k); up(dv, v); up(dqn, qn); up(dkn, kn); up(dpos, pos);
            ck(cudaMemset(dkc, 0, kc.size() * 2), "memset");
            attn_qk_prepare(dqf, dk, dv, dqn, dkn, 1e-5f, rope, dpos, T, NH, NKV, dqo, dkc, dvc, 100, nullptr, HD, false, 0, nullptr);
            ck(cudaDeviceSynchronize(), "sync");
            down(dqo, qo); down(dkc, kc); down(dvc, vc);
            Err eq, ek, ev;
            for (int t = 0; t < T; ++t) {
                const int p = 100 + t * 7;
                for (int h = 0; h < NH; ++h) {
                    const float* src = &qf[((size_t) t * NH + h) * HD];
                    double ss = 0;
                    for (int j = 0; j < HD; ++j) ss += (double) src[j] * src[j];
                    const double inv = 1.0 / std::sqrt(ss / HD + 1e-5);
                    std::vector<double> want(HD);
                    for (int j = 0; j < HD; ++j) want[(size_t) j] = (double) src[j] * inv * 3.87;
                    if (rope_on) {
                        std::vector<double> ro(HD);
                        for (int j = 0; j < HD; ++j) {
                            const int pair = j < HD / 2 ? j : j - HD / 2;
                            const double ang = (double) p * inv_freq_of(rope.theta, pair, HD);
                            const double cs = std::cos(ang), sn = std::sin(ang);
                            ro[(size_t) j] = j < HD / 2 ? want[(size_t) j] * cs - want[(size_t) (j + HD / 2)] * sn
                                                        : want[(size_t) j] * cs + want[(size_t) (j - HD / 2)] * sn;
                        }
                        want = ro;
                    }
                    for (int j = 0; j < HD; ++j) eq.add(qo[((size_t) t * NH + h) * HD + j], want[(size_t) j]);
                }
                for (int h = 0; h < NKV; ++h) {
                    const float* src = &k[((size_t) t * NKV + h) * HD];
                    double ss = 0;
                    for (int j = 0; j < HD; ++j) ss += (double) src[j] * src[j];
                    const double inv = 1.0 / std::sqrt(ss / HD + 1e-5);
                    std::vector<double> want(HD);
                    for (int j = 0; j < HD; ++j) want[(size_t) j] = (double) src[j] * inv;
                    if (rope_on) {
                        std::vector<double> ro(HD);
                        for (int j = 0; j < HD; ++j) {
                            const int pair = j < HD / 2 ? j : j - HD / 2;
                            const double ang = (double) p * inv_freq_of(rope.theta, pair, HD);
                            const double cs = std::cos(ang), sn = std::sin(ang);
                            ro[(size_t) j] = j < HD / 2 ? want[(size_t) j] * cs - want[(size_t) (j + HD / 2)] * sn
                                                        : want[(size_t) j] * cs + want[(size_t) (j - HD / 2)] * sn;
                        }
                        want = ro;
                    }
                    const int64_t cell = 100 + t;
                    for (int j = 0; j < HD; ++j) {
                        ek.add(h2f(kc[(cell * NKV + h) * HD + j]), want[(size_t) j]);
                        ev.add(h2f(vc[(cell * NKV + h) * HD + j]), (double) v[((size_t) t * NKV + h) * HD + j]);
                    }
                }
            }
            const bool ok = eq.abs < 2e-3 && ek.abs < 2e-2 && ev.abs < 2e-3;
            std::printf("muse_glimmer prepare hd128 %s: q abs %.3g rel %.3g, k abs %.3g, v abs %.3g -> %s\n",
                        rope_on ? "rope" : "nope", eq.abs, eq.rel, ek.abs, ev.abs, ok ? "ok" : "FAILED");
            if (!ok) ++fails;
            cudaFree(dqf); cudaFree(dk); cudaFree(dv); cudaFree(dqn); cudaFree(dkn); cudaFree(dqo); cudaFree(dpos); cudaFree(dkc);
            cudaFree(dvc);
        }
    }

    // ---- decode and prompt attention: head width 128, sliding window 2048 at positions past the window
    for (const int64_t window : {int64_t(0), int64_t(WINDOW)}) {
        const int64_t cells = 4096;
        const int T = 3;
        const int64_t pos0 = 3000;
        std::vector<float> q((size_t) T * NH * HD);
        for (auto& x : q) x = 0.1f * nd(rng);
        std::vector<uint16_t> kc((size_t) cells * NKV * HD), vc(kc.size());
        for (auto& x : kc) x = basalt::kernels::f16_from_f32(0.2f * nd(rng));
        for (auto& x : vc) x = basalt::kernels::f16_from_f32(0.2f * nd(rng));
        std::vector<double> want((size_t) T * NH * HD);
        ref_attn(q.data(), kc, vc, pos0, T, window, want.data());

        // decode window
        {
            float *dq = dev<float>(q.size()), *dout = dev<float>(q.size()), *dscr = dev<float>(gqa_decode_scratch_floats(cells, T, NH, HD));
            uint16_t *dkc = dev<uint16_t>(kc.size()), *dvc = dev<uint16_t>(vc.size());
            up(dq, q); up(dkc, kc); up(dvc, vc);
            std::vector<float> out(q.size());
            gqa_decode_attn(dq, dkc, dvc, NH, NKV, pos0, T, dscr, cells, dout, nullptr, nullptr, KvInt8{}, nullptr, nullptr, KvFar{},
                            nullptr, HD, window);
            ck(cudaDeviceSynchronize(), "sync");
            down(dout, out);
            Err e;
            for (size_t i = 0; i < out.size(); ++i) e.add(out[i], want[i]);
            // a single row at the same position is bitwise the same
            std::vector<float> one((size_t) NH * HD);
            float* dout1 = dev<float>((size_t) NH * HD);
            gqa_decode_attn(dq + (size_t) 2 * NH * HD, dkc, dvc, NH, NKV, pos0 + 2, 1, dscr, cells, dout1, nullptr, nullptr, KvInt8{},
                            nullptr, nullptr, KvFar{}, nullptr, HD, window);
            ck(cudaDeviceSynchronize(), "sync");
            down(dout1, one);
            bool same = true;
            for (size_t i = 0; i < one.size(); ++i) same = same && one[i] == out[(size_t) 2 * NH * HD + i];
            const bool ok = e.abs < 5e-3 && same;
            std::printf("muse_glimmer decode hd128 window %lld: abs %.3g rel %.3g, row bitwise %s -> %s\n", (long long) window,
                        e.abs, e.rel, same ? "same" : "DIFFERS", ok ? "ok" : "FAILED");
            if (!ok) ++fails;
            // microbench: one row over `cells` cells (K and V moved: cells * n_kv * hd * 2 * 2 bytes)
            const int iters = 50;
            cudaDeviceSynchronize();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i)
                gqa_decode_attn(dq, dkc, dvc, NH, NKV, pos0, 1, dscr, cells, dout, nullptr, nullptr, KvInt8{}, nullptr, nullptr,
                                KvFar{}, nullptr, HD, window);
            ck(cudaDeviceSynchronize(), "sync");
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
            const double bytes = (window > 0 ? std::min<int64_t>(cells, window) : cells) * NKV * HD * 4.0;
            std::printf("muse_glimmer decode bench window %lld: %.2f us/call, %.1f GB/s\n", (long long) window, us, bytes / us / 1e3);
            cudaFree(dq); cudaFree(dout); cudaFree(dscr); cudaFree(dkc); cudaFree(dvc); cudaFree(dout1);
        }
        // prompt chunk over the same cells
        {
            const int64_t pt = 512, ppos = pos0;
            std::vector<float> pq((size_t) pt * NH * HD);
            for (auto& x : pq) x = 0.1f * nd(rng);
            std::vector<uint16_t> kc2 = kc, vc2 = vc;
            for (size_t i = 0; i < kc2.size(); ++i) kc2[i] = kc[i];
            std::vector<double> pwant((size_t) pt * NH * HD);
            ref_attn(pq.data(), kc2, vc2, ppos, (int) 4, window, pwant.data());   // first rows only (the prompt kernel reads cells <= pos)
            float *dpq = dev<float>(pq.size()), *dpout = dev<float>(pq.size());
            uint16_t *dkc = dev<uint16_t>(kc2.size()), *dvc = dev<uint16_t>(vc2.size());
            up(dpq, pq); up(dkc, kc2); up(dvc, vc2);
            std::vector<float> out(pq.size());
            gqa_prompt_attn(dpq, dkc, dvc, NH, NKV, ppos, pt, dpout, nullptr, KvInt8{}, nullptr, 0, KvFar{}, HD, window);
            ck(cudaDeviceSynchronize(), "sync");
            down(dpout, out);
            Err e;
            for (size_t i = 0; i < (size_t) 4 * NH * HD; ++i) e.add(out[i], pwant[i]);
            const bool ok = e.abs < 5e-3;
            std::printf("muse_glimmer prompt hd128 window %lld: abs %.3g rel %.3g -> %s\n", (long long) window, e.abs, e.rel,
                        ok ? "ok" : "FAILED");
            if (!ok) ++fails;
            const int iters = 10;
            cudaDeviceSynchronize();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i)
                gqa_prompt_attn(dpq, dkc, dvc, NH, NKV, ppos, pt, dpout, nullptr, KvInt8{}, nullptr, 0, KvFar{}, HD, window);
            ck(cudaDeviceSynchronize(), "sync");
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
            std::printf("muse_glimmer prompt bench hd128 window %lld: %.1f us/call (T=512)\n", (long long) window, us);
            cudaFree(dpq); cudaFree(dpout); cudaFree(dkc); cudaFree(dvc);
        }
    }

    // ---- a ring cache: prompt and decode rows past the ring capacity with the sliding window
    {
        const int64_t cap = 512, win = 256, ppos = 700, pt = 32;
        const int64_t lo = std::max<int64_t>(0, ppos - win + 1);
        const int64_t hi = ppos + pt;
        std::vector<uint16_t> ring_k((size_t) cap * NKV * HD), ring_v(ring_k.size());
        for (auto& x : ring_k) x = basalt::kernels::f16_from_f32(0.2f * nd(rng));
        for (auto& x : ring_v) x = basalt::kernels::f16_from_f32(0.2f * nd(rng));
        std::vector<uint16_t> lin_k((size_t) (hi - lo) * NKV * HD), lin_v(lin_k.size());
        for (int64_t p = lo; p < hi; ++p) {
            const int64_t slot = p % cap, li = p - lo;
            std::copy_n(&ring_k[(size_t) slot * NKV * HD], NKV * HD, &lin_k[(size_t) li * NKV * HD]);
            std::copy_n(&ring_v[(size_t) slot * NKV * HD], NKV * HD, &lin_v[(size_t) li * NKV * HD]);
        }
        std::vector<float> q((size_t) pt * NH * HD);
        for (auto& x : q) x = 0.1f * nd(rng);
        std::vector<double> want((size_t) pt * NH * HD);
        ref_attn(q.data(), lin_k, lin_v, ppos - lo, pt, win, want.data());
        float *dq = dev<float>(q.size()), *dout = dev<float>(q.size()), *dscr = dev<float>(gqa_decode_scratch_floats(cap, 8, NH, HD));
        uint16_t *dk = dev<uint16_t>(ring_k.size()), *dv = dev<uint16_t>(ring_v.size());
        up(dq, q); up(dk, ring_k); up(dv, ring_v);
        gqa_prompt_attn(dq, dk, dv, NH, NKV, ppos, pt, dout, nullptr, KvInt8{}, nullptr, 0, KvFar{}, HD, win, cap);
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<float> out(q.size());
        down(dout, out);
        Err ep;
        for (size_t i = 0; i < out.size(); ++i) ep.add(out[i], want[i]);
        const bool pok = ep.abs < 5e-3;
        std::printf("muse_glimmer prompt ring cap 512 window 256: abs %.3g rel %.3g -> %s\n", ep.abs, ep.rel, pok ? "ok" : "FAILED");
        if (!pok) ++fails;
        // decode three rows past cap: single-row outputs are the prompt rows' (same K/V, position, window)
        float* dout_d = dev<float>((size_t) 8 * NH * HD);
        gqa_decode_attn(dq, dk, dv, NH, NKV, ppos, 8, dscr, cap, dout_d, nullptr, nullptr, KvInt8{}, nullptr, nullptr, KvFar{},
                        nullptr, HD, win);
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<float> dec((size_t) 8 * NH * HD);
        down(dout_d, dec);
        Err ed;
        for (size_t i = 0; i < dec.size(); ++i) ed.add(dec[i], want[i]);
        const bool dok = ed.abs < 5e-3;
        std::printf("muse_glimmer decode ring cap 512 window 256: abs %.3g rel %.3g -> %s\n", ed.abs, ed.rel, dok ? "ok" : "FAILED");
        if (!dok) ++fails;
        cudaFree(dq); cudaFree(dout); cudaFree(dscr); cudaFree(dk); cudaFree(dv); cudaFree(dout_d);
    }

    // ---- the attention gate on its own projection, the logits' scale and softcap, the weightless norm
    {
        const int64_t n = NH * HD * 3;
        std::vector<float> a((size_t) n), g((size_t) n), o((size_t) n);
        for (auto& x : a) x = nd(rng);
        for (auto& x : g) x = nd(rng);
        float *da = dev<float>(a.size()), *dg = dev<float>(g.size()), *dout = dev<float>(o.size());
        up(da, a); up(dg, g);
        attn_gate_sep(da, dg, dout, n, nullptr);
        ck(cudaDeviceSynchronize(), "sync");
        down(dout, o);
        Err e;
        for (int64_t i = 0; i < n; ++i) e.add(o[(size_t) i], (double) a[(size_t) i] / (1.0 + std::exp(-(double) g[(size_t) i])));
        const bool ok = e.abs < 1e-5;
        std::printf("muse_glimmer gate_sep: abs %.3g rel %.3g -> %s\n", e.abs, e.rel, ok ? "ok" : "FAILED");
        if (!ok) ++fails;
        cudaFree(da); cudaFree(dg); cudaFree(dout);
        // bf16 gate rows (the prompt path's product output) to bf16 rows and each row's rowmax
        const int64_t cols = NH * HD, rows = 3;
        std::vector<uint16_t> g16((size_t) n), o16((size_t) n);
        for (int64_t i = 0; i < n; ++i) g16[(size_t) i] = f32_to_bf16_bits(g[(size_t) i]);
        float *dab = dev<float>(a.size());
        uint16_t *dg16 = dev<uint16_t>(g16.size()), *do16 = dev<uint16_t>(o16.size());
        float* drm = dev<float>((size_t) rows);
        up(dab, a); up(dg16, g16);
        attn_gate_sep_bf16(dab, dg16, rows, cols, do16, drm, nullptr);
        ck(cudaDeviceSynchronize(), "sync");
        down(do16, o16);
        std::vector<float> rmax((size_t) rows);
        down(drm, rmax);
        Err eb;
        bool exact = true;
        for (int64_t r = 0; r < rows; ++r) {
            float amax = 0.0f;
            for (int64_t j = 0; j < cols; ++j) {
                const int64_t i = r * cols + j;
                const float want = a[(size_t) i] / (1.0f + std::exp(-bf16_bits_to_f32(g16[(size_t) i])));
                const uint16_t wb = f32_to_bf16_bits(want);
                exact = exact && (wb == o16[(size_t) i]);
                eb.add(bf16_bits_to_f32(o16[(size_t) i]), (double) bf16_bits_to_f32(wb));
                amax = std::max(amax, std::fabs(bf16_bits_to_f32(wb)));
            }
            eb.add(rmax[(size_t) r], amax);
        }
        const bool okb = exact && eb.abs < 1e-6f;
        std::printf("muse_glimmer gate_sep_bf16: abs %.3g rel %.3g, bits %s -> %s\n", eb.abs, eb.rel, exact ? "same" : "DIFFER",
                    okb ? "ok" : "FAILED");
        if (!okb) ++fails;
        cudaFree(dab); cudaFree(dg16); cudaFree(do16); cudaFree(drm);
    }
    {
        // gate+pack and the fused post-norm/residual kernels are bitwise the component kernels
        const int64_t n = NH * HD * 3, rows = 3, cols = NH * HD;
        std::vector<float> a((size_t) n), g((size_t) n);
        for (auto& x : a) x = nd(rng);
        for (auto& x : g) x = nd(rng);
        float *da = dev<float>(a.size()), *dg = dev<float>(g.size()), *ds = dev<float>(a.size());
        uint16_t* dp = dev<uint16_t>(a.size());
        up(da, a); up(dg, g);
        attn_gate_sep(da, dg, ds, n, nullptr);
        attn_gate_sep_pack(da, dg, dp, n, nullptr);
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<float> fs((size_t) n);
        std::vector<uint16_t> pb((size_t) n);
        down(ds, fs); down(dp, pb);
        bool exact = true;
        int64_t bad = 0;
        for (int64_t i = 0; i < n; ++i) {
            const uint16_t wb = f32_to_bf16_bits(fs[(size_t) i]);
            const bool same = wb == pb[(size_t) i];
            exact = exact && same;
            bad += !same;
        }
        std::printf("muse_glimmer gate_sep_pack: bits %s -> %s\n", exact ? "same" : "DIFFER", exact ? "ok" : "FAILED");
        if (!exact) {
            std::printf("  differing values: %lld of %lld\n", (long long) bad, (long long) n);
            ++fails;
        }
        cudaFree(da); cudaFree(dg); cudaFree(ds); cudaFree(dp);

        // fused post-norm + residual add: FP32 product rows and BF16 product rows
        const int64_t m = 3, K = 512;
        std::vector<float> xf((size_t) m * K), wv((size_t) K);
        std::vector<uint16_t> prev((size_t) m * K), xb((size_t) m * K);
        for (auto& v : xf) v = nd(rng);
        for (auto& v : wv) v = std::fabs(nd(rng)) + 0.1f;
        for (auto& v : prev) v = f32_to_bf16_bits(nd(rng));
        for (auto& v : xb) v = f32_to_bf16_bits(nd(rng));
        float *dxf = dev<float>(xf.size()), *dw = dev<float>(wv.size()), *dtmp = dev<float>(xf.size());
        uint16_t *dprev = dev<uint16_t>(prev.size()), *dprev2 = dev<uint16_t>(prev.size()), *dxb = dev<uint16_t>(xb.size());
        up(dxf, xf); up(dw, wv); up(dprev, prev); up(dprev2, prev); up(dxb, xb);
        rms_norm_rows(dxf, dw, dtmp, m, K, 1e-5f, nullptr);
        add_scaled(dprev, dtmp, nullptr, m * K, nullptr);
        rms_norm_rows_add_f32(dxf, dw, 1e-5f, dprev2, m, K, nullptr);
        rms_norm_rows(dxb, dw, dtmp, m, K, 1e-5f, nullptr);
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<uint16_t> want32((size_t) m * K), got32((size_t) m * K);
        down(dprev, want32); down(dprev2, got32);
        const bool f32same = std::memcmp(want32.data(), got32.data(), want32.size() * 2) == 0;
        std::printf("muse_glimmer rms_norm_add_f32: bits %s -> %s\n", f32same ? "same" : "DIFFER", f32same ? "ok" : "FAILED");
        if (!f32same) ++fails;
        // BF16 product rows: reset the residual copies and compare
        up(dprev, prev); up(dprev2, prev);
        rms_norm_rows(dxb, dw, dtmp, m, K, 1e-5f, nullptr);
        add_scaled(dprev, dtmp, nullptr, m * K, nullptr);
        rms_norm_rows_add_bf16(dxb, dw, 1e-5f, dprev2, m, K, nullptr);
        ck(cudaDeviceSynchronize(), "sync");
        down(dprev, want32); down(dprev2, got32);
        const bool bf16same = std::memcmp(want32.data(), got32.data(), want32.size() * 2) == 0;
        std::printf("muse_glimmer rms_norm_add_bf16: bits %s -> %s\n", bf16same ? "same" : "DIFFER", bf16same ? "ok" : "FAILED");
        if (!bf16same) ++fails;
        cudaFree(dxf); cudaFree(dw); cudaFree(dtmp); cudaFree(dprev); cudaFree(dprev2); cudaFree(dxb);
    }
    {
        std::vector<float> y = {1.f, -2.f, 30.f, -31.f};
        const float mult = 0.1961161345f, cap = 20.0f;
        float* dy = dev<float>(y.size());
        up(dy, y);
        logit_softcap_scale(dy, 4, mult, cap, nullptr);
        ck(cudaDeviceSynchronize(), "sync");
        down(dy, y);
        Err e;
        const float src[4] = {1.f, -2.f, 30.f, -31.f};
        for (int i = 0; i < 4; ++i) e.add(y[(size_t) i], (double) cap * std::tanh((double) src[i] * mult / cap));
        const bool ok = e.abs < 1e-5;
        std::printf("muse_glimmer logit_softcap_scale: abs %.3g rel %.3g -> %s\n", e.abs, e.rel, ok ? "ok" : "FAILED");
        if (!ok) ++fails;
        cudaFree(dy);
    }
    {
        const int64_t H = 512, T = 2;
        std::vector<float> x((size_t) T * H);
        for (auto& v : x) v = nd(rng);
        float *dx = dev<float>(x.size()), *do_ = dev<float>(x.size());
        up(dx, x);
        rms_norm_rows(dx, nullptr, do_, T, H, 1e-5f, nullptr);
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<float> out(x.size());
        down(do_, out);
        Err e;
        for (int64_t t = 0; t < T; ++t) {
            double ss = 0;
            for (int64_t j = 0; j < H; ++j) ss += (double) x[(size_t) (t * H + j)] * x[(size_t) (t * H + j)];
            const double inv = 1.0 / std::sqrt(ss / H + 1e-5);
            for (int64_t j = 0; j < H; ++j) e.add(out[(size_t) (t * H + j)], (double) x[(size_t) (t * H + j)] * inv);
        }
        const bool ok = e.abs < 1e-5;
        std::printf("muse_glimmer weightless rms: abs %.3g rel %.3g -> %s\n", e.abs, e.rel, ok ? "ok" : "FAILED");
        if (!ok) ++fails;
        cudaFree(dx); cudaFree(do_);
    }
    {
        // NVFP4 embedding rows: the planes layout of nvfp4_planes.hpp (rows 128-aligned, scales tiled)
        const int64_t rows = 256, H = 256, T = 3;
        const float tensor_scale = 0.25f;
        std::vector<uint8_t> raw((size_t) (rows * H / 64 * 36));
        for (size_t i = 0; i < rows * H / 2; ++i) raw[i] = (uint8_t) rng();
        for (size_t i = rows * H / 2; i < raw.size(); ++i) raw[i] = (uint8_t) (0x20 + (rng() % 0x30));   // finite positive E4M3
        std::vector<int32_t> tok = {0, 7, 255};
        uint8_t* draw = dev<uint8_t>(raw.size());
        int32_t* dtok = dev<int32_t>(tok.size());
        float* dout = dev<float>((size_t) T * H);
        float* dscale = dev<float>(1);
        up(draw, raw); up(dtok, tok);
        ck(cudaMemcpy(dscale, &tensor_scale, sizeof tensor_scale, cudaMemcpyHostToDevice), "up");
        embed_nvfp4_rows(draw, draw + rows * H / 2, dscale, dtok, T, H, dout, nullptr);
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<float> out((size_t) T * H);
        down(dout, out);
        static const float kE2m1[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, 0, -.5f, -1, -1.5f, -2, -3, -4, -6};
        Err e;
        for (int t = 0; t < T; ++t) {
            const int64_t row = tok[(size_t) t];
            for (int64_t j = 0; j < H; ++j) {
                const uint8_t b = raw[(size_t) (row * (H / 2) + j / 2)];
                const float code = kE2m1[j & 1 ? (b >> 4) : (b & 15)];
                float sc = 0;
                {
                    const uint8_t sb = raw[(size_t) (rows * H / 2) + (size_t) nvfp4p::scale_index(row, j / 16, H)];
                    const int ex = (sb >> 3) & 15, m = sb & 7;
                    sc = ex ? std::ldexp(1.0f + m / 8.0f, ex - 7) : std::ldexp(m / 8.0f, -6);
                }
                e.add(out[(size_t) (t * H + j)], (double) code * sc * tensor_scale);
            }
        }
        const bool ok = e.abs < 1e-7;
        std::printf("muse_glimmer embed_nvfp4_rows: abs %.3g rel %.3g -> %s\n", e.abs, e.rel, ok ? "ok" : "FAILED");
        if (!ok) ++fails;
        cudaFree(draw); cudaFree(dtok); cudaFree(dout); cudaFree(dscale);
    }
    std::printf("muse_glimmer parity: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
