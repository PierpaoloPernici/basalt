    // The Muse Glimmer tower: 14-pixel patches with two temporal taps, 1536 wide, 16 heads of 96, window attention over
    // 32 x 32 patches on 3 of 4 layers, full attention on every fourth layer and the last, axial 2D RoPE, a 32 x 32
    // position table, pixel shuffle 2, the 2-layer erf-GELU adapter, the input projection and the weightless RMS norm.
    bool muse_windows(int gx, int gy, int n, std::vector<int32_t>& winidx, std::vector<std::pair<int, int>>& se_w) const {
        winidx.clear();
        se_w.clear();
        winidx.reserve((size_t) n);
        const int win = muse_win > 0 ? muse_win : 32;
        const int nwh = (gy + win - 1) / win, nww = (gx + win - 1) / win;
        for (int wy = 0; wy < nwh; ++wy)
            for (int wx = 0; wx < nww; ++wx) {
                const int start = (int) winidx.size();
                for (int py = wy * win; py < std::min(gy, (wy + 1) * win); ++py)
                    for (int px = wx * win; px < std::min(gx, (wx + 1) * win); ++px) winidx.push_back(py * gx + px);
                if ((int) winidx.size() > start) se_w.push_back({start, (int) winidx.size()});
            }
        return (int) winidx.size() == n;
    }

    // The layers and the rest of the tower once x holds the patch embeddings in window order (and idx is on the card).
    bool run_muse_tail(int n, int gx, int gy, int pool, const TapFn& tap, std::vector<float>& out) {
        const int p = pool > 0 ? pool : 1;
        if (p > 1 && (gx % (2 * p) != 0 || gy % (2 * p) != 0)) {
            fail("video patch grid is not divisible by the compression pool");
            return false;
        }
        const int pn = n / (p * p), pgx = gx / p, pgy = gy / p;
        const int m = pn / 4;
        std::pair<int, int> se_full = {0, n};
        std::vector<int32_t> winidx;
        std::vector<std::pair<int, int>> se_w;
        if (!muse_windows(gx, gy, n, winidx, se_w)) { fail("unexpected image grid"); return false; }
        const basalt::core::OnDevice od(device);
        StreamSyncOnFail guard{stream};
        auto host_tap = [&](const std::string& name, const void* dev, size_t count, bool bf) -> bool {
            if (!tap) return true;
            CK(cudaStreamSynchronize(stream));
            std::vector<float> hb(count);
            if (!bf) CK(basalt::core::device_copy(hb.data(), dev, count * 4, cudaMemcpyDeviceToHost));
            else {
                std::vector<__nv_bfloat16> b(count);
                CK(basalt::core::device_copy(b.data(), dev, count * 2, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < count; ++i) hb[i] = __bfloat162float(b[i]);
            }
            tap(name, hb.data(), count);
            return true;
        };
        const int C = std::min(n, 1024);
        launch_muse_embed(x, pos, n, gx, gy, idx, muse_use_ij, stream);
        launch_muse_rope(rope, n, gx, idx, stream);
        if (!host_tap("embed", x, (size_t) n * ME, false)) return false;
        launch_layernorm(x, mprew, mpreb, act, n, ME, eps, stream);
        launch_bf16_to_f32(act, x, (size_t) n * ME, stream);
        const float scale_log2 = (1.0f / sqrtf((float) MD)) * 1.4426950408889634f;
        for (int l = 0; l < layers; ++l) {
            const Layer& y = L[l];
            for (int r0 = 0; r0 < n; r0 += C) {
                const int c = std::min(C, n - r0);
                launch_layernorm(x + (size_t) r0 * ME, y.ln1w, y.ln1b, act + (size_t) r0 * ME, c, ME, eps, stream);
                if (!gemm_bf16(act + (size_t) r0 * ME, y.wqkv, g, c, 3 * ME, ME)) return false;
                launch_muse_qkv(g, y.bqkv, rope, qh, kh, vh, n, r0, c, stream);
            }
            if (l < (int) muse_window.size() && muse_window[(size_t) l]) {
                for (const auto& [a, b] : se_w) launch_muse_attention(qh, kh, vh, act, n, a, b, scale_log2, stream);
            } else {
                launch_muse_attention(qh, kh, vh, act, n, se_full.first, se_full.second, scale_log2, stream);
            }
            for (int r0 = 0; r0 < n; r0 += C) {
                const int c = std::min(C, n - r0);
                float* xr = x + (size_t) r0 * ME;
                __nv_bfloat16* ar = act + (size_t) r0 * ME;
                if (!gemm_bf16(ar, y.wo, g, c, ME, ME)) return false;
                launch_bias_residual(xr, g, y.bo, c, ME, stream);
                launch_layernorm(xr, y.ln2w, y.ln2b, ar, c, ME, eps, stream);
                if (!gemm_bf16(ar, y.wup, g, c, F, ME)) return false;
                launch_bias_gelu_erf(g, y.bup, aux, c, F, stream);
                if (!gemm_bf16(aux, y.wdown, g, c, ME, F)) return false;
                launch_bias_residual(xr, g, y.bdown, c, ME, stream);
            }
            if (!host_tap("layer_out." + std::to_string(l), x, (size_t) n * ME, false)) return false;
        }
        float* xr = (float*) d_patches;
        launch_muse_scatter(x, xr, idx, n, ME, stream);
        launch_layernorm(xr, postw, postb, act, n, ME, eps, stream);
        if (!host_tap("post_ln", act, (size_t) n * ME, true)) return false;
        const __nv_bfloat16* hidden = act;
        if (p > 1) {
            __nv_bfloat16* pooled = reinterpret_cast<__nv_bfloat16*>(x);
            launch_muse_pool(act, pooled, gx, gy, p, pn, stream);
            hidden = pooled;
        }
        for (int r0 = 0; r0 < m; r0 += C) {
            const int c = std::min(C, m - r0);
            launch_muse_pixel_shuffle(hidden, aux, pgx, pgy, r0, c, stream);
            if (!gemm_bf16(aux, mfc1, g, c, 4096, 6144)) return false;
            launch_gelu_erf(g, aux, (size_t) c * 4096, stream);
            if (!gemm_bf16(aux, mfc2, g, c, 4096, 4096)) return false;
            launch_gelu_erf(g, aux, (size_t) c * 4096, stream);
            if (!gemm_bf16(aux, mproj, g, c, proj, 4096)) return false;
            launch_muse_perception_norm(g, d_out + (size_t) r0 * proj, c, proj, muse_perception_eps, stream);
        }
        out.resize((size_t) m * proj);
        CK(cudaMemcpyAsync(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        CK(cudaGetLastError());
        guard.ok = true;
        if (tap) tap("out", out.data(), out.size());
        return true;
    }

    bool run_muse(const Image& img, std::vector<float>& out, const TapFn& tap) {
        if (!arena || nmax <= 0 || img.w <= 0 || img.h <= 0 || img.rgb.size() != (size_t) img.w * (size_t) img.h * 3) {
            fail("image outside the sized range");
            return false;
        }
        const int patch = muse_patch, gx = img.w / patch, gy = img.h / patch;
        if (img.w % patch || img.h % patch || gx <= 0 || gy <= 0 || (gx & 1) || (gy & 1)) {
            fail("image outside the sized range");
            return false;
        }
        const int n = gx * gy;
        if (n > nmax) { fail("image outside the sized range"); return false; }
        std::vector<int32_t> winidx;
        std::vector<std::pair<int, int>> se_w;
        muse_windows(gx, gy, n, winidx, se_w);
        const uint8_t* d_img = (const uint8_t*) d_patches;
        CK(cudaMemcpyAsync(d_patches, img.rgb.data(), img.rgb.size(), cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(idx, winidx.data(), winidx.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        const int C = std::min(n, 1024);
        for (int r0 = 0; r0 < n; r0 += C) {
            const int c = std::min(C, n - r0);
            launch_muse_patch_rows(d_img, img.w, gx, gy, patch, idx, aux, r0, c, stream);
            if (!gemm_bf16(aux, wpatch16, x + (size_t) r0 * ME, c, ME, 2 * 3 * 14 * 14)) return false;
        }
        return run_muse_tail(n, gx, gy, 1, tap, out);
    }

    // One two-frame video group already cut into normalised float patch rows [n][1176] in raster order.
    bool run_muse_patches(const std::vector<float>& patches, Size canvas, std::vector<float>& out, const TapFn& tap) {
        if (!arena || nmax <= 0 || canvas.w <= 0 || canvas.h <= 0) { fail("image outside the sized range"); return false; }
        const int patch = muse_patch, gx = canvas.w / patch, gy = canvas.h / patch;
        if (canvas.w % patch || canvas.h % patch || gx <= 0 || gy <= 0 || (gx & 1) || (gy & 1)) {
            fail("image outside the sized range");
            return false;
        }
        const int n = gx * gy;
        constexpr int MPV = 2 * 3 * 14 * 14;
        const int pool = muse_video_pool > 0 ? muse_video_pool : 1;
        if (n > nmax || patches.size() != (size_t) n * MPV || gx % (2 * pool) != 0 || gy % (2 * pool) != 0) {
            fail(pool > 1 ? "video patch grid is not divisible by the compression pool" : "image outside the sized range");
            return false;
        }
        std::vector<int32_t> winidx;
        std::vector<std::pair<int, int>> se_w;
        muse_windows(gx, gy, n, winidx, se_w);
        const int C = std::min(n, 1024);
        float* src = (float*) d_patches;
        CK(cudaMemcpyAsync(d_patches, patches.data(), patches.size() * 4, cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(idx, winidx.data(), winidx.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        for (int r0 = 0; r0 < n; r0 += C) {
            const int c = std::min(C, n - r0);
            launch_muse_patch_rows_f32(src, idx, aux, r0, c, stream);
            if (!gemm_bf16(aux, wpatch16, x + (size_t) r0 * ME, c, ME, MPV)) return false;
        }
        return run_muse_tail(n, gx, gy, pool, tap, out);
    }

