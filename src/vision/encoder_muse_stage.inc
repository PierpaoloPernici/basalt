    // The Muse Glimmer vision tower's weight image: patch embed, position table, layer norms and biases, q/k/v/o and
    // ffn matrices bf16, ln_pre and ln_post F32, the adapter fc1/fc2 and input projection bf16.
    bool stage_muse(const Mmproj& m, bool pinned, std::string& e) {
        const Hparams& h = m.hp();
        layers = h.layers; proj = h.proj; eps = h.eps;
        size_t cur = 0;
        auto take = [&](size_t bytes) { const size_t o = cur; cur += up(bytes); return o; };
        o_wpatch16 = take((size_t) ME * 2 * 3 * 14 * 14 * 2);
        o_pos = take((size_t) ME * muse_pos_rows * 4);
        o_postw = take((size_t) ME * 4); o_postb = take((size_t) ME * 4);   // ln_post
        o_mprew = take((size_t) ME * 4); o_mpreb = take((size_t) ME * 4);   // ln_pre
        o_mfc1 = take((size_t) 4096 * 6144 * 2);
        o_mfc2 = take((size_t) 4096 * 4096 * 2);
        o_mproj = take((size_t) proj * 4096 * 2);
        LO.assign(layers, {});
        for (LayerOff& y : LO) {
            y.ln1w = take(ME * 4); y.ln1b = take(ME * 4); y.ln2w = take(ME * 4); y.ln2b = take(ME * 4);
            y.bqkv = take((size_t) 3 * ME * 4); y.bo = take(ME * 4); y.bup = take((size_t) F * 4); y.bdown = take(ME * 4);
            y.wqkv = take((size_t) 3 * ME * ME * 2); y.wo = take((size_t) ME * ME * 2);
            y.wup = take((size_t) F * ME * 2); y.wdown = take((size_t) ME * F * 2);
        }
        wbytes = cur;
        release_image();
        if (pinned) {
            int img_dev = -1;
            if (cudaGetDevice(&img_dev) == cudaSuccess) image_device = img_dev;
            else { (void) cudaGetLastError(); image_device = -1; }
            if (cudaHostAlloc((void**) &image, wbytes, cudaHostAllocDefault) != cudaSuccess) {
                (void) cudaGetLastError();
                image = nullptr; image_device = -1;
                e = "cannot pin the encoder weights";
                return false;
            }
            image_pinned = true;
        } else {
            image = (uint8_t*) std::malloc(wbytes);
            image_pinned = false; image_device = -1;
            if (!image) { e = "out of memory"; return false; }
        }
        std::memset(image, 0, wbytes);
        std::string er;
        bool ok = true;
        auto put = [&](size_t off, const std::string& n, uint32_t type, int64_t count, size_t esize) {
            const auto* t = m.need(n, type, count, er);
            if (!t) { ok = false; return; }
            std::memcpy(image + off, t->data, (size_t) count * esize);
        };
        auto f32 = [&](size_t off, const std::string& n, int64_t c) { put(off, n, 0, c, 4); };
        auto b16 = [&](size_t off, const std::string& n, int64_t c) { put(off, n, 30, c, 2); };
        b16(o_wpatch16, "v.patch_embd.weight", (int64_t) ME * 2 * 3 * 14 * 14);
        f32(o_pos, "v.position_embd.weight", (int64_t) ME * muse_pos_rows);
        f32(o_mprew, "v.ln_pre.weight", ME); f32(o_mpreb, "v.ln_pre.bias", ME);
        f32(o_postw, "v.ln_post.weight", ME); f32(o_postb, "v.ln_post.bias", ME);
        b16(o_mfc1, "mm.adapter.fc1.weight", (int64_t) 4096 * 6144);
        b16(o_mfc2, "mm.adapter.fc2.weight", (int64_t) 4096 * 4096);
        b16(o_mproj, "mm.input_projection.weight", (int64_t) proj * 4096);
        for (int l = 0; ok && l < layers; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            const LayerOff& y = LO[l];
            f32(y.ln1w, p + "ln1.weight", ME); f32(y.ln1b, p + "ln1.bias", ME);
            f32(y.ln2w, p + "ln2.weight", ME); f32(y.ln2b, p + "ln2.bias", ME);
            f32(y.bo, p + "attn_out.bias", ME);
            f32(y.bup, p + "ffn_up.bias", F); f32(y.bdown, p + "ffn_down.bias", ME);
            static const char* const qkv[3] = {"attn_q", "attn_k", "attn_v"};
            for (int i = 0; i < 3; ++i) {
                f32(y.bqkv + (size_t) i * ME * 4, p + qkv[i] + ".bias", ME);
                b16(y.wqkv + (size_t) i * ME * ME * 2, p + qkv[i] + ".weight", (int64_t) ME * ME);
            }
            b16(y.wo, p + "attn_out.weight", (int64_t) ME * ME);
            b16(y.wup, p + "ffn_up.weight", (int64_t) F * ME);
            b16(y.wdown, p + "ffn_down.weight", (int64_t) ME * F);
        }
        if (!ok) { e = er; release_image(); return false; }
        return true;
    }

