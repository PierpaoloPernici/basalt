// src/models/muse_glimmer/loaded.cpp - the Muse Glimmer 1.5 loader: the pack's meta and tensors into the shared dense
// stack, one card, its sessions and the optional DFlash 2 block drafter.
#include "models/muse_glimmer/loaded.hpp"

#include "models/muse_glimmer/sizing.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace basalt::models::muse_glimmer {

program::VramReserve vram_reserve(const model::LoadRequest& req) {
    return program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, 0, 0);
}

uint64_t weight_bytes(const TensorInfo& t) { return (tensor_payload_bytes(t) + 255) & ~(uint64_t) 255; }

uint64_t constant_bytes(const dense::Geometry& g) {
    const uint64_t one = ((uint64_t) g.head_dim * 4 + 255) & ~(uint64_t) 255;
    return 2 * one;
}

bool on_card(const std::string& name, const dense::Options& o) {
    if (name.starts_with("blk.")) return true;
    if (name.starts_with("dflash.")) return o.drafter == dense::Drafter::Block;
    return name.starts_with("token_embd") || name.starts_with("output");
}

dense::Options run_options(const GgufFile& gg, int64_t max_context, int sessions, int spec, bool draft, bool vision,
                           const std::string& kv, int64_t kv_resident) {
    const auto has = [&](const char* name) {
        for (const TensorInfo& t : gg.tensors())
            if (t.name == name) return true;
        return false;
    };
    const bool block = draft && has("dflash.fc.0.weight");
    dense::Options o;
    o.max_context = max_context;
    o.sessions = sessions;
    o.spec = spec;
    o.draft = draft;
    o.drafter = block ? dense::Drafter::Block : dense::Drafter::None;
    o.vision = vision;
    o.kv_int8 = kv == "int8" || kv == "nvfp4";
    o.kv_fp4 = kv == "nvfp4";
    o.kv_k8v5 = false;
    o.kv_resident = kv_resident;
    o.arch = kArch;
    o.vision_projector = "muse_glimmerv";
    o.vision_patch = 14;
    o.vision_merge = 2;
    o.vision_min_tokens = 0;
    o.vision_max_tokens = 4096;
    o.vision_ratio_resize = true;
    o.vision_picture_encoder = true;
    o.vision_video = true;
    o.vision_video_max_tokens = 256;
    o.vision_video_ratio_resize = true;
    o.vision_video_truncate = true;
    o.vision_video_temporal_outer = true;
    o.vision_video_raster = true;
    o.vision_video_first_frame_ts = true;
    o.vision_video_max_frames = 600;
    o.vision_video_fps = 2.0;
    o.vision_lanczos = true;   // processor_config.json: resample = 1 (PIL LANCZOS) for pictures and video frames
    return o;
}

std::vector<uint64_t> layer_weights(const GgufFile& gg, int n_layers) {
    std::vector<uint64_t> layer((size_t) n_layers, 0);
    for (const TensorInfo& t : gg.tensors()) {
        if (!t.name.starts_with("blk.")) continue;
        const int il = std::atoi(t.name.c_str() + 4);
        if (il >= 0 && il < n_layers) layer[(size_t) il] += weight_bytes(t);
    }
    return layer;
}

std::string session_refusal(int sessions, int64_t context, uint64_t need, uint64_t reserve, uint64_t free) {
    constexpr uint64_t margin = 512ull << 20;
    const uint64_t total = need + reserve + margin;
    if (total <= free) return {};
    const auto mib = [](uint64_t n) { return std::to_string((n + (1ull << 20) - 1) >> 20); };
    return "muse_glimmer: " + std::to_string(sessions) + " slot(s) at context " + std::to_string(context) + " need " + mib(need) +
           " MiB plus " + mib(reserve) + " MiB reserve and " + mib(margin) + " MiB startup margin (" + mib(total - free) +
           " MiB short). Free VRAM or lower --max-context" + (sessions > 1 ? " or --max-running" : "");
}

Loaded::~Loaded() {
    model_.reset();
    for (auto& [dev, b] : blocks_) {
        const core::OnDevice on(dev);
        cudaFree(b.base);
    }
}

model::Result Loaded::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                           std::vector<std::unique_ptr<model::ModelSession>>&) {
    std::string err;
    if (req.paths.empty()) return {model::Status::Error, "muse_glimmer: no model path"};
    program::log_vram_reserve("basalt muse_glimmer", vram_reserve(req));
    if (!plan_load(req, reads, err)) return {model::Status::Error, err};
    return {};
}

model::Result Loaded::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (std::string err; !dense::attach_drafter(*model_, err)) return {model::Status::Error, err};
    const uint64_t reserve = (uint64_t) vram_reserve(req).mib << 20;
    for (int i = 0; i < std::max(req.sessions, 1); ++i) {
        std::string err;
        if (i > 0 && !dense::room_for_session(*model_, reserve)) {
            basalt::log::info("basalt muse_glimmer", "%d slots of %d: the next would leave the KV pool short of one conversation "
                              "of the whole context", i, req.sessions);
            break;
        }
        std::unique_ptr<model::ModelSession> s = dense::make_session(*model_, err);
        if (!s) return {model::Status::Error, err};
        sessions.push_back(std::move(s));
    }
    if (std::string err; !sessions.empty() && !dense::size_kv_pool(*model_, reserve, err))
        return {model::Status::Error, err};
    return {};
}

bool Loaded::plan_load(const model::LoadRequest& req, core::LoadPlan& reads, std::string& err) {
    const std::string& path = req.paths.front();
    const GgufFile gg(path);
    desc_ = describe_meta(gg);
    dense::Geometry g = geometry(gg, err);
    if (!err.empty()) return false;
    if (g.context_length > 0 && req.max_context > g.context_length) {
        err = "muse_glimmer: --max-context " + std::to_string((long long) req.max_context) + " is beyond the model's " +
              std::to_string((long long) g.context_length);
        return false;
    }
    for (const TensorInfo& t : gg.tensors()) tensors_[t.name] = t;
    dense::Options o = run_options(gg, req.max_context, req.sessions, req.spec, req.draft, req.vision, req.kv, req.kv_resident);
    o.vision_external = o.vision && !req.vision_in_engine;
    {
        core::ModelFile file;
        std::string why;
        if (file.open(path, why) && file.load_meta(why)) {
            const core::Json* hf = file.meta().get("hf_config");
            const core::Json* vc = hf ? hf->get("vision_config") : nullptr;
            if (vc != nullptr && vc->is_object()) {
                if (const core::Json* p = vc->get("use_ij_pos_encoding"); p != nullptr && p->type == core::Json::Type::Bool) {
                    o.vision_use_ij_pos_encoding = p->b;
                    o.vision_encoding_given = true;
                }
                if (const core::Json* p = vc->get("video_compression_ratio"); p != nullptr && p->is_number() && p->i64() >= 1) {
                    o.vision_video_compression_ratio = (int) p->i64();
                    o.vision_encoding_given = true;
                }
            }
        }
    }
    o.kv_pool = o.kv_resident == 0;
    o.kv_floor = o.kv_pool ? req.kv_floor : 0;
    const bool want_block = o.drafter == dense::Drafter::Block;
    dense::BlockDrafter bd_meta;
    if (want_block && !block_meta(gg, bd_meta, g.n_embd, g.n_layers, err)) return false;
    plan_file_ = plan_.file(path);
    if (!reserve_block(gg, o, g, err)) return false;
    const int H = g.n_embd, HD = g.head_dim;
    const int64_t table_rows = (int64_t) key_u(gg, "vocab_size_padded");
    if (table_rows <= 0 || table_rows % 128 != 0 || table_rows < g.n_vocab) {
        err = "muse_glimmer: vocab_size_padded is not a multiple of 128 covering the vocabulary";
        return false;
    }
    const float qk_scale = key_f(gg, "attention.qk_scale_factor");
    // the weightless q / k RMS norms: their device constants (the query's qk_scale_factor, the key's 1)
    {
        const uint64_t bytes = (uint64_t) HD * 4;
        void* qp = take(bytes, "q norm constant", err);
        if (!qp) return false;
        void* kp = take(bytes, "k norm constant", err);
        if (!kp) return false;
        std::vector<float> qs((size_t) HD, qk_scale), ks((size_t) HD, 1.0f);
        if (cudaMemcpy(qp, qs.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(kp, ks.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "muse_glimmer: copying the q / k norm constants failed";
            return false;
        }
        q_scale_ = (const float*) qp;
        k_ones_ = (const float*) kp;
        dev_bytes_ += constant_bytes(g);
    }
    dense::Weights w;
    // The token embedding as NVFP4_PLANES (padded table rows): codes then scales, its tensor scale.
    {
        const TensorInfo* te = need_shape(gg, "token_embd.weight", kTypeNvfp4Planes, table_rows, H, err);
        if (!te) return false;
        void* p = upload(gg, *te, err);
        if (!p) return false;
        w.embd_planes = (const uint8_t*) p;
        w.embd_scales = (const uint8_t*) p + kernels::nvfp4p::scale_offset(table_rows, H);
        w.embd_rows = table_rows;
        w.embd_scale = floats(gg, "token_embd.scale", 1, err);
        if (!w.embd_scale) return false;
    }
    w.out_norm = floats(gg, "output_norm.weight", H, err);
    if (!w.out_norm) return false;
    // The head reads the real vocabulary rows over the padded table: its scale plane is at the padded offset, its
    // output rows the real vocabulary's.
    {
        const TensorInfo* ht = need_shape(gg, "output.weight", kTypeNvfp4Planes, table_rows, H, err);
        if (!ht) return false;
        void* p = upload(gg, *ht, err);
        if (!p) return false;
        w.head.type = kTypeNvfp4Planes;
        w.head.w = p;
        w.head.rows = g.n_vocab;
        w.head.cols = H;
        w.head.scale = floats(gg, "output.scale", 1, err);
        if (!w.head.scale) return false;
        w.head.scales = (const uint8_t*) p + kernels::nvfp4p::scale_offset(table_rows, H);
    }
    const std::vector<LayerFlags> flags = layer_flags(gg);
    for (int il = 0; il < g.n_layers; ++il) {
        dense::Layer L;
        L.kind = g.kinds[(size_t) il];
        if (!layer(gg, g, il, flags, L, err)) return false;
        w.layers.push_back(L);
    }
    if (want_block) {
        if (!block_drafter(gg, w.dflash, H, g.n_layers, err)) return false;
        w.dflash.window = (int) std::min<int64_t>(w.dflash.window, req.max_context);
    }
    o.gpu_weight_bytes = dev_bytes_;
    o.layer_bytes = layer_weights(gg, g.n_layers);
    if (o.vision) {
        core::ModelFile file;
        core::ModelSources srcs;
        if (!file.open(path, err)) return false;
        core::model_sources(file, srcs);
        o.mmproj = srcs.vision;
    }
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    basalt::log::info("basalt muse_glimmer", "%zu tensors, %.2f GiB on the GPU; %.2f GiB free", n_tensors_,
                      (double) dev_bytes_ / 1073741824.0, (double) free_b / 1073741824.0);
    const uint64_t full_s = dense::session_bytes(g, o.max_context, false, o.kv_format(), o.kv_resident);
    const uint64_t need_b = dense::shared_bytes(g, o.max_context, o.sessions, o.kv_format(), o.kv_resident) +
                            (o.kv_pool ? full_s : (uint64_t) o.sessions * full_s);
    const uint64_t reserve = (uint64_t) vram_reserve(req).mib << 20;
    if (const auto why = session_refusal(o.sessions, o.max_context, need_b, reserve, free_b); !why.empty()) {
        err = core::refuse_settings(why);
        return false;
    }
    model_ = dense::make_model(g, w, o, err);
    if (!model_) return false;
    reads.append(plan_);
    return true;
}

bool Loaded::layer(const GgufFile& gg, const dense::Geometry& g, int il, const std::vector<LayerFlags>& flags, dense::Layer& L,
                   std::string& err) {
    const int H = g.n_embd, AQ = g.n_head * g.head_dim, KV = g.n_kv * g.head_dim;
    const std::string p = "blk." + std::to_string(il) + ".";
    L.kind = dense::Mixer::Attention;
    L.attn_norm = floats(gg, p + "attn_norm.weight", H, err);
    L.post_attn_norm = floats(gg, p + "post_attention_norm.weight", H, err);
    L.ffn_norm = floats(gg, p + "ffn_norm.weight", H, err);
    L.post_ffw_norm = floats(gg, p + "post_ffw_norm.weight", H, err);
    L.window = flags[(size_t) il].window;
    L.rope = flags[(size_t) il].rope;
    L.q_norm = q_scale_;
    L.k_norm = k_ones_;
    if (!L.attn_norm || !L.post_attn_norm || !L.ffn_norm || !L.post_ffw_norm) return false;
    if (!linear(gg, p + "attn_q", AQ, H, L.q, err) || !linear(gg, p + "attn_k", KV, H, L.k, err) ||
        !linear(gg, p + "attn_v", KV, H, L.v, err) || !linear(gg, p + "attn_output", H, AQ, L.o, err) ||
        !linear(gg, p + "attn_gate", AQ, H, L.attn_gate, err) || !linear(gg, p + "ffn_gate", g.n_ff, H, L.gate, err) ||
        !linear(gg, p + "ffn_up", g.n_ff, H, L.up, err) || !linear(gg, p + "ffn_down", H, g.n_ff, L.down, err))
        return false;
    return true;
}

// the pack's DFlash 2 block drafter (dflash.* tensors, muse_glimmer.dflash.* metadata)
bool Loaded::block_drafter(const GgufFile& gg, dense::BlockDrafter& d, int H, int n_layers, std::string& err) {
    if (!block_meta(gg, d, H, n_layers, err)) return false;
    d.layers.clear();
    d.present = false;
    const auto u = [&](const char* k) { const MetaValue* v = gg.get(std::string(kArch) + ".dflash." + k); return v ? (int) v->u : 0; };
    const int layers = u("block_count"), ff = u("feed_forward_length");
    if (ff <= 0) {
        err = "muse_glimmer: the pack's block drafter has an invalid feed_forward_length";
        return false;
    }
    const int AQ = d.n_head * d.head_dim, KV = d.n_kv * d.head_dim;
    const int conv = d.conv_group > 0 ? 2 * 2 * (H / d.conv_group) : 0;
    for (size_t j = 0; j < d.target_layers.size(); ++j) {
        d.fc.emplace_back();
        if (!linear(gg, "dflash.fc." + std::to_string(j), H, H, d.fc.back(), err)) return false;
    }
    d.hidden_norm = floats(gg, "dflash.hidden_norm.weight", H, err);
    d.norm = floats(gg, "dflash.norm.weight", H, err);
    if (!d.hidden_norm || !d.norm) return false;
    for (int l = 0; l < layers; ++l) {
        const std::string p = "dflash.blk." + std::to_string(l) + ".";
        dense::BlockDrafter::Layer L;
        L.attn_norm = floats(gg, p + "attn_norm.weight", H, err);
        L.ffn_norm = floats(gg, p + "post_attention_norm.weight", H, err);
        L.q_norm = floats(gg, p + "attn_q_norm.weight", d.head_dim, err);
        L.k_norm = floats(gg, p + "attn_k_norm.weight", d.head_dim, err);
        if (conv > 0) {
            L.base_a = floats(gg, p + "attn_conv.base", 4 * (int64_t) H, err);
            L.base_f = floats(gg, p + "ffn_conv.base", 4 * (int64_t) H, err);
            if (!L.base_a || !L.base_f || !linear(gg, p + "attn_conv", conv, H, L.conv_a, err) ||
                !linear(gg, p + "ffn_conv", conv, H, L.conv_f, err))
                return false;
        }
        if (!L.attn_norm || !L.ffn_norm || !L.q_norm || !L.k_norm || !linear(gg, p + "attn_q", AQ, H, L.q, err) ||
            !linear(gg, p + "attn_k", KV, H, L.k, err) || !linear(gg, p + "attn_v", KV, H, L.v, err) ||
            !linear(gg, p + "attn_output", H, AQ, L.o, err) || !linear(gg, p + "ffn_gate", ff, H, L.gate, err) ||
            !linear(gg, p + "ffn_up", ff, H, L.up, err) || !linear(gg, p + "ffn_down", H, ff, L.down, err))
            return false;
        d.layers.push_back(L);
    }
    d.sel_h = bf16(gg, "dflash.selector.hidden.weight", (int64_t) d.rank * H, err);
    d.pred = bf16(gg, "dflash.selector.pred", (int64_t) d.rank * desc_.n_vocab, err);
    d.succ = bf16(gg, "dflash.selector.succ", (int64_t) d.rank * desc_.n_vocab, err);
    if (!d.sel_h || !d.pred || !d.succ) return false;
    d.present = true;
    return true;
}

bool Loaded::reserve_block(const GgufFile& gg, const dense::Options& o, const dense::Geometry& g, std::string& err) {
    uint64_t bytes = constant_bytes(g);
    for (const TensorInfo& t : gg.tensors())
        if (on_card(t.name, o)) bytes += weight_bytes(t);
    int dev = 0;
    cudaGetDevice(&dev);
    Block& b = blocks_[dev];
    if (cudaMalloc((void**) &b.base, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        blocks_.erase(dev);
        err = "muse_glimmer: out of device memory for " + std::to_string((unsigned long long) (bytes >> 20)) + " MiB of weights on CUDA" +
              std::to_string(dev);
        return false;
    }
    b.size = bytes;
    return true;
}

void* Loaded::take(uint64_t bytes, const std::string& name, std::string& err) {
    int dev = 0;
    cudaGetDevice(&dev);
    const auto it = blocks_.find(dev);
    const uint64_t need = (bytes + 255) & ~(uint64_t) 255;
    if (it == blocks_.end() || it->second.used + need > it->second.size) {
        err = "muse_glimmer: " + name + " does not fit the weights' block on CUDA" + std::to_string(dev);
        return nullptr;
    }
    void* d = it->second.base + it->second.used;
    it->second.used += need;
    ++n_tensors_;
    return d;
}

void* Loaded::upload(const GgufFile& gg, const TensorInfo& t, std::string& err) {
    void* d = take(tensor_payload_bytes(t), t.name, err);
    if (!d) return nullptr;
    queue(gg, t, d);
    dev_bytes_ += tensor_payload_bytes(t);
    return d;
}

void Loaded::queue(const GgufFile& gg, const TensorInfo& t, void* dst) {
    core::LoadItem it;
    it.file = plan_file_;
    it.off = gg.data_start() + t.offset;
    it.bytes = tensor_payload_bytes(t);
    it.dev = dst;
    cudaGetDevice(&it.device);
    plan_.add(it);
}

const TensorInfo* Loaded::need(const GgufFile& gg, const std::string& name, int type, int64_t elems, std::string& err) {
    (void) gg;
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        err = "muse_glimmer: the pack has no " + name;
        return nullptr;
    }
    const TensorInfo* t = &it->second;
    if ((int) t->type != type || (int64_t) t->elements() != elems) {
        err = "muse_glimmer: " + name + " is not the expected type and size";
        return nullptr;
    }
    return t;
}

const TensorInfo* Loaded::need_shape(const GgufFile& gg, const std::string& name, int type, int64_t rows, int64_t cols,
                                     std::string& err) {
    (void) gg;
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        err = "muse_glimmer: the pack has no " + name;
        return nullptr;
    }
    const TensorInfo* t = &it->second;
    if ((int) t->type != type || t->shape.size() != 2 || (int64_t) t->shape[0] != cols || (int64_t) t->shape[1] != rows) {
        err = "muse_glimmer: " + name + " is not the expected type and shape";
        return nullptr;
    }
    return t;
}

const float* Loaded::floats(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err) {
    const TensorInfo* t = need(gg, name, kTypeF32, elems, err);
    return t ? (const float*) upload(gg, *t, err) : nullptr;
}

const uint16_t* Loaded::bf16(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err) {
    const TensorInfo* t = need(gg, name, kTypeBf16, elems, err);
    return t ? (const uint16_t*) upload(gg, *t, err) : nullptr;
}

// `<base>.weight` (NVFP4_PLANES with its `<base>.scale`, or Q8_0 blocks) rows x cols
bool Loaded::linear(const GgufFile& gg, const std::string& base, int64_t rows, int64_t cols, dense::Linear& l, std::string& err) {
    auto it = tensors_.find(base + ".weight");
    if (it == tensors_.end()) {
        err = "muse_glimmer: the pack has no " + base + ".weight";
        return false;
    }
    const int type = (int) it->second.type;
    if (type != kTypeNvfp4Planes && type != kTypeQ8_0) {
        err = "muse_glimmer: " + base + ".weight is " + ggml_type_name(it->second.type) + "; the dense kernels read NVFP4_PLANES and Q8_0";
        return false;
    }
    if (type == kTypeNvfp4Planes && !kernels::nvfp4p::fits(rows, cols)) {
        err = "muse_glimmer: " + base + ".weight: NVFP4_PLANES of " + std::to_string(rows) + " x " + std::to_string(cols) +
              " (planes need rows in 128s and 64-value groups)";
        return false;
    }
    if (type == kTypeQ8_0 && cols % 32 != 0) {
        err = "muse_glimmer: " + base + ".weight: Q8_0 rows of " + std::to_string(cols) + " values";
        return false;
    }
    const TensorInfo* t = need_shape(gg, base + ".weight", type, rows, cols, err);
    if (!t) return false;
    l.type = type;
    l.rows = rows;
    l.cols = cols;
    l.w = upload(gg, *t, err);
    if (!l.w) return false;
    if (type == kTypeNvfp4Planes) {
        l.scale = floats(gg, base + ".scale", 1, err);
        if (!l.scale) return false;
    }
    return true;
}

}  // namespace basalt::models::muse_glimmer
