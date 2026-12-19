// src/models/muse_glimmer/meta.hpp - what a muse_glimmer pack's metadata says about the model: free of the runtime, so a
// CPU test can check it without linking the model.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/dense/model.hpp"
#include "basalt/model/adapter.hpp"

#include <string>

namespace basalt::models::muse_glimmer {

constexpr const char* kArch = "muse_glimmer";

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string(kArch) + "." + suffix);
    return v ? v->u : 0;
}
inline float key_f(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string(kArch) + "." + suffix);
    return v ? (float) v->num() : 0.0f;
}
inline bool key_b(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string(kArch) + "." + suffix);
    return v && v->u != 0;
}
/// A per-layer bool array the metadata carries (empty when absent).
inline bool key_bools(const GgufFile& g, const char* suffix, std::vector<uint8_t>& out) {
    out.clear();
    const MetaValue* v = g.get(std::string(kArch) + "." + suffix);
    if (!v) return false;
    out.reserve(v->items.size());
    for (const MetaValue& x : v->items) out.push_back((uint8_t) (x.u != 0));
    return true;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch) return "architecture is '" + arch->s + "', this adapter requires '" + kArch + "'";
    for (const char* k : {"block_count", "embedding_length", "feed_forward_length", "vocab_size", "vocab_size_padded",
                          "attention.head_count", "attention.head_count_kv", "attention.key_length", "rope.dimension_count",
                          "rope.freq_base", "attention.layer_norm_rms_epsilon", "attention.post_norm_epsilon",
                          "attention.sliding_window", "attention.qk_scale_factor", "output_multiplier", "context_length"})
        if (key_u(g, k) == 0 && key_f(g, k) == 0.0f) return std::string("missing or zero ") + kArch + "." + k;
    if (!key_b(g, "attention.qk_norm") || !key_b(g, "embedding_norm"))
        return std::string("missing ") + kArch + ".attention.qk_norm / embedding_norm";
    if (key_f(g, "final_logit_softcapping") <= 0.0f) return std::string("missing or zero ") + kArch + ".final_logit_softcapping";
    std::vector<uint8_t> sliding, rope;
    if (!key_bools(g, "attention.sliding_window_pattern", sliding) ||
        !key_bools(g, "attention.rope_layers", rope))
        return std::string("missing ") + kArch + ".attention.sliding_window_pattern / rope_layers";
    const size_t n = (size_t) key_u(g, "block_count");
    if (sliding.size() != n || rope.size() != n)
        return std::string(kArch) + ": the layer patterns do not cover the layers";
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens"))
        if ((int64_t) t->count != (int64_t) key_u(g, "vocab_size")) return std::string(kArch) + ".vocab_size differs from the tokenizer";
    if (key_u(g, "vocab_size_padded") % 128 != 0) return std::string(kArch) + ".vocab_size_padded is not a multiple of 128";
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = kArch;
    d.n_layers = (int64_t) key_u(g, "block_count");
    d.n_embd = (int64_t) key_u(g, "embedding_length");
    d.n_vocab = (int64_t) key_u(g, "vocab_size");
    d.context_length = (int64_t) key_u(g, "context_length");
    return d;
}

/// The dense stack's geometry from the metadata; empty `err` when it is whole. Every layer is attention: a sliding-window
/// layer (the window from `attention.sliding_window`) or a full one, and a layer rotates q and k only where
/// `attention.rope_layers` says so (the full layers carry no rotary positions).
inline dense::Geometry geometry(const GgufFile& g, std::string& err) {
    dense::Geometry o;
    o.n_layers = (int) key_u(g, "block_count");
    o.n_embd = (int) key_u(g, "embedding_length");
    o.n_ff = (int) key_u(g, "feed_forward_length");
    o.n_vocab = (int) key_u(g, "vocab_size");
    o.n_head = (int) key_u(g, "attention.head_count");
    o.n_kv = (int) key_u(g, "attention.head_count_kv");
    o.head_dim = (int) key_u(g, "attention.key_length");
    o.context_length = (int64_t) key_u(g, "context_length");
    o.eps = key_f(g, "attention.layer_norm_rms_epsilon");
    o.post_eps = key_f(g, "attention.post_norm_epsilon");
    o.output_mult = key_f(g, "output_multiplier");
    o.logit_softcap = key_f(g, "final_logit_softcapping");
    o.embed_norm = key_b(g, "embedding_norm");
    o.rope.rot = (int) key_u(g, "rope.dimension_count");
    o.rope.theta = key_f(g, "rope.freq_base");
    const int window = (int) key_u(g, "attention.sliding_window");
    std::vector<uint8_t> sliding, rope;
    if (!key_bools(g, "attention.sliding_window_pattern", sliding) || !key_bools(g, "attention.rope_layers", rope) ||
        (int) sliding.size() != o.n_layers || (int) rope.size() != o.n_layers) {
        err = "muse_glimmer: the layer patterns do not cover the layers";
        return o;
    }
    o.kinds.assign((size_t) o.n_layers, dense::Mixer::Attention);
    o.windows.assign((size_t) o.n_layers, 0);
    for (int il = 0; il < o.n_layers; ++il)
        if (sliding[(size_t) il]) o.windows[(size_t) il] = window;
    if (window <= 0) err = "muse_glimmer: attention.sliding_window is not positive";
    if (err.empty()) err = o.check();
    return o;
}

/// The pack's DFlash 2 block drafter (muse_glimmer.dflash.*) into the dense stack's shape; `d.present` stays false without
/// one. The per-layer window and rope flags of the target come from `geometry`.
inline bool block_meta(const GgufFile& g, dense::BlockDrafter& d, int H, int n_layers, std::string& err) {
    const auto u = [&](const char* k) { const MetaValue* v = g.get(std::string(kArch) + ".dflash." + k); return v ? (int) v->u : 0; };
    const auto f = [&](const char* k) { const MetaValue* v = g.get(std::string(kArch) + ".dflash." + k); return v ? (float) v->num() : 0.0f; };
    d.block = u("block_size");
    d.mask_id = u("mask_token_id");
    d.conv_group = u("conv_group");
    d.rank = u("selector_rank");
    d.top_k = u("selector_top_k");
    d.window = u("sliding_window");
    d.n_head = u("attention.head_count");
    d.n_kv = u("attention.head_count_kv");
    d.head_dim = u("attention.key_length");
    d.theta = f("rope.freq_base");
    d.eps = f("attention.layer_norm_rms_epsilon");
    const float dm = f("output_multiplier"), dc = f("final_logit_softcapping");
    d.output_mult = dm > 0.0f ? dm : 1.0f;
    d.logit_softcap = dc > 0.0f ? dc : 0.0f;
    const int n_blocks = u("block_count");
    d.target_layers.clear();
    if (const MetaValue* t = g.get(std::string(kArch) + ".dflash.target_layers"))
        for (const MetaValue& x : t->items) d.target_layers.push_back((int) x.u);
    bool targets_ok = !d.target_layers.empty();
    for (int tl : d.target_layers) targets_ok = targets_ok && tl >= 0 && tl < n_layers;
    const int ck = u("conv_kernel");
    const bool conv_ok = (ck == 0 && d.conv_group == 0) || (ck == 2 && d.conv_group > 0 && H % d.conv_group == 0);
    if (d.block < 2 || d.block > 16 || !targets_ok || !conv_ok || n_blocks <= 0 || d.n_kv <= 0 || d.n_head <= 0 ||
        d.n_head % d.n_kv != 0 || d.n_head / d.n_kv > 8 || (d.head_dim != 128 && d.head_dim != 256) || d.top_k <= 0 ||
        d.top_k > 64 || d.rank <= 0 || d.window <= 0) {
        err = "muse_glimmer: the pack's block drafter has a shape the engine does not run";
        return false;
    }
    d.layers.clear();
    for (int l = 0; l < n_blocks; ++l) d.layers.emplace_back();
    d.present = true;
    return true;
}

/// Per-layer flags of the target's layers: the sliding window size (0: full attention) and whether the layer rotates its
/// queries and keys.
struct LayerFlags {
    int window = 0;
    bool rope = true;
};
inline std::vector<LayerFlags> layer_flags(const GgufFile& g) {
    const int n = (int) key_u(g, "block_count");
    std::vector<uint8_t> sliding, rope;
    key_bools(g, "attention.sliding_window_pattern", sliding);
    key_bools(g, "attention.rope_layers", rope);
    std::vector<LayerFlags> out((size_t) n, LayerFlags{});
    for (int il = 0; il < n; ++il) {
        out[(size_t) il].window = il < (int) sliding.size() && sliding[(size_t) il] ? (int) key_u(g, "attention.sliding_window") : 0;
        out[(size_t) il].rope = il >= (int) rope.size() || rope[(size_t) il] != 0;
    }
    return out;
}

}  // namespace basalt::models::muse_glimmer
