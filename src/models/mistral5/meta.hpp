// src/models/mistral5/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test can
// check it without linking the model.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"

#include <initializer_list>
#include <string>

namespace basalt::models::mistral5 {

inline constexpr const char* kArch = "mistral5";

inline const MetaValue* key_any(const GgufFile& g, std::initializer_list<const char*> suffixes) {
    for (const char* s : suffixes)
        if (const MetaValue* v = g.get(std::string(kArch) + "." + s)) return v;
    return nullptr;
}

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string(kArch) + "." + suffix);
    return v ? v->u : 0;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch) return "architecture is '" + arch->s + "', this adapter requires '" + kArch + "'";
    for (const char* k : {"block_count", "embedding_length", "attention.head_count", "expert_count"})
        if (key_u(g, k) == 0) return std::string("missing or zero ") + kArch + "." + k;
    if (key_u(g, "expert_latent_length") == 0 && key_u(g, "expert_latent_dim") == 0)
        return std::string("missing or zero ") + kArch + ".expert_latent_length";
    if (key_u(g, "gdp.head_count") == 0 && key_u(g, "gdp.qk_head_count") == 0)
        return std::string("missing or zero ") + kArch + ".gdp.head_count";
    if (!key_any(g, {"layer_pattern", "hybrid_layer_pattern"}))
        return std::string("missing ") + kArch + ".layer_pattern";
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = kArch;
    d.n_layers = (int64_t) key_u(g, "block_count");
    d.n_embd = (int64_t) key_u(g, "embedding_length");
    d.n_expert = (int64_t) key_u(g, "expert_count");
    d.n_expert_used = (int64_t) key_u(g, "expert_used_count");
    d.n_ff_exp = (int64_t) key_u(g, "expert_feed_forward_length");
    d.n_expert_shared = (int64_t) key_u(g, "expert_shared_count");
    d.context_length = (int64_t) key_u(g, "context_length");
    d.n_vocab = (int64_t) key_u(g, "vocab_size");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    return d;
}

}  // namespace basalt::models::mistral5
