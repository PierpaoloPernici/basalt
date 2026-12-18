// src/models/mistral5/pack.cpp - reads the Mistral 5 pack's meta section.
#include "models/mistral5/pack.hpp"

#include "basalt/model/pack_json.hpp"

#include <sstream>
#include <utility>

namespace basalt::models::mistral5 {
namespace {

using core::Json;
using namespace basalt::model::pack_json;

constexpr int kTypeMxfp4 = 39;

std::string role_name(const std::string& role, bool mtp) {
    if (mtp) {
        if (role == "enorm") return "enorm.weight";
        if (role == "hnorm") return "hnorm.weight";
        if (role == "norm") return "shared_head_norm.weight";
        if (role == "eh_proj") return "eh_proj.weight";
    }
    static const std::pair<const char*, const char*> kNames[] = {
        {"attn_norm", "attn_norm.weight"},
        {"ffn_norm", "ffn_norm.weight"},
        {"attn_read", "attn_read.weight"},
        {"attn_write", "attn_write.weight"},
        {"attn_retain", "attn_retain.weight"},
        {"ffn_read", "ffn_read.weight"},
        {"ffn_write", "ffn_write.weight"},
        {"ffn_retain", "ffn_retain.weight"},
        {"moe_norm", "moe_sc_norm.weight"},
        {"moe_read", "moe_sc_read.weight"},
        {"moe_router", "ffn_gate_inp.weight"},
        {"moe_router_bias", "ffn_exp_probs_b"},
        {"moe_lat_norm", "moe_up_norm.weight"},
        {"moe_lat_down", "moe_down_proj.weight"},
        {"moe_lat_up", "moe_up_proj.weight"},
        {"shexp_up", "ffn_up_shexp.weight"},
        {"shexp_down", "ffn_down_shexp.weight"},
        {"ffn_up", "ffn_up.weight"},
        {"ffn_down", "ffn_down.weight"},
        {"gdp_out", "gdp_out.weight"},
        {"gdp_a_log", "gdp_a_log.weight"},
        {"gdp_dt_bias", "gdp_dt_bias.weight"},
        {"gdp_norm", "gdp_o_norm.weight"},
        {"idx_q_norm", "idx_q_norm.weight"},
        {"idx_q_norm_b", "idx_q_norm.bias"},
        {"idx_k_norm", "idx_k_norm.weight"},
        {"idx_k_norm_b", "idx_k_norm.bias"},
        {"attn_out", "attn_output.weight"},
        {"idx_q", "idx_wq_b.weight"},
        {"idx_wk", "idx_wk.weight"},
        {"idx_w", "idx_weights.weight"},
    };
    for (const auto& [canonical, raw] : kNames)
        if (role == canonical) return raw;
    return {};
}

std::string gguf_name(const std::string& name) {
    static const std::pair<const char*, const char*> kGlobal[] = {
        {"token_embd", "token_embd.weight"},
        {"output", "output.weight"},
        {"output_norm", "output_norm.weight"},
        {"readout", "output_wide_read.weight"},
    };
    for (const auto& [canonical, raw] : kGlobal)
        if (name == canonical) return raw;
    if (name.rfind("blk.", 0) == 0) {
        const size_t dot = name.find('.', 4);
        if (dot == std::string::npos) return {};
        const std::string raw = role_name(name.substr(dot + 1), false);
        return raw.empty() ? std::string() : name.substr(0, dot + 1) + raw;
    }
    if (name.rfind("mtp.", 0) == 0) {
        const std::string raw = role_name(name.substr(4), true);
        return raw.empty() ? std::string() : "mtp." + raw;
    }
    return {};
}

bool parse_gguf_pattern(const std::string& pattern, std::vector<Block>& blocks, int& n_moe, std::string& err) {
    blocks.clear();
    n_moe = 0;
    int pack_block = 0;
    for (size_t i = 0; i < pattern.size();) {
        const char c = pattern[i];
        if (c != 'M' && c != '*') {
            err = std::string("layer pattern: sublayer ") + std::to_string(i) + " is '" + c + "' (M or * with optional E or - after it)";
            return false;
        }
        Block b;
        b.layer = (int) blocks.size();
        b.tensor_layer = pack_block;
        b.kind = c == 'M' ? Kind::Gdp : Kind::Sdsa;
        ++i;
        if (i < pattern.size() && pattern[i] == 'E') {
            b.moe = n_moe++;
            blocks.push_back(b);
            ++i;
            ++pack_block;
            continue;
        }
        if (i < pattern.size() && pattern[i] == '-') {
            blocks.push_back(b);
            Block mlp;
            mlp.layer = (int) blocks.size();
            mlp.tensor_layer = pack_block;
            mlp.kind = Kind::Mlp;
            blocks.push_back(mlp);
            ++i;
            ++pack_block;
            continue;
        }
        blocks.push_back(b);
        ++pack_block;
    }
    return true;
}

bool parse_layout(const std::string& text, int expected_lines, int n_layers, const std::vector<int>& expected_index,
                  bool check_index, uint64_t offset_delta, std::vector<ExpertLayer>& experts, int first, std::string& err) {
    std::istringstream in(text);
    std::string line;
    int n = 0;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        long long l, gu, dt;
        unsigned long long off, by;
        if (!(ls >> l >> gu >> dt >> off >> by) || l < 0 || gu != kTypeMxfp4 || dt != kTypeMxfp4 || by == 0) {
            err = "experts.layout: bad line '" + line + "'";
            return false;
        }
        if (check_index && (size_t) n < expected_index.size() && l != expected_index[(size_t) n]) {
            err = "experts.layout: line " + std::to_string(n) + " names layer " + std::to_string(l) + ", expected " +
                  std::to_string(expected_index[(size_t) n]);
            return false;
        }
        if (n >= expected_lines || first + n >= n_layers) {
            err = "experts.layout: too many lines";
            return false;
        }
        experts[(size_t) (first + n)] = {(int) gu, (int) dt, offset_delta + (uint64_t) off, (uint64_t) by};
        ++n;
    }
    if (n != expected_lines) {
        err = "experts.layout: " + std::to_string(n) + " lines, expected " + std::to_string(expected_lines);
        return false;
    }
    return true;
}

}  // namespace

bool parse_pattern(const std::string& pattern, std::vector<Block>& blocks, int& n_moe, std::string& err) {
    blocks.clear();
    n_moe = 0;
    for (size_t i = 0; i < pattern.size(); ++i) {
        const char c = pattern[i];
        Block b;
        b.layer = (int) i;
        if (c == 'M' || c == '*') {
            b.kind = c == 'M' ? Kind::Gdp : Kind::Sdsa;
            if (i + 1 < pattern.size() && pattern[i + 1] == 'E') {
                b.moe = n_moe++;
                ++i;
            }
        } else if (c == '-') {
            b.kind = Kind::Mlp;
        } else {
            err = std::string("layer pattern: sublayer ") + std::to_string(i) + " is '" + c + "' (M, *, - or E after a mixer)";
            return false;
        }
        blocks.push_back(b);
    }
    return true;
}

const TensorRef* Pack::find(const std::string& n) const {
    auto it = tensors.find(n);
    if (it != tensors.end()) return &it->second;
    if (!gguf_layout) return nullptr;
    const std::string alias = gguf_name(n);
    if (alias.empty()) return nullptr;
    it = tensors.find(alias);
    return it == tensors.end() ? nullptr : &it->second;
}

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "mistral5") {
        err = path + ": not a mistral5 pack";
        return false;
    }
    const Json* kv = meta.get("gguf_kv");
    const Json* tj = meta.get("tensors");
    if (!kv || !kv->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no gguf_kv / tensors";
        return false;
    }
    p.gguf_layout = kv->get("mistral5.layer_pattern") == nullptr;
    std::string missing;
    auto get = [&](const char* s, const char* alt = nullptr) -> const Json* {
        if (const Json* j = kv->get(std::string("mistral5.") + s)) return j;
        if (alt != nullptr)
            if (const Json* j = kv->get(std::string("mistral5.") + alt)) return j;
        if (missing.empty()) missing = std::string("mistral5.") + s + (alt != nullptr ? std::string(" (or ") + alt + ")" : "");
        return nullptr;
    };
    auto num = [&](const char* s, const char* alt = nullptr) {
        const Json* j = get(s, alt);
        return j && j->is_number() ? j->num() : 0.0;
    };
    auto opt = [&](const char* s, double d, const char* alt = nullptr) {
        const Json* j = kv->get(std::string("mistral5.") + s);
        if (!j && alt != nullptr) j = kv->get(std::string("mistral5.") + alt);
        return num_or(j, d);
    };
    Geometry& g = p.geo;
    if (const Json* j = get("layer_pattern", "hybrid_layer_pattern"); j && j->is_string()) g.pattern = j->s;
    g.n_embd = (int) num("embedding_length");
    g.n_ff = (int) num("feed_forward_length");
    g.n_vocab = (int) num("vocab_size");
    g.context_length = (int64_t) num("context_length");
    g.rms_eps = (float) num("attention.layer_norm_rms_epsilon");
    g.n_head = (int) num("attention.head_count");
    g.head_dim = (int) num("attention.key_length");
    g.idx_heads = (int) num("attention.indexer.head_count", "dsa.head_count");
    g.idx_dim = (int) num("attention.indexer.key_length", "dsa.head_dim");
    g.top_k = (int) num("attention.indexer.top_k", "dsa.top_k");
    g.idx_eps = (float) num("attention.indexer.layer_norm_epsilon", "dsa.norm_eps");
    g.gdp.heads = (int) num("gdp.head_count", "gdp.qk_head_count");
    g.gdp.n = (int) num("gdp.householder_count", "gdp.num_householder");
    g.gdp.conv = (int) num("gdp.conv_kernel");
    const int gk = (int) num("gdp.key_length", "gdp.qk_head_dim");
    const int gv = (int) num("gdp.value_length", "gdp.v_head_dim");
    const int streams = (int) num("residual.stream_count", "wide_residual.count");
    g.max_forget = (float) num("residual.max_forget", "wide_residual.max_forget");
    g.n_expert = (int) num("expert_count");
    g.n_used = (int) num("expert_used_count");
    g.n_ff_exp = (int) num("expert_feed_forward_length");
    g.n_latent = (int) num("expert_latent_length", "expert_latent_dim");
    g.routed_scale = (float) num("expert_weights_scale", "expert_weight_scale");
    g.clamp = (float) num("activation_clamp", "squared_relu_tanh_clamp_scale");
    g.mtp_layers = (int) opt("nextn_predict_layers", 0);
    g.mtp_depth = (int) opt("nextn_depth", 0);
    if (g.mtp_depth == 0 && g.mtp_layers > 0) g.mtp_depth = 3;
    if (kv->get("mistral5.vision.block_count")) {
        g.vision = true;
        g.v_layers = (int) num("vision.block_count");
        g.v_width = (int) num("vision.embedding_length");
        g.v_ff = (int) num("vision.feed_forward_length");
        g.v_heads = (int) num("vision.head_count");
        g.v_patch = (int) num("vision.patch_size");
        g.v_image = (int) num("vision.image_size");
        g.v_merge = (int) num("vision.spatial_merge_size");
        g.v_theta = (float) num("vision.rope.freq_base");
        g.img_token = (int) num("vision.image_token_id");
        g.img_break = (int) num("vision.image_break_token_id");
        g.img_end = (int) num("vision.image_end_token_id");
    }
    if (!missing.empty()) {
        err = path + ": meta.gguf_kv lacks " + missing;
        return false;
    }
    int n_moe = 0;
    if (p.gguf_layout) {
        if (!parse_gguf_pattern(g.pattern, g.blocks, n_moe, err)) return false;
    } else if (!parse_pattern(g.pattern, g.blocks, n_moe, err)) {
        return false;
    }
    g.n_moe = n_moe;
    if (g.n_embd % 256 || g.n_vocab <= 0 || g.n_ff % 256 || streams != kStreams || gk != kGdpK || gv != kGdpV ||
        g.gdp.n < 1 || g.gdp.n > kGdpMaxN || g.head_dim != kSdsaHeadDim || g.n_head > kSdsaMaxHeads ||
        g.idx_dim != kIdxDim || g.idx_heads > kIdxMaxHeads || g.n_expert > 512 || g.n_used > 16 || g.n_latent % 256 ||
        g.n_ff_exp % 256 || g.top_k <= 0 || g.top_k % 128) {
        err = path + ": a Mistral 5 geometry this engine does not run";
        return false;
    }
    if (g.vision && (g.v_width % 256 || g.v_heads <= 0 || g.v_width / g.v_heads != 128 || g.v_merge != 2)) {
        err = path + ": a vision tower this engine does not run";
        return false;
    }
    for (const auto& [name, t] : tj->members) {
        TensorRef r;
        r.name = name;
        r.type = t.get("type_id") ? (int) t.get("type_id")->num() : 0;
        if (const Json* sh = t.get("shape"))
            for (const Json& dd : sh->items) r.shape.push_back(dd.u64());
        r.bytes = t.get("bytes") ? (uint64_t) t.get("bytes")->num() : 0;
        const core::ModelFile::Section* sec = p.file.find("gguf");
        if (!sec || !t.get("offset")) {
            err = path + ": tensor " + name + " has no place in the gguf section";
            return false;
        }
        r.offset = sec->offset + t.get("offset")->u64();
        p.tensors.emplace(name, std::move(r));
    }

    const core::ModelFile::Section* esec = p.file.find("experts");
    if (!esec) {
        err = path + ": no experts section";
        return false;
    }
    p.experts_range = p.file.range("experts");
    std::vector<uint8_t> text;
    if (!p.file.read("experts.layout", text, err)) return false;
    const int n_layers = g.n_moe + (g.mtp_layers > 0 ? 1 : 0);
    p.experts.assign((size_t) n_layers, ExpertLayer{});
    const core::ModelFile::Section* msec = p.file.find("mtp/experts");
    if (msec) {
        p.experts_range.bytes = (msec->offset + msec->bytes) - p.experts_range.offset;
        std::vector<int> expected;
        for (const Block& b : g.blocks)
            if (b.moe >= 0) expected.push_back(b.tensor_layer >= 0 ? b.tensor_layer : b.layer);
        if (!parse_layout(std::string(text.begin(), text.end()), g.n_moe, n_layers, expected, p.gguf_layout, 0, p.experts, 0, err))
            return false;
        if (g.mtp_layers > 0) {
            std::vector<uint8_t> mtext;
            if (!p.file.read("mtp/experts.layout", mtext, err)) return false;
            if (!parse_layout(std::string(mtext.begin(), mtext.end()), 1, n_layers, {}, false,
                              msec->offset - esec->offset, p.experts, g.n_moe, err))
                return false;
        }
    } else {
        std::istringstream in(std::string(text.begin(), text.end()));
        std::string line;
        std::vector<bool> seen((size_t) n_layers, false);
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ls(line);
            long long l, gu, dt;
            unsigned long long off, by;
            if (!(ls >> l >> gu >> dt >> off >> by) || l < 0 || l >= n_layers || seen[(size_t) l] || gu != kTypeMxfp4 ||
                dt != kTypeMxfp4) {
                err = "experts.layout: bad line '" + line + "'";
                return false;
            }
            p.experts[(size_t) l] = {(int) gu, (int) dt, off, by};
            seen[(size_t) l] = true;
        }
        for (int l = 0; l < n_layers; ++l)
            if (!seen[(size_t) l]) {
                err = "experts.layout lists no experts for layer " + std::to_string(l);
                return false;
            }
    }
    return true;
}

}  // namespace basalt::models::mistral5
