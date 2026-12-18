// src/models/muse_glimmer/adapter.cpp - the Muse Glimmer 1.5 adapter: registers the architecture and hands out its loader.
#include "models/muse_glimmer/adapter.hpp"

#include "models/muse_glimmer/loaded.hpp"
#include "models/muse_glimmer/sizing.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/kv_formats.hpp"
#include "basalt/program/options.hpp"

#include <optional>
#include <string>

namespace basalt::models::muse_glimmer {
namespace {

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Loaded>(); }
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override { muse_glimmer::plan_memory(ask, out); }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "muse_glimmer"}; }
    // the pack's tokenizer.json names the o200k split `inkling2` and sets ignore_merges
    PreTokenizer pretokenizer() const override { return {"inkling2", pretok_inkling2, true}; }
    // the template's Atem tool-call dialect (serve/models/muse_glimmer.py reads the same form)
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<atem:function_calls>\n";
        f.call_close = "</atem:function_calls>";
        f.fn_open = "<atem:invoke name=\"";
        f.fn_mid = "\">\n";
        f.fn_close = "</atem:invoke>\n";
        f.param_open = "<atem:parameter name=\"";
        f.param_mid_text = f.param_mid_value = "\">";
        f.param_close = "</atem:parameter>\n";
        f.text_end = "</atem:parameter>";
        f.trigger = "<atem:function_calls>";
        return f;
    }
    // the Atem turn and media placeholders; <|eot|> and <|end_of_text|> end the turn (<|eom|> only a block)
    model::TokenNames token_names() const override {
        return {{"<|end_of_text|>", "<|eot|>"}, "<|start|>", "<|patch|>", "<|video|>", "assistant", "system"};
    }
    // one card only for now
    program::GpuModes gpu_modes() const override { return {0, 0, 0}; }
    int max_slots() const override { return kMaxRunning; }
    bool pooled_slots(const program::CommonOptions& o) const override { return o.kv_resident == 0; }
    bool reads_beside(const program::CommonOptions&) const override { return true; }

    // the pack's drafter runs in windows of up to its block (16 rows) unless --spec says otherwise (0 or 1: plain decode)
    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec >= 2 ? o.spec : 0;
        return has_drafter(o.model) ? default_spec() : 0;
    }
    // fp16, or a hybrid cache: the 39 sliding-window layers stay fp16 and the 13 full layers take int8 or NVFP4
    model::KvFormats kv_formats() const override { return {{"fp16"}, {"int8"}, {"nvfp4"}}; }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt muse_glimmer")) return code;
        if (o.kv != "fp16" && o.kv_resident > 0) {
            basalt::log::error("basalt muse_glimmer", "--kv-resident %lld: not with --kv %s (the hybrid cache keeps its sliding rings on the card)",
                               (long long) o.kv_resident, o.kv.c_str());
            return 2;
        }
        if (o.kv_resident < 0) {
            basalt::log::error("basalt muse_glimmer", "--kv-resident %lld: cells per attention layer kept in VRAM, or 0 (all)",
                               (long long) o.kv_resident);
            return 2;
        }
        if (o.spec_given && (o.spec < 0 || o.spec > 16)) {
            basalt::log::error("basalt muse_glimmer", "--spec %d: 0 (off) to 16", o.spec);
            return 2;
        }
        if (!o.spec_given) o.spec = has_drafter(o.model) ? default_spec() : 0;
        if (o.spec >= 2 && !has_drafter(o.model)) {
            basalt::log::warn("basalt muse_glimmer", "--spec %d off: the pack has no drafter layer", o.spec);
            o.spec = 0;
        }
        return std::nullopt;
    }

private:
    static constexpr int kMaxRunning = 64;
    static constexpr int default_spec() { return 16; }
    static bool has_drafter(const std::string& path) {
        core::ModelFile file;
        std::string err;
        if (path.empty() || !file.open(path, err) || !file.load_meta(err)) return false;
        const core::Json* t = file.meta().get("tensors");
        return t != nullptr && t->get("dflash.fc.0.weight") != nullptr;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::muse_glimmer
