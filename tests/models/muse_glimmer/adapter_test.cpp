// tests/models/muse_glimmer/adapter_test.cpp - what the muse_glimmer adapter answers, through the engine's own paths
// (CPU only): its architecture, its tokenizer split and its single-card modes.
#include "models/muse_glimmer/adapter.hpp"
#include "models/muse_glimmer/meta.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/program/grammar/tool_form.hpp"
#include "basalt/program/options.hpp"

#include <cstdio>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

using namespace basalt;
using namespace basalt::models;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::unique_ptr<model::ModelAdapter> a = muse_glimmer::make_adapter();
    check(a != nullptr, "make_adapter() returns an adapter");
    if (!a) return 1;
    check(std::strcmp(a->arch(), muse_glimmer::kArch) == 0, "the adapter answers for the Basalt id");
    model::register_adapter(std::move(a));
    const model::ModelAdapter& ad = *model::find_adapter(muse_glimmer::kArch);
    check(ad.pretokenizer().split == &muse_glimmer::pretok_inkling2, "the pre-tokenizer is the inkling2 split");
    check(std::strcmp(ad.pretokenizer().name, "inkling2") == 0, "named as the pack's tokenizer.json names it");
    check(ad.pretokenizer().ignore_merges, "and ignores merges as its tokenizer.json sets it");
    const program::GpuModes m = ad.gpu_modes();
    check(m.peer == 0 && m.split == 0 && m.tensor == 0, "one card only");
    const model::KvFormats kf = ad.kv_formats();
    check(kf.size() >= 3 && std::strcmp(kf[0].name, "fp16") == 0 && std::strcmp(kf[1].name, "int8") == 0 && std::strcmp(kf[2].name, "nvfp4") == 0,
          "fp16 or the hybrid int8/NVFP4 cache");
    const model::TokenNames n = ad.token_names();
    check(n.turn == "<|start|>" && n.image_pad == "<|patch|>" && n.video_pad == "<|video|>",
          "the Atem turn and media placeholders");
    const program::grammar::ToolForm tf = ad.tool_form();
    check(tf.trigger == "<atem:function_calls>" && tf.text_end == "</atem:parameter>",
          "the Atem tool-call form names its trigger and raw-value close");
    // The pack's metadata, geometry and per-layer window / NoPE flags when a pack is given (argument or
    // BASALT_MUSE_GLIMMER_PACK); the meta JSON is all this reads, no GPU.
    const char* env = std::getenv("BASALT_MUSE_GLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    if (!pack.empty()) {
        core::ModelFile file;
        std::string err;
        if (!file.open(pack, err) || !file.load_meta(err) || !file.register_gguf_view(err)) {
            std::printf("FAIL: %s: %s\n", pack.c_str(), err.c_str());
            ++g_failures;
        } else {
            const GgufFile gg(pack);
            check(muse_glimmer::validate_meta(gg).empty(), "the pack's metadata validates");
            const model::ModelDesc d = muse_glimmer::describe_meta(gg);
            check(d.arch == "muse_glimmer" && d.n_layers == 52 && d.n_embd == 6656 && d.n_vocab == 202048 &&
                      d.context_length == 1048576, "the pack's shape is 52 layers, 6656 wide, 202048 vocabulary");
            dense::Geometry g = muse_glimmer::geometry(gg, err);
            check(err.empty(), "the pack's geometry is accepted");
            const float mult = 0.1961161345f;
            check(g.n_layers == 52 && g.n_embd == 6656 && g.n_ff == 19968 && g.n_head == 32 && g.n_kv == 2 &&
                      g.head_dim == 128 && g.eps == 1e-5f && g.post_eps == 1e-8f && g.logit_softcap == 20.0f &&
                      std::fabs(g.output_mult - mult) < 1e-5f && g.embed_norm && g.rope.rot == 128 &&
                      g.rope.theta == 500000.0f, "the geometry carries the model's epsilons, head width and logits' cap");
            check((int) g.kinds.size() == 52 &&
                      std::all_of(g.kinds.begin(), g.kinds.end(), [](dense::Mixer k) { return k == dense::Mixer::Attention; }),
                  "every layer is an attention layer");
            const std::vector<muse_glimmer::LayerFlags> f = muse_glimmer::layer_flags(gg);
            int swa = 0, full = 0;
            bool flags_ok = (int) f.size() == 52;
            for (int il = 0; il < 52 && flags_ok; ++il) {
                const bool is_full = il % 4 == 3;
                flags_ok = flags_ok && (f[(size_t) il].window == (is_full ? 0 : 2048)) && (f[(size_t) il].rope == !is_full);
                (is_full ? full : swa)++;
            }
            check(flags_ok && swa == 39 && full == 13, "39 sliding-window layers (window 2048) and 13 NoPE full layers");
            bool windows_ok = (int) g.windows.size() == 52;
            for (int il = 0; il < 52 && windows_ok; ++il) windows_ok = g.windows[(size_t) il] == (il % 4 == 3 ? 0 : 2048);
            check(windows_ok, "the geometry carries the per-layer sliding windows for the KV rings");
            check(dense::kv_format_for_layer(g, 0, 2) == 0 && dense::kv_format_for_layer(g, 3, 2) == 2 &&
                      dense::kv_format_for_layer(g, 0, 0) == 0, "sliding layers stay fp16 in a hybrid quantized run");
            if (const core::Json* hf = file.meta().get("hf_config")) {
                if (const core::Json* vc = hf->get("vision_config"); vc != nullptr && vc->is_object()) {
                    const core::Json* ij = vc->get("use_ij_pos_encoding");
                    const core::Json* vr = vc->get("video_compression_ratio");
                    check(ij != nullptr && ij->type == core::Json::Type::Bool && ij->b && vr != nullptr &&
                              vr->is_number() && vr->i64() == 4,
                          "the 1.5 vision config carries ij position encoding and video compression 4");
                }
            }
            dense::BlockDrafter bd;
            err.clear();
            check(muse_glimmer::block_meta(gg, bd, g.n_embd, g.n_layers, err), "the pack's DFlash 2 block drafter shape");
            check(bd.output_mult == 1.0f && bd.logit_softcap == 0.0f,
                  "the assistant leaves the drafter head logits unscaled (output_multiplier 1, no softcap)");
            check(bd.present && bd.block == 16 && bd.mask_id == 201818 && bd.conv_group == 16 && bd.rank == 256 &&
                      bd.top_k == 16 && bd.window == 2048 && bd.n_head == 32 && bd.n_kv == 8 && bd.head_dim == 128 &&
                      bd.target_layers == std::vector<int>({1, 13, 25, 37, 49}) && bd.layers.size() == 5,
                  "the drafter is 5 blocks, 16 rows, window 2048, selector rank 256 top-16, target layers 1,13,25,37,49");
        }
    }
    if (g_failures) {
        std::printf("ADAPTER: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ADAPTER: ok\n");
    return 0;
}
