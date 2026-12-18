// tests/models/muse_glimmer/adapter_test.cpp - what the muse_glimmer adapter answers, through the engine's own paths
// (CPU only): its architecture, its tokenizer split and its single-card modes.
#include "models/muse_glimmer/adapter.hpp"
#include "models/muse_glimmer/meta.hpp"

#include "basalt/model/adapter.hpp"
#include "basalt/program/options.hpp"

#include <cstdio>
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

int main() {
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
    const model::TokenNames n = ad.token_names();
    check(n.turn == "<|start|>" && n.image_pad == "<|patch|>" && n.video_pad == "<|video|>",
          "the Atem turn and media placeholders");
    if (g_failures) {
        std::printf("ADAPTER: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ADAPTER: ok\n");
    return 0;
}
