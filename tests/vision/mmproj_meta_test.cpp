// tests/vision/mmproj_meta_test.cpp - the projector metadata parser reads the optional Muse Glimmer video limits
// (clip.vision.video_max_frame_tokens / video_max_frames / video_fps) when the file states them and leaves them 0
// for older projector files. Host only: a minimal metadata-only GGUF.
#include "basalt/vision/mmproj.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace basalt;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

struct Gguf {
    std::vector<uint8_t> b;
    uint64_t n_kv = 0;
    template <class T> void num(T v) {
        const uint8_t* p = (const uint8_t*) &v;
        b.insert(b.end(), p, p + sizeof(T));
    }
    void str(const std::string& s) {
        num<uint64_t>(s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
    void key(const std::string& k, uint32_t t) { ++n_kv; str(k); num<uint32_t>(t); }
    void u32(const std::string& k, uint32_t v) { key(k, 4); num<uint32_t>(v); }
    void f32(const std::string& k, float v) { key(k, 6); num<float>(v); }
    void boolean(const std::string& k, bool v) { key(k, 7); num<uint8_t>(v ? 1 : 0); }
    void string(const std::string& k, const std::string& v) { key(k, 8); str(v); }
    void vec3f(const std::string& k, float a, float b_, float c) {
        key(k, 9); num<uint32_t>(6); num<uint64_t>(3);
        num<float>(a); num<float>(b_); num<float>(c);
    }
    void pattern() {
        key("clip.vision.window_attention_pattern", 9);
        num<uint32_t>(0); num<uint64_t>(50);
        for (int i = 0; i < 50; ++i) num<uint8_t>((i % 4 == 3 || i == 49) ? 0 : 1);
    }
    void header() {
        b.clear();
        n_kv = 0;
        num<uint32_t>(0x46554747u); num<uint32_t>(3); num<uint64_t>(0); num<uint64_t>(0);
    }
    void finish() {
        std::memcpy(b.data() + 16, &n_kv, sizeof n_kv);
    }
};

void common_tail(Gguf& g) {
    g.u32("clip.vision.image_size", 448);
    g.u32("clip.vision.patch_size", 14);
    g.u32("clip.vision.embedding_length", 1536);
    g.u32("clip.vision.feed_forward_length", 8960);
    g.u32("clip.vision.block_count", 50);
    g.u32("clip.vision.attention.head_count", 16);
    g.u32("clip.vision.spatial_merge_size", 2);
    g.u32("clip.vision.projection_dim", 6656);
    g.f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    g.u32("clip.vision.patch_temporal", 2);
    g.u32("clip.vision.pos_emb_height", 32);
    g.u32("clip.vision.pos_emb_width", 32);
    g.u32("clip.vision.window_grid", 32);
    g.boolean("clip.vision.use_ij_pos_encoding", true);
    g.u32("clip.vision.video_compression_ratio", 4);
    g.u32("clip.vision.adapter.in_size", 6144);
    g.u32("clip.vision.adapter.hidden_size", 4096);
    g.u32("clip.vision.perception_norm_epsilon", 1e-5f);
    g.u32("clip.vision.max_image_tokens", 4096);
    g.f32("clip.vision.rope.freq_base", 10000.f);
    g.vec3f("clip.vision.image_mean", .5f, .5f, .5f);
    g.vec3f("clip.vision.image_std", .5f, .5f, .5f);
    g.pattern();
}

std::filesystem::path temp_path(const char* name) {
    return std::filesystem::temp_directory_path() /
           (std::string("basalt_mmproj_meta_") + name + "_" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf");
}

bool write_and_open(const std::filesystem::path& path, int vmax_tokens, int vmax_frames, float vfps, bool with_video,
                    vision::Hparams& hp) {
    Gguf g;
    g.header();
    g.string("general.architecture", "clip");
    g.string("clip.vision.projector_type", "muse_glimmerv");
    common_tail(g);
    if (with_video) {
        g.u32("clip.vision.video_max_frame_tokens", (uint32_t) vmax_tokens);
        g.u32("clip.vision.video_max_frames", (uint32_t) vmax_frames);
        g.f32("clip.vision.video_fps", vfps);
    }
    g.finish();
    while (g.b.size() % 32 != 0) g.b.push_back(0);
    std::ofstream f(path, std::ios::binary);
    f.write((const char*) g.b.data(), (std::streamsize) g.b.size());
    f.close();
    vision::Mmproj mp;
    std::string err;
    if (!mp.open(core::FileRange{path.string(), 0, g.b.size()}, err, "muse_glimmerv")) {
        std::fprintf(stderr, "open %s: %s\n", path.c_str(), err.c_str());
        return false;
    }
    hp = mp.hp();
    return true;
}
}  // namespace

int main() {
    const auto with = temp_path("with");
    const auto without = temp_path("without");
    const auto bad = temp_path("bad");
    vision::Hparams hp{};
    check(write_and_open(with, 256, 600, 2.0f, true, hp), "a projector with the optional video keys opens");
    check(hp.video_max_frame_tokens == 256 && hp.video_max_frames == 600 && std::fabs(hp.video_fps - 2.f) < 1e-6f,
          "the three clip.vision.video_* keys are read");
    check(hp.use_ij_pos_encoding && hp.video_compression_ratio == 4 && hp.video_pool_factor == 2,
          "the 1.5 position/compression keys still parse alongside them");
    check(write_and_open(without, 0, 0, 0.f, false, hp), "an older projector without those keys opens");
    check(hp.video_max_frame_tokens == 0 && hp.video_max_frames == 0 && hp.video_fps == 0.f,
          "missing video limits stay 0 for the model defaults");
    check(write_and_open(bad, 256, 600, -1.0f, true, hp) == false, "a negative video fps is refused");
    std::error_code ec;
    std::filesystem::remove(with, ec);
    std::filesystem::remove(without, ec);
    std::filesystem::remove(bad, ec);
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
