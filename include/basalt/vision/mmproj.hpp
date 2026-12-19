// basalt/vision/mmproj.hpp - the vision projector file (GGUF, architecture "clip"): hyper-parameters and tensors.
//
// Opened read-only and mapped; tensor data stays in the mapping.  Only the layout the Qwen3-VL style encoder uses
// is checked, and a file that does not match is refused with the reason.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/platform/mapped_file.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::vision {

struct TensorRef {
    std::string name;
    uint32_t type = 0;               ///< ggml type id: 0 F32, 1 F16, 30 BF16
    std::vector<int64_t> ne;         ///< ggml order: ne[0] is the contiguous axis
    const void* data = nullptr;
    size_t bytes = 0;
    int64_t elems() const { int64_t n = 1; for (int64_t d : ne) n *= d; return n; }
};

struct Hparams {
    int image_size = 0, patch = 0, embd = 0, ffn = 0, layers = 0, heads = 0, merge = 0, proj = 0;
    int min_pixels = 0;   ///< smallest input area in pixels, when the file states one
    float eps = 0.f;
    float rope_theta = 0.f;   ///< the rotary base, when the file states one (clip.vision.rope.freq_base)
    float mean[3] = {0, 0, 0}, std[3] = {1, 1, 1};
    // optional encoders (muse_glimmerv):
    int patch_temporal = 1, pos_h = 0, pos_w = 0, window_grid = 0;
    int adapter_in = 0, adapter_hidden = 0, max_image_tokens = 0;
    float perception_eps = 0.f;
    bool use_ij_pos_encoding = false;    ///< clip.vision.use_ij_pos_encoding: patch (row, col) resampling order
    int video_compression_ratio = 1;     ///< clip.vision.video_compression_ratio: spatial pooling before pixel shuffle
    int video_pool_factor = 1;           ///< sqrt(video_compression_ratio)
    int video_max_frame_tokens = 0;      ///< clip.vision.video_max_frame_tokens (0 when the file does not state it)
    int video_max_frames = 0;            ///< clip.vision.video_max_frames (0 when the file does not state it)
    float video_fps = 0.f;               ///< clip.vision.video_fps (0 when the file does not state it)
    std::vector<int> window_attention;   ///< clip.vision.window_attention_pattern: 1 window attention, 0 full
};

class Mmproj {
public:
    Mmproj() = default;
    ~Mmproj();
    Mmproj(const Mmproj&) = delete;
    Mmproj& operator=(const Mmproj&) = delete;

    /// Reads the projector GGUF at `range` in place (a whole file, or the `vision/mmproj` section of a .basalt; mapped
    /// when the file system refuses unbuffered reads), parses the header and checks it is the `projector` type.  False
    /// with `err` otherwise.
    bool open(const core::FileRange& range, std::string& err, const char* projector = "qwen3vl_merger");

    /// Drops the file's bytes: tensor pointers are invalid afterwards, hp() stays.  For callers that copied the weights.
    void release();

    const Hparams& hp() const { return hp_; }
    /// The `projector` the file was opened as (the name its model asked for).
    const std::string& projector() const { return projector_; }
    /// Overrides the vision encoding options a pack's config carries when its projector file predates them.
    bool set_encoding_options(bool use_ij_pos_encoding, int video_compression_ratio, std::string& err);

    /// A tensor by name; null when absent.
    const TensorRef* find(const std::string& name) const;
    /// A required tensor of the given type and element count (ne product); null with `err` set otherwise.
    const TensorRef* need(const std::string& name, uint32_t type, int64_t elems, std::string& err) const;

private:
    void* map_ = nullptr;
    platform::MappedFile mapping_;   ///< the file's view, when `map_` is one
    bool mapped_ = false;   ///< `map_` is a file mapping (else allocated memory the file was read into)
    size_t size_ = 0;
    Hparams hp_;
    std::string projector_;
    std::map<std::string, TensorRef> tensors_;
};

}  // namespace basalt::vision
