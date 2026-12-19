// tools/vision/vision.cpp - the image half of the engine's multimodal path.
//
// Turns an image into the embeddings the text model reads in place of its <|image_pad|> tokens, with Basalt's own
// encoder (src/vision) and the model's mmproj file (vision encoder + projector).  The engine does the rest: it
// places the rows at the image's pad tokens and gives them their 2-D M-RoPE positions (see --serve GENI in
// src/program/serve/commands.cpp).
//
//   basalt-vision --model <model.basalt> [--gpu] [--threads N] [--max-tokens N]
//
// The projector is read in place from the model file's `vision/mmproj` section; nothing is copied out.
//
// Resident: prints "VIDEO on|off ..." (whether it reads video, video.hpp) and "READY <n_embd>", then per stdin line
//   ENC <image path> <output path>   ->  "OK <n_tokens> <nx> <ny> <ms>"  or  "ERR <message>"
//   ENCV <video> <output> [fps=F] [max_frames=N] [max_tokens=N]
//                                    ->  "OK <groups> <nx> <ny> <ms> <time,time,...>"  or  "ERR <message>"
//   QUIT
// The output file is  int32 {0x31455653 'SVE1', n_tokens, nx, ny, n_embd}  then float32 [n_tokens][n_embd],
// row i at grid position (x = i % nx, y = i / nx); a video's file is one such record per group, in time order, and
// its reply gives each group's time in seconds.
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifdef BASALT_VISION_CUDA
#include "basalt/vision/encoder_cuda.hpp"
#endif
#include "basalt/core/model_file.hpp"
#include "basalt/vision/encoder_cpu.hpp"
#include "basalt/vision/ffmpeg_api.hpp"
#include "basalt/vision/mmproj.hpp"
#include "basalt/vision/preprocess.hpp"
#include "basalt/vision/video.hpp"

namespace {

using namespace basalt::vision;

// One ENC path: quoted with the server's \\ and \" escapes, or an unquoted run up to the next space.
bool take_enc_path(std::string_view& rest, std::string& path) {
    path.clear();
    if (!rest.empty() && rest.front() == '"') {
        rest.remove_prefix(1);
        while (!rest.empty()) {
            const char c = rest.front();
            rest.remove_prefix(1);
            if (c == '"') return true;
            if (c == '\\') {
                if (rest.empty()) return false;
                path.push_back(rest.front());
                rest.remove_prefix(1);
            } else {
                path.push_back(c);
            }
        }
        return false;
    }
    const size_t sp = rest.find(' ');
    path.assign(rest.substr(0, sp));
    rest.remove_prefix(sp == std::string_view::npos ? rest.size() : sp);
    return !path.empty();
}

// "ENC <image> <out>": each path may be quoted (the server quotes one that contains a space, with \\ and \" escapes);
// an unquoted image path ends at the last space before the output path, for a hand-written line.
bool parse_enc(const std::string& line, std::string& img, std::string& out) {
    if (line.rfind("ENC ", 0) != 0) return false;
    std::string_view rest(line);
    rest.remove_prefix(4);
    if (rest.find('"') == std::string_view::npos) {
        const size_t sp = rest.rfind(' ');
        if (sp == std::string_view::npos || sp == 0) return false;
        img.assign(rest.substr(0, sp));
        out.assign(rest.substr(sp + 1));
        return !img.empty() && !out.empty();
    }
    if (!take_enc_path(rest, img)) return false;
    while (!rest.empty() && rest.front() == ' ') rest.remove_prefix(1);
    if (!take_enc_path(rest, out)) return false;
    while (!rest.empty() && rest.front() == ' ') rest.remove_prefix(1);
    return rest.empty() && !img.empty() && !out.empty();
}

const char* const kUsage =
    "usage: basalt-vision --model <model.basalt> [--gpu] [--threads N] [--max-tokens N]\n"
    "  reads the projector in place from the model file's vision/mmproj section;\n"
    "  reads \"ENC <image> <output>\" lines on stdin and writes each image's embeddings to <output>,\n"
    "  and \"ENCV <video> <output> [fps=F] [max_frames=N] [max_tokens=N]\" lines, one record per group;\n"
    "  --gpu runs the encoder on the GPU, else on the CPU\n";

}  // namespace

int main(int argc, char** argv) {
    std::string model;
    bool gpu = false;
    int threads = 0, max_tokens = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") {
            std::printf("%s", kUsage);
            return 0;
        }
        if (a == "--model") model = next();
        else if (a == "--gpu") gpu = true;
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--max-tokens") max_tokens = std::atoi(next().c_str());
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (model.empty()) {
        std::fprintf(stderr, "%s", kUsage);
        return 2;
    }
#ifdef BASALT_VISION_CUDA
    if (gpu) {                    // a build made for another card says so here, before it reads any model file
        std::string perr;
        if (!probe_device(perr)) {
            std::printf("ERR this build cannot run on this card: %s\n", perr.c_str());
            std::fflush(stdout);
            return 1;
        }
    }
#endif
    const auto load_t0 = std::chrono::steady_clock::now();
    std::string err;
    Mmproj mp;
    basalt::core::ModelFile file;
    if (!file.open(model, err, true) || file.range("vision/mmproj").empty()) {
        if (err.empty()) err = model + " has no vision/mmproj section";
        std::printf("ERR cannot load the vision encoder: %s\n", err.c_str());
        std::fflush(stdout);
        return 1;
    }
    std::string projector = "qwen3vl_merger";
    if (file.load_meta(err)) {
        if (const basalt::core::Json* v = file.meta().get("vision");
            v != nullptr && v->is_object()) {
            if (const basalt::core::Json* pj = v->get("projector"); pj != nullptr && pj->is_string() && !pj->s.empty())
                projector = pj->s;
        }
    }
    if (!mp.open(file.range("vision/mmproj"), err, projector.c_str())) { std::printf("ERR cannot load the vision encoder %s: %s\n", model.c_str(), err.c_str()); std::fflush(stdout); return 1; }
    const bool muse = mp.projector() == "muse_glimmerv";
    const Hparams& hp = mp.hp();
    Geometry geo;
    if (muse) {
        geo.patch = hp.patch;
        geo.merge = hp.merge;
        geo.min_tokens = 0;
        geo.max_tokens = hp.max_image_tokens > 0 ? hp.max_image_tokens : 4096;
        geo.temporal_outer = true;
        geo.raster = true;
    }
    if (max_tokens > 0) geo.max_tokens = std::max(max_tokens, geo.min_tokens);
    if (threads <= 0) threads = (int) std::max(1u, std::thread::hardware_concurrency() / 2);
    CpuEncoder cpu;
#ifdef BASALT_VISION_CUDA
    CudaEncoder cuda;
#endif
    if (gpu) {
#ifdef BASALT_VISION_CUDA
        // Sized and warmed at the largest picture before READY: the engine is started after this process and sizes
        // its expert cache from the memory that is left, so nothing may be allocated later.
        if (!cuda.init(mp, geo.max_tokens, err)) { std::printf("ERR cannot load the vision encoder: %s\n", err.c_str()); std::fflush(stdout); return 1; }
        mp.release();   // the weights are on the device: give the mapped file back
#else
        std::printf("ERR this build has no GPU encoder\n");
        std::fflush(stdout);
        return 1;
#endif
    } else if (!cpu.init(mp, threads, true, false, err)) {
        std::printf("ERR cannot load the vision encoder: %s\n", err.c_str());
        std::fflush(stdout);
        return 1;
    }
    auto encode = [&](const std::vector<float>& patches, Size sz, std::vector<float>& out) {
#ifdef BASALT_VISION_CUDA
        if (gpu) return cuda.encode(patches, sz, out);
#endif
        return cpu.encode(patches, sz, out);
    };
    auto encode_image = [&](const Image& img, std::vector<float>& out, int& nx, int& ny) -> bool {
        const int f = geo.patch * geo.merge;
        if (muse) {
            const Size sz = fit_size_ratio(img.w, img.h, geo.patch, geo.merge, geo.max_tokens);
            if (sz.w <= 0 || sz.h <= 0) return false;
            const Image canvas = resize_lanczos_to(img, sz.w, sz.h);
#ifdef BASALT_VISION_CUDA
            const bool ok = gpu ? cuda.encode_padded(canvas, out) : cpu.encode_padded(canvas, out);
#else
            const bool ok = cpu.encode_padded(canvas, out);
#endif
            nx = sz.w / f; ny = sz.h / f;
            return ok;
        }
        const Size sz = fit_size(img.w, img.h, geo);
        std::vector<float> planar, patches;
        normalize_planar(to_canvas(img, sz), planar);
        patchify(planar, sz, geo, patches);
#ifdef BASALT_VISION_CUDA
        const bool ok = gpu ? cuda.encode(patches, sz, out) : cpu.encode(patches, sz, out);
#else
        const bool ok = cpu.encode(patches, sz, out);
#endif
        nx = sz.w / f; ny = sz.h / f;
        return ok;
    };
    std::fprintf(stderr, "basalt-vision: model files loaded in %.1f s\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count());
    if (gpu) {
        const auto warm_t0 = std::chrono::steady_clock::now();
        const int side = muse ? 448 : 2048;
        const Image gray{side, side, std::vector<uint8_t>((size_t) side * side * 3, 128)};
        std::vector<float> out;
        int nx = 0, ny = 0;
        const bool ok = encode_image(gray, out, nx, ny);
        std::fprintf(stderr, "basalt-vision: warmed up at %d image tokens%s in %.1f s\n", nx * ny, ok ? "" : " (failed)",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - warm_t0).count());
    } else {
        std::fprintf(stderr, "basalt-vision: on the CPU, %d threads, no warm-up\n", threads);
    }
    const int n_embd = mp.hp().proj;
    std::printf("%s\n", video_line().c_str());
    std::printf("READY %d\n", n_embd);
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        if (line.rfind("ENCV ", 0) == 0) {
            const auto t0 = std::chrono::steady_clock::now();
            std::string vid_path, out_path;
            VideoOptions vo;
            if (muse) {
                vo.ratio_resize = true;
                vo.patch = geo.patch;
                vo.merge = geo.merge;
                vo.pool_factor = hp.video_pool_factor > 0 ? hp.video_pool_factor : 1;
                vo.max_frame_tokens = hp.video_max_frame_tokens > 0 ? hp.video_max_frame_tokens : 256;
                vo.max_frames = hp.video_max_frames > 0 ? hp.video_max_frames : 600;
                vo.fps = hp.video_fps > 0.f ? (double) hp.video_fps : 2.0;
                vo.truncate_sampling = true;
                vo.temporal_outer = true;
                vo.raster_patches = true;
                vo.first_frame_timestamps = true;
                vo.lanczos = true;
                vo.group_tokens = vo.max_frame_tokens;
            } else {
                vo.group_tokens = geo.max_tokens;
            }
            vo.gpu = gpu ? 0 : -1;   // NVDEC on the encoder's own card, in its context
#ifdef BASALT_VISION_CUDA
            if (gpu) vo.cuda_context = current_context();
#endif
            Video v;
            if (!parse_encv(line, vid_path, out_path, vo, err) || !read_video(vid_path, vo, v, err)) {
                std::printf("ERR %s\n", err.c_str());
                std::fflush(stdout);
                continue;
            }
            std::vector<float> patches, out;
            patchify_video(v.frames, (int) v.indices.size(), v.canvas, geo, patches);
            std::vector<uint8_t>().swap(v.frames);   // release decoded RGB frames before group encoding
            const int f = muse ? geo.patch * geo.merge * (hp.video_pool_factor > 0 ? hp.video_pool_factor : 1) : 32;
            const int nx = v.canvas.w / f, ny = v.canvas.h / f, n = nx * ny;
            const int groups = v.groups();
            const size_t per = groups > 0 ? patches.size() / (size_t) groups : 0;
            FILE* o = std::fopen(out_path.c_str(), "wb");
            bool ok = o != nullptr;
            for (int gi = 0; ok && gi < groups; ++gi) {
                const std::vector<float> group(patches.begin() + (ptrdiff_t) (gi * per),
                                               patches.begin() + (ptrdiff_t) ((gi + 1) * per));
                const int32_t hdr[5] = {0x31455653, n, nx, ny, n_embd};
                ok = encode(group, v.canvas, out) && std::fwrite(hdr, sizeof hdr, 1, o) == 1 &&
                     std::fwrite(out.data(), sizeof(float) * (size_t) n_embd, (size_t) n, o) == (size_t) n;
            }
            if (o) std::fclose(o);
            if (!ok) { std::printf("ERR the video could not be encoded to %s\n", out_path.c_str()); std::fflush(stdout); continue; }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::printf("OK %d %d %d %.0f %s\n", groups, nx, ny, ms, times_text(group_times(v.indices, v.fps, muse)).c_str());
            std::fflush(stdout);
            continue;
        }
        std::string img_path, out_path;
        if (!parse_enc(line, img_path, out_path)) { std::printf("ERR expected: ENC <image> <output>\n"); std::fflush(stdout); continue; }
        const auto t0 = std::chrono::steady_clock::now();
        std::ifstream f(img_path, std::ios::binary);
        const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        const bool read_ok = static_cast<bool>(f);
        f.close();   // the caller removes the input once it has the reply
        Image img;
        if (!read_ok || bytes.empty() || !decode_image(bytes.data(), bytes.size(), img, err)) {
            std::printf("ERR cannot read the image %s\n", img_path.c_str());
            std::fflush(stdout);
            continue;
        }
        std::vector<float> out;
        int nx = 0, ny = 0;
        if (!encode_image(img, out, nx, ny)) { std::printf("ERR the vision encoder failed\n"); std::fflush(stdout); continue; }
        const int n = nx * ny;
        FILE* o = std::fopen(out_path.c_str(), "wb");
        if (!o) { std::printf("ERR cannot write %s (errno %d)\n", out_path.c_str(), errno); std::fflush(stdout); continue; }
        const int32_t hdr[5] = {0x31455653, n, nx, ny, n_embd};
        const bool ok = std::fwrite(hdr, sizeof hdr, 1, o) == 1 &&
                        std::fwrite(out.data(), sizeof(float) * (size_t) n_embd, (size_t) n, o) == (size_t) n;
        std::fclose(o);
        if (!ok) { std::printf("ERR short write to %s\n", out_path.c_str()); std::fflush(stdout); continue; }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("OK %d %d %d %.0f\n", n, nx, ny, ms);
        std::fflush(stdout);
    }
    return 0;
}
