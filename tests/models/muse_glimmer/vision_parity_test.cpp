// tests/models/muse_glimmer/vision_parity_test.cpp - the Muse Glimmer vision tower through the pack's vision/mmproj:
// the 1.5 use_ij position order on a non-square picture (the embed tap's spatial deltas against the position table) and
// the video compression ratio 4 path (2x2 pool before pixel shuffle, then the adapter) against an independent CPU
// reference built from the same post-ln rows and adapter weights; the CPU encoder against the GPU path; and, when a
// second argument points at a directory made by `tools/muse_glimmer_vision_reference.py --dump DIR`, all 50 layer taps,
// post_ln and the picture/video outputs against that 50-layer float32 NumPy oracle. Needs a Muse Glimmer pack (argument
// or BASALT_MUSE_GLIMMER_PACK) and a GPU; exits 77 without either.
#include "basalt/core/model_file.hpp"
#include "basalt/vision/encoder_cpu.hpp"
#include "basalt/vision/encoder_cuda.hpp"
#include "basalt/vision/preprocess.hpp"
#include "basalt/vision/video.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

using namespace basalt;

namespace {
constexpr int E = 1536, PROJ = 6656;
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}
float bf16f(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t f32bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
float bf16r(float f) { return bf16f(f32bf16(f)); }

bool load_npy(const std::string& path, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[6];
    f.read(magic, 6);
    if (!f || std::memcmp(magic, "\x93NUMPY", 6) != 0) return false;
    unsigned char ver[2];
    f.read((char*) ver, 2);
    uint32_t hlen = 0;
    if (ver[0] == 1) {
        unsigned char b[2];
        f.read((char*) b, 2);
        hlen = (uint32_t) (b[0] | (b[1] << 8));
    } else {
        unsigned char b[4];
        f.read((char*) b, 4);
        hlen = (uint32_t) b[0] | ((uint32_t) b[1] << 8) | ((uint32_t) b[2] << 16) | ((uint32_t) b[3] << 24);
    }
    std::string header(hlen, '\0');
    f.read(header.data(), (std::streamsize) hlen);
    if (!f || header.find("'<f4'") == std::string::npos) return false;
    const size_t lp = header.find('('), rp = header.find(')', lp);
    if (lp == std::string::npos || rp == std::string::npos) return false;
    size_t total = 1;
    for (size_t i = lp + 1; i < rp;) {
        while (i < rp && !std::isdigit((unsigned char) header[i])) ++i;
        if (i >= rp) break;
        size_t v = 0;
        while (i < rp && std::isdigit((unsigned char) header[i])) v = v * 10 + (size_t) (header[i++] - '0');
        total *= v;
    }
    out.resize(total);
    f.read((char*) out.data(), (std::streamsize) (total * sizeof(float)));
    return (bool) f;
}

void taps_of(int side, int size, int i, int& i0, int& i1, float& w0, float& w1) {
    const float src = ((float) i + 0.5f) * (float) side / (float) size - 0.5f;
    const float fl = std::floor(src);
    const int a = (int) fl;
    float a0 = std::max(1.0f - std::fabs(src - fl), 0.0f);
    float a1 = std::max(1.0f - std::fabs(src - fl - 1.0f), 0.0f);
    if (a < 0 || a >= side) a0 = 0.0f;
    if (a + 1 < 0 || a + 1 >= side) a1 = 0.0f;
    i0 = std::min(std::max(a, 0), side - 1);
    i1 = std::min(std::max(a + 1, 0), side - 1);
    w0 = a0;
    w1 = a1;
}

// one BF16 weight matrix row product against BF16-representable rows in float32 accumulation, the reference adapter's
// input/output are BF16 rows (the GPU's cublas gemm runs BF16 inputs with fp32 accumulation)
void gemm_bf16_rows(const std::vector<float>& x, const uint16_t* w, int rows, int K, std::vector<float>& y) {
    y.assign((size_t) rows, 0.0f);
    for (int r = 0; r < rows; ++r) {
        const uint16_t* wr = w + (size_t) r * K;
        double s = 0.0;
        for (int k = 0; k < K; ++k) s += (double) bf16f(wr[k]) * (double) x[(size_t) k];
        y[(size_t) r] = (float) s;
    }
}
std::vector<float> round_rows(const std::vector<float>& x) {
    std::vector<float> o(x.size());
    for (size_t i = 0; i < x.size(); ++i) o[i] = bf16r(x[i]);
    return o;
}
}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSE_GLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    const std::string ref_dir = argc > 2 ? argv[2] : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Muse Glimmer pack (argument or BASALT_MUSE_GLIMMER_PACK) or no GPU\n");
        return 77;
    }
    core::ModelFile file;
    std::string err;
    if (!file.open(pack, err)) {
        std::fprintf(stderr, "%s: %s\n", pack.c_str(), err.c_str());
        return 1;
    }
    vision::Mmproj mp;
    if (!mp.open(file.range("vision/mmproj"), err, "muse_glimmerv")) {
        std::fprintf(stderr, "vision: %s\n", err.c_str());
        return 1;
    }
    check(mp.hp().use_ij_pos_encoding, "the pack's projector carries clip.vision.use_ij_pos_encoding = 1");
    check(mp.hp().video_compression_ratio == 4 && mp.hp().video_pool_factor == 2,
          "the pack's projector carries clip.vision.video_compression_ratio = 4 (pool factor 2)");
    vision::CudaEncoder enc;
    if (!enc.init(mp, 16, err)) {
        std::fprintf(stderr, "encoder init: %s\n", err.c_str());
        return 1;
    }
    const int w = 112, h = 56, gx = w / 14, gy = h / 14, n = gx * gy;   // 8x4 patches, 4x2 merged picture tokens
    vision::Image gray{w, h, std::vector<uint8_t>((size_t) w * h * 3, 128)};
    std::vector<float> rows;
    std::map<std::string, std::vector<float>> taps;
    auto tap = [&](const std::string& name, const float* p, size_t count) { taps[name].assign(p, p + count); };
    if (!enc.encode_padded(gray, rows, tap)) {
        std::fprintf(stderr, "encode_padded: %s\n", enc.last_error().c_str());
        return 1;
    }
    check(rows.size() == (size_t) 8 * PROJ, "the non-square picture makes 8 x 6656 rows");
    const auto it = taps.find("embed");
    check(it != taps.end() && it->second.size() == (size_t) n * E, "the embedding tap holds 8 x 4 patch rows");
    if (it != taps.end() && it->second.size() == (size_t) n * E) {
        // constant picture: every patch gets the same patch product, so embed[row] - embed[0] is the position table's
        // bilinear difference in the 1.5 ij order. The position table is [32][32][1536] F32 in the projector file.
        const vision::TensorRef* pt = mp.find("v.position_embd.weight");
        if (!pt || pt->type != 0 || pt->bytes != (size_t) 32 * 32 * E * 4) {
            check(false, "the projector's position table is F32 [32][32][1536]");
        } else {
            const float* table = (const float*) pt->data;
            const std::vector<float>& emb = it->second;
            int ay0, ay1, ax0, ax1;
            float awy0, awy1, awx0, awx1;
            taps_of(32, gy, 0, ay0, ay1, awy0, awy1);
            taps_of(32, gx, 0, ax0, ax1, awx0, awx1);
            const float aw00 = awy0 * awx0, aw01 = awy0 * awx1, aw10 = awy1 * awx0, aw11 = awy1 * awx1;
            double worst = 0;
            for (int py = 0; py < gy; ++py)
                for (int px = 0; px < gx; ++px) {
                    const int orig = py * gx + px;
                    int y0, y1, x0, x1;
                    float wy0, wy1, wx0, wx1;
                    taps_of(32, gy, py, y0, y1, wy0, wy1);
                    taps_of(32, gx, px, x0, x1, wx0, wx1);
                    const float w00 = wy0 * wx0, w01 = wy0 * wx1, w10 = wy1 * wx0, w11 = wy1 * wx1;
                    for (int c = 0; c < E; ++c) {
                        const auto p = [&](int y, int x) { return table[((size_t) y * 32 + x) * E + c]; };
                        const float d0 = aw00 * p(ay0, ax0) + aw01 * p(ay0, ax1) + aw10 * p(ay1, ax0) + aw11 * p(ay1, ax1);
                        const float d1 = w00 * p(y0, x0) + w01 * p(y0, x1) + w10 * p(y1, x0) + w11 * p(y1, x1);
                        worst = std::max(worst, std::fabs(((double) emb[(size_t) orig * E + c] - emb[(size_t) c]) - (double) (d1 - d0)));
                    }
                }
            std::printf("vision embed ij deltas 8x4: max abs %.3g\n", worst);
            check(worst < 2e-3, "the embed tap's position deltas match the 1.5 ij table on a non-square picture");
        }
    }

    // --- video compression ratio 4: a still looped as a two-frame group pools its post-ln 2x2 blocks before pixel
    // shuffle; build the same pool + shuffle + adapter on the CPU from the image path's post-ln tap and compare.
    const int pgx = gx / 2, pgy = gy / 2, m = (gx / 4) * (gy / 4);   // 2 rows expected
    std::vector<uint8_t> pattern((size_t) w * h * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int c = 0; c < 3; ++c) pattern[((size_t) y * w + x) * 3 + c] = (uint8_t) ((x * 7 + y * 13 + c * 53) % 256);
    vision::Image still{w, h, pattern};
    rows.clear();
    taps.clear();
    if (!enc.encode_padded(still, rows, tap)) {
        std::fprintf(stderr, "encode_padded (still): %s\n", enc.last_error().c_str());
        return 1;
    }
    const auto pl = taps.find("post_ln");
    check(pl != taps.end() && pl->second.size() == (size_t) n * E, "the image path's post_ln tap is 8 x 4 patches");
    vision::Geometry geo;
    geo.patch = 14; geo.merge = 2; geo.min_tokens = 0; geo.max_tokens = 256; geo.temporal_outer = true; geo.raster = true;
    std::vector<uint8_t> frames((size_t) 2 * w * h * 3);
    std::memcpy(frames.data(), pattern.data(), pattern.size());
    std::memcpy(frames.data() + pattern.size(), pattern.data(), pattern.size());
    std::vector<float> patches;
    vision::patchify_video(frames, 2, vision::Size{w, h}, geo, patches);
    std::vector<float> video_rows;
    if (!enc.encode(patches, vision::Size{w, h}, video_rows)) {
        std::fprintf(stderr, "encode (video group): %s\n", enc.last_error().c_str());
        return 1;
    }
    check(video_rows.size() == (size_t) m * PROJ, "the 8x4 video group pools to 2 x 6656 rows (compression 4)");
    if (video_rows.size() == (size_t) m * PROJ && pl != taps.end() && pl->second.size() == (size_t) n * E) {
        // pool 2x2 of the post-ln raster rows, rounded BF16
        std::vector<float> pooled((size_t) pgx * pgy * E);
        for (int by = 0; by < pgy; ++by)
            for (int bx = 0; bx < pgx; ++bx)
                for (int c = 0; c < E; ++c) {
                    float s = 0.0f;
                    for (int dy = 0; dy < 2; ++dy)
                        for (int dx = 0; dx < 2; ++dx)
                            s += bf16r(pl->second[(size_t) ((by * 2 + dy) * gx + bx * 2 + dx) * E + c]);
                    pooled[(size_t) (by * pgx + bx) * E + c] = bf16r(s * 0.25f);
                }
        // pixel shuffle: [m][4 * E], fields interleaved e * 4 + q
        std::vector<float> act((size_t) m * 4 * E);
        const int mw = pgx / 2;
        for (int r = 0; r < m; ++r) {
            const int by = r / mw, bx = r % mw;
            for (int e = 0; e < E; ++e)
                for (int q = 0; q < 4; ++q) {
                    const int dy = q / 2, dx = q % 2;
                    const int sr = (2 * by + dy) * pgx + (2 * bx + dx);
                    act[(size_t) r * 4 * E + e * 4 + q] = pooled[(size_t) sr * E + e];
                }
        }
        // adapter: fc1 -> gelu_erf -> bf16 -> fc2 -> gelu_erf -> bf16 -> input_projection -> weightless rms (eps 1e-5)
        const vision::TensorRef* fc1 = mp.find("mm.adapter.fc1.weight");
        const vision::TensorRef* fc2 = mp.find("mm.adapter.fc2.weight");
        const vision::TensorRef* ip = mp.find("mm.input_projection.weight");
        if (!fc1 || !fc2 || !ip || fc1->type != 30 || fc2->type != 30 || ip->type != 30) {
            check(false, "the adapter tensors are BF16");
        } else {
            const uint16_t* w1 = (const uint16_t*) fc1->data;
            const uint16_t* w2 = (const uint16_t*) fc2->data;
            const uint16_t* w3 = (const uint16_t*) ip->data;
            std::vector<float> ref((size_t) m * PROJ);
            for (int r = 0; r < m; ++r) {
                std::vector<float> x(act.begin() + (ptrdiff_t) ((size_t) r * 4 * E), act.begin() + (ptrdiff_t) ((size_t) (r + 1) * 4 * E));
                std::vector<float> y;
                gemm_bf16_rows(x, w1, 4096, 4 * E, y);
                for (float& v : y) v = bf16r(0.5f * v * (1.0f + std::erf((double) v / std::sqrt(2.0))));
                gemm_bf16_rows(y, w2, 4096, 4096, x);
                for (float& v : x) v = bf16r(0.5f * v * (1.0f + std::erf((double) v / std::sqrt(2.0))));
                gemm_bf16_rows(x, w3, PROJ, 4096, y);
                double ss = 0;
                for (float& v : y) { v = bf16r(v); ss += (double) v * v; }
                const float inv = 1.0f / std::sqrt((float) (ss / PROJ) + 1e-5f);
                for (int c = 0; c < PROJ; ++c) ref[(size_t) r * PROJ + c] = y[(size_t) c] * inv;
            }
            double maxd = 0, sumsq = 0, refsq = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                const double d = std::fabs((double) video_rows[i] - ref[i]);
                maxd = std::max(maxd, d);
                sumsq += d * d;
                refsq += (double) ref[i] * ref[i];
            }
            const double rel = std::sqrt(sumsq / std::max(refsq, 1e-300));
            std::printf("video pooled adapter vs CPU reference: max abs %.3g, rel L2 %.3g\n", maxd, rel);
            check(rel < 5e-3 && maxd < 0.05, "the video group's compressed rows match the pooled CPU reference");
        }
    }
    // --- CPU encoder (--vision cpu): the same picture and video group against the GPU path
    {
        vision::CpuEncoder cpu;
        if (!cpu.init(mp, 4, true, false, err)) {
            check(false, std::string("the CPU encoder initializes: ") + err);
        } else {
            std::vector<float> cpu_pic, cpu_vid;
            const bool pic_ok = cpu.encode_padded(still, cpu_pic);
            const bool vid_ok = cpu.encode(patches, vision::Size{w, h}, cpu_vid);
            check(pic_ok && cpu_pic.size() == rows.size() && cpu_pic.size() == (size_t) 8 * PROJ,
                  "the CPU encoder makes the 8 x 6656 picture rows");
            check(vid_ok && cpu_vid.size() == video_rows.size() && cpu_vid.size() == (size_t) m * PROJ,
                  "the CPU encoder makes the 2 x 6656 compressed video rows");
            const auto compare = [&](const std::vector<float>& a, const std::vector<float>& b, const char* what) {
                if (a.size() != b.size() || a.empty()) { check(false, what); return; }
                double dot = 0, na = 0, nb = 0, sumsq = 0, maxd = 0;
                for (size_t i = 0; i < a.size(); ++i) {
                    dot += (double) a[i] * b[i];
                    na += (double) a[i] * a[i];
                    nb += (double) b[i] * b[i];
                    sumsq += ((double) a[i] - b[i]) * ((double) a[i] - b[i]);
                    maxd = std::max(maxd, std::fabs((double) a[i] - b[i]));
                }
                const double cos = dot / std::sqrt(std::max(na * nb, 1e-300));
                const double rel = std::sqrt(sumsq / std::max(nb, 1e-300));
                std::printf("%s: cpu vs gpu cos %.9f rel L2 %.4g max abs %.4g\n", what, cos, rel, maxd);
                check(cos > 0.985 && rel < 0.2, what);
            };
            compare(cpu_pic, rows, "CPU picture matches the GPU path");
            compare(cpu_vid, video_rows, "CPU video group matches the GPU path");
        }
    }
    // --- optional full 50-layer oracle dump from tools/muse_glimmer_vision_reference.py --dump DIR
    if (!ref_dir.empty()) {
        const auto compare = [&](const std::string& name, const std::vector<float>& got) {
            std::vector<float> want;
            if (!load_npy(ref_dir + "/" + name + ".npy", want)) {
                check(false, "oracle file " + name + ".npy is readable");
                return;
            }
            if (want.size() != got.size() || got.empty()) {
                check(false, "oracle " + name + " matches the engine shape");
                return;
            }
            double dot = 0, na = 0, nb = 0, sq = 0;
            for (size_t i = 0; i < got.size(); ++i) {
                const double a = got[i], b = want[i];
                dot += a * b; na += a * a; nb += b * b; sq += (a - b) * (a - b);
            }
            const double cos = dot / std::sqrt(std::max(na * nb, 1e-300));
            const double rel = std::sqrt(sq / std::max(nb, 1e-300));
            std::printf("vision oracle %-12s n=%zu cos %.7f rel L2 %.4g\n", name.c_str(), got.size(), cos, rel);
            check(cos > 0.97 && rel < 0.25, "the engine matches the 50-layer NumPy oracle for " + name);
        };
        if (const auto it = taps.find("embed"); it != taps.end()) compare("embed", it->second);
        if (const auto it = taps.find("post_ln"); it != taps.end()) compare("post_ln", it->second);
        compare("out", rows);
        std::vector<float> want_video;
        if (load_npy(ref_dir + "/video.npy", want_video)) {
            if (want_video.size() != video_rows.size() || video_rows.empty()) {
                check(false, "oracle video.npy matches the engine video shape");
            } else {
                double dot = 0, na = 0, nb = 0, sq = 0;
                for (size_t i = 0; i < video_rows.size(); ++i) {
                    dot += (double) video_rows[i] * want_video[i];
                    na += (double) video_rows[i] * video_rows[i];
                    nb += (double) want_video[i] * want_video[i];
                    sq += ((double) video_rows[i] - want_video[i]) * ((double) video_rows[i] - want_video[i]);
                }
                const double cos = dot / std::sqrt(std::max(na * nb, 1e-300));
                const double rel = std::sqrt(sq / std::max(nb, 1e-300));
                std::printf("vision oracle video        n=%zu cos %.7f rel L2 %.4g\n", video_rows.size(), cos, rel);
                check(cos > 0.97 && rel < 0.25, "the engine matches the 50-layer NumPy oracle for video");
            }
        }
        // per-layer taps, when the dump has them: all 50 layer_out.N checked
        int checked_layers = 0;
        double min_cos = 1.0, worst_rel = 0.0;
        for (int l = 0; l < 50; ++l) {
            const std::string name = "layer_out." + std::to_string(l);
            const auto it = taps.find(name);
            std::vector<float> want;
            if (it == taps.end() || !load_npy(ref_dir + "/" + name + ".npy", want) || want.size() != it->second.size() || want.empty())
                continue;
            double dot = 0, na = 0, nb = 0, sq = 0;
            for (size_t i = 0; i < want.size(); ++i) {
                const double a = it->second[i], b = want[i];
                dot += a * b; na += a * a; nb += b * b; sq += (a - b) * (a - b);
            }
            const double cos = dot / std::sqrt(std::max(na * nb, 1e-300));
            const double rel = std::sqrt(sq / std::max(nb, 1e-300));
            min_cos = std::min(min_cos, cos);
            worst_rel = std::max(worst_rel, rel);
            ++checked_layers;
        }
        if (checked_layers > 0) {
            std::printf("vision oracle 50 layers: %d layer_out taps, min cos %.7f, worst rel L2 %.4g\n", checked_layers,
                        min_cos, worst_rel);
            check(checked_layers == 50 && min_cos > 0.95 && worst_rel < 0.35,
                  "all 50 layer outputs match the 50-layer NumPy oracle");
        }
    }
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
