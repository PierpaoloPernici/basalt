// tests/models/muse_glimmer/forward_parity_test.cpp - the Muse Glimmer text forward end to end against the float
// reference (tools/muse_glimmer_reference.py): the greedy tokens of the reference prompt, and the engine's logits rows
// against the reference's `--logits-out` .npy when given. Needs a Muse Glimmer pack (argument or
// BASALT_MUSE_GLIMMER_PACK) and its GPU; exits 77 without either.
#include "basalt/core/model_file.hpp"
#include "basalt/model/adapter.hpp"
#include "models/muse_glimmer/adapter.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

// A minimal reader of NumPy's .npy: the little-endian float32 C-order array the reference writes.
struct Npy {
    std::vector<float> data;
    std::vector<int64_t> shape;
};
bool load_npy(const std::string& path, Npy& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    char magic[6];
    f.read(magic, 6);
    if (!f || std::memcmp(magic, "\x93NUMPY", 6) != 0) {
        err = path + ": not an .npy";
        return false;
    }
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
    if (!f || header.find("'<f4'") == std::string::npos) {
        err = path + ": not a little-endian float32 .npy";
        return false;
    }
    const size_t p = header.find("'shape':");
    const size_t lp = header.find('(', p), rp = header.find(')', lp);
    if (p == std::string::npos || lp == std::string::npos || rp == std::string::npos) {
        err = path + ": no shape in the header";
        return false;
    }
    int64_t total = 1;
    for (size_t i = lp + 1; i < rp;) {
        while (i < rp && !std::isdigit((unsigned char) header[i])) ++i;
        if (i >= rp) break;
        int64_t v = 0;
        while (i < rp && std::isdigit((unsigned char) header[i])) v = v * 10 + (header[i++] - '0');
        out.shape.push_back(v);
        total *= v;
    }
    out.data.resize((size_t) total);
    f.read((char*) out.data.data(), (std::streamsize) (total * (int64_t) sizeof(float)));
    if (!f) {
        err = path + ": short array";
        return false;
    }
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSE_GLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    const std::string logits_npy = argc > 2 ? argv[2] : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Muse Glimmer pack (argument or BASALT_MUSE_GLIMMER_PACK) or no GPU\n");
        return 77;
    }
    core::ModelFile file;
    std::string err;
    if (!file.open(pack, err) || !file.load_meta(err) || !file.register_gguf_view(err)) {
        std::fprintf(stderr, "%s: %s\n", pack.c_str(), err.c_str());
        return 1;
    }
    const std::unique_ptr<model::ModelAdapter> a = models::muse_glimmer::make_adapter();
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 512;
    req.sessions = 1;
    model::Started started;
    if (const model::Result e = a->start(req, started); !e.ok()) {
        std::fprintf(stderr, "start: %s\n", e.message.c_str());
        return 1;
    }
    std::unique_ptr<model::ModelSession>& s = started.sessions.front();
    if (const model::Result e = s->prepare(); !e.ok()) {
        std::fprintf(stderr, "session: %s\n", e.message.c_str());
        return 1;
    }
    const int32_t prompt[5] = {954, 7963, 323, 11698, 373};
    int32_t picks[5] = {};
    int32_t next = -1;
    model::DecodeRequest r;
    r.tokens = prompt;
    r.n_tokens = 5;
    r.pos = 0;
    r.next_token = &next;
    r.row_tokens = picks;
    if (const model::Result e = s->decode_window(r); !e.ok()) {
        std::fprintf(stderr, "decode: %s\n", e.message.c_str());
        return 1;
    }
    check(next == 13796, "the prompt's last row picks 13796 (Paris)");
    if (!logits_npy.empty()) {
        Npy want;
        if (!load_npy(logits_npy, want, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        const int64_t nv = started.model->desc().n_vocab;
        if (want.shape.size() != 2 || want.shape[0] != 5 || want.shape[1] != nv) {
            std::fprintf(stderr, "%s: expected shape (5, %lld)\n", logits_npy.c_str(), (long long) nv);
            return 1;
        }
        std::vector<float> got((size_t) nv);
        double max_abs = 0, max_rel = 0, sumsq = 0;
        int64_t n_cmp = 0;
        bool top1_ok = true;
        for (int row = 0; row < 5; ++row) {
            if (const model::Result e = s->copy_logits(row, got.data()); !e.ok()) {
                std::fprintf(stderr, "copy_logits: %s\n", e.message.c_str());
                return 1;
            }
            int64_t g_best = 0, w_best = 0;
            for (int64_t j = 0; j < nv; ++j) {
                const double w = want.data[(size_t) row * nv + (size_t) j];
                const double g = got[(size_t) j];
                const double d = std::fabs(g - w);
                max_abs = std::max(max_abs, d);
                max_rel = std::max(max_rel, d / std::max(1e-2, std::fabs(w)));
                sumsq += d * d;
                ++n_cmp;
                if (got[(size_t) j] > got[(size_t) g_best]) g_best = j;
                if (w > want.data[(size_t) row * nv + (size_t) w_best]) w_best = j;
            }
            top1_ok = top1_ok && g_best == w_best;
        }
        std::printf("logits: max abs %.4g, max rel %.4g, rms %.4g over %lld values\n", max_abs, max_rel,
                    std::sqrt(sumsq / (double) std::max<int64_t>(n_cmp, 1)), (long long) n_cmp);
        // The dense stack's BF16 residual stream and FP16 attention against the float32 reference: a BF16/FP16
        // simulation of the same forward is as far off as the engine is.
        check(max_abs < 1.0 && top1_ok, "the logits rows are close to the reference and their top-1 tokens match");
    }
    // The reference's next greedy tokens after the prompt.
    const int32_t want_next[3] = {26, 589, 7963};
    int32_t tok = next;
    for (int i = 0; i < 3; ++i) {
        int32_t nxt = -1;
        model::DecodeRequest d;
        d.tokens = &tok;
        d.n_tokens = 1;
        d.pos = 5 + i;
        d.next_token = &nxt;
        if (const model::Result e = s->decode_window(d); !e.ok()) {
            std::fprintf(stderr, "decode: %s\n", e.message.c_str());
            return 1;
        }
        check(nxt == want_next[i], "token " + std::to_string(i + 2) + " is " + std::to_string(want_next[i]));
        tok = nxt;
    }
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
