// tests/models/muse_glimmer/draft_parity_test.cpp - the Muse Glimmer DFlash-2 drafter against the float reference
// (tools/muse_glimmer_reference.py --draft-out D.npy --draft-logits-out L.npy): the standard prompt's draft ids and
// confidences, determinism, and when given the reference block head logits. Needs a Muse Glimmer pack (argument or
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
    const std::string draft_npy = argc > 2 ? argv[2] : "";
    const std::string logits_npy = argc > 3 ? argv[3] : "";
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
    req.draft = true;
    req.spec = 16;
    model::Started started;
    if (const model::Result e = a->start(req, started); !e.ok()) {
        std::fprintf(stderr, "start: %s\n", e.message.c_str());
        return 1;
    }
    std::unique_ptr<model::ModelSession>& s = started.sessions.front();
    if (const model::Result e = s->prepare(); !e.ok()) {
        std::fprintf(stderr, "prepare: %s\n", e.message.c_str());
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
    // The float reference's first draft after this anchor (tools/muse_glimmer_reference.py --draft-out).
    const int32_t want_ids[15] = {26, 589, 3168, 373, 702, 1574, 954, 6996, 323, 290, 6996, 373, 310, 290, 3721};
    const float want_conf[15] = {0.359553f, 0.236964f, 0.736939f, 0.376204f, 0.388987f,
                                 0.524322f, 0.934370f, 0.925524f, 0.533260f, 0.912279f,
                                 0.541244f, 0.341303f, 0.300127f, 0.447202f, 0.380739f};
    if (const model::Result e = s->draft_begin(next, 5, 15); !e.ok()) {
        std::fprintf(stderr, "draft_begin: %s\n", e.message.c_str());
        return 1;
    }
    int32_t ids[32] = {};
    float conf[32] = {};
    int n = 0;
    if (const model::Result e = s->draft_end(ids, conf, 15, n, {}); !e.ok()) {
        std::fprintf(stderr, "draft_end: %s\n", e.message.c_str());
        return 1;
    }
    check(n == 15, "the drafter offers 15 drafts");
    bool ids_ok = n == 15;
    for (int i = 0; i < n && i < 15; ++i) ids_ok = ids_ok && ids[i] == want_ids[i];
    check(ids_ok, "the draft ids match the reference (anchored on 13796)");
    bool conf_ok = n == 15;
    float max_conf_d = 0;
    for (int i = 0; i < n && i < 15; ++i) {
        const float d = std::fabs(conf[i] - want_conf[i]);
        max_conf_d = std::max(max_conf_d, d);
        conf_ok = conf_ok && d < 0.03f;
    }
    std::printf("draft confidences: max abs %.4g\n", max_conf_d);
    check(conf_ok, "the draft confidences match the reference within 0.03");
    // The block head logits (rows 1 .. block_size - 1) against the reference's matrix, when given.
    const int64_t nv = started.model->desc().n_vocab;
    std::vector<float> got_logits((size_t) (n == 15 ? 15 : 0) * (size_t) nv);
    bool logits_copied = false;
    if (n == 15) {
        if (const model::Result e = s->copy_draft_logits(got_logits.data(), nv); !e.ok()) {
            std::fprintf(stderr, "copy_draft_logits: %s\n", e.message.c_str());
            return 1;
        }
        logits_copied = true;
    }
    if (!logits_npy.empty() && logits_copied) {
        Npy want;
        if (!load_npy(logits_npy, want, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        if (want.shape.size() != 2 || want.shape[0] != 15 || want.shape[1] != nv) {
            std::fprintf(stderr, "%s: expected shape (15, %lld)\n", logits_npy.c_str(), (long long) nv);
            return 1;
        }
        double max_abs = 0, sumsq = 0;
        int64_t n_cmp = 0;
        bool top1_ok = true;
        for (int row = 0; row < 15; ++row) {
            int64_t g_best = 0, w_best = 0;
            for (int64_t j = 0; j < nv; ++j) {
                const double g = got_logits[(size_t) row * (size_t) nv + (size_t) j];
                const double w = want.data[(size_t) row * (size_t) nv + (size_t) j];
                const double d = std::fabs(g - w);
                max_abs = std::max(max_abs, d);
                sumsq += d * d;
                ++n_cmp;
                if (g > got_logits[(size_t) row * (size_t) nv + (size_t) g_best]) g_best = j;
                if (w > want.data[(size_t) row * (size_t) nv + (size_t) w_best]) w_best = j;
            }
            top1_ok = top1_ok && g_best == w_best;
        }
        std::printf("draft logits: max abs %.4g, rms %.4g over %lld values\n", max_abs,
                    std::sqrt(sumsq / (double) std::max<int64_t>(n_cmp, 1)), (long long) n_cmp);
        check(max_abs < 1.0 && top1_ok, "the drafter's block logits are close to the reference and their top-1 rows match");
    } else if (logits_copied) {
        check(std::all_of(got_logits.begin(), got_logits.end(), [](float v) { return std::isfinite(v); }),
              "the drafter's block logits are finite");
    }
    if (!draft_npy.empty()) {
        Npy want;
        if (!load_npy(draft_npy, want, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        if (want.shape.size() != 2 || want.shape[0] != 15 || want.shape[1] != 2) {
            std::fprintf(stderr, "%s: expected shape (15, 2)\n", draft_npy.c_str());
            return 1;
        }
        bool ok = n == 15;
        double max_c = 0;
        for (int i = 0; i < n && i < 15; ++i) {
            ok = ok && ids[i] == (int32_t) want.data[(size_t) i * 2];
            max_c = std::max(max_c, std::fabs((double) conf[i] - (double) want.data[(size_t) i * 2 + 1]));
        }
        check(ok && max_c < 0.03, "the draft ids and confidences match " + draft_npy);
    }
    // The same anchor drafts the same block again (no state changed between the calls).
    if (const model::Result e = s->draft_begin(next, 5, 15); !e.ok()) {
        std::fprintf(stderr, "draft_begin (repeat): %s\n", e.message.c_str());
        return 1;
    }
    int32_t ids2[32] = {};
    float conf2[32] = {};
    int n2 = 0;
    if (const model::Result e = s->draft_end(ids2, conf2, 15, n2, {}); !e.ok()) {
        std::fprintf(stderr, "draft_end (repeat): %s\n", e.message.c_str());
        return 1;
    }
    bool same = n2 == n && std::memcmp(ids, ids2, (size_t) n * sizeof(int32_t)) == 0 &&
                std::memcmp(conf, conf2, (size_t) n * sizeof(float)) == 0;
    check(same, "the same anchor drafts the same ids and confidences bit for bit");
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
