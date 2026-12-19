// tests/models/muse_glimmer/kv_state_test.cpp - Muse Glimmer's hybrid quantized KV (--kv nvfp4, sliding-window rings)
// through a conversation checkpoint after the prompt has wrapped the ring, with the DFlash-2 drafter on, and the
// drafter's near-context fallback when fewer than a 16-token block of positions remain. Needs a Muse Glimmer pack
// (argument or BASALT_MUSE_GLIMMER_PACK) and a GPU; exits 77 without either.
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/model/adapter.hpp"
#include "models/muse_glimmer/adapter.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

std::vector<int32_t> greedy(model::ModelSession& s, int32_t tok, int64_t pos, int n) {
    std::vector<int32_t> out;
    for (int i = 0; i < n; ++i) {
        int32_t next = -1;
        model::DecodeRequest r;
        r.tokens = &tok;
        r.n_tokens = 1;
        r.pos = pos + i;
        r.next_token = &next;
        if (const model::Result e = s.decode_window(r); !e.ok()) {
            std::fprintf(stderr, "decode: %s\n", e.message.c_str());
            std::exit(1);
        }
        out.push_back(next);
        tok = next;
    }
    return out;
}

std::vector<uint8_t> save(model::ModelSession& s, int64_t pos) {
    core::RunningState rs;
    if (const model::Result e = s.running_state(pos, true, rs); !e.ok()) {
        std::fprintf(stderr, "running_state: %s\n", e.message.c_str());
        std::exit(1);
    }
    std::vector<uint8_t> bytes(rs.bytes());
    std::memcpy(bytes.data(), rs.head.data(), rs.head.size());
    std::string err;
    if (!core::running_copy_out(rs, bytes.data(), err)) {
        std::fprintf(stderr, "copy out: %s\n", err.c_str());
        std::exit(1);
    }
    return bytes;
}

bool restore(model::ModelSession& s, const std::vector<uint8_t>& bytes, int64_t pos) {
    core::RunningState rs;
    if (!s.running_state(pos, false, rs).ok() || rs.bytes() != bytes.size()) return false;
    std::string err;
    if (!core::running_copy_in(rs, bytes.data(), err)) return false;
    return s.running_restored(pos, bytes.data()).ok();
}
std::vector<int32_t> run_long(const model::ModelAdapter& a, const std::string& pack, const std::string& kv,
                               int64_t kv_resident) {
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 4096;
    req.sessions = 1;
    req.kv = kv;
    req.kv_resident = kv_resident;
    req.draft = false;
    req.spec = 0;
    model::Started started;
    if (const model::Result e = a.start(req, started); !e.ok()) {
        std::fprintf(stderr, "start (%s, resident %lld): %s\n", kv.c_str(), (long long) kv_resident, e.message.c_str());
        std::exit(1);
    }
    std::unique_ptr<model::ModelSession>& s = started.sessions.front();
    if (const model::Result e = s->prepare(); !e.ok()) {
        std::fprintf(stderr, "session: %s\n", e.message.c_str());
        std::exit(1);
    }
    const int n = 1200;   // longer than the 512 resident cells: the rest streams from page-locked host memory
    std::vector<int32_t> prompt((size_t) n);
    for (int i = 0; i < n; ++i) prompt[(size_t) i] = 1000 + (int32_t) ((i * 7919) % 100000);
    model::PrefillRequest p;
    p.tokens = prompt.data();
    p.n_tokens = n - 1;
    p.total_tokens = n - 1;
    if (const model::Result e = s->prefill_chunk(p); !e.ok()) {
        std::fprintf(stderr, "prefill: %s\n", e.message.c_str());
        std::exit(1);
    }
    const std::vector<int32_t> lead = greedy(*s, prompt.back(), n - 1, 6);
    const int64_t at = n - 1 + 6;
    const std::vector<uint8_t> state = save(*s, at);
    const std::vector<int32_t> first = greedy(*s, lead.back(), at, 12);
    if (kv_resident > 0) {
        if (!restore(*s, state, at)) {
            std::fprintf(stderr, "restore failed (%s, resident %lld)\n", kv.c_str(), (long long) kv_resident);
            std::exit(1);
        }
        if (save(*s, at) != state) {
            std::fprintf(stderr, "restored streamed state differs (%s)\n", kv.c_str());
            std::exit(1);
        }
        if (greedy(*s, lead.back(), at, 12) != first) {
            std::fprintf(stderr, "restored streamed tokens differ (%s)\n", kv.c_str());
            std::exit(1);
        }
    }
    return first;
}
}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSE_GLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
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
    req.max_context = 8192;
    req.sessions = 1;
    req.kv = "nvfp4";
    req.draft = true;
    req.spec = 16;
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
    // 6,600 tokens: positions pass the sliding-window ring cap (2,048 + 4,096 = 6,144 cells), so the ring is in wrap
    const int n = 6600;
    std::vector<int32_t> prompt((size_t) n);
    for (int i = 0; i < n; ++i) prompt[(size_t) i] = 1000 + (int32_t) ((i * 7919) % 100000);
    model::PrefillRequest p;
    p.tokens = prompt.data();
    p.n_tokens = n - 1;
    p.total_tokens = n - 1;
    if (const model::Result e = s->prefill_chunk(p); !e.ok()) {
        std::fprintf(stderr, "prefill: %s\n", e.message.c_str());
        return 1;
    }
    const std::vector<int32_t> lead = greedy(*s, prompt.back(), n - 1, 8);
    const int64_t at = n - 1 + 8;
    // The drafter still offers its block on the wrapped, quantized target cache.
    if (const model::Result e = s->draft_begin(lead.back(), at, 15); !e.ok()) {
        std::fprintf(stderr, "draft_begin: %s\n", e.message.c_str());
        return 1;
    }
    int32_t ids[32] = {};
    float conf[32] = {};
    int nd = 0;
    if (const model::Result e = s->draft_end(ids, conf, 15, nd, {}); !e.ok()) {
        std::fprintf(stderr, "draft_end: %s\n", e.message.c_str());
        return 1;
    }
    check(nd == 15, "the DFlash-2 drafter offers 15 drafts past the ring wrap with --kv nvfp4");
    const std::vector<uint8_t> state = save(*s, at);
    check(state.size() == s->running_bytes(), "the saved nvfp4 state is running_bytes() long");
    const std::vector<int32_t> first = greedy(*s, lead.back(), at, 24);
    check(restore(*s, state, at), "the wrapped nvfp4 state goes back");
    check(save(*s, at) == state, "saved again it has the same bytes");
    const std::vector<int32_t> again = greedy(*s, lead.back(), at, 24);
    check(again == first, "the same greedy tokens after restoring the wrapped nvfp4 ring");
    // Fill to within 12 positions of the context end: fewer than the drafter's 16-token block remain, so drafting
    // falls back to plain decode and the last tokens still decode.
    const int64_t next = at + 24;
    const int fill = 8180 - (int) next;
    if (fill > 0) {
        std::vector<int32_t> more((size_t) fill);
        for (int i = 0; i < fill; ++i) more[(size_t) i] = 1000 + (int32_t) (((next + i) * 7919) % 100000);
        model::PrefillRequest q;
        q.tokens = more.data();
        q.n_tokens = fill;
        q.pos = next;
        q.total_tokens = fill;
        if (const model::Result e = s->prefill_chunk(q); !e.ok()) {
            std::fprintf(stderr, "prefill tail: %s\n", e.message.c_str());
            return 1;
        }
    }
    if (const model::Result e = s->draft_begin(prompt[0], 8180, 15); !e.ok()) {
        std::fprintf(stderr, "draft_begin near end: %s\n", e.message.c_str());
        return 1;
    }
    nd = -1;
    if (const model::Result e = s->draft_end(ids, conf, 15, nd, {}); !e.ok()) {
        std::fprintf(stderr, "draft_end near end: %s\n", e.message.c_str());
        return 1;
    }
    check(nd == 0, "near the context end (12 positions of room) the drafter falls back to plain decode");
    const std::vector<int32_t> last = greedy(*s, prompt[0], 8180, 4);
    check(last.size() == 4 && last[0] >= 0, "the last positions still decode under --kv nvfp4 with the drafter loaded");
    // release the wrapped model before the streaming case starts its own
    s.reset();
    started.sessions.clear();
    started.model.reset();
    // --kv-resident: full layers stream cells past the resident count from page-locked host memory (the sliding rings
    // stay on the card); the same greedy tokens as all-resident, and the streamed state survives save/restore.
    for (const char* kv : {"int8", "nvfp4"}) {
        const std::vector<int32_t> resident = run_long(*a, pack, kv, 0);
        const std::vector<int32_t> streamed = run_long(*a, pack, kv, 512);
        check(resident == streamed, std::string("--kv-resident 512 --kv ") + kv + " gives the resident greedy tokens");
    }
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
