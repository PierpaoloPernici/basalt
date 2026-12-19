// src/models/muse_glimmer/memory_plan.cpp - the dry run of a Muse Glimmer start: the one-card sizing and its checks,
// from the pack's tensor table alone.
#include "models/muse_glimmer/sizing.hpp"

#include "models/muse_glimmer/loaded.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/kv_floor.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/core/vmm.hpp"

#include <memory>

namespace basalt::models::muse_glimmer {

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    if (ask.cards.size() != 1) {
        p.reason = "muse_glimmer: the dry run covers one card";
        return;
    }
    std::string err;
    struct Read {
        std::unique_ptr<const GgufFile> gg;
    };
    const GgufFile& gg = *ask.reads->get<Read>([&](Read& r) { r.gg = std::make_unique<const GgufFile>(req.paths.front()); }).gg;
    dense::Geometry g = geometry(gg, err);
    if (!err.empty()) {
        p.reason = err;
        return;
    }
    if (g.context_length > 0 && ask.context > g.context_length) {
        p.reason = "muse_glimmer: --max-context " + std::to_string((long long) ask.context) + " is beyond the model's " +
                   std::to_string((long long) g.context_length);
        return;
    }
    dense::Options o = run_options(gg, ask.context, req.sessions, req.spec, req.draft, req.vision, ask.kv, req.kv_resident);
    o.vision_external = o.vision && !req.vision_in_engine;
    o.kv_pool = o.kv_resident == 0;
    o.kv_floor = o.kv_pool ? req.kv_floor : 0;
    dense::BlockDrafter bd;
    if (o.drafter == dense::Drafter::Block) {
        if (!block_meta(gg, bd, g.n_embd, g.n_layers, err)) {
            p.reason = err;
            return;
        }
        bd.window = (int) std::min<int64_t>(bd.window, ask.context);
    }
    p.kv = ask.kv;
    p.context = ask.context;
    p.longest = g.context_length;
    model::CardMemory c;
    c.device = ask.cards[0].device;
    c.role = "main";
    c.free = ask.cards[0].free;
    c.total = ask.cards[0].total;
    c.reserve = (uint64_t) vram_reserve(req).mib << 20;
    uint64_t weights = constant_bytes(g);
    for (const TensorInfo& t : gg.tensors())
        if (on_card(t.name, o)) weights += weight_bytes(t);
    c.weights = core::cuda_malloc_bytes(weights);
    const bool mtp = false;
    const uint64_t full_s = dense::session_bytes(g, o.max_context, mtp, o.kv_format(), o.kv_resident);
    c.workspace = dense::start_scratch_bytes(g, o, bd);
    const uint64_t reserve = c.reserve;
    c.reserve += dense::pool_spare_bytes(o);
    c.kv_per_token = dense::position_bytes(g, o);
    c.kv_full = full_s + (o.drafter == dense::Drafter::Block ? dense::block_session_bytes(g, bd) : 0);
    c.kv = o.kv_pool ? 0 : (uint64_t) o.sessions * full_s;
    if (const uint64_t host_b = dense::session_host_bytes(g, o.max_context, o.kv_format(), o.kv_resident))
        p.host.pinned += (uint64_t) o.sessions * host_b;
    // plan_load's check: the sessions against what the weights leave, past the reserve and a margin
    const uint64_t loaded = c.weights, after_weights = c.free > loaded ? c.free - loaded : 0;
    const uint64_t need_b = dense::shared_bytes(g, o.max_context, o.sessions, o.kv_format(), o.kv_resident) +
                            (o.kv_pool ? full_s : (uint64_t) o.sessions * full_s);
    if (loaded + reserve > c.free) {
        p.why = "muse_glimmer: out of device memory for " + std::to_string((unsigned long long) (loaded >> 20)) + " MiB of weights";
    } else if (const auto why = session_refusal(o.sessions, o.max_context, need_b, reserve, after_weights); !why.empty()) {
        p.why = why;
    } else if (o.kv_pool) {
        const uint64_t taken = c.workspace + c.reserve;
        const uint64_t room = after_weights > taken ? after_weights - taken : 0;
        const core::KvFloorShape shape = dense::kv_floor_shape(g, o, bd, core::vmm::supported() ? core::vmm::granularity() : 0);
        const core::KvFloorPlan one{1, o.max_context, [&](int64_t q) { return shape.plan.conv(q) + dense::kSessionGraphs; }};
        p.why = core::kv_pool_context_refusal("", one, room);
        std::vector<model::KvFloorLaid> laid;
        if (p.why.empty())
            p.why = model::plan_kv_floor(o.kv_floor, {{shape, room, room, (uint64_t) shape.plan.slots * dense::kSessionGraphs, 0}}, laid);
        if (!laid.empty()) model::lay_kv_floor(c, laid[0]);
    }
    p.cards.push_back(c);
    p.host.available = ask.host_available;
}

}  // namespace basalt::models::muse_glimmer
