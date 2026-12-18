// src/dense/session_state.cpp - a dense session's state out of the forward: the running state's checkpoints, the cells'
// save and restore, and the KV pool's growth and trim.
#include "session_internal.hpp"

namespace basalt::dense {

Session::RingInfo Session::kv_ring_info() const {
    RingInfo ri;
    std::vector<int> attn_ils;
    for (int il = m_.lb; il < m_.le; ++il)
        if (g_.kinds[(size_t) il] == Mixer::Attention) attn_ils.push_back(il);
    for (int ai = 0; ai < m_.n_attn; ++ai) {
        const int il = attn_ils[(size_t) ai];
        const int window = il < (int) g_.windows.size() ? g_.windows[(size_t) il] : 0;
        const int64_t cap = kv_layer_cap(m_.o.max_context, window, m_.o.kv_format(), m_.o.kv_resident);
        if (window <= 0 || cap >= m_.o.max_context) continue;
        if (!st_.pooled.empty()) {
            ri.any = true;
            ri.base = (uint8_t*) st_.kc[(size_t) ai];
            ri.cs = st_.kq[(size_t) ai].cs;
            ri.cap = cap;
            ri.window = window;
            return ri;
        }
    }
    return ri;
}

Result Session::running_state(int64_t pos, bool save, core::RunningState& s) {
    if (save) {
        if (Result r = settle(pos); !r.ok()) return r;
        const int64_t W = block_ ? std::min<int64_t>(m_.w.dflash.window, st_.dctx_cap) : 0;
        const int64_t valid = std::clamp<int64_t>(pos - st_.dctx_from, 0, std::min<int64_t>(W, pos));
        const int64_t head[4] = {st_.rope_delta, pos, st_.tail_cell, valid};
        s.head.assign((const uint8_t*) head, (const uint8_t*) head + sizeof head);
    } else {
        if (!join_commit()) return fail(m_.o.arch + ": a layer split runs on at most 8 cards");
        s.head.assign(kHeadBytes, 0);
    }
    s.regions.clear();
    if (const size_t n = (size_t) m_.n_gdn * st_.gdn_floats * 4) s.regions.push_back({st_.gdn, n});
    if (drafter_) s.regions.push_back({st_.tail, (size_t) g_.n_embd * 4});
    if (block_)
        for (size_t l = 0; l < st_.dk.size(); ++l) {
            s.regions.push_back({st_.dk[l], block_ring_bytes()});
            s.regions.push_back({st_.dv[l], block_ring_bytes()});
        }
    if (const RingInfo ri = kv_ring_info(); ri.any && ri.cs > 0 && ri.cap > 0 && ri.window > 0) {
        const int64_t w = ri.window, cap = ri.cap;
        if (pos > 0 && pos < w) {
            s.regions.push_back({ri.base, (size_t) pos * (size_t) ri.cs});
        } else if (pos >= w) {
            const int64_t first = ((pos - w) % cap + cap) % cap;
            const int64_t run = std::min<int64_t>(w, cap - first);
            if (run > 0) s.regions.push_back({ri.base + (size_t) first * (size_t) ri.cs, (size_t) run * (size_t) ri.cs});
            if (w - run > 0) s.regions.push_back({ri.base, (size_t) (w - run) * (size_t) ri.cs});
        }
    }
    s.stream = st_.stream;
    s.peer_regions.clear();
    s.further.clear();
    bool first_later = true;
    if (!each_later_card([&](Model& card, SessionState& ss, int dev) {
        if (card.n_gdn == 0) return;
        const core::DeviceRegion region{ss.gdn, (size_t) card.n_gdn * ss.gdn_floats * 4};
        if (first_later) {
            s.peer_regions.push_back(region);
            s.peer_stream = ss.stream;
            s.peer_device = dev;
            first_later = false;
            return;
        }
        core::RunningState::LaterCard later;
        later.regions.push_back(region);
        later.stream = ss.stream;
        later.device = dev;
        s.further.push_back(std::move(later));
    })) return fail(m_.o.arch + ": a layer split runs on at most 8 cards");
    return {};
}

Result Session::running_restored(int64_t pos, const uint8_t* head) {
    pend_T_ = 0;
    committed_ = -1;
    int64_t h[4];
    std::memcpy(h, head, sizeof h);
    const int64_t W = block_ ? std::min<int64_t>(m_.w.dflash.window, st_.dctx_cap) : 0;
    if (h[1] != pos || h[3] < 0 || h[3] > W || h[3] > pos) {
        st_.dctx_from = pos;   // the block drafter's cells are not this conversation's
        return fail("restoring the state failed: its head does not match the position");
    }
    st_.rope_delta = h[0];
    st_.tail_cell = h[2];
    st_.tail_pos3[0] = st_.tail_pos3[1] = st_.tail_pos3[2] = (int32_t) (st_.tail_cell + st_.rope_delta);
    st_.dctx_from = pos - h[3];
    return {};
}

// No cache to lend: all it holds is state the driver moves to host memory. Both cards' work is finished first.
Result Session::set_low_memory(bool, int64_t&) {
    if (!join_commit() || !sync_chain(st_)) return fail(m_.o.arch + ": " + cudaGetErrorString(cudaGetLastError()));
    return {};
}

// a quantized cache's K bytes per position, and how many code bytes one scale byte covers (int8: 32, NVFP4: 8)
size_t Session::q_row() const {
    const size_t values = (size_t) g_.n_kv * g_.head_dim;
    return m_.o.kv_k8v5 ? kernels::kv8_key_bytes(values) : kernels::kv_code_bytes(values, m_.o.kv_fp4);
}

// the conversation's attention layers: the main card's, then the second card's (a layer split); kv_state maps i to its
// card's state and its index there
size_t Session::kv_layers() const {
    size_t n = st_.kc.size();
    for (const SessionState* p = st_.peer.get(); p != nullptr; p = p->peer.get()) n += p->kc.size();
    return n;
}

const SessionState& Session::kv_state(size_t& i) const {
    const SessionState* s = &st_;
    while (s->peer && i >= s->kc.size()) {
        i -= s->kc.size();
        s = s->peer.get();
    }
    return *s;
}

// ---- the KV pool (model/adapter.hpp, core/pooled_kv.hpp): the caches' first `positions` cells backed from the model's pool
Result Session::kv_back(int64_t positions) {
    if (st_.pooled.empty()) return {};
    const core::OnDevice on(m_.dev);
    bool refused = false;
    std::string err;
    // new pages are cleared on the model's clear stream (the greatest priority, nothing queued on it)
    if (st_.pooled.back(std::min<int64_t>(positions, m_.o.max_context), m_.kv_pool, m_.clear_stream, refused, err)) return {};
    return {refused ? Status::Refused : Status::Error, m_.o.arch + ": " + err};
}

// a slot that holds nothing gives back its own buffers and its window graphs (their memory is counted in the pool's)
void Session::kv_trim(int64_t positions) {
    const core::OnDevice on(m_.dev);
    if (positions <= 0 && !st_.pooled.empty()) {
        if (!join_commit() || !sync_chain(st_)) return;
        drop_graphs(st_);
    }
    st_.pooled.trim(positions, m_.kv_pool);
}

std::string Session::kv_pool_line() const {
    if (st_.pooled.empty()) return {};
    char line[200];
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %lld positions (%.0f MiB)",
                  (double) m_.kv_pool.pool.free() / 1048576.0, (double) m_.kv_pool.pool.budget() / 1048576.0,
                  (long long) st_.pooled.backed(), (double) st_.pooled.backing() / 1048576.0);
    return line;
}

size_t Session::cells_bytes(int64_t positions) const {
    const size_t values = (size_t) g_.n_kv * g_.head_dim;
    const auto layer_bytes = [&](int fmt) -> uint64_t {
        if (fmt == 0) return 2 * row_bytes(false);
        if (fmt == 3) return kernels::kv8_key_bytes(values) + kernels::kv8_value_bytes(values);
        const bool f4 = fmt == 2;
        return 2 * (kernels::kv_code_bytes(values, f4) + kernels::kv_scale_bytes(values, f4));
    };
    uint64_t bytes = 0;
    for (int ai = 0; ai < m_.n_attn; ++ai) {
        int64_t cap = m_.o.max_context;
        int fmt = m_.o.kv_format();
        for (int il = m_.lb; il < m_.le; ++il)
            if (m_.attn_index[(size_t) il] == ai) {
                const int w = il < (int) g_.windows.size() ? g_.windows[(size_t) il] : 0;
                cap = kv_layer_cap(m_.o.max_context, w, m_.o.kv_format(), m_.o.kv_resident);
                fmt = kv_format_for_layer(g_, il, m_.o.kv_format());
                break;
            }
        bytes += (uint64_t) std::min<int64_t>(positions, cap) * layer_bytes(fmt);
    }
    const size_t peer_layers = kv_layers() - (size_t) m_.n_attn;
    bytes += (uint64_t) peer_layers * (uint64_t) positions * layer_bytes(m_.o.kv_format());
    bytes += (drafter_ ? (uint64_t) positions * 2 * row_bytes(false) : 0);
    return (size_t) bytes;
}

Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.o.max_context) return fail(m_.o.arch + ": invalid cell count");
    if (!sync_chain(st_)) return fail(m_.o.arch + ": " + cudaGetErrorString(cudaGetLastError()));
    kv.clear();
    // a layer's array: its first `split` bytes on the card (`dev`, cells cs_now apart), the rest streamed (`far`, host memory)
    int64_t cs_now = 0;
    const auto down = [&](const void* dev, const void* far_buf, size_t split, core::ConversationBuffer& to, size_t bytes, size_t row) {
        to.resize_for_overwrite(bytes);
        return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
            const size_t a = at < split ? std::min(n, split - at) : 0;
            return (a == 0 || core::cells_copy(p, (uint8_t*) dev, at, a, row, cs_now, true)) &&
                   (a == n || basalt::core::device_copy(p + a, (const uint8_t*) far_buf + (at + a - split), n - a, cudaMemcpyDefault) == cudaSuccess);
        });
    };
    struct LayerMeta { int64_t cap; int fmt; };
    std::vector<LayerMeta> caps;
    auto scan_caps = [&](const Model& card, const SessionState&) {
        for (int ai = 0; ai < card.n_attn; ++ai) {
            int64_t cap = card.o.max_context;
            int fmt = card.o.kv_format();
            for (int il = card.lb; il < card.le; ++il)
                if (card.attn_index[(size_t) il] == ai) {
                    const int w = il < (int) card.g.windows.size() ? card.g.windows[(size_t) il] : 0;
                    cap = kv_layer_cap(card.o.max_context, w, card.o.kv_format(), card.o.kv_resident);
                    fmt = kv_format_for_layer(card.g, il, card.o.kv_format());
                    break;
                }
            caps.push_back({cap, fmt});
        }
    };
    scan_caps(m_, st_);
    each_later_card([&](Model& card, SessionState& ss, int) { scan_caps(card, ss); });
    for (size_t i = 0; i < kv_layers() + (drafter_ ? 1 : 0); ++i) {
        const bool mtp = i == kv_layers();
        size_t j = i;
        const SessionState& ls = mtp ? st_ : kv_state(j);
        const core::OnDevice on(ls.dev);
        const int fmt = mtp ? 0 : caps[j].fmt;
        const int64_t cells_i = mtp ? positions : std::min<int64_t>(positions, caps[j].cap);
        cs_now = mtp ? st_.mtp_cs : ls.kq[j].cs;
        const bool quant = fmt != 0;
        const bool k5 = fmt == 3;
        const bool f4 = fmt == 2;
        const size_t values = (size_t) g_.n_kv * g_.head_dim;
        const size_t qr = !quant ? row_bytes(false) : k5 ? kernels::kv8_key_bytes(values) : kernels::kv_code_bytes(values, f4);
        const size_t vr = !quant ? row_bytes(false) : k5 ? kernels::kv8_value_bytes(values) : qr;
        const size_t q_scale = f4 ? 8 : 32;
        core::ConversationKv k;
        k.format = !quant ? 1 : k5 ? 4 : f4 ? 3 : 2;
        k.cells = cells_i;
        k.heads = g_.n_kv;
        k.head_dim = g_.head_dim;
        k.page_size = 1;
        const size_t rows = (size_t) cells_i * qr;
        const size_t vrows = (size_t) cells_i * vr;
        const size_t row_one = qr;
        const kernels::KvFar f = mtp ? kernels::KvFar{} : ls.far_kv[j];
        const size_t split = (size_t) std::min<int64_t>(f.at, cells_i) * row_one;
        const size_t vsplit = (size_t) std::min<int64_t>(f.at, cells_i) * vr;
        bool ok;
        if (quant) {
            const kernels::KvInt8& q = ls.kq[j];
            ok = down(q.k, f.q8.k, split, k.k, rows, qr) && down(q.v, f.q8.v, vsplit, k.v, vrows, vr);
            if (ok && !k5) {
                const size_t sr = qr / q_scale;
                ok = down(q.ks, f.q8.ks, split / q_scale, k.k_scale, rows / q_scale, sr) &&
                     down(q.vs, f.q8.vs, vsplit / q_scale, k.v_scale, rows / q_scale, sr);
            }
        } else {
            ok = down(mtp ? st_.mtp_kc : ls.kc[j], f.k, split, k.k, rows, row_bytes(false)) &&
                 down(mtp ? st_.mtp_vc : ls.vc[j], f.v, split, k.v, rows, row_bytes(false));
        }
        if (!ok) return fail("reading the KV cells back failed");
        kv.push_back(std::move(k));
    }
    return {};
}

Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (!join_commit() || !sync_chain(st_)) return fail(m_.o.arch + ": " + cudaGetErrorString(cudaGetLastError()));
    if (kv.size() != kv_layers() + (drafter_ ? 1 : 0)) return fail(m_.o.arch + ": a parked conversation has other caches");
    if (positions < 0 || positions > m_.o.max_context) return fail(m_.o.arch + ": a parked conversation is longer than the context");
    if (Result b = kv_back(positions); !b.ok()) return b;
    int64_t cs_now = 0;
    const auto up = [&](void* dev, void* far_buf, size_t split, const core::ConversationBuffer& from, size_t bytes, size_t row) {
        return from.size() >= bytes && from.visit(0, bytes, [&](const uint8_t* p, size_t n, size_t at) {
            const size_t a = at < split ? std::min(n, split - at) : 0;
            return (a == 0 || core::cells_copy(const_cast<uint8_t*>(p), (uint8_t*) dev, at, a, row, cs_now, false)) &&
                   (a == n || basalt::core::device_copy((uint8_t*) far_buf + (at + a - split), p + a, n - a, cudaMemcpyDefault) == cudaSuccess);
        });
    };
    struct LayerMeta { int64_t cap; int fmt; };
    std::vector<LayerMeta> caps;
    auto scan_caps = [&](const Model& card, const SessionState&) {
        for (int ai = 0; ai < card.n_attn; ++ai) {
            int64_t cap = card.o.max_context;
            int fmt = card.o.kv_format();
            for (int il = card.lb; il < card.le; ++il)
                if (card.attn_index[(size_t) il] == ai) {
                    const int w = il < (int) card.g.windows.size() ? card.g.windows[(size_t) il] : 0;
                    cap = kv_layer_cap(card.o.max_context, w, card.o.kv_format(), card.o.kv_resident);
                    fmt = kv_format_for_layer(card.g, il, card.o.kv_format());
                    break;
                }
            caps.push_back({cap, fmt});
        }
    };
    scan_caps(m_, st_);
    each_later_card([&](Model& card, SessionState& ss, int) { scan_caps(card, ss); });
    for (size_t i = 0; i < kv.size(); ++i) {
        const bool mtp = i == kv_layers();
        size_t j = i;
        const SessionState& ls = mtp ? st_ : kv_state(j);
        const core::OnDevice on(ls.dev);
        const int fmt = mtp ? 0 : caps[j].fmt;
        const int64_t cells_i = mtp ? positions : std::min<int64_t>(positions, caps[j].cap);
        cs_now = mtp ? st_.mtp_cs : ls.kq[j].cs;
        const bool quant = fmt != 0;
        const bool k5 = fmt == 3;
        const bool f4 = fmt == 2;
        const size_t values = (size_t) g_.n_kv * g_.head_dim;
        const size_t qr = !quant ? row_bytes(false) : k5 ? kernels::kv8_key_bytes(values) : kernels::kv_code_bytes(values, f4);
        const size_t vr = !quant ? row_bytes(false) : k5 ? kernels::kv8_value_bytes(values) : qr;
        const size_t q_scale = f4 ? 8 : 32;
        const core::ConversationKv& k = kv[i];
        const int want_format = !quant ? 1 : k5 ? 4 : f4 ? 3 : 2;
        if (k.format != want_format || k.heads != g_.n_kv || k.head_dim != g_.head_dim)
            return fail(m_.o.arch + ": a parked conversation has other caches");
        const size_t rows = (size_t) cells_i * qr;
        const size_t vrows = (size_t) cells_i * vr;
        const size_t row_one = qr;
        const kernels::KvFar f = mtp ? kernels::KvFar{} : ls.far_kv[j];
        const size_t split = (size_t) std::min<int64_t>(f.at, cells_i) * row_one;
        const size_t vsplit = (size_t) std::min<int64_t>(f.at, cells_i) * vr;
        bool ok;
        if (quant) {
            const kernels::KvInt8& q = ls.kq[j];
            ok = up(q.k, f.q8.k, split, k.k, rows, qr) && up(q.v, f.q8.v, vsplit, k.v, vrows, vr);
            if (ok && !k5) {
                const size_t sr = qr / q_scale;
                ok = up(q.ks, f.q8.ks, split / q_scale, k.k_scale, rows / q_scale, sr) &&
                     up(q.vs, f.q8.vs, vsplit / q_scale, k.v_scale, rows / q_scale, sr);
            }
        } else {
            ok = up(mtp ? st_.mtp_kc : ls.kc[j], f.k, split, k.k, rows, row_bytes(false)) &&
                 up(mtp ? st_.mtp_vc : ls.vc[j], f.v, split, k.v, rows, row_bytes(false));
        }
        if (!ok) return fail(m_.o.arch + ": a parked conversation has other caches");
    }
    pend_T_ = 0;
    committed_ = -1;
    return {};
}

Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (!draws_.set_bias(bias, st_.stream, e)) return fail(e);
    return {};
}

}  // namespace basalt::dense
