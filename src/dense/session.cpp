// src/dense/session.cpp - a dense session's state on its cards (init_state, drop_graphs, free_state), the session's start,
// and make_session.
#include "session_internal.hpp"

namespace basalt::dense {

// One session's device state on the card of model `m` (its layers' cells and recurrent state; on the card that holds layer 0
// also the logits, the picks and the drafter's state), on the current device.
bool init_state(Model& m, SessionState& st, std::string& err) {
    cudaGetDevice(&st.dev);
    const Geometry& g = m.g;
    if (cudaStreamCreateWithPriority(&st.stream, cudaStreamNonBlocking, decode_priority()) != cudaSuccess ||
        cudaStreamCreateWithPriority(&st.side, cudaStreamNonBlocking, decode_priority()) != cudaSuccess ||
        cudaEventCreateWithFlags(&st.fork, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&st.join, cudaEventDisableTiming) != cudaSuccess) {
        err = "cannot create a CUDA stream";
        return false;
    }
    // the drafter's state, the logits and the picks on the card that holds layer 0
    const bool head = m.lb == 0, mtp = head && m.o.drafter == Drafter::Mtp, block = head && m.o.drafter == Drafter::Block;
    const size_t blockbytes = block ? (size_t) block_session_bytes(g, m.w.dflash) : 0;
    // with the KV pool the arena holds no cells: each cache reserves the whole context's range and maps it as it is used
    const bool pooled = m.o.kv_pool;
    const bool alt = !pooled || m.sessions_made++ == 0;
    const size_t C = (size_t) g.conv_channels(), HV = (size_t) g.gdn_v_heads;
    st.gdn_floats = (size_t) g.gdn_state * HV * g.gdn_state + C * 3;
    const size_t ng = (size_t) m.n_gdn;
    const uint64_t dev_bytes = session_bytes(g, pooled ? 0 : m.o.max_context, mtp, m.o.kv_format(), m.o.kv_resident, m.lb, m.le) -
                               (alt ? 0 : ng * st.gdn_floats * 4);
    // with the KV pool the session's own buffers are a fixed region of the pool too, mapped while the slot holds a
    // conversation (kv_back), so an idle slot costs nothing
    if (pooled) {
        void* base = st.pooled.add_fixed(dev_bytes + blockbytes, err);
        if (!base) return false;
        st.arena.adopt(base, dev_bytes + blockbytes);
    } else if (!st.arena.reserve(dev_bytes + blockbytes)) {
        err = m.o.arch + ": out of device memory for a session of " + std::to_string((long long) m.o.max_context) +
              " cells (" + std::to_string((unsigned long long) (dev_bytes >> 20)) + " MiB); lower --max-context or --max-running";
        return false;
    }
    if (ng) {
        st.gdn = st.gdn_first = st.arena.take<float>(ng * st.gdn_floats);
        st.gdn_alt = alt ? st.arena.take<float>(ng * st.gdn_floats) : nullptr;
    }
    // with K/V streaming each full-attention layer keeps its first `near` cells here and the rest in page-locked host
    // memory; the sliding-window layers keep their rings on the card
    auto layer_window = [&](int il) { return il < (int) g.windows.size() ? g.windows[(size_t) il] : 0; };
    auto attn_fmt = [&](int il) { return kv_format_for_layer(g, il, m.o.kv_format()); };
    const uint64_t kv_row_marker = (uint64_t) g.n_kv * g.head_dim;
    uint8_t* host = nullptr;
    {
        uint64_t hb = 0;
        for (int il = m.lb; il < m.le; ++il)
            if (g.kinds[(size_t) il] == Mixer::Attention &&
                kv_layer_streamed(m.o.max_context, layer_window(il), m.o.kv_resident))
                hb += (uint64_t) (m.o.max_context - resident_cells(m.o.max_context, m.o.kv_resident)) *
                      kv_cell_bytes(g, attn_fmt(il));
        if (hb > 0 && cudaHostAlloc(&st.far_host, hb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError();
            st.far_host = nullptr;
            err = m.o.arch + ": out of page-locked memory for the streamed K/V (" + std::to_string((unsigned long long) (hb >> 20)) +
                  " MiB); raise --kv-resident or lower --max-context or --max-running";
            return false;
        }
        if (hb > 0) host = (uint8_t*) st.far_host;
    }
    // the far cells of one streamed layer, carved from the host block (device-mapped: the same address on the card)
    const auto far_view = [&](kernels::KvFar& f, int fmt, int64_t near) {
        f.at = near;
        const size_t far_cells = (size_t) (m.o.max_context - near);
        const size_t vals = kv_row_marker;
        if (fmt != 0) {
            f.q8.fp4 = fmt == 2;
            f.q8.k8v5 = fmt == 3;
            if (fmt == 3) {
                const size_t kb = (size_t) g.n_kv * kernels::kv8_key_bytes((size_t) g.head_dim);
                const size_t vb = (size_t) g.n_kv * kernels::kv8_value_bytes((size_t) g.head_dim);
                f.q8.k = (int8_t*) host; host += far_cells * kb;
                f.q8.v = (int8_t*) host; host += far_cells * vb;
            } else if (fmt == 2) {
                f.q8.k = (int8_t*) host; host += far_cells * (vals / 2);
                f.q8.v = (int8_t*) host; host += far_cells * (vals / 2);
                f.q8.ks = (uint16_t*) host; host += far_cells * (vals / 16);
                f.q8.vs = (uint16_t*) host; host += far_cells * (vals / 16);
            } else {
                f.q8.k = (int8_t*) host; host += far_cells * vals;
                f.q8.v = (int8_t*) host; host += far_cells * vals;
                f.q8.ks = (uint16_t*) host; host += far_cells * (vals / 64) * 2;
                f.q8.vs = (uint16_t*) host; host += far_cells * (vals / 64) * 2;
            }
        } else {
            f.k = (uint16_t*) host;
            f.v = f.k + far_cells * vals;
            host = (uint8_t*) (f.v + far_cells * vals);
        }
    };
    const uint64_t kv_row = (uint64_t) g.n_kv * g.head_dim;   // one cell's values
    // with the KV pool the full layers' cells share one range of the context and the sliding-window rings one range of
    // their ring capacity, a position's cells side by side (core::PooledKv::add_cells), backed on demand (kv_back)
    std::vector<void*> full_at, ring_at;
    int64_t full_cs = 0, ring_cs = 0, ring_cap = 0;
    size_t full_next = 0, ring_next = 0;
    if (pooled) {
        std::vector<uint64_t> full, ring;
        if (!pool_ranges(g, m.o, full, ring, ring_cap)) {
            err = m.o.arch + ": sliding-window layers of different ring capacities";
            return false;
        }
        if (!full.empty() && (full_cs = st.pooled.add_cells(full, m.o.max_context, full_at, err)) == 0) return false;
        if (!ring.empty() && (ring_cs = st.pooled.add_cells(ring, ring_cap, ring_at, err)) == 0) return false;
    }
    std::vector<int> attn_ils;
    for (int il = m.lb; il < m.le; ++il)
        if (g.kinds[(size_t) il] == Mixer::Attention) attn_ils.push_back(il);
    for (int i = 0; i < m.n_attn; ++i) {
        const int il = attn_ils[(size_t) i];
        const int window = layer_window(il);
        const int fmt = attn_fmt(il);
        const int64_t near = kv_layer_dev_cells(m.o.max_context, window, m.o.kv_resident);
        const bool streamed = kv_layer_streamed(m.o.max_context, window, m.o.kv_resident);
        const bool ring_layer = pooled && ring_cs != 0 && window > 0 && near < m.o.max_context;
        auto take = [&](uint64_t per_cell, uint64_t n_cells) -> void* {
            if (!pooled) return st.arena.take_bytes((size_t) (per_cell * n_cells));
            if (ring_layer) return ring_at[ring_next++];
            return full_at[full_next++];
        };
        kernels::KvInt8 q8;
        st.far_kv.emplace_back();
        if (streamed) far_view(st.far_kv.back(), fmt, near);
        if (fmt != 0) {
            const bool f4 = fmt == 2, k5 = fmt == 3;
            q8.fp4 = f4;
            q8.k8v5 = k5;
            if (k5) {
                q8.k = (int8_t*) take(kernels::kv8_key_bytes(kv_row), (uint64_t) near);
                q8.v = (int8_t*) take(kernels::kv8_value_bytes(kv_row), (uint64_t) near);
            } else {
                q8.k = (int8_t*) take(kernels::kv_code_bytes(kv_row, f4), (uint64_t) near);
                q8.v = (int8_t*) take(kernels::kv_code_bytes(kv_row, f4), (uint64_t) near);
                q8.ks = (uint16_t*) take(kernels::kv_scale_bytes(kv_row, f4), (uint64_t) near);
                q8.vs = (uint16_t*) take(kernels::kv_scale_bytes(kv_row, f4), (uint64_t) near);
            }
            st.kc.push_back(nullptr);
            st.vc.push_back(nullptr);
            if (!q8.v) {
                err = m.o.arch + ": the KV cache does not fit the session's arena";
                return false;
            }
            q8.cs = pooled ? full_cs : 0;
        } else {
            st.kc.push_back((uint16_t*) take(kv_row * 2, (uint64_t) near));
            st.vc.push_back((uint16_t*) take(kv_row * 2, (uint64_t) near));
            q8.cs = pooled ? (ring_layer ? ring_cs : full_cs) : 0;
        }
        st.kq.push_back(q8);
    }
    if (mtp) {
        if (pooled) {
            if (full_next + 2 > full_at.size()) { err = m.o.arch + ": the KV pool has no room for the drafter"; return false; }
            st.mtp_kc = (uint16_t*) full_at[full_next++];
            st.mtp_vc = (uint16_t*) full_at[full_next++];
            st.mtp_cs = full_cs;
        } else {
            st.mtp_kc = (uint16_t*) st.arena.take_bytes((size_t) (kv_row * 2 * (uint64_t) m.o.max_context));
            st.mtp_vc = (uint16_t*) st.arena.take_bytes((size_t) (kv_row * 2 * (uint64_t) m.o.max_context));
            st.mtp_cs = 0;
        }
        st.hid = st.arena.take<float>((size_t) kWindow * g.n_embd);
        st.tail = st.arena.take<float>(g.n_embd);
        st.chain = st.arena.take<float>(2 * (size_t) g.n_embd);
        st.lp = st.arena.take<float>((size_t) kWindow * kernels::kLogprobStride);
        st.win_tok = st.arena.take<int32_t>(kWindow);
        if (!st.win_tok) {
            err = m.o.arch + ": the drafter's buffers do not fit the session's arena";
            return false;
        }
    }
    if (block) {
        const BlockDrafter& bd = m.w.dflash;
        st.dctx_cap = bd.window + 256;
        for (size_t l = 0; l < bd.layers.size(); ++l) {
            st.dk.push_back(st.arena.take<uint16_t>((size_t) st.dctx_cap * bd.n_kv * bd.head_dim));
            st.dv.push_back(st.arena.take<uint16_t>((size_t) st.dctx_cap * bd.n_kv * bd.head_dim));
        }
        st.dacc = st.arena.take<float>((size_t) kWindow * g.n_embd);
        st.dids = st.arena.take<int32_t>(kWindow);
        st.dconf = st.arena.take<float>(kWindow);
        st.dq_ids = st.arena.take<int32_t>((size_t) kWindow * kDraftQ);
        st.dq_p = st.arena.take<float>((size_t) kWindow * kDraftQ);
        st.dtree = st.arena.take<kernels::DraftTree>(1);
        st.dtree_out = st.arena.take<kernels::TreeVerifyOut>(1);
        st.win_tok = st.arena.take<int32_t>(kWindow);
        if (!st.win_tok) {
            err = m.o.arch + ": the block drafter's buffers do not fit the session's arena";
            return false;
        }
    }
    if (head) {
        st.logits = st.arena.take<float>((size_t) kWindow * g.n_vocab);
        st.picks = st.arena.take<int32_t>(kWindow);
    }
    st.n_keep = st.arena.take<int32_t>(4);
    if (!st.n_keep || (ng && !st.gdn) || (!st.kc.empty() && !m.o.kv_quantized() && !st.vc.back())) {
        err = m.o.arch + ": a session's buffers do not fit its arena";
        return false;
    }
    if (pooled) st.pooled.set_unmapped(kSessionGraphs);   // a running slot's graphs: counted in the pool beside its pages
    // (a pooled region is cleared as it is mapped)
    if (!pooled && ng && cudaMemsetAsync(st.gdn, 0, ng * st.gdn_floats * 4, st.stream) != cudaSuccess) {
        err = "clearing the recurrent state failed";
        return false;
    }
    return cudaStreamSynchronize(st.stream) == cudaSuccess;
}

// The session's own window graphs gone (captured again on their next run, at the same addresses).
void drop_graphs(SessionState& st) {
    for (cudaGraphExec_t& e : st.mtp_wg)
        if (e) {
            cudaGraphExecDestroy(e);
            e = nullptr;
        }
    for (auto& per_buffer : st.wg)
        for (cudaGraphExec_t& e : per_buffer)
            if (e) {
                cudaGraphExecDestroy(e);
                e = nullptr;
            }
    for (auto& per_buffer : st.tree_wg)
        for (cudaGraphExec_t& e : per_buffer)
            if (e) {
                cudaGraphExecDestroy(e);
                e = nullptr;
            }
    for (cudaGraphExec_t& e : st.bd_wg)
        if (e) {
            cudaGraphExecDestroy(e);
            e = nullptr;
        }
    for (cudaGraphExec_t& e : st.bctx_wg)
        if (e) {
            cudaGraphExecDestroy(e);
            e = nullptr;
        }
}

// What init_state made, on the current device (the arena frees itself).
void free_state(SessionState& st) {
    drop_graphs(st);
    if (st.stream) cudaStreamDestroy(st.stream);
    if (st.side) cudaStreamDestroy(st.side);
    if (st.fork) cudaEventDestroy(st.fork);
    if (st.join) cudaEventDestroy(st.join);
    if (st.far_host) cudaFreeHost(st.far_host);
}

Session::~Session() {
    if (shape_windows_) basalt::log::info("basalt dense tree", "windows %lld, nodes %lld, branches %lld", shape_windows_, shape_nodes_, shape_branches_);
    st_.peer.reset();
    free_state(st_);
    if (done_) cudaEventDestroy(done_);
    if (d_hist_) cudaFree(d_hist_);
    if (h_picks_) cudaFreeHost(h_picks_);
}

bool Session::init(std::string& err) {
    drafter_ = m_.o.drafter == Drafter::Mtp;
    block_ = m_.o.drafter == Drafter::Block;
    draws_.init((int) g_.n_vocab, [this](size_t bytes) -> void* {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return nullptr;
        owned_.emplace_back(v);
        return v;
    });
    if (!init_state(m_, st_, err)) return false;
    if (m_.split && !split_session(m_, st_, err)) return false;
    if (cudaHostAlloc((void**) &h_picks_, kWindow * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess) {
        err = "out of page-locked memory";
        return false;
    }
    lp_scratch_.resize(1);
    return true;
}

// The block drafter's width for n drafts: its own block, or wider (up to the window) right after a window that kept
// most of a block, so a run of accepted drafts can grow past the block; the policy reads each draft's confidence.
int Session::block_width(int n) const {
    if (m_.w.dflash.sel_u_scale) return m_.w.dflash.block;
    return wide_ ? std::clamp(n + 1, m_.w.dflash.block, kWindow) : m_.w.dflash.block;
}

std::unique_ptr<model::ModelSession> make_session(Model& m, std::string& err) {
    auto s = std::make_unique<Session>(m);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::dense
