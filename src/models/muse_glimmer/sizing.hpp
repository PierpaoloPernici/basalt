// src/models/muse_glimmer/sizing.hpp - what the loader and the dry run share: the run's options and the pack's bytes.
#pragma once

#include "models/muse_glimmer/meta.hpp"

#include "basalt/model/flags.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/program/flag_rules.hpp"

#include <initializer_list>
#include <string>
#include <vector>

namespace basalt::models::muse_glimmer {

constexpr int kTypeF32 = 0, kTypeQ8_0 = 8, kTypeBf16 = 30, kTypeNvfp4Planes = 45;

/// --vram-reserve-mib on this model: given as it is, none when unset.
program::VramReserve vram_reserve(const model::LoadRequest& req);

/// The device bytes a weight takes: its payload in the card's weight block, 256-byte aligned.
uint64_t weight_bytes(const TensorInfo& t);

/// The two device norm constants a layer's weightless q / k norms read (qk_scale on q, 1 on k).
uint64_t constant_bytes(const dense::Geometry& g);

/// Whether the load places tensor `name` on the card: every layer, the global tensors, and the drafter when it runs.
bool on_card(const std::string& name, const dense::Options& o);

/// The dense stack's options for a run of these flags.
dense::Options run_options(const GgufFile& gg, int64_t max_context, int sessions, int spec, bool draft, bool vision,
                           const std::string& kv, int64_t kv_resident);

/// The pack's weight bytes of each layer (its blk.N tensors).
std::vector<uint64_t> layer_weights(const GgufFile& gg, int n_layers);

/// Why the sessions do not fit what the weights leave.
std::string session_refusal(int sessions, int64_t context, uint64_t need, uint64_t reserve, uint64_t free);

/// The dry run of a start (memory_plan.cpp), from the pack's tensor table.
void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p);

}  // namespace basalt::models::muse_glimmer
