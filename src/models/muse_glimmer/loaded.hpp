// src/models/muse_glimmer/loaded.hpp - the Muse Glimmer loader: reads the pack into the shared dense stack and makes the
// sessions.
#pragma once

#include "models/muse_glimmer/meta.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/program/options.hpp"

#include <cuda_runtime.h>

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::muse_glimmer {

class Loaded final : public model::LoadedModel {
public:
    ~Loaded() override;

    const model::ModelDesc& desc() const override { return desc_; }
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>&) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

private:
    bool plan_load(const model::LoadRequest& req, core::LoadPlan& reads, std::string& err);
    bool layer(const GgufFile& gg, const dense::Geometry& g, int il, const std::vector<LayerFlags>& flags, dense::Layer& L,
               std::string& err);
    bool block_drafter(const GgufFile& gg, dense::BlockDrafter& d, int H, int n_layers, std::string& err);
    bool reserve_block(const GgufFile& gg, const dense::Options& o, const dense::Geometry& g, std::string& err);
    void* take(uint64_t bytes, const std::string& name, std::string& err);
    void* upload(const GgufFile& gg, const TensorInfo& t, std::string& err);
    void queue(const GgufFile& gg, const TensorInfo& t, void* dst);
    const TensorInfo* need(const GgufFile& gg, const std::string& name, int type, int64_t elems, std::string& err);
    const TensorInfo* need_shape(const GgufFile& gg, const std::string& name, int type, int64_t rows, int64_t cols,
                                 std::string& err);
    const float* floats(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err);
    const uint16_t* bf16(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err);
    bool linear(const GgufFile& gg, const std::string& base, int64_t rows, int64_t cols, dense::Linear& l, std::string& err);

    model::ModelDesc desc_;
    dense::ModelPtr model_;
    std::map<std::string, TensorInfo> tensors_;
    struct Block {
        uint8_t* base = nullptr;
        uint64_t size = 0, used = 0;
    };
    std::map<int, Block> blocks_;
    size_t n_tensors_ = 0;
    uint64_t dev_bytes_ = 0;
    const float* q_scale_ = nullptr;   // qk_scale_factor repeated [head_dim]
    const float* k_ones_ = nullptr;    // 1.0 [head_dim]
    core::LoadPlan plan_;
    int plan_file_ = 0;
};

}  // namespace basalt::models::muse_glimmer
