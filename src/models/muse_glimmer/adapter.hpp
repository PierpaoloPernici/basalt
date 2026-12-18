// src/models/muse_glimmer/adapter.hpp - the Muse Glimmer 1.5 adapter's entry points.
#pragma once

#include <cstddef>
#include <memory>
#include <vector>

namespace basalt::model {
class ModelAdapter;
}

namespace basalt::models::muse_glimmer {

std::unique_ptr<model::ModelAdapter> make_adapter();

/// The o200k pre-tokenizer the pack's tokenizer.json names `inkling2`: `ends` gets where each piece of text ends.
void pretok_inkling2(const char* text, size_t size, std::vector<size_t>& ends);

}  // namespace basalt::models::muse_glimmer
