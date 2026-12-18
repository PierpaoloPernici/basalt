// src/models/muse_glimmer/pretok_muse_glimmer.cpp - the `inkling2` pre-tokenizer of the Muse Glimmer tokenizer.json:
// the checkpoint's o200k split, the shared cased split with its contractions and digits in groups of three from the left
// (program/tokenizer/pretok_cased.hpp).  Shared code never names a model; this is the model's own rule.
#include "models/muse_glimmer/adapter.hpp"

#include "pretok_cased.hpp"

namespace basalt::models::muse_glimmer {

void pretok_inkling2(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, {true, false});
}

}  // namespace basalt::models::muse_glimmer
