// include/strata/kernels/bitmask.hpp - in-place grammar bitmask application on device logits.
#pragma once

#include <cstdint>
#include <string>

namespace strata::kernels {

// Applies per-row token bitmasks in place on device `logits` [n_rows, n_vocab].
// `bitmasks` is [n_masks, n_words] uint32_t on device (n_words = (n_vocab + 31) / 32).
// `row_mask_idx` is [n_rows] int32_t on device; rows with row_mask_idx[r] < 0 are skipped.
// Any token v with ((bitmasks[idx * n_words + (v >> 5)] >> (v & 31)) & 1u) == 0 gets -INFINITY.
// Rows with row_mask_idx[r] >= n_masks are safely skipped when n_masks >= 0.
bool apply_token_bitmask_inplace(
    float* logits,
    const uint32_t* bitmasks,
    const int32_t* row_mask_idx,
    int n_rows,
    int n_vocab,
    int n_words,
    int n_masks,
    void* stream,
    std::string* err = nullptr);

}  // namespace strata::kernels
