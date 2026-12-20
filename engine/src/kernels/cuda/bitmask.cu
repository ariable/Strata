// src/kernels/cuda/bitmask.cu - apply per-row XGrammar token bitmasks in place on device logits.
#include "strata/kernels/bitmask.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>

namespace strata::kernels {
namespace {

__global__ void k_apply_token_bitmask_inplace(
    float* __restrict__ logits,
    const uint32_t* __restrict__ bitmasks,
    const int32_t* __restrict__ row_mask_idx,
    int n_rows,
    int n_vocab,
    int n_words,
    int n_masks) {
    const int r = (int) blockIdx.y;
    if (r >= n_rows) return;
    const int midx = row_mask_idx[r];
    if (midx < 0 || (n_masks >= 0 && midx >= n_masks)) return;

    const int tid = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int wid = tid >> 3;
    if (wid >= n_words) return;
    const int sub = tid & 7;
    const int v0 = (wid << 5) + (sub << 2);
    if (v0 >= n_vocab) return;

    const uint32_t w = bitmasks[(size_t) midx * (size_t) n_words + (size_t) wid];
    const uint32_t nib = (w >> (sub << 2)) & 0xFu;
    if (nib == 0xFu) return;

    float* __restrict__ row_logits = logits + (size_t) r * (size_t) n_vocab;
    if (nib == 0u && v0 + 4 <= n_vocab && (((uintptr_t) (row_logits + v0)) & 15u) == 0u) {
        *reinterpret_cast<float4*>(row_logits + v0) = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        return;
    }

    for (int b = 0; b < 4; ++b) {
        const int v = v0 + b;
        if (v < n_vocab && ((nib >> b) & 1u) == 0u) {
            row_logits[v] = -INFINITY;
        }
    }
}

}  // namespace

bool apply_token_bitmask_inplace(
    float* logits,
    const uint32_t* bitmasks,
    const int32_t* row_mask_idx,
    int n_rows,
    int n_vocab,
    int n_words,
    int n_masks,
    void* stream,
    std::string* err) {
    if (!logits || !bitmasks || !row_mask_idx || n_rows <= 0 || n_vocab <= 0 || n_words <= 0 || n_masks <= 0) {
        return true;
    }
    const int threads = 256;
    const int total_threads_per_row = n_words * 8;
    const dim3 grid((unsigned) ((total_threads_per_row + threads - 1) / threads), (unsigned) n_rows);
    k_apply_token_bitmask_inplace<<<grid, threads, 0, (cudaStream_t) stream>>>(
        logits, bitmasks, row_mask_idx, n_rows, n_vocab, n_words, n_masks);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        if (err) {
            *err = std::string("apply_token_bitmask_inplace launch: ") + cudaGetErrorString(e);
        }
        return false;
    }
    return true;
}

}  // namespace strata::kernels
