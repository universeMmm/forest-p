"""Optional fixed B4/S512 kernels for the existing M5 attention path."""

from functools import cache

import torch

from ._mps_attention_shader import COMMON


_FORWARD = r"""// Follow the production COMMON block. A group keeps the full causal prefix
// of 16 query rows until both the saved probabilities and P @ V are ready.
kernel void forward_shared_512(device float* packed, device float* prob,
                               device float* output,
                               uint3 tile [[threadgroup_position_in_grid]],
                               uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    constexpr int S = 512, H = 8, Rows = 16, D = 64;
    threadgroup float scratch[Rows * S];
    int first_row = int(tile.y) * Rows;
    int prefix = first_row + Rows;
    for (uint key_tile = simd; key_tile <= tile.y; key_tile += 4) {
        int col = int(key_tile) * Rows;
        auto block = tensor(scratch, dextents<int, 2>{S, Rows}, array<int, 2>{1, S})
            .slice<Rows, Rows>(col, 0);
        score_tile<Rows>(packed, packed, S, H, int(tile.z), first_row, col, false, block);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint local = simd; local < Rows; local += 4) {
        uint row = uint(first_row) + local;
        uint out_at = (tile.z * S + row) * S;
        uint local_at = local * S;
        float maximum = -INFINITY;
        for (uint key = lane; key <= row; key += 32)
            maximum = max(maximum, scratch[local_at + key]);
        maximum = softmax_center(simd_max(maximum));
        float sum = 0.0f;
        for (uint key = lane; key <= row; key += 32) {
            float value = precise::exp(scratch[local_at + key] - maximum);
            scratch[local_at + key] = value;
            sum += value;
        }
        float inverse_sum = softmax_reciprocal(simd_sum(sum));
        for (uint key = lane; key < uint(prefix); key += 32) {
            float value = key <= row ? scratch[local_at + key] * inverse_sum : 0.0f;
            scratch[local_at + key] = value;
            prob[out_at + key] = value;
        }
        for (uint key = lane + uint(prefix); key < S; key += 32)
            prob[out_at + key] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int batch = int(tile.z) / H, head = int(tile.z) % H, stride = H * D;
    auto p_view = tensor(scratch, dextents<int, 2>{prefix, Rows}, array<int, 2>{1, S})
        .slice<dynamic_extent, Rows>(0, 0);
    auto v_view = matrix_view(packed + (batch * S * 3 * H + 2 * H + head) * D,
                              prefix, D, 3 * stride).slice<D, dynamic_extent>(0, 0);
    auto destination = matrix_view(output + (batch * S * H + head) * D, S, D, stride)
        .slice<D, Rows>(0, first_row);
    constexpr auto desc = matmul2d_descriptor(Rows, D);
    matmul2d<desc, execution_simdgroups<4>> product;
    product.run(p_view, v_view, destination);
}
"""

_BACKWARD = r"""// This shader follows the production COMMON block, including score_tile.
// One group computes a complete causal strip of sixteen query rows.
kernel void score_normalize_512(device float* packed, device float* dout,
                                device const float* prob, device float* output,
                                constant long& backward,
                                uint3 tile [[threadgroup_position_in_grid]],
                                uint simd [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    constexpr int S = 512, H = 8, Rows = 16;
    threadgroup float scores[Rows * S];
    int first_row = int(tile.y) * Rows;
    for (uint key_tile = simd; key_tile <= tile.y; key_tile += 4) {
        int col = int(key_tile) * Rows;
        auto block = tensor(scores, dextents<int, 2>{S, Rows}, array<int, 2>{1, S})
            .slice<Rows, Rows>(col, 0);
        score_tile<Rows>(packed, dout, S, H, int(tile.z), first_row, col, backward != 0, block);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint local_row = simd; local_row < Rows; local_row += 4) {
        uint row = uint(first_row) + local_row;
        uint global_offset = (tile.z * S + row) * S;
        uint local_offset = local_row * S;
        if (backward) {
            float row_dot = 0.0f;
            for (uint key = lane; key <= row; key += 32)
                row_dot += scores[local_offset + key] * prob[global_offset + key];
            row_dot = simd_sum(row_dot);
            // The existing product kernel reads 32-position panels. Define
            // the future positions inside this panel even though score tiles are 16 wide.
            uint product_end = (row / 32 + 1) * 32;
            for (uint key = lane; key < product_end; key += 32) {
                output[global_offset + key] = key <= row
                    ? (scores[local_offset + key] - row_dot) * prob[global_offset + key]
                    : 0.0f;
            }
        } else {
            float row_max = -INFINITY;
            for (uint key = lane; key <= row; key += 32)
                row_max = max(row_max, scores[local_offset + key]);
            row_max = softmax_center(simd_max(row_max));
            float sum = 0.0f;
            for (uint key = lane; key <= row; key += 32) {
                float value = precise::exp(scores[local_offset + key] - row_max);
                scores[local_offset + key] = value;
                sum += value;
            }
            float inverse_sum = softmax_reciprocal(simd_sum(sum));
            for (uint key = lane; key < S; key += 32) {
                output[global_offset + key] = key <= row
                    ? scores[local_offset + key] * inverse_sum : 0.0f;
            }
        }
    }
}
"""


@cache
def get_s512_kernels():
    try:
        if not torch.backends.mps.is_available() or torch.backends.mps.get_name() != "Apple M5":
            return None
        forward = torch.mps.compile_shader(COMMON + "\n" + _FORWARD).forward_shared_512
        backward = torch.mps.compile_shader(COMMON + "\n" + _BACKWARD).score_normalize_512
        if any(kernel.thread_execution_width != 32 or kernel.max_threads_per_threadgroup < 128
               for kernel in (forward, backward)):
            return None
        return forward, backward
    except (RuntimeError, OSError, AttributeError, SyntaxError, TypeError):
        return None
