"""Private FP32 M5 causal attention for S48, H4 and compact D16 heads."""


SOURCE = r"""
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

enum : int {
    kSequence = 48,
    kHeads = 4,
    kHeadWidth = 16,
    kTile = 16,
    kRowStride = kHeads * kHeadWidth,
    kPackedStride = 3 * kRowStride,
};

inline auto matrix_view(device float* data, int rows, int cols, int stride) {
    return tensor(data, dextents<int, 2>{cols, rows}, array<int, 2>{1, stride});
}

template<typename Destination>
inline void score_tile(device float* qkv, device float* dout, int batch_head,
                       int row, int col, bool backward, Destination dst) {
    const int b = batch_head / kHeads, h = batch_head % kHeads;
    auto packed_base = qkv + b * kSequence * kPackedStride + h * kHeadWidth;
    auto out_base = dout + b * kSequence * kRowStride + h * kHeadWidth;
    auto left = matrix_view(backward ? out_base : packed_base, kSequence, kHeadWidth,
                            backward ? kRowStride : kPackedStride).slice<kHeadWidth, kTile>(0, row);
    auto right = matrix_view(packed_base + (backward ? 2 : 1) * kRowStride, kSequence,
                             kHeadWidth, kPackedStride).slice<kHeadWidth, kTile>(0, col);
    constexpr auto desc = matmul2d_descriptor(kTile, kTile, kHeadWidth, false, true, false);
    matmul2d<desc, execution_simdgroups<1>> op;
    if (backward) {
        op.run(left, right, dst);  // dP = dO @ V^T
    } else {
        // The compact 16×16×16 primitive allows only one cooperative input.
        // Apply the D16 scale to Q before accumulation to avoid an unscaled overflow.
        auto q = op.template get_left_input_cooperative_tensor<float, float, float>();
        q.load(left);
        for (uint i = 0; i < q.get_capacity(); ++i) q[i] *= 0.25f;
        op.run(q, right, dst);
    }
}

// One group per 16-query block and batch/head. All 48 probability columns are defined.
kernel void short_scores(device float* qkv, device float* dout, device float* prob,
                         device float* scores, device float* output, constant long& backward,
                         uint3 tile [[threadgroup_position_in_grid]],
                         uint simd [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[kTile * kSequence];
    const int first_row = int(tile.y) * kTile;
    for (uint key_tile = simd; key_tile <= tile.y; key_tile += 4) {
        const int col = int(key_tile) * kTile;
        auto dst = tensor(scratch, dextents<int, 2>{kSequence, kTile},
                          array<int, 2>{1, kSequence}).slice<kTile, kTile>(col, 0);
        score_tile(qkv, dout, int(tile.z), first_row, col, backward != 0, dst);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint local_row = simd; local_row < kTile; local_row += 4) {
        const uint row = uint(first_row) + local_row;
        const uint base = (tile.z * kSequence + row) * kSequence;
        float values[2];
        for (uint i = 0; i < 2; ++i) {
            const uint col = 32 * i + lane;
            values[i] = col <= row ? scratch[local_row * kSequence + col] : 0.0f;
        }
        if (backward) {
            // Incorporate the QK scale before the subtraction to preserve FP32 range.
            float dot = 0.0f;
            for (uint i = 0; i < 2; ++i) {
                const uint col = 32 * i + lane;
                values[i] *= 0.25f;
                if (col <= row) dot += values[i] * prob[base + col];
            }
            dot = simd_sum(dot);
            for (uint i = 0; i < 2; ++i) {
                const uint col = 32 * i + lane;
                if (col < kSequence) scores[base + col] = col <= row ? (values[i] - dot) * prob[base + col] : 0.0f;
            }
        } else {
            float maximum = -INFINITY;
            for (uint i = 0; i < 2; ++i)
                if (32 * i + lane <= row) maximum = max(maximum, values[i]);
            maximum = simd_max(maximum);
            float total = 0.0f;
            for (uint i = 0; i < 2; ++i) {
                values[i] = 32 * i + lane <= row ? precise::exp(values[i] - maximum) : 0.0f;
                total += values[i];
            }
            const float inv_total = 1.0f / simd_sum(total);
            for (uint i = 0; i < 2; ++i) {
                const uint col = 32 * i + lane;
                if (col < kSequence) scratch[local_row * kSequence + col] = prob[base + col] = values[i] * inv_total;
            }
        }
    }

    if (!backward) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0) {
            const int b = int(tile.z) / kHeads, h = int(tile.z) % kHeads;
            const int prefix = first_row + kTile;
            auto p = tensor(scratch, dextents<int, 2>{prefix, kTile},
                            array<int, 2>{1, kSequence}).slice<dynamic_extent, kTile>(0, 0);
            auto v = matrix_view(qkv + b * kSequence * kPackedStride + 2 * kRowStride + h * kHeadWidth,
                                 prefix, kHeadWidth, kPackedStride).slice<kHeadWidth, dynamic_extent>(0, 0);
            auto y = matrix_view(output + b * kSequence * kRowStride + h * kHeadWidth, kSequence,
                                 kHeadWidth, kRowStride).slice<kHeadWidth, kTile>(0, first_row);
            constexpr auto desc = matmul2d_descriptor(kTile, kHeadWidth);
            matmul2d<desc, execution_simdgroups<1>> op;
            op.run(p, v, y);
        }
    }
}

// One SIMD group per gradient, row tile and batch/head. Each writes its own packed tile.
kernel void product(device float* qkv, device float* dout, device float* scores,
                    device float* prob, device float* dqkv,
                    uint3 tile [[threadgroup_position_in_grid]]) {
    const int derivative = int(tile.x), row = int(tile.y) * kTile;
    const int b = int(tile.z) / kHeads, h = int(tile.z) % kHeads;
    const int packed_base = b * kSequence * kPackedStride + h * kHeadWidth;
    const int out_base = b * kSequence * kRowStride + h * kHeadWidth;
    auto dst = matrix_view(dqkv + packed_base + derivative * kRowStride, kSequence, kHeadWidth,
                           kPackedStride).slice<kHeadWidth, kTile>(0, row);
    if (derivative == 0) {
        // dQ = dS @ K, using only the row tile's causal prefix.
        const int prefix = row + kTile;
        auto ds = matrix_view(scores + (tile.z * kSequence + row) * kSequence, kTile, prefix,
                              kSequence).slice<dynamic_extent, kTile>(0, 0);
        auto k = matrix_view(qkv + packed_base + kRowStride, prefix, kHeadWidth,
                             kPackedStride).slice<kHeadWidth, dynamic_extent>(0, 0);
        constexpr auto desc = matmul2d_descriptor(kTile, kHeadWidth);
        matmul2d<desc, execution_simdgroups<1>> op;
        op.run(ds, k, dst);
    } else {
        // dK = dS^T @ Q; dV = P^T @ dO. Only this suffix has contributing queries.
        const int suffix = kSequence - row;
        auto left = (derivative == 1 ? scores : prob) + (tile.z * kSequence + row) * kSequence + row;
        auto right = derivative == 1 ? qkv + packed_base + row * kPackedStride
                                     : dout + out_base + row * kRowStride;
        auto a = matrix_view(left, suffix, kTile, kSequence).slice<kTile, dynamic_extent>(0, 0);
        auto bmat = matrix_view(right, suffix, kHeadWidth, derivative == 1 ? kPackedStride : kRowStride)
                        .slice<kHeadWidth, dynamic_extent>(0, 0);
        constexpr auto desc = matmul2d_descriptor(kTile, kHeadWidth, int(dynamic_extent), true, false, false);
        matmul2d<desc, execution_simdgroups<1>> op;
        op.run(a, bmat, dst);
    }
}
"""
