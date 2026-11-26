"""Metal source specialized to the activation and scale types by the MPS loader."""

SOURCE = r"""
#include <metal_stdlib>
using namespace metal;
using activation_t = ACTIVATION_TYPE;
using weight_t = WEIGHT_TYPE;

// One SIMD group owns a row. All 32 lanes participate, also on short rows.
kernel void rms_forward(device const activation_t* x, device const activation_t* residual,
                        device const weight_t* weight, device activation_t* normalized,
                        device activation_t* summed, device float* inv_rms,
                        constant long& width, constant float& eps,
                        uint row [[threadgroup_position_in_grid]],
                        uint lane [[thread_position_in_threadgroup]]) {
    uint base = row * uint(width);
    float squares = 0.0f;
    for (uint col = lane; col < uint(width); col += 32) {
        activation_t sum = activation_t(float(x[base + col]) + float(residual[base + col]));
        summed[base + col] = sum;
        squares += float(sum) * float(sum);
    }
    float inv = rsqrt(simd_sum(squares) / float(width) + eps);
    if (lane == 0) inv_rms[row] = inv;
    for (uint col = lane; col < uint(width); col += 32) {
        normalized[base + col] = activation_t(float(summed[base + col]) * inv * float(weight[col]));
    }
}

kernel void rms_backward(device const activation_t* dy, device const activation_t* dskip,
                         device const activation_t* summed, device const weight_t* weight,
                         device const float* inv_rms, device activation_t* dx,
                         constant long& width, constant long& has_skip,
                         uint row [[threadgroup_position_in_grid]],
                         uint lane [[thread_position_in_threadgroup]]) {
    uint base = row * uint(width);
    float inv = inv_rms[row];
    float dot = 0.0f;
    for (uint col = lane; col < uint(width); col += 32) {
        float y = float(summed[base + col]) * inv;
        dot += (float(dy[base + col]) * float(weight[col])) * y;
    }
    float mean_dot = simd_sum(dot) / float(width);
    for (uint col = lane; col < uint(width); col += 32) {
        uint i = base + col;
        float direct = float(dy[i]) * float(weight[col]);
        activation_t grad = activation_t(inv * (direct - float(summed[i]) * inv * mean_dot));
        dx[i] = has_skip ? activation_t(float(grad) + float(dskip[i])) : grad;
    }
}

// Rows within a tile accumulate in FP32; consecutive threads read adjacent columns.
kernel void rms_weight_partial(device const activation_t* dy, device const activation_t* summed,
                               device const float* inv_rms, device float* partial,
                               constant long& rows, constant long& width,
                               uint i [[thread_position_in_grid]]) {
    uint tile = i / uint(width);
    uint col = i % uint(width);
    float acc = 0.0f;
    for (uint row = tile * 64; row < min((tile + 1) * 64, uint(rows)); ++row) {
        uint j = row * uint(width) + col;
        acc += float(dy[j]) * (float(summed[j]) * inv_rms[row]);
    }
    partial[i] = acc;
}
"""

# The decoder's width fits in eight FP32 registers per lane. Each SIMD group
# owns a row, and each threadgroup has eight SIMD groups.
TILED_256 = r"""
#include <metal_stdlib>
using namespace metal;

kernel void rms_backward_256(device const float* dy, device const float* dskip,
                             device const float* summed, device const float* weight,
                             device const float* inv_rms, device float* dx,
                             device float* partial, constant long& rows,
                             constant long& has_skip,
                             uint tile [[threadgroup_position_in_grid]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float dw_by_simd[8][256];
    float dw[8] = {};
    for (uint r = simd; r < 16; r += 8) {
        uint row = tile * 16 + r;
        if (row >= uint(rows)) break;
        uint start = row * 256 + lane;
        float inv = inv_rms[row];
        float y[8], direct[8];
        float dot = 0.0f;
        for (uint j = 0; j < 8; ++j) {
            uint i = start + j * 32;
            float g = dy[i];
            y[j] = summed[i] * inv;
            direct[j] = g * weight[lane + j * 32];
            dot += direct[j] * y[j];
            dw[j] += g * y[j];
        }
        float mean_dot = simd_sum(dot) / 256.0f;
        for (uint j = 0; j < 8; ++j) {
            uint i = start + j * 32;
            float grad = inv * (direct[j] - y[j] * mean_dot);
            dx[i] = has_skip ? grad + dskip[i] : grad;
        }
    }
    // Padded SIMD groups also reach the barrier and contribute zero.
    for (uint j = 0; j < 8; ++j) dw_by_simd[simd][lane + j * 32] = dw[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = 0.0f;
    for (uint s = 0; s < 8; ++s) acc += dw_by_simd[s][tid];
    partial[tile * 256 + tid] = acc;
}
"""
