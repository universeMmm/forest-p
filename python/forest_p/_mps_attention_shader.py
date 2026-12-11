"""FP32 tiled causal attention for packed M5 QKV tensors."""

from functools import cache

import torch


COMMON = r"""
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline auto matrix_view(device float* data, int rows, int cols, int stride) {
    return tensor(data, dextents<int,2>{cols, rows}, array<int,2>{1,stride});
}

// Match PyTorch's all-negative-infinity softmax rows by keeping their mass zero.
inline float softmax_center(float maximum) {
    return maximum == -INFINITY ? 0.0f : maximum;
}

inline float softmax_reciprocal(float sum) {
    return sum == 0.0f ? 0.0f : 1.0f / sum;
}

// Q K^T, or dO V^T during backward. The destination may be a device or
// threadgroup tile. Scaling Q and K before accumulating preserves FP32 range.
template<int Tile = 32, typename Destination>
inline void score_tile(device float* packed, device float* dout, int seq, int heads,
                       int batch_head, int row, int col, bool backward, Destination dst) {
    int b = batch_head / heads, h = batch_head % heads, step = 64 * heads;
    auto left = backward ? dout + (b * seq * heads + h) * 64
                         : packed + (b * seq * 3 * heads + h) * 64;
    auto right = packed + (b * seq * 3 * heads + (backward ? 2 : 1) * heads + h) * 64;
    auto a = matrix_view(left, seq, 64, (backward ? 1 : 3)*step).slice<64,Tile>(0,row);
    auto bmat = matrix_view(right, seq, 64, 3*step).slice<64,Tile>(0,col);
    constexpr auto desc = matmul2d_descriptor(Tile, Tile, 64, false, true, false);
    matmul2d<desc, execution_simdgroups<1>> op;
    if (backward) {
        // Fold the score scale into dO before accumulating dO @ V^T.
        auto gradient = op.template get_left_input_cooperative_tensor<float, float, float>();
        gradient.load(a);
        for (uint i = 0; i < gradient.get_capacity(); ++i) gradient[i] *= 0.125f;
        op.run(gradient, bmat, dst);
    } else {
        // PyTorch's FP32 math path scales both operands before accumulating.
        // Scaling a completed dot product can overflow even when the score fits.
        constexpr float scale = 0.3535533905932738f;  // 64^(-1/4)
        constexpr auto scaled_desc = matmul2d_descriptor(Tile, Tile, 32, false, true, false,
                                                          matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<scaled_desc, execution_simdgroups<1>> scaled_op;
        auto query = scaled_op.template get_left_input_cooperative_tensor<float, float, float>();
        auto key = scaled_op.template get_right_input_cooperative_tensor<float, float, float>();
        auto result = scaled_op.template get_destination_cooperative_tensor<decltype(query), decltype(key), float>();
        for (uint i = 0; i < result.get_capacity(); ++i) result[i] = 0.0f;
        for (int start = 0; start < 64; start += 32) {
            auto qa = matrix_view(left, seq, 64, 3*step).slice<32,Tile>(start,row);
            auto kb = matrix_view(right, seq, 64, 3*step).slice<32,Tile>(start,col);
            query.load(qa);
            key.load(kb);
            for (uint i = 0; i < query.get_capacity(); ++i) query[i] *= scale;
            for (uint i = 0; i < key.get_capacity(); ++i) key[i] *= scale;
            scaled_op.run(query, key, result);
        }
        result.store(dst);
    }
}
"""


SCORES_AND_NORMALIZE = r"""
// Compute Q K^T in forward and dO V^T in backward on the causal tiles only.
kernel void scores(device float* packed, device float* dout, device float* scores,
                   constant long& seq, constant long& heads, constant long& backward,
                   uint3 tile [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
    if (tile.x > tile.y) {
        // The auxiliary probability tensor is fully defined. In backward this
        // triangle is scratch space and no consumer traverses it.
        if (!backward) {
            uint col = 32 * tile.x + lane;
            uint start = (tile.z * seq + 32 * tile.y) * seq + col;
            for (uint row = 0; row < 32; ++row) scores[start + row * seq] = 0.0f;
        }
        return;
    }
    int col = tile.x * 32, row = tile.y * 32;
    auto dst = matrix_view(scores + tile.z * seq * seq, seq, seq, seq).slice<32,32>(col,row);
    score_tile(packed, dout, seq, heads, tile.z, row, col, backward, dst);
}

// Normalize a row or apply the softmax Jacobian, zeroing the within-tile causal tail.
kernel void normalize(device float* data, device float* prob, constant long& seq,
                      constant long& backward, uint simd [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint group [[threadgroup_position_in_grid]]) {
    uint row_id=group*4+simd, row=row_id % uint(seq), base=row_id*uint(seq);
    uint end=(row/32+1)*32;
    if (backward) {
        float dot = 0.0f;
        for (uint k=lane; k<=row; k+=32) dot+=data[base+k]*prob[base+k];
        dot=simd_sum(dot);
        for (uint k=lane;k<end;k+=32)
            data[base+k] = k<=row ? (data[base+k]-dot)*prob[base+k] : 0.0f;
    } else {
        float mx=-INFINITY;
        for(uint k=lane;k<=row;k+=32) mx=max(mx,data[base+k]);
        mx=softmax_center(simd_max(mx));
        float sum=0.0f;
        for(uint k=lane;k<end;k+=32) {
            float value = k<=row ? precise::exp(data[base+k]-mx) : 0.0f;
            data[base+k]=value;
            sum+=value;
        }
        float inv=softmax_reciprocal(simd_sum(sum));
        for(uint k=lane;k<end;k+=32) data[base+k]*=inv;
    }
}

"""

PRODUCT = r"""
// Forward (P @ V) and dQ (dS @ K) use a prefix of the sequence. dK
// and dV use the suffix beginning at this tile of key/value positions.
kernel void product(device float* packed, device float* dout, device float* scores,
                    device float* prob, device float* output,
                    constant long& seq, constant long& heads, constant long& backward,
                    uint3 tile [[threadgroup_position_in_grid]]) {
    int derivative=tile.x, row=tile.y*ATTENTION_TILE, b=tile.z/heads, h=tile.z%heads;
    int stride=heads*64, base=b*seq*stride+h*64;
    int packed_base=b*seq*3*stride+h*64;
    int out_stride=backward ? 3*stride : stride;
    auto dst=matrix_view(output+(backward ? packed_base+derivative*stride : base),
                         seq,64,out_stride).slice<64,ATTENTION_TILE>(0,row);
    if (!backward || derivative==0) {
        int length=row+ATTENTION_TILE;
        auto a=matrix_view(scores+(tile.z*seq+row)*seq,ATTENTION_TILE,length,seq).slice<dynamic_extent,ATTENTION_TILE>(0,0);
        auto bmat=matrix_view(packed+packed_base+(backward ? 1 : 2)*stride,
                              length,64,3*stride).slice<64,dynamic_extent>(0,0);
        constexpr auto desc=matmul2d_descriptor(ATTENTION_TILE,64);
        matmul2d<desc,execution_simdgroups<2>> op;
        op.run(a,bmat,dst);
    } else {
        int length=seq-row;
        auto left=(derivative==1 ? scores : prob)+(tile.z*seq+row)*seq+row;
        auto right=derivative==1 ? packed+packed_base+row*3*stride : dout+base+row*stride;
        auto a=matrix_view(left,length,ATTENTION_TILE,seq).slice<ATTENTION_TILE,dynamic_extent>(0,0);
        auto bmat=matrix_view(right,length,64,derivative==1 ? 3*stride : stride)
                      .slice<64,dynamic_extent>(0,0);
        constexpr auto desc=matmul2d_descriptor(ATTENTION_TILE,64,int(dynamic_extent),true,false,false);
        matmul2d<desc,execution_simdgroups<2>> op;
        op.run(a,bmat,dst);
    }
}
"""

SOURCE = COMMON + SCORES_AND_NORMALIZE + "#define ATTENTION_TILE 32\n" + PRODUCT


@cache
def get_kernels():
    name = getattr(torch.backends.mps, "get_name", None)
    if not torch.backends.mps.is_available() or name is None or name() != "Apple M5":
        return None
    try:
        lib = torch.mps.compile_shader(SOURCE)
        for kernel, lanes in ((lib.scores, 32), (lib.normalize, 128), (lib.product, 64)):
            if kernel.thread_execution_width != 32 or kernel.max_threads_per_threadgroup < lanes:
                return None
        return lib
    except (RuntimeError, AttributeError, SyntaxError, TypeError):
        return None


# A workgroup owns every key for one block of queries. Forward keeps
# normalized probabilities in shared memory for P @ V, and also saves them
# for backward. Backward writes the normalized dS tile for the product kernel.
SHORT_SCORES = r"""
kernel void short_scores(device float* packed, device float* dout, device float* prob,
                         device float* scores, device float* output, constant long& heads,
                         constant long& backward, constant long& length,
                         uint3 tile [[threadgroup_position_in_grid]],
                         uint simd [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    // Keep the established 128-token path fully specialized.
    int seq = ATTENTION_TILE == 32 ? 128 : int(length);
    threadgroup float scratch[ATTENTION_TILE * 128];
    int first_row = tile.y * ATTENTION_TILE;
    for (uint key_tile = simd; key_tile <= tile.y; key_tile += 4) {
        int col = key_tile * ATTENTION_TILE;
        auto dst = tensor(scratch, dextents<int,2>{seq,ATTENTION_TILE},
                          array<int,2>{1,seq}).slice<ATTENTION_TILE,ATTENTION_TILE>(col,0);
        score_tile<ATTENTION_TILE>(packed, dout, seq, heads, tile.z, first_row, col, backward, dst);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint local = simd; local < ATTENTION_TILE; local += 4) {
        uint row = first_row + local;
        uint base = (tile.z * seq + row) * seq;
        float vals[4];
        for (uint i = 0; i < 4; ++i) {
            uint k = 32 * i + lane;
            vals[i] = k <= row ? scratch[local * seq + k] : 0.0f;
        }
        if (backward) {
            float dot = 0.0f;
            for (uint i = 0; i < 4; ++i) {
                uint k = 32 * i + lane;
                if (k <= row) dot += vals[i] * prob[base + k];
            }
            dot = simd_sum(dot);
            for (uint i = 0; i < 4; ++i) {
                uint k = 32 * i + lane;
                if (k < uint(seq)) scores[base + k] = k <= row ? (vals[i] - dot) * prob[base + k] : 0.0f;
            }
        } else {
            float mx = -INFINITY;
            for (uint i = 0; i < 4; ++i)
                if (32 * i + lane <= row) mx = max(mx, vals[i]);
            mx = softmax_center(simd_max(mx));
            float sum = 0.0f;
            for (uint i = 0; i < 4; ++i) {
                vals[i] = 32 * i + lane <= row ? precise::exp(vals[i] - mx) : 0.0f;
                sum += vals[i];
            }
            float inv = softmax_reciprocal(simd_sum(sum));
            for (uint i = 0; i < 4; ++i) {
                uint k = 32 * i + lane;
                if (k < uint(seq)) scratch[local * seq + k] = scores[base + k] = vals[i] * inv;
            }
        }
    }
    if (!backward) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int h = tile.z % heads, b = tile.z / heads, stride = heads * 64;
        int prefix = first_row + ATTENTION_TILE;
        auto a = tensor(scratch, dextents<int,2>{prefix,ATTENTION_TILE},
                        array<int,2>{1,seq}).slice<dynamic_extent,ATTENTION_TILE>(0,0);
        auto v = matrix_view(packed + (b * seq * 3 * heads + 2 * heads + h) * 64,
                             prefix,64,3 * stride).slice<64,dynamic_extent>(0,0);
        auto y = matrix_view(output + (b * seq * heads + h) * 64, seq,64,stride).slice<64,ATTENTION_TILE>(0,first_row);
        constexpr auto desc = matmul2d_descriptor(ATTENTION_TILE,64);
        matmul2d<desc,execution_simdgroups<4>> op;
        op.run(a,v,y);
    }
}
"""


@cache
def get_short_kernel():
    # The generic library already checked M5 capability. If the additional
    # 16 KiB shared tile is unavailable, the original implementation handles 128.
    try:
        lib = torch.mps.compile_shader(COMMON + "#define ATTENTION_TILE 32\n" + SHORT_SCORES)
        kernel = lib.short_scores
        if kernel.thread_execution_width == 32 and kernel.max_threads_per_threadgroup >= 128:
            return kernel
    except (RuntimeError, AttributeError, SyntaxError, TypeError):
        pass
    return None


@cache
def get_variable_kernels():
    # Compile independently so an unsupported 16-row matrix primitive leaves
    # the established 128- and 512-token libraries available.
    try:
        lib = torch.mps.compile_shader(COMMON + "#define ATTENTION_TILE 16\n" + SHORT_SCORES + PRODUCT)
        for kernel, lanes in ((lib.short_scores, 128), (lib.product, 64)):
            if kernel.thread_execution_width != 32 or kernel.max_threads_per_threadgroup < lanes:
                return None
        return lib
    except (RuntimeError, AttributeError, SyntaxError, TypeError):
        return None
