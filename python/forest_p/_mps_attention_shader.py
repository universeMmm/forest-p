"""FP32 tiled causal attention for packed M5 QKV tensors."""

from functools import cache

import torch


SOURCE = r"""
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline auto matrix_view(device float* data, int rows, int cols, int stride) {
    return tensor(data, dextents<int,2>{cols, rows}, array<int,2>{1,stride});
}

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
    int b = tile.z / heads, h = tile.z % heads;
    int col = tile.x * 32, row = tile.y * 32, step = 64 * heads;
    auto left = backward ? dout + (b * seq * heads + h) * 64
                         : packed + (b * seq * 3 * heads + h) * 64;
    auto right = packed + (b * seq * 3 * heads + (backward ? 2 : 1) * heads + h) * 64;
    auto a = matrix_view(left, seq, 64, (backward ? 1 : 3)*step).slice<64,32>(0,row);
    auto bmat = matrix_view(right, seq, 64, 3*step).slice<64,32>(0,col);
    auto dst = matrix_view(scores + tile.z * seq * seq, seq, seq, seq).slice<32,32>(col,row);
    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false);
    matmul2d<desc, execution_simdgroups<1>> op;
    if (backward) {
        op.run(a, bmat, dst);
    } else {
        // PyTorch's FP32 math path scales both operands before accumulating.
        // Scaling a completed dot product can overflow even when the score fits.
        constexpr float scale = 0.3535533905932738f;  // 64^(-1/4)
        constexpr auto scaled_desc = matmul2d_descriptor(32, 32, 32, false, true, false,
                                                          matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<scaled_desc, execution_simdgroups<1>> scaled_op;
        auto query = scaled_op.get_left_input_cooperative_tensor<float, float, float>();
        auto key = scaled_op.get_right_input_cooperative_tensor<float, float, float>();
        auto result = scaled_op.get_destination_cooperative_tensor<decltype(query), decltype(key), float>();
        for (uint i = 0; i < result.get_capacity(); ++i) result[i] = 0.0f;
        for (int start = 0; start < 64; start += 32) {
            auto qa = matrix_view(left, seq, 64, 3*step).slice<32,32>(start,row);
            auto kb = matrix_view(right, seq, 64, 3*step).slice<32,32>(start,col);
            query.load(qa);
            key.load(kb);
            for (uint i = 0; i < query.get_capacity(); ++i) query[i] *= scale;
            for (uint i = 0; i < key.get_capacity(); ++i) key[i] *= scale;
            scaled_op.run(query, key, result);
        }
        result.store(dst);
    }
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
            data[base+k] = k<=row ? (data[base+k]-dot)*prob[base+k]*0.125f : 0.0f;
    } else {
        float mx=-INFINITY;
        for(uint k=lane;k<=row;k+=32) mx=max(mx,data[base+k]);
        mx=simd_max(mx);
        float sum=0.0f;
        for(uint k=lane;k<end;k+=32) {
            float value = k<=row ? precise::exp(data[base+k]-mx) : 0.0f;
            data[base+k]=value;
            sum+=value;
        }
        float inv=1.0f/simd_sum(sum);
        for(uint k=lane;k<end;k+=32) data[base+k]*=inv;
    }
}

// Forward (P @ V) and dQ (dS @ K) use a prefix of the sequence. dK
// and dV use the suffix beginning at this tile of key/value positions.
kernel void product(device float* packed, device float* dout, device float* scores,
                    device float* prob, device float* output,
                    constant long& seq, constant long& heads, constant long& backward,
                    uint3 tile [[threadgroup_position_in_grid]]) {
    int derivative=tile.x, row=tile.y*32, b=tile.z/heads, h=tile.z%heads;
    int stride=heads*64, base=b*seq*stride+h*64;
    int packed_base=b*seq*3*stride+h*64;
    int out_stride=backward ? 3*stride : stride;
    auto dst=matrix_view(output+(backward ? packed_base+derivative*stride : base),
                         seq,64,out_stride).slice<64,32>(0,row);
    if (!backward || derivative==0) {
        int length=row+32;
        auto a=matrix_view(scores+(tile.z*seq+row)*seq,32,length,seq).slice<dynamic_extent,32>(0,0);
        auto bmat=matrix_view(packed+packed_base+(backward ? 1 : 2)*stride,
                              length,64,3*stride).slice<64,dynamic_extent>(0,0);
        constexpr auto desc=matmul2d_descriptor(32,64);
        matmul2d<desc,execution_simdgroups<2>> op;
        op.run(a,bmat,dst);
    } else {
        int length=seq-row;
        auto left=(derivative==1 ? scores : prob)+(tile.z*seq+row)*seq+row;
        auto right=derivative==1 ? packed+packed_base+row*3*stride : dout+base+row*stride;
        auto a=matrix_view(left,length,32,seq).slice<32,dynamic_extent>(0,0);
        auto bmat=matrix_view(right,length,64,derivative==1 ? 3*stride : stride)
                      .slice<64,dynamic_extent>(0,0);
        constexpr auto desc=matmul2d_descriptor(32,64,int(dynamic_extent),true,false,false);
        matmul2d<desc,execution_simdgroups<2>> op;
        op.run(a,bmat,dst);
    }
}
"""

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
