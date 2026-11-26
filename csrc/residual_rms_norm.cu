#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/BFloat16.h>
#include <torch/library.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <tuple>

namespace {

constexpr int kThreads = 256;
constexpr int kWarp = 32;
constexpr int kItems = 4;
constexpr int kMaxWidth = kThreads * kItems;

__device__ float warp_sum(float value) {
    for (int offset = kWarp / 2; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

// All threads participate, including lanes past the end of a short row.
__device__ float block_sum(float value) {
    __shared__ float warp_totals[kThreads / kWarp];
    __shared__ float total;
    const int lane = threadIdx.x % kWarp;
    const int warp = threadIdx.x / kWarp;
    value = warp_sum(value);
    if (lane == 0) {
        warp_totals[warp] = value;
    }
    __syncthreads();
    if (warp == 0) {
        value = warp_sum(lane < kThreads / kWarp ? warp_totals[lane] : 0.0f);
        if (lane == 0) {
            total = value;
        }
    }
    __syncthreads();
    return total;
}

template <typename Activation, typename Weight>
__global__ void residual_rms_forward(
    const Activation* x, const Activation* residual, const Weight* weight,
    Activation* normalized, Activation* summed, float* inv_rms,
    int64_t rows, int width, float eps) {
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t start = row * width;
        float values[kItems];
        float squares = 0.0f;
        #pragma unroll
        for (int item = 0; item < kItems; ++item) {
            const int col = threadIdx.x + item * kThreads;
            if (col < width) {
                const int64_t index = start + col;
                // The unfused addition rounds to the activation dtype.
                const Activation sum = Activation(float(x[index]) + float(residual[index]));
                summed[index] = sum;
                values[item] = float(sum);
                squares += values[item] * values[item];
            }
        }
        const float inv = rsqrtf(block_sum(squares) / width + eps);
        if (threadIdx.x == 0) {
            inv_rms[row] = inv;
        }
        #pragma unroll
        for (int item = 0; item < kItems; ++item) {
            const int col = threadIdx.x + item * kThreads;
            if (col < width) {
                normalized[start + col] = Activation(values[item] * inv * float(weight[col]));
            }
        }
    }
}

template <typename Activation, typename Weight>
__global__ void residual_rms_backward(
    const Activation* grad_norm, const Activation* grad_sum,
    const Activation* summed, const Weight* weight, const float* inv_rms,
    Activation* grad_input, float* partial_weight, int64_t rows, int width) {
    float weight_sums[kItems] = {};
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t start = row * width;
        const float inv = inv_rms[row];
        float normalized[kItems];
        float grad_scaled[kItems];
        float dot = 0.0f;
        #pragma unroll
        for (int item = 0; item < kItems; ++item) {
            const int col = threadIdx.x + item * kThreads;
            if (col < width) {
                const float dy = float(grad_norm[start + col]);
                normalized[item] = float(summed[start + col]) * inv;
                grad_scaled[item] = dy * float(weight[col]);
                dot += grad_scaled[item] * normalized[item];
                weight_sums[item] += dy * normalized[item];
            }
        }
        const float mean_dot = block_sum(dot) / width;
        #pragma unroll
        for (int item = 0; item < kItems; ++item) {
            const int col = threadIdx.x + item * kThreads;
            if (col < width) {
                const int64_t index = start + col;
                Activation grad = Activation(inv * (grad_scaled[item] - normalized[item] * mean_dot));
                if (grad_sum != nullptr) {
                    grad = Activation(float(grad) + float(grad_sum[index]));
                }
                grad_input[index] = grad;
            }
        }
    }
    // Each block owns its partial row; the final FP32 reduction needs no atomics.
    #pragma unroll
    for (int item = 0; item < kItems; ++item) {
        const int col = threadIdx.x + item * kThreads;
        if (col < width) {
            partial_weight[blockIdx.x * width + col] = weight_sums[item];
        }
    }
}

void check_base(const at::Tensor& x, const at::Tensor& weight) {
    TORCH_CHECK(x.is_cuda() && x.layout() == at::kStrided && x.is_contiguous(),
                "forest-p expects a contiguous CUDA activation");
    TORCH_CHECK(x.dim() >= 1 && x.numel() > 0 && x.size(-1) <= kMaxWidth,
                "forest-p expects a nonempty activation with last dimension in [1, 1024]");
    TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kBFloat16,
                "forest-p supports FP32 and BF16 activations");
    TORCH_CHECK(weight.device() == x.device() && weight.layout() == at::kStrided &&
                weight.is_contiguous() && weight.dim() == 1 && weight.size(0) == x.size(-1),
                "forest-p expects a contiguous weight vector of matching width on the activation device");
    TORCH_CHECK(weight.scalar_type() == at::kFloat || weight.scalar_type() == x.scalar_type(),
                "forest-p weight must be FP32 or match the activation dtype");
}

void check_matching(const at::Tensor& tensor, const at::Tensor& activation, const char* name) {
    TORCH_CHECK(tensor.device() == activation.device() && tensor.layout() == at::kStrided &&
                tensor.scalar_type() == activation.scalar_type() && tensor.sizes() == activation.sizes(),
                "forest-p ", name, " must match the activation shape, device and dtype");
}

// check_base has restricted the dispatch to these three combinations.
template <class Launch>
void with_types(const at::Tensor& x, const at::Tensor& weight, Launch launch) {
    if (x.scalar_type() == at::kFloat) {
        launch(float{}, float{});
    } else if (weight.scalar_type() == at::kFloat) {
        launch(c10::BFloat16{}, float{});
    } else {
        launch(c10::BFloat16{}, c10::BFloat16{});
    }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> forward_cuda(
    const at::Tensor& x, const at::Tensor& residual, const at::Tensor& weight, double eps) {
    check_base(x, weight);
    check_matching(residual, x, "residual");
    TORCH_CHECK(residual.is_contiguous(), "forest-p expects a contiguous residual");
    TORCH_CHECK(std::isfinite(eps) && eps >= 0, "forest-p expects a finite nonnegative epsilon");
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    const int width = static_cast<int>(x.size(-1));
    const int64_t rows = x.numel() / width;
    const int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
    auto normalized = at::empty(x.sizes(), x.options());
    auto summed = at::empty(x.sizes(), x.options());
    auto inv_rms = at::empty({rows}, x.options().dtype(at::kFloat));
    with_types(x, weight, [&](auto activation_type, auto weight_type) {
        using A = decltype(activation_type);
        using W = decltype(weight_type);
        residual_rms_forward<<<blocks, kThreads, 0, stream>>>(
            x.const_data_ptr<A>(), residual.const_data_ptr<A>(), weight.const_data_ptr<W>(),
            normalized.mutable_data_ptr<A>(), summed.mutable_data_ptr<A>(), inv_rms.mutable_data_ptr<float>(),
            rows, width, static_cast<float>(eps));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {normalized, summed, inv_rms};
}

std::tuple<at::Tensor, at::Tensor> backward_cuda(
    const std::optional<at::Tensor>& grad_norm, const std::optional<at::Tensor>& grad_sum,
    const at::Tensor& summed, const at::Tensor& weight, const at::Tensor& inv_rms) {
    check_base(summed, weight);
    const int width = static_cast<int>(summed.size(-1));
    const int64_t rows = summed.numel() / width;
    TORCH_CHECK(inv_rms.device() == summed.device() && inv_rms.scalar_type() == at::kFloat &&
                inv_rms.layout() == at::kStrided && inv_rms.is_contiguous() &&
                inv_rms.dim() == 1 && inv_rms.size(0) == rows, "forest-p expects one FP32 inverse RMS per row");
    const c10::cuda::CUDAGuard guard(summed.device());
    if (grad_sum) {
        check_matching(*grad_sum, summed, "grad_sum");
    }
    if (!grad_norm) {
        auto grad_input = grad_sum ? grad_sum->clone(at::MemoryFormat::Contiguous) : at::zeros_like(summed);
        return {grad_input, at::zeros_like(weight)};
    }
    check_matching(*grad_norm, summed, "grad_norm");
    // PyTorch may pass transposed views or zero-stride gradients (e.g. loss.sum()).
    const auto dy = grad_norm->contiguous();
    const auto ds = grad_sum ? grad_sum->contiguous() : at::Tensor{};
    const auto stream = c10::cuda::getCurrentCUDAStream(summed.get_device()).stream();
    auto grad_input = at::empty(summed.sizes(), summed.options());
    const int blocks = static_cast<int>(std::min<int64_t>(rows, 512));
    auto partial_weight = at::empty({blocks, width}, weight.options().dtype(at::kFloat));
    with_types(summed, weight, [&](auto activation_type, auto weight_type) {
        using A = decltype(activation_type);
        using W = decltype(weight_type);
        residual_rms_backward<<<blocks, kThreads, 0, stream>>>(
            dy.const_data_ptr<A>(), ds.defined() ? ds.const_data_ptr<A>() : nullptr,
            summed.const_data_ptr<A>(), weight.const_data_ptr<W>(), inv_rms.const_data_ptr<float>(),
            grad_input.mutable_data_ptr<A>(), partial_weight.mutable_data_ptr<float>(), rows, width);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {grad_input, partial_weight.sum(at::IntArrayRef{0}).to(weight.scalar_type())};
}

} // namespace

TORCH_LIBRARY(forest_p, m) {
    m.def("residual_rms_norm(Tensor x, Tensor residual, Tensor weight, float eps) "
          "-> (Tensor normalized, Tensor summed, Tensor inv_rms)");
    m.def("residual_rms_norm_backward(Tensor? grad_norm, Tensor? grad_sum, Tensor summed, "
          "Tensor weight, Tensor inv_rms) -> (Tensor grad_input, Tensor grad_weight)");
}

TORCH_LIBRARY_IMPL(forest_p, CUDA, m) {
    m.impl("residual_rms_norm", &forward_cuda);
    m.impl("residual_rms_norm_backward", &backward_cuda);
}
