"""Experimental FP16 FFN operand buffers with FP32 accumulators and gradients."""

from functools import cache

import torch
from torch.nn import functional as F

from ._mps_mlp_shader import HEADER, Tile


SHAPE = (4, 512, 512)
ROWS, WIDTH, HIDDEN = 2048, 512, 2048
SCALE = 4096
# Output geometry, reduction length, input orientation, and current FFN tiling.
PRODUCTS = {
    "up": (ROWS, HIDDEN, WIDTH, "nt", Tile(64, 64, 4)),
    "down": (ROWS, WIDTH, HIDDEN, "nt", Tile(32, 64, 2, 4)),
    "gate": (ROWS, HIDDEN, WIDTH, "nn", Tile(32, 64, 2, 4)),
    "input_grad": (ROWS, WIDTH, HIDDEN, "nn", Tile(32, 64, 2, 4)),
    "up_grad": (HIDDEN, WIDTH, ROWS, "tn", Tile(64, 32, 2)),
    "down_grad": (WIDTH, HIDDEN, ROWS, "tn", Tile(32, 128, 4, 4)),
}

PACK = r"""
inline auto half_view(device half* data, int rows, int cols) {
    return tensor(data, dextents<int, 2>{cols, rows}, ::metal::array<int, 2>{1, cols});
}

kernel void pack_cotangent(device const float* input, device half* output,
                           uint index [[thread_position_in_grid]]) {
    output[index] = half(input[index] * 4096.0f);
}
"""


def products():
    source = []
    for name, (rows, cols, depth, axes, tile) in PRODUCTS.items():
        m, n, groups, panel = tile
        left = (f"half_view(left, {depth}, {rows}).slice<M, dynamic_extent>(row, 0)" if axes[0] == "t" else
                f"half_view(left, {rows}, {depth}).slice<dynamic_extent, M>(0, row)")
        right = (f"half_view(right, {cols}, {depth}).slice<dynamic_extent, N>(0, col)" if axes[1] == "t" else
                 f"half_view(right, {depth}, {cols}).slice<N, dynamic_extent>(col, 0)")
        a_transposed, b_transposed = (str(axis == "t").lower() for axis in axes)
        output_dtype = "half" if name in {"up", "gate"} else "float"
        slope = "device float* slope, " if name in {"up", "gate"} else ""
        epilogue = "    value.store(dest);"
        if name == "up":
            epilogue = f"""    auto slope_out = fp_matrix_view(slope, {rows}, {cols}).slice<N,M>(col,row);
    auto deriv = op.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    auto packed = op.get_destination_cooperative_tensor<decltype(a), decltype(b), half>();
    for (uint i = 0; i < value.get_capacity(); ++i) {{
        float z = value[i];
        float cdf = 0.5f * (1.0f + c10::metal::erf(z * 0.7071067811865476f));
        deriv[i] = cdf + z * (0.3989422804014327f * precise::exp(-0.5f * (z * z)));
        packed[i] = half(z * cdf);
    }}
    packed.store(dest);
    deriv.store(slope_out);"""
        elif name == "gate":
            epilogue = f"""    auto saved = fp_matrix_view(slope, {rows}, {cols}).slice<N,M>(col,row);
    auto deriv = op.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    auto packed = op.get_destination_cooperative_tensor<decltype(a), decltype(b), half>();
    deriv.load(saved);
    for (uint i = 0; i < value.get_capacity(); ++i) packed[i] = half(value[i] * deriv[i]);
    packed.store(dest);"""
        elif name.endswith("grad"):
            epilogue = """    for (uint i = 0; i < value.get_capacity(); ++i) value[i] *= (1.0f / 4096.0f);
    value.store(dest);"""
        dest_view = "half_view" if output_dtype == "half" else "fp_matrix_view"
        source.append(f"""
kernel void {name}(device half* left, device half* right, device {output_dtype}* out, {slope}
                   uint group [[threadgroup_position_in_grid]]) {{
    constexpr int M = {m}, N = {n};
    int2 position = tile_origin<M, N, {panel}>(group, {rows}, {cols});
    int row = position.x, col = position.y;
    auto a = {left};
    auto b = {right};
    auto dest = {dest_view}(out, {rows}, {cols}).slice<N,M>(col,row);
    constexpr auto desc = matmul2d_descriptor(M, N, int(dynamic_extent), {a_transposed}, {b_transposed}, false);
    matmul2d<desc, execution_simdgroups<{groups}>> op;
    auto value = op.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    op.run(a, b, value);
{epilogue}
}}
""")
    return "\n".join(source)


@cache
def compile_kernel():
    lib = torch.mps.compile_shader(HEADER + PACK + products())
    launch_lanes = {name: spec[-1].simdgroups * 32 for name, spec in PRODUCTS.items()}
    launch_lanes["pack_cotangent"] = 128
    for name, lanes in launch_lanes.items():
        op = getattr(lib, name)
        if op.thread_execution_width != 32 or op.max_threads_per_threadgroup < lanes:
            raise RuntimeError(f"Unexpected M5 launch limits for {name}")
    return lib


@cache
def _available():
    try:
        compile_kernel()
    except (RuntimeError, OSError, SyntaxError, TypeError, AttributeError):
        return False
    return True


@torch.compiler.assume_constant_result
def available():
    return _available()


def multiply(lib, name, left, right, out, *extra):
    rows, cols, _, _, tile = PRODUCTS[name]
    getattr(lib, name)(left, right, out, *extra, **tile.launch(rows, cols))


def forward(x, up, down):
    lib = compile_kernel()
    input_half, up_half, down_half = (v.resolve_neg().half() for v in (x, up, down))
    hidden = x.new_empty((ROWS, HIDDEN), dtype=torch.float16)
    slope = x.new_empty((ROWS, HIDDEN))
    out = torch.empty_like(x)
    multiply(lib, "up", input_half, up_half, hidden, slope)
    multiply(lib, "down", hidden, down_half, out)
    return out, hidden, slope, input_half, up_half, down_half


def backward(dout, hidden, slope, x, up, down):
    lib = compile_kernel()
    scaled = torch.empty_like(dout, dtype=torch.float16, memory_format=torch.contiguous_format)
    lib.pack_cotangent(dout.resolve_neg().contiguous(), scaled, threads=ROWS * WIDTH, group_size=128)
    dpre = torch.empty_like(hidden)
    multiply(lib, "gate", scaled, down, dpre, slope)
    dx = torch.empty_like(x, dtype=torch.float32)
    dw_up = torch.empty_like(up, dtype=torch.float32)
    dw_down = torch.empty_like(down, dtype=torch.float32)
    multiply(lib, "input_grad", dpre, up, dx)
    multiply(lib, "up_grad", dpre, x, dw_up)
    multiply(lib, "down_grad", scaled, hidden, dw_down)
    return dx, dw_up, dw_down


_OPS = torch.library.Library("forest_ffn_half", "DEF")
_OPS.define("forward(Tensor x, Tensor up, Tensor down) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)")
_OPS.define("backward(Tensor dout, Tensor h, Tensor slope, Tensor x, Tensor up, Tensor down) -> (Tensor, Tensor, Tensor)")
_OPS.impl("forward", forward, "MPS")
_OPS.impl("backward", backward, "MPS")


@torch.library.register_fake("forest_ffn_half::forward")
def _fake_forward(x, up, down):
    return (torch.empty_like(x), x.new_empty((ROWS, HIDDEN), dtype=torch.float16), x.new_empty((ROWS, HIDDEN)),
            *(torch.empty_like(v, dtype=torch.float16) for v in (x, up, down)))


@torch.library.register_fake("forest_ffn_half::backward")
def _fake_backward(dout, h, slope, x, up, down):
    return tuple(torch.empty_like(v, dtype=torch.float32) for v in (x, up, down))


def _setup(ctx, inputs, output):
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(*output[1:])
    ctx.save_for_backward(*inputs, *output[1:])


def _differentiate(ctx, dout, *_):
    if dout is None:
        return None, None, None
    x, up, down, *saved = ctx.saved_tensors
    if torch.is_grad_enabled():
        with torch.autocast("mps", enabled=False):
            out = F.linear(F.gelu(F.linear(x, up)), down)
            return torch.autograd.grad(out, (x, up, down), dout, create_graph=True)
    return torch.ops.forest_ffn_half.backward.default(dout, *saved)


torch.library.register_autograd("forest_ffn_half::forward", _differentiate, setup_context=_setup)


def gelu_mlp(x, up, down):
    out, *_ = torch.ops.forest_ffn_half.forward.default(x, up, down)
    return out
