"""Metal 4 FP32 kernels for a two-projection GELU feed-forward layer."""

from functools import cache
from typing import NamedTuple

import torch


class Tile(NamedTuple):
    rows: int
    cols: int
    simdgroups: int
    panel: int = 1

    def launch(self, rows, cols):
        lanes = 32 * self.simdgroups
        return {"threads": (rows // self.rows) * (cols // self.cols) * lanes, "group_size": lanes}


class Tiling(NamedTuple):
    up: Tile
    gate: Tile
    dw_up: Tile
    dw_down: Tile


TILING = {
    256: Tiling(Tile(32, 32, 1), Tile(32, 32, 1), Tile(32, 64, 2), Tile(32, 64, 2)),
    512: Tiling(Tile(64, 64, 4), Tile(32, 32, 1, 4), Tile(64, 32, 2), Tile(32, 128, 4, 4)),
}


SOURCE = r"""
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <c10/metal/special_math.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline auto fp_matrix_view(device float* data, int rows, int cols) {
    return tensor(data, dextents<int, 2>{cols, rows}, ::metal::array<int, 2>{1, cols});
}

// Adjacent threadgroups cover a small panel of rows before moving across
// columns. This reuses the same weight tile across multiple token tiles.
template<int M, int N, int Panel>
inline int2 tile_origin(uint group, int rows, int cols) {
    int ncols = cols / N;
    if constexpr (Panel == 1) return int2((group / ncols) * M, (group % ncols) * N);
    int panel = group / (ncols * Panel);
    int local_id = group % (ncols * Panel);
    int panel_rows = min(Panel, rows / M - panel * Panel);
    return int2((panel * Panel + local_id % panel_rows) * M, (local_id / panel_rows) * N);
}

// The projection and its GELU share a register tile. Save the exact derivative
// alongside the activation for backward, in place of saving the preactivation.
kernel void up(device float* x, device float* w, device float* h, device float* slope,
               constant long& rows, constant long& width, constant long& hidden,
               uint group [[threadgroup_position_in_grid]]) {
    constexpr int M = UP_M, N = UP_N;
    int2 tile_index = tile_origin<M, N, UP_PANEL>(group, rows, hidden);
    int row = tile_index.x, col = tile_index.y;
    auto a = fp_matrix_view(x, rows, width).slice<dynamic_extent, M>(0, row);
    auto b = fp_matrix_view(w, hidden, width).slice<dynamic_extent, N>(0, col);
    auto dest = fp_matrix_view(h, rows, hidden).slice<N, M>(col, row);
    auto saved = fp_matrix_view(slope, rows, hidden).slice<N, M>(col, row);
    constexpr auto tile = matmul2d_descriptor(M, N, int(dynamic_extent), false, true, false);
    matmul2d<tile, execution_simdgroups<UP_SIMDS>> mm;
    auto value = mm.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    auto deriv = mm.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    mm.run(a, b, value);
    for (uint i = 0; i < value.get_capacity(); ++i) {
        float z = value[i];
        float cdf = 0.5f * (1.0f + c10::metal::erf(z * 0.7071067811865476f));
        deriv[i] = cdf + z * (0.3989422804014327f * precise::exp(-0.5f * (z * z)));
        value[i] = z * cdf;
    }
    value.store(dest);
    deriv.store(saved);
}

// dHidden = (dOutput @ W_down) * GELU'(preactivation).
kernel void gate(device float* dout, device float* w, device float* slope, device float* dpre,
                 constant long& rows, constant long& width, constant long& hidden,
                 uint group [[threadgroup_position_in_grid]]) {
    constexpr int M = GATE_M, N = GATE_N;
    int2 tile_index = tile_origin<M, N, GATE_PANEL>(group, rows, hidden);
    int row = tile_index.x, col = tile_index.y;
    auto a = fp_matrix_view(dout, rows, width).slice<dynamic_extent, M>(0, row);
    auto b = fp_matrix_view(w, width, hidden).slice<N, dynamic_extent>(col, 0);
    auto saved = fp_matrix_view(slope, rows, hidden).slice<N, M>(col, row);
    auto dest = fp_matrix_view(dpre, rows, hidden).slice<N, M>(col, row);
    constexpr auto tile = matmul2d_descriptor(M, N);
    matmul2d<tile, execution_simdgroups<GATE_SIMDS>> mm;
    auto grad = mm.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    auto deriv = mm.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    deriv.load(saved);
    mm.run(a, b, grad);
    for (uint i = 0; i < grad.get_capacity(); ++i) grad[i] *= deriv[i];
    grad.store(dest);
}

// Reduce over training tokens directly into a weight-gradient tile.
template<int M, int N, int Simds, int Panel>
inline void weight_gradient(device float* left, device float* right, device float* out,
                            int m, int n, int k, uint group) {
    int2 tile_index = tile_origin<M, N, Panel>(group, m, n);
    int row = tile_index.x, col = tile_index.y;
    auto a = fp_matrix_view(left, k, m).slice<M, dynamic_extent>(row, 0);
    auto b = fp_matrix_view(right, k, n).slice<N, dynamic_extent>(col, 0);
    auto c = fp_matrix_view(out, m, n).slice<N, M>(col, row);
    constexpr auto tile = matmul2d_descriptor(M, N, int(dynamic_extent), true, false, false);
    matmul2d<tile, execution_simdgroups<Simds>> mm;
    mm.run(a, b, c);
}

kernel void dw_up(device float* left, device float* right, device float* out,
                  constant long& m, constant long& n, constant long& k,
                  uint group [[threadgroup_position_in_grid]]) {
    weight_gradient<DW_UP_M, DW_UP_N, DW_UP_SIMDS, DW_UP_PANEL>(left, right, out, m, n, k, group);
}

kernel void dw_down(device float* left, device float* right, device float* out,
                    constant long& m, constant long& n, constant long& k,
                    uint group [[threadgroup_position_in_grid]]) {
    weight_gradient<DW_DOWN_M, DW_DOWN_N, DW_DOWN_SIMDS, DW_DOWN_PANEL>(left, right, out, m, n, k, group);
}
"""


@cache
def get_kernels(width=256):
    """Other devices and older Metal/PyTorch builds keep using native linear and GELU."""
    name = getattr(torch.backends.mps, "get_name", None)
    if not torch.backends.mps.is_available() or name is None or name() != "Apple M5":
        return None
    try:
        layout = TILING[width]
        definitions = [
            f"#define {op.upper()}_{key} {value}"
            for op, tile in layout._asdict().items()
            for key, value in zip(("M", "N", "SIMDS", "PANEL"), tile)
        ]
        lib = torch.mps.compile_shader("\n".join(definitions) + "\n" + SOURCE)
        for op, tile in layout._asdict().items():
            kernel = getattr(lib, op)
            if kernel.thread_execution_width != 32 or kernel.max_threads_per_threadgroup < 32 * tile.simdgroups:
                return None
        return lib
    except (RuntimeError, SyntaxError, TypeError, AttributeError):
        pass
    return None
