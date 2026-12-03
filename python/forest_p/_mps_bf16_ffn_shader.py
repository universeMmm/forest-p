"""Metal TensorOps shader for the qualified M5 BF16 feed-forward shape."""

from typing import NamedTuple


SHAPE = (4, 512, 512)
ROWS, WIDTH, HIDDEN = 2048, 512, 2048


class Tile(NamedTuple):
    rows: int
    cols: int
    simdgroups: int
    panel: int = 1

    def launch(self, rows, cols):
        lanes = 32 * self.simdgroups
        return {"threads": (rows // self.rows) * (cols // self.cols) * lanes, "group_size": lanes}


PRODUCTS = {
    "up": (ROWS, HIDDEN, WIDTH, "nt", Tile(64, 64, 4)),
    "down": (ROWS, WIDTH, HIDDEN, "nt", Tile(32, 64, 2, 4)),
    "gate": (ROWS, HIDDEN, WIDTH, "nn", Tile(32, 64, 2, 4)),
    "input_grad": (ROWS, WIDTH, HIDDEN, "nn", Tile(32, 64, 2, 4)),
    "up_grad": (HIDDEN, WIDTH, ROWS, "tn", Tile(64, 32, 2)),
    "down_grad": (WIDTH, HIDDEN, ROWS, "tn", Tile(32, 128, 4, 4)),
}

VIEW = r"""
inline auto bf_view(device bfloat* data, int rows, int cols) {
    return tensor(data, dextents<int, 2>{cols, rows}, ::metal::array<int, 2>{1, cols});
}
"""


def epilogue(name, rows, cols):
    if name == "up":
        return f"""    auto preact = bf_view(extra, {rows}, {cols}).slice<N, M>(col, row);
    auto rounded = op.get_destination_cooperative_tensor<decltype(a), decltype(b), bfloat>();
    auto activated = op.get_destination_cooperative_tensor<decltype(a), decltype(b), bfloat>();
    for (uint i = 0; i < value.get_capacity(); ++i) {{
        rounded[i] = bfloat(value[i]);
        float z = float(rounded[i]);
        float cdf = 0.5f * (1.0f + c10::metal::erf(z * 0.7071067811865476f));
        activated[i] = bfloat(z * cdf);
    }}
    rounded.store(preact);
    activated.store(dest);"""
    if name == "gate":
        return f"""    auto preact = bf_view(extra, {rows}, {cols}).slice<N, M>(col, row);
    auto rounded = op.get_destination_cooperative_tensor<decltype(a), decltype(b), bfloat>();
    auto packed = op.get_destination_cooperative_tensor<decltype(a), decltype(b), bfloat>();
    rounded.load(preact);
    for (uint i = 0; i < value.get_capacity(); ++i) {{
        auto tmp0 = static_cast<float>(bfloat(value[i]));
        auto tmp2 = static_cast<float>(rounded[i]);
        auto tmp1 = static_cast<float>(tmp0);
        auto tmp3 = static_cast<float>(tmp2);
        auto tmp4 = 0.7071067811865476;
        auto tmp5 = tmp3 * tmp4;
        auto tmp6 = c10::metal::erf(tmp5);
        auto tmp7 = 1.0;
        auto tmp8 = tmp6 + tmp7;
        auto tmp9 = 0.5;
        auto tmp10 = tmp8 * tmp9;
        auto tmp11 = tmp3 * tmp3;
        auto tmp12 = -0.5;
        auto tmp13 = tmp11 * tmp12;
        auto tmp14 = metal::precise::exp(tmp13);
        auto tmp15 = 0.3989422804014327;
        auto tmp16 = tmp14 * tmp15;
        auto tmp17 = tmp3 * tmp16;
        auto tmp18 = tmp10 + tmp17;
        auto tmp19 = tmp1 * tmp18;
        auto tmp20 = static_cast<bfloat>(tmp19);
        packed[i] = tmp20;
    }}
    packed.store(dest);"""
    if name in {"up_grad", "down_grad"}:
        return """    for (uint i = 0; i < value.get_capacity(); ++i) value[i] = float(bfloat(value[i]));
    value.store(dest);"""
    return """    auto rounded = op.get_destination_cooperative_tensor<decltype(a), decltype(b), bfloat>();
    for (uint i = 0; i < value.get_capacity(); ++i) rounded[i] = bfloat(value[i]);
    rounded.store(dest);"""


def render(header):
    source = [header, VIEW]
    for name, (rows, cols, depth, axes, tile) in PRODUCTS.items():
        m, n, groups, panel = tile
        left = (f"bf_view(left, {depth}, {rows}).slice<M, dynamic_extent>(row, 0)" if axes[0] == "t" else
                f"bf_view(left, {rows}, {depth}).slice<dynamic_extent, M>(0, row)")
        right = (f"bf_view(right, {cols}, {depth}).slice<dynamic_extent, N>(0, col)" if axes[1] == "t" else
                 f"bf_view(right, {depth}, {cols}).slice<N, dynamic_extent>(col, 0)")
        trans_a, trans_b = (str(axis == "t").lower() for axis in axes)
        master_gradient = name in {"up_grad", "down_grad"}
        view = "fp_matrix_view" if master_gradient else "bf_view"
        output = "float" if master_gradient else "bfloat"
        extra = "device bfloat* extra, " if name in {"up", "gate"} else ""
        source.append(f"""
kernel void {name}(device bfloat* left, device bfloat* right, device {output}* out, {extra}
                   uint group [[threadgroup_position_in_grid]]) {{
    constexpr int M = {m}, N = {n};
    int2 position = tile_origin<M, N, {panel}>(group, {rows}, {cols});
    int row = position.x, col = position.y;
    auto a = {left};
    auto b = {right};
    auto dest = {view}(out, {rows}, {cols}).slice<N, M>(col, row);
    constexpr auto desc = matmul2d_descriptor(M, N, int(dynamic_extent), {trans_a}, {trans_b}, false);
    matmul2d<desc, execution_simdgroups<{groups}>> op;
    auto value = op.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    op.run(a, b, value);
{epilogue(name, rows, cols)}
}}
""")
    return "\n".join(source)
