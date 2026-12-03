"""Shared Metal pipelines and the fixed FP32 AdamW launch layout."""

from itertools import accumulate

LANES = 128
VECTOR = 4
ELEMENTS = LANES * VECTOR
PER_LAUNCH = 6
MAX_BUFFERS = 31
STEPS_PER_LAUNCH = 26
METADATA_ROW_WORDS = 64  # 256-byte stride for views of the uploaded int32 table.

UPDATE_MATH = r"""
#include <metal_stdlib>

using namespace metal;

inline void update(device float4* param, device const float4* grad,
                   device float4* first, device float4* second, uint index,
                   float2 factors, constant float* args) {
    float4 g = grad[index];
    float4 p = param[index];
    float beta1 = args[1], beta2 = args[2], weight_decay = args[3];
    if (weight_decay != 0.0f) {
        p -= args[0] * weight_decay * p;
    }
    float4 m = beta1 * first[index] + (1.0f - beta1) * g;
    float4 v = beta2 * second[index] + (1.0f - beta2) * g * g;
    float4 denominator = precise::sqrt(v) / factors.y + args[4];
    p -= factors.x * m / denominator;
    first[index] = m;
    second[index] = v;
    param[index] = p;
}
"""

STEP_MATH = r"""
inline void advance_individual(device float* value, device float2* factors,
                               constant float* args, uint index) {
    float step = value[0] + 1.0f;
    value[0] = step;
    float correction1 = 1.0f - precise::pow(args[1], step);
    float correction2 = 1.0f - precise::pow(args[2], step);
    factors[index] = float2(args[0] / correction1, precise::sqrt(correction2));
}
"""


def geometry(sizes):
    if not sizes or any(size <= 0 or size % ELEMENTS for size in sizes):
        raise ValueError("Direct-buffer kernels require positive 512-element multiples.")
    ordered = sorted(range(len(sizes)), key=lambda i: (-sizes[i], i))
    updates = tuple(tuple(ordered[i:i + PER_LAUNCH]) for i in range(0, len(ordered), PER_LAUNCH))
    scalars = tuple(range(i, min(i + STEPS_PER_LAUNCH, len(sizes)))
                    for i in range(0, len(sizes), STEPS_PER_LAUNCH))
    rows = [(group.start,) + (0,) * (METADATA_ROW_WORDS - 1) for group in scalars]
    for group in updates:
        ends = tuple(accumulate(sizes[i] // ELEMENTS for i in group))
        unused = PER_LAUNCH - len(group)
        # Repeated endpoints leave padding slots unreachable in the final dispatch.
        row = ends + (ends[-1],) * unused + group + (0,) * unused
        rows.append(row + (0,) * (METADATA_ROW_WORDS - len(row)))
    return scalars, updates, tuple(rows)


def render():
    update_args = [f"device {qualifier}float4* {name}{i}" for i in range(PER_LAUNCH)
                   for qualifier, name in (("", "p"), ("const ", "g"), ("", "m"), ("", "v"))]
    update_args += ["device const float2* factors", "constant float* args", "constant uint* row"]
    assert len(update_args) <= MAX_BUFFERS
    update_args += ["uint block [[threadgroup_position_in_grid]]", "uint lane [[thread_position_in_threadgroup]]"]
    update = [f"kernel void update_all({', '.join(update_args)}) {{"]
    for slot in range(PER_LAUNCH):
        start = "0u" if slot == 0 else f"row[{slot - 1}]"
        factor = f"row[{PER_LAUNCH + slot}]"
        update.extend((f"    if (block < row[{slot}]) {{",
                       f"        uint index = (block - {start}) * {LANES}u + lane;",
                       f"        update(p{slot}, g{slot}, m{slot}, v{slot}, index, factors[{factor}], args);",
                       "        return;", "    }"))
    update.append("}")

    advance_args = [f"device float* s{i}" for i in range(STEPS_PER_LAUNCH)]
    advance_args += ["device float2* factors", "constant float* args", "constant uint* row"]
    assert len(advance_args) <= MAX_BUFFERS
    advance_args += ["uint lane [[thread_position_in_grid]]"]
    advance = [f"kernel void advance_all({', '.join(advance_args)}) {{",
               "    device float* step;", "    switch (lane) {"]
    advance += [f"        case {i}: step = s{i}; break;" for i in range(STEPS_PER_LAUNCH)]
    advance += ["        default: return;", "    }",
                "    advance_individual(step, factors, args, row[0] + lane);", "}"]
    return "\n\n".join((UPDATE_MATH, STEP_MATH, "\n".join(update), "\n".join(advance)))
