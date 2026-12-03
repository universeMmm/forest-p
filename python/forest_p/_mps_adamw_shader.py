"""The qualified TinyDecoder update grid and scalar-step entry points."""

from itertools import accumulate

LANES = 128
VECTOR = 4
ELEMENTS = LANES * VECTOR
PER_LAUNCH = 6
MAX_BUFFERS = 31
STEPS_PER_LAUNCH = 26

HEADER = r"""
#include <metal_stdlib>

using namespace metal;

kernel void advance_steps(device float* steps, device float2* factors,
                          constant float* args, uint index [[thread_position_in_grid]]) {
    float step = steps[index] + 1.0f;
    steps[index] = step;
    float correction1 = 1.0f - precise::pow(args[1], step);
    float correction2 = 1.0f - precise::pow(args[2], step);
    factors[index] = float2(args[0] / correction1, precise::sqrt(correction2));
}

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


def layout(sizes):
    if not sizes or any(size <= 0 or size % ELEMENTS for size in sizes):
        raise ValueError("Direct-buffer kernels require positive 512-element multiples.")
    ordered = sorted(range(len(sizes)), key=lambda i: (-sizes[i], i))
    return tuple(tuple(ordered[i:i + PER_LAUNCH]) for i in range(0, len(ordered), PER_LAUNCH))


def render(sizes):
    pieces = [HEADER]
    for number, group in enumerate(layout(sizes)):
        arguments = [f"device {qualifier}float4* {field}{i}"
                     for i in group for qualifier, field in (("", "p"), ("const ", "g"), ("", "m"), ("", "v"))]
        arguments += ["device const float2* factors", "constant float* args"]
        assert len(arguments) <= MAX_BUFFERS
        arguments += ["uint block [[threadgroup_position_in_grid]]", "uint lane [[thread_position_in_threadgroup]]"]
        ends = tuple(accumulate(sizes[i] // ELEMENTS for i in group))
        body = [f"kernel void update_{number}({', '.join(arguments)}) {{"]
        for i, begin, end in zip(group, (0, *ends[:-1]), ends, strict=True):
            body.append(f"    if (block < {end}u) {{")
            body.append(f"        uint index = (block - {begin}u) * {LANES}u + lane;")
            body.append(f"        update(p{i}, g{i}, m{i}, v{i}, index, factors[{i}], args);")
            body.append("        return;")
            body.append("    }")
        body.append("}")
        pieces.append("\n".join(body))
    return "\n\n".join(pieces)


def scalar_groups(count):
    return tuple(range(i, min(i + STEPS_PER_LAUNCH, count)) for i in range(0, count, STEPS_PER_LAUNCH))


def individual_steps(count):
    """Update PyTorch's original scalar tensors without rebinding their storage."""
    helpers = [r"""
inline void advance_individual(device float* value, device float2* factors,
                               constant float* args, uint index) {
    float step = value[0] + 1.0f;
    value[0] = step;
    float correction1 = 1.0f - precise::pow(args[1], step);
    float correction2 = 1.0f - precise::pow(args[2], step);
    factors[index] = float2(args[0] / correction1, precise::sqrt(correction2));
}
"""]
    for number, group in enumerate(scalar_groups(count)):
        params = [f"device float* s{i}" for i in group] + ["device float2* factors", "constant float* args"]
        assert len(params) <= MAX_BUFFERS
        params += ["uint lane [[thread_position_in_grid]]"]
        body = [f"kernel void advance_group_{number}({', '.join(params)}) {{", "    switch (lane) {"]
        body += [f"        case {local}: advance_individual(s{i}, factors, args, {i}u); break;"
                 for local, i in enumerate(group)]
        body += ["    }", "}"]
        helpers.append("\n".join(body))
    return "\n\n".join(helpers)
