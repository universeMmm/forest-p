struct Dimensions { count: u32, block_len: u32, reserved1: u32, reserved2: u32 }
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> shape: Dimensions;

@compute @workgroup_size(64)
fn add(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < shape.count { out[id.x] = a[id.x] + b[id.x]; }
}

// Each workgroup owns one granted logical block in the packed input.
var<workgroup> partial: array<f32, 128>;

@compute @workgroup_size(128)
fn dot(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>) {
    let first = group.x * shape.block_len;
    let length = min(shape.count - first, shape.block_len);
    var sum = 0.0f;
    for (var i = lane; i < length; i += 128u) {
        sum += a[first + i] * b[first + i];
    }
    partial[lane] = sum;
    workgroupBarrier();
    for (var step = 64u; step > 0u; step >>= 1u) {
        if lane < step { partial[lane] += partial[lane + step]; }
        workgroupBarrier();
    }
    if lane == 0u { out[group.x] = partial[0]; }
}
