struct Dimensions {
    rows: u32,
    inner: u32,
    cols: u32,
    padding: u32,
}

@group(0) @binding(0) var<storage, read> a: array<i32>;
@group(0) @binding(1) var<storage, read> b: array<i32>;
@group(0) @binding(2) var<storage, read_write> c: array<i32>;
@group(0) @binding(3) var<uniform> shape: Dimensions;

@compute @workgroup_size(8, 8)
fn multiply(@builtin(global_invocation_id) id: vec3<u32>) {
    let col = id.x;
    let row = id.y;
    if row >= shape.rows || col >= shape.cols { return; }
    var sum = 0i;
    for (var k = 0u; k < shape.inner; k++) {
        sum += a[row * shape.inner + k] * b[k * shape.cols + col];
    }
    c[row * shape.cols + col] = sum;
}
