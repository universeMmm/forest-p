// Each invocation reuses four coefficients from B across four output rows.
// The host selects this layout when a row contains whole vec4<i32> groups.
struct Dimensions {
    rows: u32,
    inner: u32,
    cols: u32,
    padding: u32,
}
@group(0) @binding(0) var<storage, read> a: array<i32>;
@group(0) @binding(1) var<storage, read> b: array<vec4<i32>>;
@group(0) @binding(2) var<storage, read_write> c: array<vec4<i32>>;
@group(0) @binding(3) var<uniform> shape: Dimensions;

@compute @workgroup_size(8, 8)
fn multiply4(@builtin(global_invocation_id) id: vec3<u32>) {
    let col = id.x;
    let stride = shape.cols / 4u;
    let row = 4u * id.y;
    if col >= stride || row >= shape.rows { return; }
    let last = shape.rows - 1u;
    let row0 = row * shape.inner;
    let row1 = min(row + 1u, last) * shape.inner;
    let row2 = min(row + 2u, last) * shape.inner;
    let row3 = min(row + 3u, last) * shape.inner;
    var s0 = vec4<i32>(0);
    var s1 = vec4<i32>(0);
    var s2 = vec4<i32>(0);
    var s3 = vec4<i32>(0);
    for (var k = 0u; k < shape.inner; k++) {
        let coefficients = b[k * stride + col];
        s0 += a[row0+k] * coefficients;
        s1 += a[row1+k] * coefficients;
        s2 += a[row2+k] * coefficients;
        s3 += a[row3+k] * coefficients;
    }
    c[row*stride+col] = s0;
    if row+1u <= last { c[(row+1u)*stride+col] = s1; }
    if row+2u <= last { c[(row+2u)*stride+col] = s2; }
    if row+3u <= last { c[(row+3u)*stride+col] = s3; }
}
