const DEPTH_PIXELS: u32 = 217088u;

@group(0) @binding(0) var<storage, read> distort_map_u32: array<u32>;
@group(0) @binding(1) var<storage, read> depth_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> undistorted_out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= DEPTH_PIXELS) {
        return;
    }
    let d_idx = distort_map_u32[i];
    if (d_idx < DEPTH_PIXELS) {
        undistorted_out[i] = depth_in[d_idx];
    } else {
        undistorted_out[i] = 0.0;
    }
}
