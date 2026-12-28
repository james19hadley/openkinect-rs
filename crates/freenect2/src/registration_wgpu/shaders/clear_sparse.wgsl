const DEPTH_PIXELS: u32 = 217088u;

@group(0) @binding(0) var<storage, read> dirty_idx: array<u32>;
@group(0) @binding(1) var<storage, read_write> point_min: array<atomic<u32>>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= DEPTH_PIXELS) {
        return;
    }
    let d = dirty_idx[i];
    if (d != 0u) {
        atomicStore(&point_min[d - 1u], 0u);
    }
}
