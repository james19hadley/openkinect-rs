struct RegParams {
    // x = color.fx, y = color.cx + 0.5, z = color.shift_m, w = FILTER_TOLERANCE
    color_proj: vec4<f32>,
    // x = enable_filter (0 or 1)
    flags: vec4<u32>,
}

const DEPTH_WIDTH: u32 = 512u;
const DEPTH_HEIGHT: u32 = 424u;
const DEPTH_PIXELS: u32 = 217088u;
const COLOR_PIXELS_I32: i32 = 2073600;
const INVALID_ROW_OFF: i32 = -2147483647 - 1;

@group(0) @binding(0) var<uniform> params: RegParams;
@group(0) @binding(1) var<storage, read> distort_map_u32: array<u32>;
@group(0) @binding(2) var<storage, read> depth_to_color_map_x: array<f32>;
@group(0) @binding(3) var<storage, read> depth_to_color_row_off: array<i32>;
@group(0) @binding(4) var<storage, read> depth_in: array<f32>;
@group(0) @binding(5) var<storage, read_write> undistorted_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> color_depth_map_out: array<i32>;
@group(0) @binding(7) var<storage, read_write> dirty_idx: array<u32>;
@group(0) @binding(8) var<storage, read_write> point_min: array<atomic<u32>>;

@compute @workgroup_size(32, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= DEPTH_WIDTH || y >= DEPTH_HEIGHT) {
        return;
    }
    let i = y * DEPTH_WIDTH + x;
    let enable_filter = params.flags.x != 0u;

    let d_idx = distort_map_u32[i];
    var z: f32 = 0.0;
    var valid_dist = false;
    if (d_idx < DEPTH_PIXELS) {
        z = depth_in[d_idx];
        valid_dist = true;
    }
    undistorted_out[i] = z;

    var c_off: i32 = -1;
    if (valid_dist && z > 0.0) {
        let rx = (depth_to_color_map_x[i] + (params.color_proj.z / z)) * params.color_proj.x
            + params.color_proj.y;
        let row_off = depth_to_color_row_off[i];
        if (rx >= -2147483648.0 && rx < 2147483648.0 && row_off != INVALID_ROW_OFF) {
            let cx = i32(rx);
            // Overflow-free exact check for `0 <= i64(row_off) + i64(cx) < COLOR_PIXELS_I32`.
            if (row_off >= 0) {
                if (cx >= -row_off && cx < COLOR_PIXELS_I32 - row_off) {
                    c_off = row_off + cx;
                }
            } else {
                let neg_r = -row_off;
                if (cx >= neg_r) {
                    let diff = cx - neg_r;
                    if (diff < COLOR_PIXELS_I32) {
                        c_off = diff;
                    }
                }
            }
        }
    }

    color_depth_map_out[i] = c_off;

    if (enable_filter) {
        if (c_off >= 0) {
            // Encode positive IEEE-754 f32 `z > 0.0` as `0x7F800000u - bitcast<u32>(z)` so `+inf -> 0u`
            // and `atomicMax` finds the bit-exact minimum `z` with a read-before-atomic L2 guard.
            let inv_z = 0x7F800000u - bitcast<u32>(z);
            let u_off = u32(c_off);
            dirty_idx[i] = u_off + 1u;
            if (atomicLoad(&point_min[u_off]) < inv_z) {
                atomicMax(&point_min[u_off], inv_z);
            }
        } else {
            dirty_idx[i] = 0u;
        }
    }
}
