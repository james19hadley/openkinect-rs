struct RegParams {
    color_proj: vec4<f32>,
    flags: vec4<u32>,
}

const DEPTH_WIDTH: u32 = 512u;
const DEPTH_HEIGHT: u32 = 424u;
const COLOR_WIDTH_I32: i32 = 1920;
const COLOR_PIXELS_I32: i32 = 2073600;
const POS_INF_BITS: u32 = 0x7F800000u;
const FILTER_TOLERANCE_SAFE_LO: f32 = 0.00999;

@group(0) @binding(0) var<uniform> params: RegParams;
@group(0) @binding(1) var<storage, read> rgb_in: array<u32>;
@group(0) @binding(2) var<storage, read> undistorted_in: array<f32>;
@group(0) @binding(3) var<storage, read> color_depth_map_in: array<i32>;
@group(0) @binding(4) var<storage, read> point_min: array<u32>;
@group(0) @binding(5) var<storage, read_write> registered_out: array<u32>;

@compute @workgroup_size(32, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= DEPTH_WIDTH || y >= DEPTH_HEIGHT) {
        return;
    }
    let i = y * DEPTH_WIDTH + x;

    let c_off = color_depth_map_in[i];
    if (c_off < 0 || c_off >= COLOR_PIXELS_I32) {
        registered_out[i] = 0u;
        return;
    }

    let c_off_u = u32(c_off);
    if (params.flags.x != 0u) {
        let z = undistorted_in[i];
        // Gather exact 5x3 morphological min (via inverted u32 max) around `c_off`.
        var max_inv: u32 = point_min[c_off_u];
        if (c_off >= COLOR_WIDTH_I32 + 2 && c_off < COLOR_PIXELS_I32 - COLOR_WIDTH_I32 - 2) {
            let r0 = c_off_u - 1920u;
            let r1 = c_off_u;
            let r2 = c_off_u + 1920u;
            max_inv = max(max_inv, max(point_min[r0 - 2u], point_min[r0 - 1u]));
            max_inv = max(max_inv, max(point_min[r0], max(point_min[r0 + 1u], point_min[r0 + 2u])));
            max_inv = max(max_inv, max(point_min[r1 - 2u], point_min[r1 - 1u]));
            max_inv = max(max_inv, max(point_min[r1 + 1u], point_min[r1 + 2u]));
            max_inv = max(max_inv, max(point_min[r2 - 2u], point_min[r2 - 1u]));
            max_inv = max(max_inv, max(point_min[r2], max(point_min[r2 + 1u], point_min[r2 + 2u])));
        } else {
            for (var dr: i32 = -1; dr <= 1; dr++) {
                let row_base = c_off + dr * COLOR_WIDTH_I32;
                for (var dc: i32 = -2; dc <= 2; dc++) {
                    let q = row_base + dc;
                    if (q >= 0 && q < COLOR_PIXELS_I32) {
                        max_inv = max(max_inv, point_min[u32(q)]);
                    }
                }
            }
        }
        let min_z = bitcast<f32>(POS_INF_BITS - max_inv);
        let diff = z - min_z;
        let occluded = !(diff < FILTER_TOLERANCE_SAFE_LO * z)
            && ((diff / z) > params.color_proj.w);
        if (occluded) {
            registered_out[i] = 0u;
            return;
        }
    }

    registered_out[i] = rgb_in[c_off_u];
}
