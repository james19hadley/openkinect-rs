const COLOR_WIDTH_U32: u32 = 1920u;
const COLOR_WIDTH_I32: i32 = 1920;
const COLOR_HEIGHT_I32: i32 = 1080;
const BIGDEPTH_HEIGHT_U32: u32 = 1082u;
const COLOR_PIXELS_I32: i32 = 2073600;
const POS_INF_BITS: u32 = 0x7F800000u;
const TILE_W: u32 = 36u;

@group(0) @binding(0) var<storage, read> point_min: array<u32>;
@group(0) @binding(1) var<storage, read_write> bigdepth_out: array<f32>;

var<workgroup> sh_tile: array<u32, 360>;

fn load_bigdepth_cell(lx: u32, ly: u32, base_x: i32, base_y: i32) {
    let rx = base_x + i32(lx);
    let ry = base_y + i32(ly);
    var v: u32 = 0u;
    if (rx >= 0 && rx < COLOR_WIDTH_I32 && ry >= 0 && ry < COLOR_HEIGHT_I32) {
        v = point_min[u32(ry * COLOR_WIDTH_I32 + rx)];
    }
    sh_tile[ly * TILE_W + lx] = v;
}

@compute @workgroup_size(32, 8, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let base_x = i32(wid.x * 32u) - 2;
    let base_y = i32(wid.y * 8u) - 2;

    // Division-free coalesced halo load: 256 interior + 64 top + 20 left + 20 right = 360 cells.
    load_bigdepth_cell(lid.x + 2u, lid.y + 2u, base_x, base_y);
    if (lid.y < 2u) {
        load_bigdepth_cell(lid.x + 2u, lid.y, base_x, base_y);
    } else if (lid.y == 2u && lid.x < 20u) {
        load_bigdepth_cell(lid.x & 1u, lid.x >> 1u, base_x, base_y);
    } else if (lid.y == 3u && lid.x < 20u) {
        load_bigdepth_cell(34u + (lid.x & 1u), lid.x >> 1u, base_x, base_y);
    }
    workgroupBarrier();

    let x = gid.x;
    let y = gid.y;
    if (x >= COLOR_WIDTH_U32 || y >= BIGDEPTH_HEIGHT_U32) {
        return;
    }

    let p_u = y * COLOR_WIDTH_U32 + x;
    var max_inv: u32 = 0u;
    if (x >= 2u && x <= 1917u) {
        let lx0 = lid.x + 2u;
        let ly0 = lid.y + 2u;
        let r0 = (ly0 - 2u) * TILE_W + lx0;
        let r1 = (ly0 - 1u) * TILE_W + lx0;
        let r2 = ly0 * TILE_W + lx0;
        max_inv = max(max_inv, max(sh_tile[r0 - 2u], sh_tile[r0 - 1u]));
        max_inv = max(max_inv, max(sh_tile[r0], max(sh_tile[r0 + 1u], sh_tile[r0 + 2u])));
        max_inv = max(max_inv, max(sh_tile[r1 - 2u], sh_tile[r1 - 1u]));
        max_inv = max(max_inv, max(sh_tile[r1], max(sh_tile[r1 + 1u], sh_tile[r1 + 2u])));
        max_inv = max(max_inv, max(sh_tile[r2 - 2u], sh_tile[r2 - 1u]));
        max_inv = max(max_inv, max(sh_tile[r2], max(sh_tile[r2 + 1u], sh_tile[r2 + 2u])));
    } else {
        let p = i32(p_u);
        for (var r: i32 = 0; r <= 2; r++) {
            let row_base = p - r * COLOR_WIDTH_I32;
            for (var c: i32 = -2; c <= 2; c++) {
                let q = row_base - c;
                if (q >= 0 && q < COLOR_PIXELS_I32) {
                    max_inv = max(max_inv, point_min[u32(q)]);
                }
            }
        }
    }
    bigdepth_out[p_u] = bitcast<f32>(POS_INF_BITS - max_inv);
}
