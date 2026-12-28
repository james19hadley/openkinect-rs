@group(0) @binding(1) var<storage, read> depth_ir_edge: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> depth_out: array<f32>;

// 34x10 halo for 32x8 workgroup: 340 * 8 = 2,720 bytes (2x smaller packed vec2<f32>!).
const TILE2_W: u32 = 34u;
var<workgroup> sh_tile2: array<vec2<f32>, 340>;

fn load_halo2_cell(lx: u32, ly: u32, base_x: i32, base_y: i32) {
    let gx = u32(clamp(base_x + i32(lx), 0, i32(DEPTH_WIDTH) - 1));
    let gy = u32(clamp(base_y + i32(ly), 0, i32(DEPTH_HEIGHT) - 1));
    sh_tile2[ly * TILE2_W + lx] = depth_ir_edge[gy * DEPTH_WIDTH + gx];
}

@compute @workgroup_size(32, 8, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let base_x = i32(wid.x * 32u) - 1;
    let base_y = i32(wid.y * 8u) - 1;

    // Division-free coalesced halo load: 256 interior + 32 top + 32 bottom + 10 left + 10 right = 340.
    load_halo2_cell(lid.x + 1u, lid.y + 1u, base_x, base_y);
    if (lid.y == 0u) {
        load_halo2_cell(lid.x + 1u, 0u, base_x, base_y);
    } else if (lid.y == 7u) {
        load_halo2_cell(lid.x + 1u, 9u, base_x, base_y);
    } else if (lid.y == 1u && lid.x < 10u) {
        load_halo2_cell(0u, lid.x, base_x, base_y);
    } else if (lid.y == 2u && lid.x < 10u) {
        load_halo2_cell(33u, lid.x, base_x, base_y);
    }
    workgroupBarrier();

    let x = gid.x;
    let y = gid.y;
    if (x >= DEPTH_WIDTH || y >= DEPTH_HEIGHT) {
        return;
    }

    let cslot = (lid.y + 1u) * TILE2_W + (lid.x + 1u);
    let center = sh_tile2[cslot];
    let raw_depth = center.x;
    let center_ir_bits = bitcast<u32>(center.y);
    let center_edge_ok = (center_ir_bits & 0x80000000u) == 0u;
    let ir_sum = bitcast<f32>(center_ir_bits & 0x7FFFFFFFu);

    var filtered: f32 = 0.0;
    if (raw_depth >= params.edge_b.w && raw_depth <= params.depth_and_flags.x) {
        if (x < 1u || y < 1u || x > 510u || y > 422u) {
            filtered = raw_depth;
        } else {
            var ir_sum_acc = ir_sum;
            var squared_ir_sum_acc = ir_sum * ir_sum;
            var min_depth = raw_depth;
            var max_depth = raw_depth;

            let offsets = array<u32, 8>(
                cslot - TILE2_W - 1u,
                cslot - TILE2_W,
                cslot - TILE2_W + 1u,
                cslot - 1u,
                cslot + 1u,
                cslot + TILE2_W - 1u,
                cslot + TILE2_W,
                cslot + TILE2_W + 1u,
            );
            for (var k: u32 = 0u; k < 8u; k++) {
                let other = sh_tile2[offsets[k]];
                let o_ir_bits = bitcast<u32>(other.y);
                let o_edge_ok = (o_ir_bits & 0x80000000u) == 0u;
                let o_ir = bitcast<f32>(o_ir_bits & 0x7FFFFFFFu);
                ir_sum_acc += o_ir;
                squared_ir_sum_acc += o_ir * o_ir;

                let gated_other_d = select(0.0, other.x, o_edge_ok);
                if (0.0 < gated_other_d) {
                    min_depth = min(min_depth, gated_other_d);
                    max_depth = max(max_depth, gated_other_d);
                }
            }

            let var_num = squared_ir_sum_acc * 9.0 - ir_sum_acc * ir_sum_acc;
            let edge_avg = max(ir_sum_acc / 9.0, params.edge_a.x);
            let std_ok = (var_num >= 0.0)
                && (((sqrt(max(var_num, 0.0)) / 9.0) / edge_avg) >= params.edge_a.y);

            let abs_min_diff = abs(raw_depth - min_depth);
            let abs_max_diff = abs(raw_depth - max_depth);
            let avg_diff = (abs_min_diff + abs_max_diff) * 0.5;
            let max_abs_diff = max(abs_min_diff, abs_max_diff);

            let cond0 = (0.0 < raw_depth)
                && std_ok
                && (params.edge_a.z < abs_min_diff)
                && (params.edge_a.w < abs_max_diff)
                && (params.edge_b.x < max_abs_diff)
                && (params.edge_b.y < avg_diff);

            if (!cond0 && center_edge_ok && !(0.0 > params.edge_b.z)) {
                filtered = raw_depth;
            }
        }
    }

    depth_out[(DEPTH_HEIGHT - 1u - y) * DEPTH_WIDTH + x] = filtered;
}
