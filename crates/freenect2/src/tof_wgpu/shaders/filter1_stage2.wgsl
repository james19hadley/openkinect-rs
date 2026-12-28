@group(0) @binding(1) var<storage, read> xz_table: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> stage1_ab: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> depth_ir_edge: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> depth_out: array<f32>;

const TILE_W: u32 = 18u;
var<workgroup> sh_a: array<vec4<f32>, 324>;
var<workgroup> sh_b: array<vec4<f32>, 324>;
var<workgroup> sh_invz: array<f32, 324>;

fn load_stage1_cell(lx: u32, ly: u32, base_x: i32, base_y: i32) {
    let x = u32(clamp(base_x + i32(lx), 0, i32(DEPTH_WIDTH) - 1));
    let y = u32(clamp(base_y + i32(ly), 0, i32(DEPTH_HEIGHT) - 1));
    let i = y * DEPTH_WIDTH + x;
    let ab0 = stage1_ab[i];
    let ab1 = stage1_ab[DEPTH_PIXELS + i];
    let ab2 = stage1_ab[DEPTH_PIXELS * 2u + i];
    let a = vec3<f32>(ab0.x, ab1.x, ab2.x);
    let b = vec3<f32>(ab0.y, ab1.y, ab2.y);
    let n2 = a * a + b * b;
    let zero_n = n2 == vec3<f32>(0.0);
    let inv = select(vec3<f32>(1.0) / sqrt(select(n2, vec3<f32>(1.0), zero_n)), vec3<f32>(0.0), zero_n);
    let slot = ly * TILE_W + lx;
    sh_a[slot] = vec4<f32>(a, inv.x);
    sh_b[slot] = vec4<f32>(b, inv.y);
    sh_invz[slot] = inv.z;
}

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let base_x = i32(wid.x * 16u) - 1;
    let base_y = i32(wid.y * 16u) - 1;

    // 256 interior cells + 68 halo cells (16 top + 16 bottom + 18 left + 18 right = 324).
    load_stage1_cell(lid.x + 1u, lid.y + 1u, base_x, base_y);
    let tid = lid.y * 16u + lid.x;
    if (tid < 68u) {
        var hx: u32 = 0u;
        var hy: u32 = 0u;
        if (tid < 16u) {
            hx = tid + 1u;
            hy = 0u;
        } else if (tid < 32u) {
            hx = (tid - 16u) + 1u;
            hy = 17u;
        } else if (tid < 50u) {
            hx = 0u;
            hy = tid - 32u;
        } else {
            hx = 17u;
            hy = tid - 50u;
        }
        load_stage1_cell(hx, hy, base_x, base_y);
    }
    workgroupBarrier();

    let x = gid.x;
    let y = gid.y;
    if (x >= DEPTH_WIDTH || y >= DEPTH_HEIGHT) {
        return;
    }
    let i = y * DEPTH_WIDTH + x;
    let cslot = (lid.y + 1u) * TILE_W + (lid.x + 1u);
    let ca4 = sh_a[cslot];
    let cb4 = sh_b[cslot];
    let cinv = vec3<f32>(ca4.w, cb4.w, sh_invz[cslot]);
    let self_a = ca4.xyz;
    let self_b = cb4.xyz;

    var out_a = self_a;
    var out_b = self_b;
    var edge_ok = true;

    if (x >= 1u && y >= 1u && x <= 510u && y <= 422u) {
        let ab_mult = params.ab_mult_and_frq.x;
        let jb_ab = params.bilateral_and_phase.x;
        let base_threshold = (jb_ab * jb_ab) / (ab_mult * ab_mult);

        let norm2 = self_a * self_a + self_b * self_b;
        var zero_poison = (norm2 == vec3<f32>(0.0));
        let c0 = norm2 < vec3<f32>(base_threshold);
        let threshold = select(vec3<f32>(base_threshold), vec3<f32>(0.0), c0);
        let jb_exp = select(vec3<f32>(params.bilateral_and_phase.z), vec3<f32>(0.0), c0);

        let m_norm_a = self_a * cinv;
        let m_norm_b = self_b * cinv;

        var weight_acc = vec3<f32>(0.0);
        var weighted_a = vec3<f32>(0.0);
        var weighted_b = vec3<f32>(0.0);
        var dist_acc = vec3<f32>(0.0);

        let offsets = array<u32, 8>(
            cslot - TILE_W - 1u,
            cslot - TILE_W,
            cslot - TILE_W + 1u,
            cslot - 1u,
            cslot + 1u,
            cslot + TILE_W - 1u,
            cslot + TILE_W,
            cslot + TILE_W + 1u,
        );
        let gws = array<f32, 8>(
            params.gaussian_0_3.x,
            params.gaussian_0_3.y,
            params.gaussian_0_3.z,
            params.gaussian_0_3.w,
            params.gaussian_4_7.y,
            params.gaussian_4_7.z,
            params.gaussian_4_7.w,
            params.gaussian_8_and_dealias.x,
        );

        for (var k: u32 = 0u; k < 4u; k++) {
            let nslot = offsets[k];
            let gw = gws[k];
            let oa4 = sh_a[nslot];
            let ob4 = sh_b[nslot];
            let oinv = vec3<f32>(oa4.w, ob4.w, sh_invz[nslot]);
            let oa = oa4.xyz;
            let ob = ob4.xyz;
            let o_norm2 = oa * oa + ob * ob;
            let is_neighbor_active = o_norm2 >= threshold;
            zero_poison = zero_poison | (is_neighbor_active & (o_norm2 == vec3<f32>(0.0)));

            let dot = (oa * oinv) * m_norm_a + (ob * oinv) * m_norm_b;
            let dist = (-dot + vec3<f32>(1.0)) * 0.5;
            let w = select(vec3<f32>(0.0), vec3<f32>(gw) * exp(vec3<f32>(-1.442695) * jb_exp * dist), is_neighbor_active);

            weighted_a += w * oa;
            weighted_b += w * ob;
            weight_acc += w;
            dist_acc += select(vec3<f32>(0.0), dist, is_neighbor_active);
        }

        let cw = params.gaussian_4_7.x;
        weight_acc += vec3<f32>(cw);
        weighted_a += cw * self_a;
        weighted_b += cw * self_b;

        for (var k: u32 = 4u; k < 8u; k++) {
            let nslot = offsets[k];
            let gw = gws[k];
            let oa4 = sh_a[nslot];
            let ob4 = sh_b[nslot];
            let oinv = vec3<f32>(oa4.w, ob4.w, sh_invz[nslot]);
            let oa = oa4.xyz;
            let ob = ob4.xyz;
            let o_norm2 = oa * oa + ob * ob;
            let is_neighbor_active = o_norm2 >= threshold;
            zero_poison = zero_poison | (is_neighbor_active & (o_norm2 == vec3<f32>(0.0)));

            let dot = (oa * oinv) * m_norm_a + (ob * oinv) * m_norm_b;
            let dist = (-dot + vec3<f32>(1.0)) * 0.5;
            let w = select(vec3<f32>(0.0), vec3<f32>(gw) * exp(vec3<f32>(-1.442695) * jb_exp * dist), is_neighbor_active);

            weighted_a += w * oa;
            weighted_b += w * ob;
            weight_acc += w;
            dist_acc += select(vec3<f32>(0.0), dist, is_neighbor_active);
        }

        let valid_w = (weight_acc > vec3<f32>(0.0)) & (!zero_poison);
        let denom = select(vec3<f32>(1.0), weight_acc, valid_w);
        out_a = select(vec3<f32>(0.0), weighted_a / denom, valid_w);
        out_b = select(vec3<f32>(0.0), weighted_b / denom, valid_w);
        let edge_vec = (dist_acc < vec3<f32>(params.bilateral_and_phase.y)) & (!zero_poison);
        edge_ok = all(edge_vec);
    }

    let xz = xz_table[i];
    let di = compute_stage2(out_a, out_b, xz.x, xz.y);
    if (params.flags.y != 0u) {
        depth_ir_edge[i] = pack_depth_ir_edge(di.x, di.y, edge_ok);
    } else {
        depth_out[(DEPTH_HEIGHT - 1u - y) * DEPTH_WIDTH + x] = di.x;
    }
}
