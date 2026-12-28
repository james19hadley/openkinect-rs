@group(0) @binding(1) var<storage, read> lut11to16: array<f32>;
@group(0) @binding(2) var<storage, read> xz_table: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> p0_packed: array<u32>;
@group(0) @binding(4) var<storage, read> trig_lut: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> packet: array<u32>;
@group(0) @binding(6) var<storage, read_write> ir_out: array<f32>;
@group(0) @binding(7) var<storage, read_write> depth_ir_edge: array<vec2<f32>>;
@group(0) @binding(8) var<storage, read_write> depth_out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let y = wid.x;
    if (y >= DEPTH_HEIGHT) {
        return;
    }
    let tid = lid.x;
    let src_row = select(423u - y, y + 212u, y < 212u);
    let row_off = src_row * SUBFRAME_ROW_U32S;
    let x0 = tid;
    let x1 = tid + 256u;
    let i0 = y * DEPTH_WIDTH + x0;
    let i1 = y * DEPTH_WIDTH + x1;
    let xz0 = xz_table[i0];
    let xz1 = xz_table[i1];
    let v0 = xz0.y > 0.0;
    let v1 = xz1.y > 0.0;
    let ab_mult = params.ab_mult_and_frq.x;
    let emit_ir = params.flags.z != 0u;

    var a0 = vec3<f32>(0.0);
    var b0 = vec3<f32>(0.0);
    var a1 = vec3<f32>(0.0);
    var b1 = vec3<f32>(0.0);
    var amp0: f32 = 0.0;
    var amp1: f32 = 0.0;

    if (tid < SUBFRAME_ROW_U32S) {
        sh_row[tid] = packet[row_off + tid];
        sh_row[SUBFRAME_ROW_U32S + tid] = packet[SUBFRAME_U32_LEN + row_off + tid];
        sh_row[SUBFRAME_ROW_U32S * 2u + tid] = packet[2u * SUBFRAME_U32_LEN + row_off + tid];
    }
    workgroupBarrier();
    let f0_0 = eval_freq_sh(0u, x0, i0, params.ab_mult_and_frq.y, ab_mult, v0, emit_ir);
    let f0_1 = eval_freq_sh(0u, x1, i1, params.ab_mult_and_frq.y, ab_mult, v1, emit_ir);
    a0.x = f0_0.x; b0.x = f0_0.y; amp0 += f0_0.z;
    a1.x = f0_1.x; b1.x = f0_1.y; amp1 += f0_1.z;
    workgroupBarrier();

    if (tid < SUBFRAME_ROW_U32S) {
        sh_row[tid] = packet[3u * SUBFRAME_U32_LEN + row_off + tid];
        sh_row[SUBFRAME_ROW_U32S + tid] = packet[4u * SUBFRAME_U32_LEN + row_off + tid];
        sh_row[SUBFRAME_ROW_U32S * 2u + tid] = packet[5u * SUBFRAME_U32_LEN + row_off + tid];
    }
    workgroupBarrier();
    let f1_0 = eval_freq_sh(1u, x0, i0, params.ab_mult_and_frq.z, ab_mult, v0, emit_ir);
    let f1_1 = eval_freq_sh(1u, x1, i1, params.ab_mult_and_frq.z, ab_mult, v1, emit_ir);
    a0.y = f1_0.x; b0.y = f1_0.y; amp0 += f1_0.z;
    a1.y = f1_1.x; b1.y = f1_1.y; amp1 += f1_1.z;
    workgroupBarrier();

    if (tid < SUBFRAME_ROW_U32S) {
        sh_row[tid] = packet[6u * SUBFRAME_U32_LEN + row_off + tid];
        sh_row[SUBFRAME_ROW_U32S + tid] = packet[7u * SUBFRAME_U32_LEN + row_off + tid];
        sh_row[SUBFRAME_ROW_U32S * 2u + tid] = packet[8u * SUBFRAME_U32_LEN + row_off + tid];
    }
    workgroupBarrier();
    let f2_0 = eval_freq_sh(2u, x0, i0, params.ab_mult_and_frq.w, ab_mult, v0, emit_ir);
    let f2_1 = eval_freq_sh(2u, x1, i1, params.ab_mult_and_frq.w, ab_mult, v1, emit_ir);
    a0.z = f2_0.x; b0.z = f2_0.y; amp0 += f2_0.z;
    a1.z = f2_1.x; b1.z = f2_1.y; amp1 += f2_1.z;

    let out_row = (DEPTH_HEIGHT - 1u - y) * DEPTH_WIDTH;
    if (emit_ir) {
        let scale = 0.3333333 * params.phase_and_out_mult.w;
        ir_out[out_row + x0] = min(amp0 * scale, 65535.0);
        ir_out[out_row + x1] = min(amp1 * scale, 65535.0);
    }

    let di0 = compute_stage2(a0, b0, xz0.x, xz0.y);
    let di1 = compute_stage2(a1, b1, xz1.x, xz1.y);
    if (params.flags.y != 0u) {
        depth_ir_edge[i0] = pack_depth_ir_edge(di0.x, di0.y, true);
        depth_ir_edge[i1] = pack_depth_ir_edge(di1.x, di1.y, true);
    } else {
        depth_out[out_row + x0] = di0.x;
        depth_out[out_row + x1] = di1.x;
    }
}
