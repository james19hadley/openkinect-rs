@group(0) @binding(1) var<storage, read> lut11to16: array<f32>;
@group(0) @binding(2) var<storage, read> xz_table: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> p0_packed: array<u32>;
@group(0) @binding(4) var<storage, read> trig_lut: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> packet: array<u32>;
@group(0) @binding(6) var<storage, read_write> ir_out: array<f32>;
@group(0) @binding(7) var<storage, read_write> stage1_ab: array<vec2<f32>>;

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
    let v0 = xz_table[i0].y > 0.0;
    let v1 = xz_table[i1].y > 0.0;
    let ab_mult = params.ab_mult_and_frq.x;
    let emit_ir = params.flags.z != 0u;

    var amp0: f32 = 0.0;
    var amp1: f32 = 0.0;
    let frqs = array<f32, 3>(
        params.ab_mult_and_frq.y,
        params.ab_mult_and_frq.z,
        params.ab_mult_and_frq.w,
    );

    for (var f: u32 = 0u; f < 3u; f++) {
        let sb = f * 3u;
        if (tid < SUBFRAME_ROW_U32S) {
            sh_row[tid] = packet[sb * SUBFRAME_U32_LEN + row_off + tid];
            sh_row[SUBFRAME_ROW_U32S + tid] = packet[(sb + 1u) * SUBFRAME_U32_LEN + row_off + tid];
            sh_row[SUBFRAME_ROW_U32S * 2u + tid] = packet[(sb + 2u) * SUBFRAME_U32_LEN + row_off + tid];
        }
        workgroupBarrier();

        let o0 = eval_freq_sh(f, x0, i0, frqs[f], ab_mult, v0, emit_ir);
        let o1 = eval_freq_sh(f, x1, i1, frqs[f], ab_mult, v1, emit_ir);
        stage1_ab[f * DEPTH_PIXELS + i0] = o0.xy;
        stage1_ab[f * DEPTH_PIXELS + i1] = o1.xy;
        amp0 += o0.z;
        amp1 += o1.z;
        workgroupBarrier();
    }

    if (emit_ir) {
        let out_row = (DEPTH_HEIGHT - 1u - y) * DEPTH_WIDTH;
        let scale = 0.3333333 * params.phase_and_out_mult.w;
        ir_out[out_row + x0] = min(amp0 * scale, 65535.0);
        ir_out[out_row + x1] = min(amp1 * scale, 65535.0);
    }
}
