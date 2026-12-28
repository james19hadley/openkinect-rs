fn compute_stage2(a: vec3<f32>, b: vec3<f32>, xmultiplier: f32, zmultiplier: f32) -> vec2<f32> {
    let zero_ab = (a == vec3<f32>(0.0)) & (b == vec3<f32>(0.0));
    let safe_a = select(a, vec3<f32>(1.0), zero_ab);
    var ph = select(atan2(b, safe_a), vec3<f32>(0.0), zero_ab);
    let wrap_s = ph + vec3<f32>(TWO_PI);
    let wrap_err = (wrap_s - vec3<f32>(TWO_PI)) - ph;
    let ph_wrapped = wrap_s + (vec3<f32>(TWO_PI_LO) - wrap_err);
    ph = select(ph, ph_wrapped, ph < vec3<f32>(0.0));
    ph = select(ph, vec3<f32>(0.0), ph >= vec3<f32>(TWO_PI));

    let ir = sqrt(a * a + b * b) * params.ab_mult_and_frq.x;
    let ir_sum = ir.x + ir.y + ir.z;
    let ir_min = min(ir.x, min(ir.y, ir.z));
    let ir_max = max(ir.x, max(ir.y, ir.z));

    var phase_final: f32 = 0.0;
    if (ir_min >= params.gaussian_8_and_dealias.z && ir_sum >= params.gaussian_8_and_dealias.w) {
        let t0 = fma(ph.x, K3_OVER_2PI_HI, ph.x * K3_OVER_2PI_LO);
        let t1 = fma(ph.y, K15_OVER_2PI_HI, ph.y * K15_OVER_2PI_LO);
        let t2 = fma(ph.z, K2_OVER_2PI_HI, ph.z * K2_OVER_2PI_LO);

        let t5 = floor((t1 - t0) * 0.333333 + 0.5) * 3.0 + t0;
        var t3 = -t2 + t5;
        let t4 = t3 * 2.0;
        let c1 = t4 >= -t4;
        let f1 = select(-2.0, 2.0, c1);
        let f2 = select(-0.5, 0.5, c1);
        t3 *= f2;
        t3 = (t3 - floor(t3)) * f1;

        let abs_t3 = abs(t3);
        let c2 = 0.5 < abs_t3 && abs_t3 < 1.5;
        var t6 = select(t5, t5 + 15.0, c2);
        var t7 = select(t1, t1 + 15.0, c2);
        var t8 = (floor((-t2 + t6) * 0.5 + 0.5) * 2.0 + t2) * 0.5;

        t6 *= 0.333333;
        t7 *= 0.066667;
        let t9 = t8 + t6 + t7;
        var t10 = t9 * 0.333333;

        t6 = fma(t6, TWO_PI, t6 * TWO_PI_LO);
        t7 = fma(t7, TWO_PI, t7 * TWO_PI_LO);
        t8 = fma(t8, TWO_PI, t8 * TWO_PI_LO);

        let t8_new = t7 * 0.826977 - t8 * 0.110264;
        let t6_new = t8 * 0.551318 - t6 * 0.826977;
        let t7_new = t6 * 0.110264 - t7 * 0.551318;
        t8 = t8_new;
        t6 = t6_new;
        t7 = t7_new;

        let norm = t8 * t8 + t6 * t6 + t7 * t7;
        if (t9 < 0.0) {
            t10 = 0.0;
        }

        let slope = params.confidence.x;
        let ir_x_raw = select(ir_max, ir_min, 0.0 < slope);
        var ir_x = log(max(ir_x_raw, 1e-30));
        ir_x = (ir_x * slope * 0.301030 + params.confidence.y) * 3.321928;
        ir_x = exp(ir_x);
        ir_x = clamp(ir_x, params.confidence.z, params.confidence.w);
        ir_x *= ir_x;

        if (ir_x >= norm) {
            phase_final = t10;
        } else {
            phase_final = 0.0;
        }
    }

    if (0.0 < phase_final) {
        phase_final += params.bilateral_and_phase.w;
    }

    let depth_linear = zmultiplier * phase_final;
    let max_depth = phase_final * params.gaussian_8_and_dealias.y * 2.0;

    var depth = depth_linear;
    if (0.0 < depth_linear && 0.0 < max_depth) {
        let x_scale = (xmultiplier * 90.0) / (max_depth * max_depth * 8192.0);
        var depth_fit = depth_linear / (-depth_linear * x_scale + 1.0);
        if (depth_fit < 0.0) {
            depth_fit = 0.0;
        }
        depth = depth_fit;
    }

    return vec2<f32>(depth, ir_sum);
}

// Pack `(depth, ir_sum, edge_ok)` into `vec2<f32>` using the IEEE-754 sign bit of `ir_sum`
// (`ir_sum >= 0.0` always; sign bit `1` encodes `!edge_ok`, including `-0.0` via bitcast).
fn pack_depth_ir_edge(depth: f32, ir_sum: f32, edge_ok: bool) -> vec2<f32> {
    let ir_bits = bitcast<u32>(abs(ir_sum));
    let packed_ir = bitcast<f32>(select(ir_bits | 0x80000000u, ir_bits, edge_ok));
    return vec2<f32>(depth, packed_ir);
}
