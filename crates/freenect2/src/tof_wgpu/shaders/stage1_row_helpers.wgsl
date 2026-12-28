fn read_p0_u16(freq: u32, pixel_idx: u32) -> u32 {
    let flat = freq * DEPTH_PIXELS + pixel_idx;
    let word = p0_packed[flat >> 1u];
    let shift = (flat & 1u) * 16u;
    return (word >> shift) & 0xFFFFu;
}

var<workgroup> sh_row: array<u32, 528>; // 3 subframes * 176 u32s = 2,112 B

fn decode_sh(sub_local: u32, x: u32) -> f32 {
    if (x < 1u || x > 510u) {
        return lut11to16[0u];
    }
    let col_perm = (x >> 2u) + ((x & 3u) << 7u);
    let bit_pos = col_perm * 11u;
    let u32_off = sub_local * SUBFRAME_ROW_U32S + (bit_pos >> 5u);
    let bit_shift = bit_pos & 31u;
    var raw = sh_row[u32_off] >> bit_shift;
    if (bit_shift > 21u) {
        raw = raw | (sh_row[u32_off + 1u] << (32u - bit_shift));
    }
    return lut11to16[raw & 2047u];
}

fn eval_freq_sh(
    freq: u32,
    x: u32,
    pixel_idx: u32,
    frq_mult: f32,
    ab_mult: f32,
    valid: bool,
    compute_amp: bool,
) -> vec3<f32> {
    if (!valid) {
        return vec3<f32>(0.0);
    }
    let m0 = decode_sh(0u, x);
    let m1 = decode_sh(1u, x);
    let m2 = decode_sh(2u, x);
    if (m0 == 32767.0 || m1 == 32767.0 || m2 == 32767.0) {
        return vec3<f32>(0.0, 0.0, 65535.0);
    }
    let lut_base = read_p0_u16(freq, pixel_idx) * 3u;
    let cs0 = trig_lut[lut_base];
    let cs1 = trig_lut[lut_base + 1u];
    let cs2 = trig_lut[lut_base + 2u];
    let ir_a = (cs0.x * m0 + cs1.x * m1 + cs2.x * m2) * frq_mult;
    let ir_b = (cs0.y * m0 + cs1.y * m1 + cs2.y * m2) * frq_mult;
    let ir_amp = select(0.0, sqrt(ir_a * ir_a + ir_b * ir_b) * ab_mult, compute_amp);
    return vec3<f32>(ir_a, ir_b, ir_amp);
}
