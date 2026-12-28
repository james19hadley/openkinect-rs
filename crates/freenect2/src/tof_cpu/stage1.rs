//! Stage 1: packed 11-bit IR subframe row unpacking and fused `AoSoA` three-phase demodulation.

#![forbid(unsafe_code)]

use super::tables::{
    DEPTH_LUT_SIZE, DEPTH_SUBFRAME_ROW_BYTES, PAD_WIDTH, SATURATED_RAW_F32, TRIG_CHUNK_LANES,
    TRIG_CHUNKS_PER_ROW,
};
use crate::types::DEPTH_WIDTH;

/// Unpack all `512` packed 11-bit samples from one `704`-byte subframe row into `out`,
/// mapping directly through the preconverted `f32` `lut11to16` and applying border sentinel
/// `lut_f32[0]` at `x = 0` and `x = 511`.
///
/// Iterates `c` outer (`0..16`) and `g` inner (`0..4`) so each `32`-element `dst32` output
/// segment is written sequentially in L1 without strided scattering across the scanline.
/// Marked `#[inline(never)]` so it stays clean scalar x86-64 (avoiding AVX-512 `vpinsrb`/
/// `vgatherdps`/`vscatterqps` auto-vectorization regressions inside `pulp::V4` dispatch).
#[inline(never)]
pub(super) fn unpack_subframe_row_lut_f32(
    row: &[u8; DEPTH_SUBFRAME_ROW_BYTES],
    lut_f32: &[f32; DEPTH_LUT_SIZE],
    out: &mut [f32; DEPTH_WIDTH],
) {
    const MASK: u64 = 0x7FF;
    let (dst_blocks, _) = out.as_chunks_mut::<32>();
    for (c, dst32) in dst_blocks.iter_mut().enumerate() {
        let off = c * 11;
        for g in 0..4 {
            let b = g * 176 + off;
            let lo = u64::from_le_bytes(row[b..b + 8].try_into().unwrap_or([0; 8]));
            let hi = u64::from_le_bytes(row[b + 3..b + 11].try_into().unwrap_or([0; 8])) >> 31;
            dst32[g] = lut_f32[(lo & MASK) as usize];
            dst32[g + 4] = lut_f32[((lo >> 11) & MASK) as usize];
            dst32[g + 8] = lut_f32[((lo >> 22) & MASK) as usize];
            dst32[g + 12] = lut_f32[((lo >> 33) & MASK) as usize];
            dst32[g + 16] = lut_f32[((lo >> 44) & MASK) as usize];
            dst32[g + 20] = lut_f32[(hi & MASK) as usize];
            dst32[g + 24] = lut_f32[((hi >> 11) & MASK) as usize];
            dst32[g + 28] = lut_f32[((hi >> 22) & MASK) as usize];
        }
    }
    out[0] = lut_f32[0];
    out[DEPTH_WIDTH - 1] = lut_f32[0];
}

/// Fused Stage 1 demodulation for one frequency row from row-interleaved `AoSoA` trig chunks
/// (`[chunk_16][6][16]`), writing `out_n` (unfiltered amplitude `n` when `!WITH_NORM` so Stage 2
/// skips 3× redundant `sqrt`) or normalized `(n2, na, nb)` when `WITH_NORM`.
///
/// Uses explicit `pulp::Simd` operations with exact non-FMA IEEE-754 arithmetic so IR output
/// matches the C++ `libfreenect2` oracle bit-for-bit (`max_abs_err == 0.0`).
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::inline_always
)]
pub(super) fn stage1_freq_row_aosoa<S: pulp::Simd, const WITH_NORM: bool>(
    simd: S,
    trig_freq_row: &[f32],
    zr: &[f32; DEPTH_WIDTH],
    m0: &[f32; DEPTH_WIDTH],
    m1: &[f32; DEPTH_WIDTH],
    m2: &[f32; DEPTH_WIDTH],
    frq_mult: f32,
    ab_mult: f32,
    out_a: &mut [f32; PAD_WIDTH],
    out_b: &mut [f32; PAD_WIDTH],
    out_n2_or_amp: &mut [f32; PAD_WIDTH],
    out_na: &mut [f32; PAD_WIDTH],
    out_nb: &mut [f32; PAD_WIDTH],
    ir_acc: &mut [f32; DEPTH_WIDTH],
) {
    let lanes = S::F32_LANES;
    let oa = &mut out_a[1..=DEPTH_WIDTH];
    let ob = &mut out_b[1..=DEPTH_WIDTH];
    let on2 = &mut out_n2_or_amp[1..=DEPTH_WIDTH];
    let ona = &mut out_na[1..=DEPTH_WIDTH];
    let onb = &mut out_nb[1..=DEPTH_WIDTH];

    let v_zero = simd.splat_f32s(0.0_f32);
    let v_one = simd.splat_f32s(1.0_f32);
    let v_sat = simd.splat_f32s(SATURATED_RAW_F32);
    let v_ir_sat = simd.splat_f32s(65_535.0_f32);
    let v_fm = simd.splat_f32s(frq_mult);
    let v_ab = simd.splat_f32s(ab_mult);

    if lanes <= TRIG_CHUNK_LANES && TRIG_CHUNK_LANES.is_multiple_of(lanes) {
        let sub_chunks = TRIG_CHUNK_LANES / lanes;
        let (trig_v, _) = S::as_simd_f32s(trig_freq_row);
        let (zr_v, _) = S::as_simd_f32s(zr);
        let (m0_v, _) = S::as_simd_f32s(m0);
        let (m1_v, _) = S::as_simd_f32s(m1);
        let (m2_v, _) = S::as_simd_f32s(m2);
        let (oa_v, _) = S::as_mut_simd_f32s(oa);
        let (ob_v, _) = S::as_mut_simd_f32s(ob);
        let (on2_v, _) = S::as_mut_simd_f32s(on2);
        let (ona_v, _) = S::as_mut_simd_f32s(ona);
        let (onb_v, _) = S::as_mut_simd_f32s(onb);
        let (ir_v, _) = S::as_mut_simd_f32s(ir_acc);
        for (chunk, trig_c) in trig_v
            .chunks_exact(6 * sub_chunks)
            .take(TRIG_CHUNKS_PER_ROW)
            .enumerate()
        {
            let ci_base = chunk * sub_chunks;
            for sc in 0..sub_chunks {
                let ci = ci_base + sc;
                let tc0 = trig_c[sc];
                let tc1 = trig_c[sub_chunks + sc];
                let tc2 = trig_c[2 * sub_chunks + sc];
                let ts0 = trig_c[3 * sub_chunks + sc];
                let ts1 = trig_c[4 * sub_chunks + sc];
                let ts2 = trig_c[5 * sub_chunks + sc];

                let zv = zr_v[ci];
                let v0 = m0_v[ci];
                let v1 = m1_v[ci];
                let v2 = m2_v[ci];

                let valid_z = simd.greater_than_f32s(zv, v_zero);
                let sat = simd.or_m32s(
                    simd.or_m32s(simd.equal_f32s(v0, v_sat), simd.equal_f32s(v1, v_sat)),
                    simd.equal_f32s(v2, v_sat),
                );
                let ok = simd.and_m32s(valid_z, simd.not_m32s(sat));

                let a_sum = simd.add_f32s(
                    simd.add_f32s(simd.mul_f32s(tc0, v0), simd.mul_f32s(tc1, v1)),
                    simd.mul_f32s(tc2, v2),
                );
                let b_sum = simd.add_f32s(
                    simd.add_f32s(simd.mul_f32s(ts0, v0), simd.mul_f32s(ts1, v1)),
                    simd.mul_f32s(ts2, v2),
                );
                let a = simd.mul_f32s(a_sum, v_fm);
                let b = simd.mul_f32s(b_sum, v_fm);
                let n2 = simd.add_f32s(simd.mul_f32s(a, a), simd.mul_f32s(b, b));
                let n = simd.sqrt_f32s(n2);
                let amp = simd.mul_f32s(n, v_ab);

                oa_v[ci] = simd.select_f32s(ok, a, v_zero);
                ob_v[ci] = simd.select_f32s(ok, b, v_zero);
                if WITH_NORM {
                    let has_norm = simd.and_m32s(ok, simd.greater_than_f32s(n2, v_zero));
                    let inv = simd.div_f32s(v_one, simd.select_f32s(has_norm, n, v_one));
                    on2_v[ci] = simd.select_f32s(ok, n2, v_zero);
                    ona_v[ci] = simd.select_f32s(has_norm, simd.mul_f32s(a, inv), v_zero);
                    onb_v[ci] = simd.select_f32s(has_norm, simd.mul_f32s(b, inv), v_zero);
                } else {
                    on2_v[ci] = simd.select_f32s(ok, amp, v_zero);
                }

                let ir_add =
                    simd.select_f32s(valid_z, simd.select_f32s(sat, v_ir_sat, amp), v_zero);
                ir_v[ci] = simd.add_f32s(ir_v[ci], ir_add);
            }
        }
        return;
    }

    for chunk in 0..TRIG_CHUNKS_PER_ROW {
        let base = chunk * TRIG_CHUNK_LANES;
        let t_off = chunk * (6 * TRIG_CHUNK_LANES);
        let tc0 = &trig_freq_row[t_off..t_off + 16];
        let tc1 = &trig_freq_row[t_off + 16..t_off + 32];
        let tc2 = &trig_freq_row[t_off + 32..t_off + 48];
        let ts0 = &trig_freq_row[t_off + 48..t_off + 64];
        let ts1 = &trig_freq_row[t_off + 64..t_off + 80];
        let ts2 = &trig_freq_row[t_off + 80..t_off + 96];

        for lane in 0..TRIG_CHUNK_LANES {
            let x = base + lane;
            let valid_z = zr[x] > 0.0_f32;
            let v0 = m0[x];
            let v1 = m1[x];
            let v2 = m2[x];
            let sat = v0 == SATURATED_RAW_F32 || v1 == SATURATED_RAW_F32 || v2 == SATURATED_RAW_F32;

            let a = (tc0[lane] * v0 + tc1[lane] * v1 + tc2[lane] * v2) * frq_mult;
            let b = (ts0[lane] * v0 + ts1[lane] * v1 + ts2[lane] * v2) * frq_mult;
            let n2 = a * a + b * b;
            let n = n2.sqrt();
            let amp = n * ab_mult;

            let ok = valid_z && !sat;
            oa[x] = if ok { a } else { 0.0_f32 };
            ob[x] = if ok { b } else { 0.0_f32 };
            if WITH_NORM {
                let n2_out = if ok { n2 } else { 0.0_f32 };
                let has_norm = ok && n2 > 0.0_f32;
                let inv = 1.0_f32 / (if has_norm { n } else { 1.0_f32 });
                on2[x] = n2_out;
                ona[x] = if has_norm { a * inv } else { 0.0_f32 };
                onb[x] = if has_norm { b * inv } else { 0.0_f32 };
            } else {
                on2[x] = if ok { amp } else { 0.0_f32 };
            }
            ir_acc[x] += if !valid_z {
                0.0_f32
            } else if sat {
                65_535.0_f32
            } else {
                amp
            };
        }
    }
}
