//! Stage 2: multi-frequency phase dealiasing, confidence clamping, and perspective depth projection.

#![forbid(unsafe_code)]

use super::simd_math::{
    all_edge_ones, simd_abs_f32s, simd_cpp_max, simd_cpp_min, simd_fast_atan2_wrap,
    simd_fast_exp_clamped, simd_fast_ln_pos, simd_floor_small, simd_neg_f32s,
};
use super::tables::{DepthProcessorParams, TWO_PI_F64};
use crate::pool::fma_f64;
use crate::types::DEPTH_WIDTH;

/// Precomputed safe monotonic clamp bounds for Stage 2's dealiasing confidence curve
/// `exp((ln(x) * slope * 0.301030 + offset) * 3.321928)` clamped to `[min_conf, max_conf]`.
#[derive(Clone, Copy)]
pub(super) struct Stage2ConfClamp {
    x_always_max: f32,
    x_always_min: f32,
}

impl Stage2ConfClamp {
    #[inline]
    #[allow(clippy::cast_possible_truncation, clippy::approx_constant)]
    pub(super) fn from_params(params: &DepthProcessorParams) -> Self {
        let slope = params.ab_confidence_slope;
        let offset = params.ab_confidence_offset;
        let min_c = params.min_dealias_confidence;
        let max_c = params.max_dealias_confidence;
        if slope < 0.0_f32
            && min_c > 0.0_f32
            && max_c >= min_c
            && slope.is_finite()
            && offset.is_finite()
            && min_c.is_finite()
            && max_c.is_finite()
        {
            let s = fma_f64::<false>(f64::from(slope * 0.301_030_f32), 3.321_928_f64, 0.0);
            let b = f64::from(offset) * 3.321_928_f64;
            let x_max = (((f64::from(max_c).ln() - b) / s).exp() * 0.995) as f32;
            let x_min = (((f64::from(min_c).ln() - b) / s).exp() * 1.005) as f32;
            if x_max.is_finite() && x_min.is_finite() && x_max > 0.0 && x_min > x_max {
                return Self {
                    x_always_max: x_max,
                    x_always_min: x_min,
                };
            }
        }
        Self {
            x_always_max: f32::NEG_INFINITY,
            x_always_min: f32::INFINITY,
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::approx_constant,
    clippy::excessive_precision,
    clippy::inline_always,
    clippy::too_many_lines,
    clippy::manual_midpoint
)]
#[inline(always)]
pub(super) fn stage2_row_padded<
    S: pulp::Simd,
    const WRITE_GATED: bool,
    const PRECOMPUTED_AMP: bool,
    const USE_FMA: bool,
>(
    simd: S,
    in_planes: [&[f32; DEPTH_WIDTH]; 6],
    in_amps: [&[f32; DEPTH_WIDTH]; 3],
    x_row: &[f32; DEPTH_WIDTH],
    z_row: &[f32; DEPTH_WIDTH],
    edge_row: &[u8; DEPTH_WIDTH],
    params: &DepthProcessorParams,
    conf_clamp: Stage2ConfClamp,
    raw_depth_out: &mut [f32],
    gated_depth_out: &mut [f32],
    ir_sum_out: &mut [f32],
) {
    // 90.0 / 8192.0 = 45 * 2^-12 is exact in IEEE-754 f32 (0 bit differences vs f64 division).
    const X_SCALE_NUM: f32 = 90.0_f32 / 8192.0_f32;
    // Exact hi+lo splits of {3, 15, 2} / (2*pi) and 2*pi for bit-exact f32 FMA scaling.
    const S0_HI: f32 = 0.477_464_824_9_f32;
    const S0_LO: f32 = 4.360_753_536e-9_f32;
    const S1_HI: f32 = 2.387_324_095_f32;
    const S1_LO: f32 = 5.160_609_007e-8_f32;
    const S2_HI: f32 = 0.318_309_873_3_f32;
    const S2_LO: f32 = 1.284_127_649e-8_f32;
    const TWO_PI_HI: f32 = 6.283_185_482_f32;
    const TWO_PI_LO: f32 = -1.748_455_531e-7_f32;

    let lanes = S::F32_LANES;
    let v_zero = simd.splat_f32s(0.0_f32);
    let v_ab_mult = simd.splat_f32s(params.ab_multiplier);
    let v_ind_thr = simd.splat_f32s(params.individual_ab_threshold);
    let v_ab_thr = simd.splat_f32s(params.ab_threshold);
    let slope_positive = 0.0_f32 < params.ab_confidence_slope;

    let n_chunks = DEPTH_WIDTH / lanes;
    let (p0_v, _) = S::as_simd_f32s(in_planes[0]);
    let (p1_v, _) = S::as_simd_f32s(in_planes[1]);
    let (p2_v, _) = S::as_simd_f32s(in_planes[2]);
    let (p3_v, _) = S::as_simd_f32s(in_planes[3]);
    let (p4_v, _) = S::as_simd_f32s(in_planes[4]);
    let (p5_v, _) = S::as_simd_f32s(in_planes[5]);
    let (amp0_v, _) = S::as_simd_f32s(in_amps[0]);
    let (amp1_v, _) = S::as_simd_f32s(in_amps[1]);
    let (amp2_v, _) = S::as_simd_f32s(in_amps[2]);
    let (x_v, _) = S::as_simd_f32s(x_row);
    let (z_v, _) = S::as_simd_f32s(z_row);
    let raw_slice = if WRITE_GATED {
        &mut raw_depth_out[1..=DEPTH_WIDTH]
    } else {
        &mut raw_depth_out[..DEPTH_WIDTH]
    };
    let (raw_v, _) = S::as_mut_simd_f32s(raw_slice);
    let (gated_v, _) = if WRITE_GATED {
        S::as_mut_simd_f32s(&mut gated_depth_out[1..=DEPTH_WIDTH])
    } else {
        (&mut [][..], &mut [][..])
    };
    let (ir_sum_v, _) = if WRITE_GATED {
        S::as_mut_simd_f32s(&mut ir_sum_out[1..=DEPTH_WIDTH])
    } else {
        (&mut [][..], &mut [][..])
    };

    for ci in 0..n_chunks {
        let base = ci * lanes;

        let (a0, a1, a2) = if PRECOMPUTED_AMP {
            (amp0_v[ci], amp1_v[ci], amp2_v[ci])
        } else {
            let va0 = p0_v[ci];
            let vb0 = p1_v[ci];
            let va1 = p2_v[ci];
            let vb1 = p3_v[ci];
            let va2 = p4_v[ci];
            let vb2 = p5_v[ci];
            (
                simd.mul_f32s(
                    simd.sqrt_f32s(simd.add_f32s(simd.mul_f32s(va0, va0), simd.mul_f32s(vb0, vb0))),
                    v_ab_mult,
                ),
                simd.mul_f32s(
                    simd.sqrt_f32s(simd.add_f32s(simd.mul_f32s(va1, va1), simd.mul_f32s(vb1, vb1))),
                    v_ab_mult,
                ),
                simd.mul_f32s(
                    simd.sqrt_f32s(simd.add_f32s(simd.mul_f32s(va2, va2), simd.mul_f32s(vb2, vb2))),
                    v_ab_mult,
                ),
            )
        };

        let asum = simd.add_f32s(simd.add_f32s(a0, a1), a2);
        let ir_min = simd_cpp_min(simd, simd_cpp_min(simd, a0, a1), a2);
        let thr_ok = simd.and_m32s(
            simd.greater_than_or_equal_f32s(ir_min, v_ind_thr),
            simd.greater_than_or_equal_f32s(asum, v_ab_thr),
        );

        if simd.first_true_m32s(thr_ok) >= lanes {
            raw_v[ci] = simd.mul_f32s(z_v[ci], v_zero);
            if WRITE_GATED {
                ir_sum_v[ci] = asum;
                gated_v[ci] = v_zero;
            }
            continue;
        }

        // Compute dealiasing confidence bound before `atan2` so `a0, a1, a2, ir_min, ir_max` die
        // early and do not spill across the 3 trigonometric evaluations on 16-register AVX2.
        let ir_x_in = if slope_positive {
            ir_min
        } else {
            simd_cpp_max(simd, simd_cpp_max(simd, a0, a1), a2)
        };
        let v_min_conf = simd.splat_f32s(params.min_dealias_confidence);
        let v_max_conf = simd.splat_f32s(params.max_dealias_confidence);
        let not_max = simd.or_m32s(
            simd.less_than_f32s(ir_x_in, v_zero),
            simd.greater_than_f32s(ir_x_in, simd.splat_f32s(conf_clamp.x_always_max)),
        );
        let ir_clamped = if simd.first_true_m32s(not_max) >= lanes {
            v_max_conf
        } else if simd
            .first_true_m32s(simd.less_than_f32s(ir_x_in, simd.splat_f32s(conf_clamp.x_always_min)))
            >= lanes
        {
            v_min_conf
        } else {
            let ln_ir = simd_fast_ln_pos::<S, USE_FMA>(simd, ir_x_in);
            let exp_arg = simd.mul_f32s(
                simd.add_f32s(
                    simd.mul_f32s(
                        ln_ir,
                        simd.splat_f32s(params.ab_confidence_slope * 0.301_030_f32),
                    ),
                    simd.splat_f32s(params.ab_confidence_offset),
                ),
                simd.splat_f32s(3.321_928_f32),
            );
            let exp_ir = simd_fast_exp_clamped::<S, USE_FMA>(simd, exp_arg);
            simd_cpp_min(simd, v_max_conf, simd_cpp_max(simd, v_min_conf, exp_ir))
        };
        let ir_clamped_sq = simd.mul_f32s(ir_clamped, ir_clamped);
        if WRITE_GATED {
            ir_sum_v[ci] = asum;
        }

        // Reload each frequency pair from L1 cache right at its `atan2` call to avoid keeping
        // 6 input vectors live in registers across all 3 evaluations.
        let ph0 = simd_fast_atan2_wrap::<S, USE_FMA>(simd, p1_v[ci], p0_v[ci]);
        let ph1 = simd_fast_atan2_wrap::<S, USE_FMA>(simd, p3_v[ci], p2_v[ci]);
        let ph2 = simd_fast_atan2_wrap::<S, USE_FMA>(simd, p5_v[ci], p4_v[ci]);

        let (t0, t1, t2) = if USE_FMA {
            (
                simd.mul_add_e_f32s(
                    ph0,
                    simd.splat_f32s(S0_HI),
                    simd.mul_f32s(ph0, simd.splat_f32s(S0_LO)),
                ),
                simd.mul_add_e_f32s(
                    ph1,
                    simd.splat_f32s(S1_HI),
                    simd.mul_f32s(ph1, simd.splat_f32s(S1_LO)),
                ),
                simd.mul_add_e_f32s(
                    ph2,
                    simd.splat_f32s(S2_HI),
                    simd.mul_f32s(ph2, simd.splat_f32s(S2_LO)),
                ),
            )
        } else {
            let mut p0b = [0.0_f32; 16];
            let mut p1b = [0.0_f32; 16];
            let mut p2b = [0.0_f32; 16];
            S::as_mut_simd_f32s(&mut p0b[..lanes]).0[0] = ph0;
            S::as_mut_simd_f32s(&mut p1b[..lanes]).0[0] = ph1;
            S::as_mut_simd_f32s(&mut p2b[..lanes]).0[0] = ph2;
            for i in 0..lanes {
                p0b[i] = (f64::from(p0b[i]) / TWO_PI_F64 * 3.0) as f32;
                p1b[i] = (f64::from(p1b[i]) / TWO_PI_F64 * 15.0) as f32;
                p2b[i] = (f64::from(p2b[i]) / TWO_PI_F64 * 2.0) as f32;
            }
            (
                S::as_simd_f32s(&p0b[..lanes]).0[0],
                S::as_simd_f32s(&p1b[..lanes]).0[0],
                S::as_simd_f32s(&p2b[..lanes]).0[0],
            )
        };

        let v_half = simd.splat_f32s(0.5_f32);
        let v_two = simd.splat_f32s(2.0_f32);
        let v_third = simd.splat_f32s(0.333_333_f32);

        let t5 = simd.add_f32s(
            simd.mul_f32s(
                simd_floor_small(
                    simd,
                    simd.add_f32s(simd.mul_f32s(simd.sub_f32s(t1, t0), v_third), v_half),
                ),
                simd.splat_f32s(3.0_f32),
            ),
            t0,
        );
        let t3_init = simd.sub_f32s(t5, t2);
        let c1 = simd.greater_than_or_equal_f32s(t3_init, simd_neg_f32s(simd, t3_init));
        let f1 = simd.select_f32s(c1, v_two, simd.splat_f32s(-2.0_f32));
        let f2 = simd.select_f32s(c1, v_half, simd.splat_f32s(-0.5_f32));
        let t3_s = simd.mul_f32s(t3_init, f2);
        let t3 = simd.mul_f32s(simd.sub_f32s(t3_s, simd_floor_small(simd, t3_s)), f1);

        let abs_t3 = simd_abs_f32s(simd, t3);
        let c2 = simd.and_m32s(
            simd.greater_than_f32s(abs_t3, v_half),
            simd.less_than_f32s(abs_t3, simd.splat_f32s(1.5_f32)),
        );
        let v_15 = simd.splat_f32s(15.0_f32);
        let t6_a = simd.select_f32s(c2, simd.add_f32s(t5, v_15), t5);
        let t7_a = simd.select_f32s(c2, simd.add_f32s(t1, v_15), t1);
        let t8_a = simd.mul_f32s(
            simd.add_f32s(
                simd.mul_f32s(
                    simd_floor_small(
                        simd,
                        simd.add_f32s(simd.mul_f32s(simd.sub_f32s(t6_a, t2), v_half), v_half),
                    ),
                    v_two,
                ),
                t2,
            ),
            v_half,
        );

        let t6_b = simd.mul_f32s(t6_a, v_third);
        let t7_b = simd.mul_f32s(t7_a, simd.splat_f32s(0.066_667_f32));
        let t9 = simd.add_f32s(simd.add_f32s(t8_a, t6_b), t7_b);
        let t10 = simd.select_f32s(
            simd.less_than_f32s(t9, v_zero),
            v_zero,
            simd.mul_f32s(t9, v_third),
        );

        let (t6, t7, t8) = if USE_FMA {
            let v_2pi_hi = simd.splat_f32s(TWO_PI_HI);
            let v_2pi_lo = simd.splat_f32s(TWO_PI_LO);
            (
                simd.mul_add_e_f32s(t6_b, v_2pi_hi, simd.mul_f32s(t6_b, v_2pi_lo)),
                simd.mul_add_e_f32s(t7_b, v_2pi_hi, simd.mul_f32s(t7_b, v_2pi_lo)),
                simd.mul_add_e_f32s(t8_a, v_2pi_hi, simd.mul_f32s(t8_a, v_2pi_lo)),
            )
        } else {
            let mut b6 = [0.0_f32; 16];
            let mut b7 = [0.0_f32; 16];
            let mut b8 = [0.0_f32; 16];
            S::as_mut_simd_f32s(&mut b6[..lanes]).0[0] = t6_b;
            S::as_mut_simd_f32s(&mut b7[..lanes]).0[0] = t7_b;
            S::as_mut_simd_f32s(&mut b8[..lanes]).0[0] = t8_a;
            for i in 0..lanes {
                b6[i] = (f64::from(b6[i]) * TWO_PI_F64) as f32;
                b7[i] = (f64::from(b7[i]) * TWO_PI_F64) as f32;
                b8[i] = (f64::from(b8[i]) * TWO_PI_F64) as f32;
            }
            (
                S::as_simd_f32s(&b6[..lanes]).0[0],
                S::as_simd_f32s(&b7[..lanes]).0[0],
                S::as_simd_f32s(&b8[..lanes]).0[0],
            )
        };

        let v_c826 = simd.splat_f32s(0.826_977_f32);
        let v_c110 = simd.splat_f32s(0.110_264_f32);
        let v_c551 = simd.splat_f32s(0.551_318_f32);
        let t8n = simd.sub_f32s(simd.mul_f32s(t7, v_c826), simd.mul_f32s(t8, v_c110));
        let t6n = simd.sub_f32s(simd.mul_f32s(t8, v_c551), simd.mul_f32s(t6, v_c826));
        let t7n = simd.sub_f32s(simd.mul_f32s(t6, v_c110), simd.mul_f32s(t7, v_c551));
        let norm = simd.add_f32s(
            simd.add_f32s(simd.mul_f32s(t8n, t8n), simd.mul_f32s(t6n, t6n)),
            simd.mul_f32s(t7n, t7n),
        );

        let phase_ok = simd.and_m32s(thr_ok, simd.greater_than_or_equal_f32s(ir_clamped_sq, norm));
        let mut phase = simd.select_f32s(phase_ok, t10, v_zero);
        phase = simd.select_f32s(
            simd.greater_than_f32s(phase, v_zero),
            simd.add_f32s(phase, simd.splat_f32s(params.phase_offset)),
            phase,
        );

        let xmult = x_v[ci];
        let zmult = z_v[ci];
        let depth_linear = simd.mul_f32s(zmult, phase);
        let max_depth = simd.mul_f32s(phase, simd.splat_f32s(params.unambiguous_dist * 2.0_f32));
        let cond1 = simd.and_m32s(
            simd.greater_than_f32s(depth_linear, v_zero),
            simd.greater_than_f32s(max_depth, v_zero),
        );
        let x_scale = simd.div_f32s(
            simd.mul_f32s(xmult, simd.splat_f32s(X_SCALE_NUM)),
            simd.mul_f32s(max_depth, max_depth),
        );
        let depth_fit_raw = simd.div_f32s(
            depth_linear,
            simd.add_f32s(
                simd.mul_f32s(simd_neg_f32s(simd, depth_linear), x_scale),
                simd.splat_f32s(1.0_f32),
            ),
        );
        let depth_fit = simd.select_f32s(
            simd.greater_than_f32s(depth_fit_raw, v_zero),
            depth_fit_raw,
            v_zero,
        );
        let raw_out = simd.select_f32s(cond1, depth_fit, depth_linear);
        raw_v[ci] = raw_out;

        if WRITE_GATED {
            let e_src = &edge_row[base..base + lanes];
            if all_edge_ones(e_src) {
                gated_v[ci] = raw_out;
            } else {
                let mut e_u32 = [0_u32; 16];
                for i in 0..lanes {
                    e_u32[i] = u32::from(e_src[i] == 1);
                }
                let e_mask =
                    simd.equal_u32s(S::as_simd_u32s(&e_u32[..lanes]).0[0], simd.splat_u32s(1));
                gated_v[ci] = simd.select_f32s(e_mask, raw_out, v_zero);
            }
        }
    }
}
