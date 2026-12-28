//! Unit tests for `tof_kde` phase unwrapping, fast math helpers, Fourier/spatial parity, and
//! parameter sanitization.

#![forbid(unsafe_code)]

use super::kernel::filter_kde_scalar;
use super::stage2::rank_hypotheses_x8;
use super::tables::{HYP_W1, HYP_W2, HYP_W3, HYPOTHESES_KNM};
use super::*;
use crate::tof_cpu::TWO_PI_F64;
use crate::tof_cpu::simd_math::{EXP2_NEG_CLAMP, fast_atan_octant_poly, fast_exp2_neg_x8};

#[inline(always)]
#[allow(clippy::inline_always)]
fn fast_exp2_neg_x4(y: [f32; 4]) -> [f32; 4] {
    let r = fast_exp2_neg_x8::<false>([y[0], y[1], y[2], y[3], 0.0, 0.0, 0.0, 0.0]);
    [r[0], r[1], r[2], r[3]]
}

/// Branchless 4-lane `atan2(y, x)` wrapped to `[0, 2*pi)` in `f32` (`max error < 3e-7 rad`).
#[inline]
#[allow(clippy::excessive_precision, clippy::needless_bitwise_bool)]
fn fast_atan2_wrap_x4(y: [f32; 4], x: [f32; 4]) -> [f32; 4] {
    const PI: f32 = std::f32::consts::PI;
    const TWO_PI: f32 = 2.0 * std::f32::consts::PI;
    const FRAC_PI_2: f32 = std::f32::consts::FRAC_PI_2;

    let mut out = [0.0_f32; 4];
    for i in 0..4 {
        let fx = x[i];
        let fy = y[i];
        let abs_x = fx.abs();
        let abs_y = fy.abs();
        let mn = if abs_x < abs_y { abs_x } else { abs_y };
        let mx = if abs_x > abs_y { abs_x } else { abs_y };
        let safe_mx = if mx > 0.0 { mx } else { 1.0 };
        let poly = fast_atan_octant_poly::<false>(mn, safe_mx);
        let mut ang = if abs_y > abs_x {
            FRAC_PI_2 - poly
        } else {
            poly
        };
        if fx < 0.0 {
            ang = PI - ang;
        }
        let phase = if fy < 0.0 { TWO_PI - ang } else { ang };
        let zero_or_wrap = (mx == 0.0) | (phase >= TWO_PI);
        out[i] = if zero_or_wrap { 0.0_f32 } else { phase };
    }
    out
}

/// Branchless 4-lane `atan(u)` for `u >= 0` (`max error < 5e-7 rad`).
#[inline(always)]
#[allow(clippy::excessive_precision, clippy::inline_always)]
fn fast_atan_pos_x4(u: [f32; 4]) -> [f32; 4] {
    const FRAC_PI_2: f32 = std::f32::consts::FRAC_PI_2;

    let mut out = [0.0_f32; 4];
    for i in 0..4 {
        let ui = u[i];
        let inv = ui > 1.0_f32;
        let mn = if inv { 1.0_f32 } else { ui };
        let mx = if inv { ui } else { 1.0_f32 };
        let poly = fast_atan_octant_poly::<false>(mn, mx);
        out[i] = if inv { FRAC_PI_2 - poly } else { poly };
    }
    out
}

fn rank_hypotheses_x4<const USE_THREE: bool>(
    t0: [f32; 4],
    t1: [f32; 4],
    t2: [f32; 4],
) -> ([[f32; 4]; 3], [[f32; 4]; 3]) {
    let (ph, err) = rank_hypotheses_x8::<USE_THREE, false>(
        [t0[0], t0[1], t0[2], t0[3], 0.0, 0.0, 0.0, 0.0],
        [t1[0], t1[1], t1[2], t1[3], 0.0, 0.0, 0.0, 0.0],
        [t2[0], t2[1], t2[2], t2[3], 0.0, 0.0, 0.0, 0.0],
    );
    let p4 = |a: [f32; 8]| [a[0], a[1], a[2], a[3]];
    (
        [p4(ph[0]), p4(ph[1]), p4(ph[2])],
        [p4(err[0]), p4(err[1]), p4(err[2])],
    )
}

#[test]
fn kde_defaults_and_tables_work_without_alloc_after_init() -> Result<(), Freenect2Error> {
    let mut proc = KdeDepthPacketProcessor::uninitialized();
    let ir = vec![0.0_f32; DEPTH_PIXELS];
    let depth = vec![0.0_f32; DEPTH_PIXELS];
    let mut ir_mut = ir;
    let mut depth_mut = depth;
    assert!(matches!(
        proc.process(&[0_u8; 32], &mut ir_mut, &mut depth_mut),
        Err(Freenect2Error::MissingCalibration(_))
    ));

    let cam = IrCameraParams {
        fx: 365.0,
        fy: 365.0,
        cx: 255.5,
        cy: 211.5,
        k1: 0.0,
        k2: 0.0,
        k3: 0.0,
        p1: 0.0,
        p2: 0.0,
    };
    let p0 = P0Tables::allocated();
    let mut kde = KdeDepthPacketProcessor::new(
        cam,
        &p0,
        DepthProcessorConfig {
            min_depth: 0.5,
            max_depth: 8.5,
            enable_bilateral_filter: true,
            enable_edge_aware_filter: true,
        },
    )?;
    kde.set_kde_parameters(KdeParams {
        num_hypotheses: 3,
        ..KdeParams::default()
    });
    assert_eq!(kde.kde_parameters().num_hypotheses, 3);
    let pkt = vec![0_u8; crate::DEPTH_MIN_PACKET_BYTES];
    kde.process(&pkt, &mut ir_mut, &mut depth_mut)?;
    assert!(depth_mut.iter().all(|&d| d == 0.0));
    Ok(())
}

#[test]
fn kde_unwraps_beyond_4500mm_on_synthetic_tof() -> Result<(), Freenect2Error> {
    // Construct uniform synthetic ToF subframes corresponding to ~6200 mm (> 4.5 m).
    let (pkt, lut) = build_uniform_tof_packet(6200.0, 80.0);

    let cam = IrCameraParams {
        fx: 365.0,
        fy: 365.0,
        cx: 255.5,
        cy: 211.5,
        k1: 0.0,
        k2: 0.0,
        k3: 0.0,
        p1: 0.0,
        p2: 0.0,
    };
    let p0 = P0Tables::allocated();
    let mut ir_out = vec![0.0_f32; DEPTH_PIXELS];
    let mut depth_out = vec![0.0_f32; DEPTH_PIXELS];
    for (bilateral, edge_aware, n_hyp) in
        [(false, false, 2_u8), (true, true, 2_u8), (true, true, 3_u8)]
    {
        let mut kde = KdeDepthPacketProcessor::new(
            cam,
            &p0,
            DepthProcessorConfig {
                min_depth: 0.5,
                max_depth: 8.5,
                enable_bilateral_filter: bilateral,
                enable_edge_aware_filter: edge_aware,
            },
        )?;
        let mut params = *kde.parameters();
        params.ab_multiplier_per_frq = [1.0, 1.0, 1.0];
        kde.set_parameters(params);
        kde.set_kde_parameters(KdeParams {
            num_hypotheses: n_hyp,
            ..KdeParams::default()
        });
        kde.load_lookup_table(&lut)?;

        kde.process(&pkt, &mut ir_out, &mut depth_out)?;
        let center_d = depth_out[(DEPTH_HEIGHT / 2) * DEPTH_WIDTH + (DEPTH_WIDTH / 2)];
        assert!(
            (center_d - 6200.0).abs() < 25.0,
            "expected ~6200 mm KDE depth > 4.5 m (bilat={bilateral}, hyp={n_hyp}), got {center_d}"
        );
    }
    Ok(())
}

#[test]
fn fast_math_helpers_match_std_within_tolerance() {
    for base in -26..=0 {
        #[allow(clippy::cast_precision_loss)]
        let ys = [
            base as f32,
            base as f32 + 0.17,
            base as f32 + 0.53,
            (base as f32 + 0.89).min(0.0),
        ];
        let approx = fast_exp2_neg_x4(ys);
        for (&y, &a) in ys.iter().zip(&approx) {
            let exact = 2.0_f32.powf(y);
            if y >= EXP2_NEG_CLAMP {
                let rel = (a - exact).abs() / exact.max(1e-30);
                assert!(
                    rel < 5.0e-6,
                    "fast_exp2_neg_x4({y}): approx={a}, exact={exact}, rel={rel}"
                );
            } else {
                assert!(
                    (0.0..=1.0e-7).contains(&a),
                    "fast_exp2_neg_x4({y}) clamp failed: {a}"
                );
            }
        }
    }

    let xs = [1.0_f32, -1.0, -0.35, 0.0];
    let ys = [0.25_f32, 2.5, -0.8, 0.0];
    let angs = fast_atan2_wrap_x4(ys, xs);
    for i in 0..4 {
        let mut exact = ys[i].atan2(xs[i]);
        if exact < 0.0 {
            exact += 2.0 * std::f32::consts::PI;
        }
        if exact >= 2.0 * std::f32::consts::PI {
            exact = 0.0;
        }
        let diff = (angs[i] - exact).abs();
        assert!(
            diff < 2.0e-6,
            "fast_atan2_wrap_x4({}, {}): approx={}, exact={}, diff={diff}",
            ys[i],
            xs[i],
            angs[i],
            exact
        );
    }

    let us = [0.0_f32, 0.2, 1.0, 42.5];
    let atans = fast_atan_pos_x4(us);
    for (&u, &a) in us.iter().zip(&atans) {
        let exact = u.atan();
        assert!(
            (a - exact).abs() < 2.0e-6,
            "fast_atan_pos_x4({u}): approx={a}, exact={exact}"
        );
    }

    let t0 = [0.4_f32, 1.7, 2.6, 0.9];
    let t1 = [1.2_f32, 8.3, 12.1, 4.4];
    let t2 = [0.8_f32, 1.1, 1.9, 0.3];
    let (ph2, err2) = rank_hypotheses_x4::<false>(t0, t1, t2);
    let (ph3, err3) = rank_hypotheses_x4::<true>(t0, t1, t2);
    for lane in 0..4 {
        let mut scored: Vec<(f32, f32)> = HYPOTHESES_KNM
            .iter()
            .map(|&(k, n, m)| {
                let e1 = 3.0 * n + t0[lane] - 15.0 * k - t1[lane];
                let e2 = 3.0 * n + t0[lane] - 2.0 * m - t2[lane];
                let e3 = 15.0 * k + t1[lane] - 2.0 * m - t2[lane];
                let err = HYP_W1 * e1 * e1 + HYP_W2 * e2 * e2 + HYP_W3 * e3 * e3;
                let ph = (t0[lane] / 3.0 + n + t1[lane] / 15.0 + k + t2[lane] * 0.5 + m) / 3.0;
                (err, ph)
            })
            .collect();
        scored.sort_by(|a, b| a.0.total_cmp(&b.0));
        for h in 0..2 {
            assert!(
                (err2[h][lane] - scored[h].0).abs() < 1e-4,
                "2-hyp err mismatch lane={lane} h={h}: got {}, expected {}",
                err2[h][lane],
                scored[h].0
            );
            assert!((ph2[h][lane] - scored[h].1).abs() < 1e-5);
        }
        for h in 0..3 {
            assert!(
                (err3[h][lane] - scored[h].0).abs() < 1e-4,
                "3-hyp err mismatch lane={lane} h={h}: got {}, expected {}",
                err3[h][lane],
                scored[h].0
            );
            assert!((ph3[h][lane] - scored[h].1).abs() < 1e-5);
        }
    }
}

#[test]
fn set_kde_parameters_sanitizes_invalid_and_extreme_values() -> Result<(), Freenect2Error> {
    let mut proc = KdeDepthPacketProcessor::uninitialized();
    proc.set_kde_parameters(KdeParams {
        kde_sigma_sqr: f32::NAN,
        unwrapping_likelihood_scale: -5.0,
        phase_confidence_scale: 0.0,
        kde_threshold: f32::INFINITY,
        kde_neighborhood_size: 0,
        num_hypotheses: 99,
    });
    let p = proc.kde_parameters();
    let def = KdeParams::default();
    assert!((p.kde_sigma_sqr - def.kde_sigma_sqr).abs() < 1e-9);
    assert!((p.unwrapping_likelihood_scale - def.unwrapping_likelihood_scale).abs() < 1e-9);
    assert!((p.phase_confidence_scale - def.phase_confidence_scale).abs() < 1e-9);
    assert!((p.kde_threshold - def.kde_threshold).abs() < 1e-9);
    assert_eq!(p.kde_neighborhood_size, 1);
    assert_eq!(p.num_hypotheses, 3);

    proc.set_kde_parameters(KdeParams {
        kde_neighborhood_size: 128,
        num_hypotheses: 1,
        ..def
    });
    assert_eq!(proc.kde_parameters().kde_neighborhood_size, 16);
    assert_eq!(proc.kde_parameters().num_hypotheses, 2);

    let cam = IrCameraParams {
        fx: 365.0,
        fy: 365.0,
        cx: 255.5,
        cy: 211.5,
        k1: 0.0,
        k2: 0.0,
        k3: 0.0,
        p1: 0.0,
        p2: 0.0,
    };
    let p0 = P0Tables::allocated();
    let mut kde = KdeDepthPacketProcessor::new(cam, &p0, DepthProcessorConfig::default())?;
    kde.set_kde_parameters(KdeParams {
        kde_neighborhood_size: 1,
        num_hypotheses: 3,
        ..def
    });
    let pkt = vec![0_u8; crate::DEPTH_MIN_PACKET_BYTES];
    let mut ir = vec![0.0_f32; DEPTH_PIXELS];
    let mut depth = vec![0.0_f32; DEPTH_PIXELS];
    kde.process(&pkt, &mut ir, &mut depth)?;
    assert!(depth.iter().all(|v| v.is_finite()));
    Ok(())
}

fn build_uniform_tof_packet(target_depth_mm: f64, amplitude: f64) -> (Vec<u8>, Vec<i16>) {
    let mut lut = vec![0_i16; crate::DEPTH_LUT_SIZE];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = if i < 1024 {
            i16::try_from(i).unwrap_or(0)
        } else {
            -i16::try_from(i - 1024).unwrap_or(0)
        };
    }
    // In Kinect v2 KDE phase unwrapping: S = phase_total * (1/3 + 1/15 + 1/2) / 3 = depth / 625.0,
    // and each frequency's wrapped phase is phi_f = ((S mod f) / f) * 2*pi for f in [3, 15, 2].
    let s_val = target_depth_mm / 625.0;
    let freqs = [3.0_f64, 15.0, 2.0];
    let phase_p = [
        0.0_f64,
        2.0 * std::f64::consts::PI / 3.0,
        4.0 * std::f64::consts::PI / 3.0,
    ];
    let mut pkt = vec![0_u8; crate::DEPTH_MIN_PACKET_BYTES];
    for (f, &freq) in freqs.iter().enumerate() {
        let phi_f = ((s_val % freq) / freq) * TWO_PI_F64;
        for (p, &pp) in phase_p.iter().enumerate() {
            let sf = f * 3 + p;
            let sample = (amplitude * (phi_f + pp).cos()).round();
            #[allow(clippy::cast_possible_truncation)]
            let s_i16 = sample as i16;
            let code = if s_i16 >= 0 {
                u16::try_from(s_i16).unwrap_or(0)
            } else {
                1024_u16 + u16::try_from(-s_i16).unwrap_or(0)
            };
            for y in 0..DEPTH_HEIGHT {
                let row_base =
                    sf * crate::DEPTH_SUBFRAME_BYTES + y * crate::DEPTH_SUBFRAME_ROW_BYTES;
                for x in 1..(DEPTH_WIDTH - 1) {
                    let col_perm = (x >> 2) + ((x & 3) << 7);
                    let bit_pos = col_perm * 11;
                    let byte_off = row_base + (bit_pos >> 3);
                    let bit_shift = bit_pos & 7;
                    let cur = u32::from(pkt[byte_off])
                        | (u32::from(pkt[byte_off + 1]) << 8)
                        | (u32::from(*pkt.get(byte_off + 2).unwrap_or(&0)) << 16);
                    let val = cur | (u32::from(code & 0x7FF) << bit_shift);
                    let le = val.to_le_bytes();
                    pkt[byte_off] = le[0];
                    pkt[byte_off + 1] = le[1];
                    if let Some(b2) = pkt.get_mut(byte_off + 2) {
                        *b2 = le[2];
                    }
                }
            }
        }
    }
    (pkt, lut)
}

#[test]
fn kde_matches_cpu_below_4500mm_on_synthetic_tof() -> Result<(), Freenect2Error> {
    let (pkt, lut) = build_uniform_tof_packet(2100.0, 120.0);

    let cam = IrCameraParams {
        fx: 365.0,
        fy: 365.0,
        cx: 255.5,
        cy: 211.5,
        k1: 0.0,
        k2: 0.0,
        k3: 0.0,
        p1: 0.0,
        p2: 0.0,
    };
    let p0 = P0Tables::allocated();
    let cfg = DepthProcessorConfig {
        min_depth: 0.5,
        max_depth: 4.5,
        enable_bilateral_filter: true,
        enable_edge_aware_filter: true,
    };
    let mut cpu = CpuDepthPacketProcessor::new(cam, &p0, cfg)?;
    let mut cpu_params = *cpu.parameters();
    cpu_params.ab_multiplier_per_frq = [1.0, 1.0, 1.0];
    cpu.set_parameters(cpu_params);
    cpu.load_lookup_table(&lut)?;

    let mut ir_cpu = vec![0.0_f32; DEPTH_PIXELS];
    let mut depth_cpu = vec![0.0_f32; DEPTH_PIXELS];
    cpu.process(&pkt, &mut ir_cpu, &mut depth_cpu)?;

    let mut ir_kde = vec![0.0_f32; DEPTH_PIXELS];
    let mut depth_kde = vec![0.0_f32; DEPTH_PIXELS];
    for n_hyp in [2_u8, 3_u8] {
        let mut kde = KdeDepthPacketProcessor::new(cam, &p0, cfg)?;
        kde.set_parameters(cpu_params);
        kde.set_kde_parameters(KdeParams {
            num_hypotheses: n_hyp,
            ..KdeParams::default()
        });
        kde.load_lookup_table(&lut)?;
        kde.process(&pkt, &mut ir_kde, &mut depth_kde)?;

        let mut max_err = 0.0_f32;
        let mut checked = 0_usize;
        for y in 16..(DEPTH_HEIGHT - 16) {
            for x in 16..(DEPTH_WIDTH - 16) {
                let idx = y * DEPTH_WIDTH + x;
                let c = depth_cpu[idx];
                let k = depth_kde[idx];
                assert!(
                    c > 1500.0 && k > 1500.0,
                    "expected valid depth at ({x},{y})"
                );
                max_err = max_err.max((k - c).abs());
                checked += 1;
            }
        }
        assert!(checked > 100_000);
        assert!(
            max_err <= 1.0e-2,
            "KDE ({n_hyp} hyp) diverged from CPU on uniform <4.5m ToF: max_err={max_err}"
        );
    }
    Ok(())
}

// Helper computing exact `sum_gauss` from stored `confs` for scalar parity tests
// (since the Fourier fast path computes `sum_gauss` inline as `A_0` without populating
// `sum_gauss_h`).
#[allow(clippy::too_many_arguments)]
fn exact_sum_gauss(
    confs: [&[f32]; 3],
    gauss_kernel: &[f32],
    y: usize,
    x: usize,
    from_y: isize,
    to_y: isize,
    from_x: isize,
    to_x: isize,
    radius: usize,
    nh: usize,
) -> f32 {
    let oy_i = isize::try_from(y).unwrap_or(0);
    let x_i = isize::try_from(x).unwrap_or(0);
    let r_i = isize::try_from(radius).unwrap_or(5);
    let mut sg = 0.0_f32;
    for dy in from_y..=to_y {
        let ny = usize::try_from(oy_i + dy).unwrap_or(0);
        let gy = gauss_kernel[usize::try_from(dy + r_i).unwrap_or(0)];
        for dx in from_x..=to_x {
            let nx = usize::try_from(x_i + dx).unwrap_or(0);
            let g = gy * gauss_kernel[usize::try_from(dx + r_i).unwrap_or(0)];
            let idx = ny * DEPTH_WIDTH + nx;
            for conf_h in confs.iter().take(nh) {
                sg += g * conf_h[idx];
            }
        }
    }
    sg
}

#[test]
#[allow(clippy::too_many_lines)]
fn kde_simd_pruning_matches_scalar_reference_on_step_and_deep_scenes() -> Result<(), Freenect2Error>
{
    // Exercise both `<4.5 m` and `>4.5 m` (second-hypothesis) regimes plus a sharp step edge
    // so Fourier-separable KDE, range guards, and 8-wide spatial fallback all run and match.
    let (mut pkt, lut) = build_uniform_tof_packet(2100.0, 120.0);
    let (pkt_deep, _) = build_uniform_tof_packet(6200.0, 120.0);
    // Copy bottom half of every subframe from the 6.2 m scene to create a sharp 4.1 m step.
    for sf in 0..9 {
        let sf_off = sf * crate::DEPTH_SUBFRAME_BYTES;
        let mid = (DEPTH_HEIGHT / 2) * crate::DEPTH_SUBFRAME_ROW_BYTES;
        let end = DEPTH_HEIGHT * crate::DEPTH_SUBFRAME_ROW_BYTES;
        pkt[sf_off + mid..sf_off + end].copy_from_slice(&pkt_deep[sf_off + mid..sf_off + end]);
    }

    let cam = IrCameraParams {
        fx: 365.0,
        fy: 365.0,
        cx: 255.5,
        cy: 211.5,
        k1: 0.0,
        k2: 0.0,
        k3: 0.0,
        p1: 0.0,
        p2: 0.0,
    };
    let p0 = P0Tables::allocated();
    let cfg = DepthProcessorConfig {
        min_depth: 0.5,
        max_depth: 8.5,
        enable_bilateral_filter: true,
        enable_edge_aware_filter: true,
    };
    for (n_hyp, sigma_sqr) in [
        (2_u8, 0.023_928_223_f32),
        (3_u8, 0.023_928_223_f32),
        (2_u8, 0.002_f32),
    ] {
        // `sigma_sqr = 0.002` forces `K > 32` so the 8-wide spatial fallback path is also verified.
        let mut kde = KdeDepthPacketProcessor::new(cam, &p0, cfg)?;
        let mut p = *kde.parameters();
        p.ab_multiplier_per_frq = [1.0, 1.0, 1.0];
        kde.set_parameters(p);
        kde.set_kde_parameters(KdeParams {
            kde_sigma_sqr: sigma_sqr,
            num_hypotheses: n_hyp,
            ..KdeParams::default()
        });
        kde.load_lookup_table(&lut)?;

        let mut ir = vec![0.0_f32; DEPTH_PIXELS];
        let mut depth = vec![0.0_f32; DEPTH_PIXELS];
        kde.process(&pkt, &mut ir, &mut depth)?;
        assert!(depth.iter().all(|v| v.is_finite()));

        let phase_refs = [&kde.phases[0][..], &kde.phases[1][..], &kde.phases[2][..]];
        let conf_refs = [&kde.confs[0][..], &kde.confs[1][..], &kde.confs[2][..]];
        let (x_table, z_table) = kde.cpu_front.kde_xz_tables();
        let radius = kde.kde_params.kde_neighborhood_size;
        let r_i = isize::try_from(radius).unwrap_or(5);
        let inv_2sigma2 = -0.5_f32 / kde.kde_params.kde_sigma_sqr;
        let nh = usize::from(n_hyp);
        for y in [1_usize, 32, 210, 211, 212, 213, 380, 422] {
            let oy_i = isize::try_from(y).unwrap_or(0);
            let from_y = if y > radius { -r_i } else { -oy_i + 1 };
            let to_y = if y + radius < 423 { r_i } else { 423 - oy_i };
            let xz_off = (DEPTH_HEIGHT - 1 - y) * DEPTH_WIDTH;
            for x in (1..511).step_by(7) {
                let x_i = isize::try_from(x).unwrap_or(1);
                let from_x = if x > radius { -r_i } else { -x_i + 1 };
                let to_x = if x < 510 - radius { r_i } else { 510 - x_i };
                let idx = y * DEPTH_WIDTH + x;
                let sg = exact_sum_gauss(
                    conf_refs,
                    &kde.gauss_kernel,
                    y,
                    x,
                    from_y,
                    to_y,
                    from_x,
                    to_x,
                    radius,
                    nh,
                );
                let scalar_ref = filter_kde_scalar(
                    y,
                    x,
                    from_y,
                    to_y,
                    from_x,
                    to_x,
                    radius,
                    phase_refs,
                    conf_refs,
                    &kde.gauss_kernel,
                    inv_2sigma2,
                    nh,
                    sg,
                    x_table[xz_off + x],
                    z_table[xz_off + x],
                    kde.parameters(),
                    kde.kde_params.kde_threshold,
                );
                assert!(
                    (depth[idx] - scalar_ref).abs() <= 1e-4,
                    "KDE vs scalar mismatch (n_hyp={n_hyp}, sigma2={sigma_sqr}) at ({x},{y}): got={} scalar={}",
                    depth[idx],
                    scalar_ref
                );
            }
        }
    }
    Ok(())
}

#[test]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines
)]
fn kde_noisy_slanted_scene_matches_scalar_reference_within_1e4() -> Result<(), Freenect2Error> {
    // Realistic noisy slanted multi-range scene spanning 0.9 m .. 7.8 m with competing
    // hypotheses, out-of-range phase candidates, and per-pixel noise (defeating flat-band
    // branch-and-bound shortcuts).
    let mut lut = vec![0_i16; crate::DEPTH_LUT_SIZE];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = if i < 1024 {
            i16::try_from(i).unwrap_or(0)
        } else {
            -i16::try_from(i - 1024).unwrap_or(0)
        };
    }
    let freqs = [3.0_f64, 15.0, 2.0];
    let phase_p = [
        0.0_f64,
        2.0 * std::f64::consts::PI / 3.0,
        4.0 * std::f64::consts::PI / 3.0,
    ];
    let mut pkt = vec![0_u8; crate::DEPTH_MIN_PACKET_BYTES];
    let mut rng: u64 = 0x5EED_CAFE_1234_5678;
    let mut next_noise = || -> f64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        // Signed pseudo-noise in [-8.0, 8.0]
        ((rng & 0xFFFF) as f64 / 32_768.0 - 1.0) * 8.0
    };

    for y in 0..DEPTH_HEIGHT {
        for x in 1..(DEPTH_WIDTH - 1) {
            // Continuous diagonal ramp (900..5200 mm) plus a deep 6400..7800 mm quadrant and
            // a sharp foreground step box at 1400 mm.
            let base_depth = if (160..320).contains(&x) && (120..260).contains(&y) {
                1400.0 + (x - 160) as f64 * 2.5
            } else if y > 280 && x > 256 {
                6400.0 + (y - 280) as f64 * 9.5
            } else {
                900.0 + (x as f64) * 5.2 + (y as f64) * 3.8
            };
            let s_val = base_depth / 625.0;
            let amp = if (x + y) % 19 == 0 { 28.0 } else { 95.0 };
            for (f, &freq) in freqs.iter().enumerate() {
                let phi_f = ((s_val % freq) / freq) * TWO_PI_F64;
                for (p, &pp) in phase_p.iter().enumerate() {
                    let sf = f * 3 + p;
                    let sample = (amp * (phi_f + pp).cos() + next_noise()).round();
                    let s_i16 = (sample as i16).clamp(-1023, 1023);
                    let code = if s_i16 >= 0 {
                        u16::try_from(s_i16).unwrap_or(0)
                    } else {
                        1024_u16 + u16::try_from(-s_i16).unwrap_or(0)
                    };
                    let row_base =
                        sf * crate::DEPTH_SUBFRAME_BYTES + y * crate::DEPTH_SUBFRAME_ROW_BYTES;
                    let col_perm = (x >> 2) + ((x & 3) << 7);
                    let bit_pos = col_perm * 11;
                    let byte_off = row_base + (bit_pos >> 3);
                    let bit_shift = bit_pos & 7;
                    let cur = u32::from(pkt[byte_off])
                        | (u32::from(pkt[byte_off + 1]) << 8)
                        | (u32::from(*pkt.get(byte_off + 2).unwrap_or(&0)) << 16);
                    let val = cur | (u32::from(code & 0x7FF) << bit_shift);
                    let le = val.to_le_bytes();
                    pkt[byte_off] = le[0];
                    pkt[byte_off + 1] = le[1];
                    if let Some(b2) = pkt.get_mut(byte_off + 2) {
                        *b2 = le[2];
                    }
                }
            }
        }
    }

    let cam = IrCameraParams {
        fx: 365.456,
        fy: 365.456,
        cx: 254.878,
        cy: 205.395,
        k1: 0.090_547_4,
        k2: -0.268_19,
        k3: 0.095_086_2,
        p1: 0.0,
        p2: 0.0,
    };
    let p0 = P0Tables::allocated();
    for (max_m, n_hyp) in [(4.5_f32, 2_u8), (8.5_f32, 2_u8), (8.5_f32, 3_u8)] {
        let mut kde = KdeDepthPacketProcessor::new(
            cam,
            &p0,
            DepthProcessorConfig {
                min_depth: 0.5,
                max_depth: max_m,
                enable_bilateral_filter: true,
                enable_edge_aware_filter: true,
            },
        )?;
        let mut p = *kde.parameters();
        p.ab_multiplier_per_frq = [1.0, 1.0, 1.0];
        kde.set_parameters(p);
        kde.set_kde_parameters(KdeParams {
            num_hypotheses: n_hyp,
            ..KdeParams::default()
        });
        kde.load_lookup_table(&lut)?;

        let mut ir = vec![0.0_f32; DEPTH_PIXELS];
        let mut depth = vec![0.0_f32; DEPTH_PIXELS];
        kde.process(&pkt, &mut ir, &mut depth)?;

        let phase_refs = [&kde.phases[0][..], &kde.phases[1][..], &kde.phases[2][..]];
        let conf_refs = [&kde.confs[0][..], &kde.confs[1][..], &kde.confs[2][..]];
        let (x_table, z_table) = kde.cpu_front.kde_xz_tables();
        let radius = kde.kde_params.kde_neighborhood_size;
        let r_i = isize::try_from(radius).unwrap_or(5);
        let inv_2sigma2 = -0.5_f32 / kde.kde_params.kde_sigma_sqr;
        let nh = usize::from(n_hyp);

        let mut max_err = 0.0_f32;
        let mut checked = 0_usize;
        for y in (1..DEPTH_HEIGHT - 1).step_by(11) {
            let oy_i = isize::try_from(y).unwrap_or(0);
            let from_y = if y > radius { -r_i } else { -oy_i + 1 };
            let to_y = if y + radius < 423 { r_i } else { 423 - oy_i };
            let xz_off = (DEPTH_HEIGHT - 1 - y) * DEPTH_WIDTH;
            for x in (1..DEPTH_WIDTH - 1).step_by(9) {
                let x_i = isize::try_from(x).unwrap_or(1);
                let from_x = if x > radius { -r_i } else { -x_i + 1 };
                let to_x = if x < 510 - radius { r_i } else { 510 - x_i };
                let idx = y * DEPTH_WIDTH + x;
                let sg = exact_sum_gauss(
                    conf_refs,
                    &kde.gauss_kernel,
                    y,
                    x,
                    from_y,
                    to_y,
                    from_x,
                    to_x,
                    radius,
                    nh,
                );
                let scalar_ref = filter_kde_scalar(
                    y,
                    x,
                    from_y,
                    to_y,
                    from_x,
                    to_x,
                    radius,
                    phase_refs,
                    conf_refs,
                    &kde.gauss_kernel,
                    inv_2sigma2,
                    nh,
                    sg,
                    x_table[xz_off + x],
                    z_table[xz_off + x],
                    kde.parameters(),
                    kde.kde_params.kde_threshold,
                );
                let err = (depth[idx] - scalar_ref).abs();
                if err > max_err {
                    max_err = err;
                }
                checked += 1;
            }
        }
        assert!(checked > 1500);
        assert!(
            max_err <= 1e-4,
            "noisy slanted KDE parity failed (max_m={max_m}, n_hyp={n_hyp}): max_err={max_err}"
        );
    }
    Ok(())
}
