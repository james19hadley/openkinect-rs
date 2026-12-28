//! Unit tests for `tof_cpu` calibration tables, unpacking, SIMD transcendentals, and streaming.

#![forbid(unsafe_code)]

use super::simd_math::{
    fast_exp2_bilateral_x16_exact, simd_fast_atan2_wrap, simd_fast_exp_clamped, simd_fast_ln_pos,
};
use super::stage1::unpack_subframe_row_lut_f32;
use super::tables::{COLUMN_BIT_ADDRS, COLUMN_MASK_11BIT, SATURATED_RAW_MEASUREMENT};
use super::*;
use crate::calibration::P0_TABLES_RESPONSE_SIZE;
use crate::pool::arch_has_fma;
use crate::types::{DEPTH_HEIGHT, DEPTH_WIDTH};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn test_ir_params() -> IrCameraParams {
    IrCameraParams {
        fx: 365.729_3,
        fy: 365.729_3,
        cx: 257.603_8,
        cy: 206.867,
        k1: 0.086_768_14,
        k2: -0.267_656_4,
        k3: 0.101_132_5,
        p1: 0.0,
        p2: 0.0,
    }
}

#[test]
fn lut11to16_endpoints_and_monotonicity() {
    let lut = IrCameraTables::build_lookup_table();
    assert_eq!(lut[0], 0);
    assert_eq!(lut[1], 1);
    assert_eq!(lut[128], 128);
    assert_eq!(lut[256], 256);
    assert_eq!(lut[1023], 16_320);
    assert_eq!(lut[1024], 32_767);
    assert_eq!(lut[1025], -1);
    assert_eq!(lut[2047], -16_320);
}

#[test]
fn distort_undistort_round_trip() {
    let params = IrCameraParams {
        p1: 0.001_2,
        p2: -0.001_5,
        ..test_ir_params()
    };
    for &(xu, yu) in &[(0.0, 0.0), (0.25, -0.15), (-0.4, 0.35), (0.55, 0.45)] {
        let (xd, yd) = IrCameraTables::distort(&params, xu, yu);
        let (rx, ry, ok) = IrCameraTables::undistort(&params, xd, yd);
        assert!(ok);
        assert!((rx - xu).abs() < 1e-12);
        assert!((ry - yu).abs() < 1e-12);
    }
}

#[test]
fn ir_camera_tables_rejects_invalid_params() {
    assert_eq!(
        IrCameraTables::new(IrCameraParams::default()),
        Err(Freenect2Error::InvalidIrCameraParams {
            reason: "focal lengths fx and fy must be non-zero"
        })
    );
    assert_eq!(
        IrCameraTables::new(IrCameraParams {
            fx: f32::NAN,
            ..test_ir_params()
        }),
        Err(Freenect2Error::InvalidIrCameraParams {
            reason: "all parameters must be finite"
        })
    );
}

#[test]
fn processor_negative_errors_and_border_decode() -> TestResult {
    let mut proc = CpuDepthPacketProcessor::uninitialized();
    let packet = vec![0_u8; DEPTH_MIN_PACKET_BYTES];
    let mut ir = vec![0.0_f32; DEPTH_PIXELS];
    let mut depth = vec![0.0_f32; DEPTH_PIXELS];

    assert_eq!(
        proc.process(&packet, &mut ir, &mut depth),
        Err(Freenect2Error::MissingCalibration(
            MissingCalibration::P0Tables
        ))
    );

    let p0_buf = vec![0_u8; P0_TABLES_RESPONSE_SIZE];
    proc.load_p0_tables_from_command_response(&p0_buf)?;
    assert_eq!(
        proc.process(&packet, &mut ir, &mut depth),
        Err(Freenect2Error::MissingCalibration(
            MissingCalibration::XzTables
        ))
    );

    proc.load_ir_camera_params(test_ir_params())?;
    assert_eq!(
        proc.process(&packet[..DEPTH_MIN_PACKET_BYTES - 1], &mut ir, &mut depth),
        Err(Freenect2Error::Protocol(ProtocolError::PacketTooShort {
            min: DEPTH_MIN_PACKET_BYTES,
            actual: DEPTH_MIN_PACKET_BYTES - 1
        }))
    );
    assert_eq!(
        proc.process(&packet, &mut ir[..DEPTH_PIXELS - 1], &mut depth),
        Err(Freenect2Error::InvalidBufferLength {
            expected: DEPTH_PIXELS,
            actual: DEPTH_PIXELS - 1
        })
    );
    assert_eq!(
        proc.process(&packet, &mut ir, &mut depth[..DEPTH_PIXELS - 1]),
        Err(Freenect2Error::InvalidBufferLength {
            expected: DEPTH_PIXELS,
            actual: DEPTH_PIXELS - 1
        })
    );

    let lut = IrCameraTables::build_lookup_table();
    assert_eq!(decode_pixel_measurement(&packet, &lut, 0, 0, 10)?, 0);
    assert_eq!(decode_pixel_measurement(&packet, &lut, 0, 511, 10)?, 0);
    assert_eq!(decode_pixel_measurement(&packet, &lut, 0, 100, 424)?, 0);
    Ok(())
}

#[test]
fn from_tables_and_set_parameters_sync() -> TestResult {
    let ir_params = test_ir_params();
    let tables = IrCameraTables::new(ir_params)?;
    let p0 = P0Tables::from_command_response(&vec![0x11_u8; P0_TABLES_RESPONSE_SIZE])?;
    let mut proc = CpuDepthPacketProcessor::from_tables(
        &tables,
        &p0,
        DepthProcessorConfig {
            min_depth: 0.8,
            max_depth: 3.5,
            enable_bilateral_filter: true,
            enable_edge_aware_filter: false,
        },
    );
    assert_eq!(proc.x_table(), Some(tables.x_table()));
    assert_eq!(proc.z_table(), Some(tables.z_table()));
    assert_eq!(proc.parameters().min_depth.to_bits(), 800.0_f32.to_bits());
    assert_eq!(proc.parameters().max_depth.to_bits(), 3500.0_f32.to_bits());

    let mut custom_params = *proc.parameters();
    custom_params.phase_in_rad = [0.1, 2.2, 4.3];
    custom_params.min_depth = 1200.0;
    custom_params.max_depth = 4000.0;
    proc.set_parameters(custom_params);
    assert!((proc.configuration().min_depth - 1.2).abs() < 1e-6);
    assert!((proc.configuration().max_depth - 4.0).abs() < 1e-6);
    assert!(proc.trig_tables().is_some());
    Ok(())
}

#[test]
fn fused_streaming_handles_all_filter_modes_band_edges_and_saturation() -> TestResult {
    let ir_params = test_ir_params();
    let p0 = P0Tables::allocated();
    let mut lut = IrCameraTables::build_lookup_table();
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = if i < 1024 {
            i16::try_from(i).unwrap_or(0)
        } else {
            -i16::try_from(i - 1024).unwrap_or(0)
        };
    }
    lut[1024] = SATURATED_RAW_MEASUREMENT;

    let freqs = [3.0_f64, 15.0, 2.0];
    let phase_p = [
        0.0_f64,
        2.0 * std::f64::consts::PI / 3.0,
        4.0 * std::f64::consts::PI / 3.0,
    ];
    let mut pkt = vec![0_u8; DEPTH_MIN_PACKET_BYTES];
    for y in 0..DEPTH_HEIGHT {
        // Vary depth across worker band seams and inject saturated pixels on one row.
        let depth_mm = if y < DEPTH_HEIGHT / 2 { 1600.0 } else { 2800.0 };
        let s_val = depth_mm / 625.0;
        for (f, &freq) in freqs.iter().enumerate() {
            let phi_f = ((s_val % freq) / freq) * TWO_PI_F64;
            for (p, &pp) in phase_p.iter().enumerate() {
                let sf = f * 3 + p;
                let sample = (115.0_f64 * (phi_f + pp).cos()).round();
                #[allow(clippy::cast_possible_truncation)]
                let s_i16 = sample as i16;
                let code = if y == 100 && f == 0 && p == 0 {
                    1024_u16 // saturated raw measurement
                } else if s_i16 >= 0 {
                    u16::try_from(s_i16).unwrap_or(0)
                } else {
                    1024_u16 + u16::try_from(-s_i16).unwrap_or(0)
                };
                let row_base = sf * DEPTH_SUBFRAME_BYTES + y * DEPTH_SUBFRAME_ROW_BYTES;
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

    let mut proc = CpuDepthPacketProcessor::new(ir_params, &p0, DepthProcessorConfig::default())?;
    let mut params = *proc.parameters();
    params.ab_multiplier_per_frq = [1.0, 1.0, 1.0];
    proc.set_parameters(params);
    proc.load_lookup_table(&lut)?;

    let mut ir = vec![0.0_f32; DEPTH_PIXELS];
    let mut depth = vec![0.0_f32; DEPTH_PIXELS];
    let mut ir_ref = vec![0.0_f32; DEPTH_PIXELS];
    for (idx, (bilat, edge)) in [(true, true), (true, false), (false, true), (false, false)]
        .into_iter()
        .enumerate()
    {
        proc.set_configuration(DepthProcessorConfig {
            enable_bilateral_filter: bilat,
            enable_edge_aware_filter: edge,
            ..DepthProcessorConfig::default()
        });
        proc.process(&pkt, &mut ir, &mut depth)?;
        assert!(ir.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!(depth.iter().all(|v| v.is_finite() && *v >= 0.0));
        let valid = depth.iter().filter(|&&d| d > 1000.0 && d < 4000.0).count();
        assert!(
            valid > 150_000,
            "expected valid depth count for ({bilat},{edge})"
        );
        // IR output is invariant across bilateral/edge filter settings.
        if idx == 0 {
            ir_ref.copy_from_slice(&ir);
        } else {
            assert_eq!(
                ir, ir_ref,
                "IR must be invariant to filter mode ({bilat},{edge})"
            );
        }
    }
    Ok(())
}

fn f32_ulp_diff(a: f32, b: f32) -> u32 {
    let ab = a.to_bits();
    let bb = b.to_bits();
    if ab == bb || (a.abs().to_bits() == 0 && b.abs().to_bits() == 0) {
        return 0;
    }
    let ord = |u: u32| {
        if (u & 0x8000_0000) != 0 {
            !u
        } else {
            u | 0x8000_0000
        }
    };
    ord(ab).abs_diff(ord(bb))
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn fast_exp2_bilateral_x16_exact_ulp_accuracy() {
    fn check<const USE_FMA: bool>() {
        // Exact edge values including `exp2(0.0) == 1.0` bit-exact and `-125.0` clamp.
        let edge = [
            0.0_f32, -0.0, -0.5, -1.0, -2.0, -7.25, -10.5, -31.75, -64.0, -100.0, -124.5, -125.0,
            -125.5, -200.0, -0.25, -0.125,
        ];
        let edge_out = fast_exp2_bilateral_x16_exact::<USE_FMA>(edge);
        assert_eq!(
            edge_out[0].to_bits(),
            1.0_f32.to_bits(),
            "exp2(0.0) must be bit-exact 1.0 (USE_FMA={USE_FMA})"
        );
        assert_eq!(
            edge_out[1].to_bits(),
            1.0_f32.to_bits(),
            "exp2(-0.0) must be bit-exact 1.0 (USE_FMA={USE_FMA})"
        );
        assert_eq!(
            edge_out[12].to_bits(),
            edge_out[11].to_bits(),
            "inputs below -125.0 must clamp to -125.0"
        );
        assert_eq!(
            edge_out[13].to_bits(),
            edge_out[11].to_bits(),
            "inputs below -125.0 must clamp to -125.0"
        );

        // Sweep 160_000 evenly spaced points across [-125.0, 0.0] against f64::exp2.
        let total = 160_000_usize;
        let mut max_ulp = 0_u32;
        let mut batch = [0.0_f32; 16];
        for base in (0..total).step_by(16) {
            for (lane, slot) in batch.iter_mut().enumerate() {
                let t = (base + lane) as f64 / (total - 1) as f64;
                *slot = (-125.0_f64 * t) as f32;
            }
            let got = fast_exp2_bilateral_x16_exact::<USE_FMA>(batch);
            for lane in 0..16 {
                let exact = f64::from(batch[lane]).exp2() as f32;
                let ulp = f32_ulp_diff(got[lane], exact);
                if ulp > max_ulp {
                    max_ulp = ulp;
                }
            }
        }
        assert!(
            max_ulp <= 1,
            "fast_exp2_bilateral_x16_exact::<{USE_FMA}> max_ulp={max_ulp} > 1"
        );
    }

    check::<false>();
    check::<true>();
}

#[test]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines
)]
fn simd_transcendentals_ulp_accuracy() {
    struct VerifyTranscendentals<const USE_FMA: bool>;

    impl<const USE_FMA: bool> pulp::WithSimd for VerifyTranscendentals<USE_FMA> {
        type Output = ();

        #[inline(always)]
        #[allow(clippy::inline_always)]
        fn with_simd<S: pulp::Simd>(self, simd: S) {
            let lanes = S::F32_LANES;
            let mut xbuf = [0.0_f32; 16];
            let mut ybuf = [0.0_f32; 16];
            let mut obuf = [0.0_f32; 16];

            // 1. simd_fast_exp_clamped: exact 0.0 -> 1.0 and <= 1 ULP across [-87.0, 88.0].
            xbuf[..lanes].fill(0.0_f32);
            let out0 =
                simd_fast_exp_clamped::<S, USE_FMA>(simd, S::as_simd_f32s(&xbuf[..lanes]).0[0]);
            S::as_mut_simd_f32s(&mut obuf[..lanes]).0[0] = out0;
            assert_eq!(
                obuf[0].to_bits(),
                1.0_f32.to_bits(),
                "simd_fast_exp_clamped(0.0) must be bit-exact 1.0"
            );

            let mut max_exp_ulp = 0_u32;
            let exp_n = 32_768_usize;
            for base in (0..exp_n).step_by(lanes) {
                for (i, slot) in xbuf.iter_mut().enumerate().take(lanes) {
                    let t = (base + i) as f64 / (exp_n - 1) as f64;
                    *slot = (-87.0_f64 + 175.0_f64 * t) as f32;
                }
                let res =
                    simd_fast_exp_clamped::<S, USE_FMA>(simd, S::as_simd_f32s(&xbuf[..lanes]).0[0]);
                S::as_mut_simd_f32s(&mut obuf[..lanes]).0[0] = res;
                for i in 0..lanes {
                    let exact = f64::from(xbuf[i]).exp() as f32;
                    max_exp_ulp = max_exp_ulp.max(f32_ulp_diff(obuf[i], exact));
                }
            }
            assert!(
                max_exp_ulp <= 1,
                "simd_fast_exp_clamped::<{USE_FMA}> max_ulp={max_exp_ulp} > 1"
            );

            // 2. simd_fast_ln_pos: <= 2 ULP across [1e-5, 1e6].
            let mut max_ln_ulp = 0_u32;
            let ln_n = 16_384_usize;
            for base in (0..ln_n).step_by(lanes) {
                for (i, slot) in xbuf.iter_mut().enumerate().take(lanes) {
                    let t = (base + i) as f64 / (ln_n - 1) as f64;
                    *slot = (-11.5_f64 + 25.3_f64 * t).exp() as f32;
                }
                let res =
                    simd_fast_ln_pos::<S, USE_FMA>(simd, S::as_simd_f32s(&xbuf[..lanes]).0[0]);
                S::as_mut_simd_f32s(&mut obuf[..lanes]).0[0] = res;
                for i in 0..lanes {
                    let exact = f64::from(xbuf[i]).ln() as f32;
                    max_ln_ulp = max_ln_ulp.max(f32_ulp_diff(obuf[i], exact));
                }
            }
            assert!(
                max_ln_ulp <= 2,
                "simd_fast_ln_pos::<{USE_FMA}> max_ulp={max_ln_ulp} > 2"
            );

            // 3. simd_fast_atan2_wrap: exact axes + C++ wrap semantics + <= 1 ULP (FMA) / <= 2 ULP (non-FMA).
            let edges = [
                (0.0_f32, 0.0_f32),
                (0.0, 1.0),
                (0.0, -1.0),
                (1.0, 0.0),
                (-1.0, 0.0),
                (1.0, 1.0),
                (1.0, -1.0),
                (-1.0, -1.0),
                (-1.0, 1.0),
                (-1e-7, 1.0),
                (1e-7, 1.0),
                (-1e-7, -1.0),
                (1e-7, -1.0),
                (-1e-12, 1.0),
                (0.414_213_57, 1.0),
                (-0.414_213_57, 1.0),
            ];
            for chunk in edges.chunks(lanes) {
                for i in 0..lanes {
                    let (ey, ex) = chunk[i.min(chunk.len() - 1)];
                    ybuf[i] = ey;
                    xbuf[i] = ex;
                }
                let res = simd_fast_atan2_wrap::<S, USE_FMA>(
                    simd,
                    S::as_simd_f32s(&ybuf[..lanes]).0[0],
                    S::as_simd_f32s(&xbuf[..lanes]).0[0],
                );
                S::as_mut_simd_f32s(&mut obuf[..lanes]).0[0] = res;
                for i in 0..chunk.len() {
                    let (ey, ex) = chunk[i];
                    let ref_ph = if ey == 0.0 && ex == 0.0 {
                        0.0_f32
                    } else {
                        let p = f64::from(ey).atan2(f64::from(ex)) as f32;
                        let w = if p < 0.0 {
                            (f64::from(p) + TWO_PI_F64) as f32
                        } else {
                            p
                        };
                        if w >= (TWO_PI_F64 as f32) { 0.0 } else { w }
                    };
                    let ulp = f32_ulp_diff(obuf[i], ref_ph);
                    assert!(
                        ulp <= 1,
                        "atan2 edge ({ey}, {ex}) USE_FMA={USE_FMA}: got {} ref {} ulp={ulp}",
                        obuf[i],
                        ref_ph
                    );
                }
            }

            let mut max_atan_ulp = 0_u32;
            let mut state = 0x9E37_79B9_7F4A_7C15_u64;
            let atan_n = 32_768_usize;
            for _ in (0..atan_n).step_by(lanes) {
                for i in 0..lanes {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    let ang = -std::f64::consts::PI
                        + TWO_PI_F64 * ((state & 0xFFFF_FFFF) as f64 / f64::from(u32::MAX));
                    let rad = (-6.0 + 14.0 * (((state >> 32) & 0xFFFF) as f64 / 65535.0)).exp();
                    xbuf[i] = (rad * ang.cos()) as f32;
                    ybuf[i] = (rad * ang.sin()) as f32;
                }
                let res = simd_fast_atan2_wrap::<S, USE_FMA>(
                    simd,
                    S::as_simd_f32s(&ybuf[..lanes]).0[0],
                    S::as_simd_f32s(&xbuf[..lanes]).0[0],
                );
                S::as_mut_simd_f32s(&mut obuf[..lanes]).0[0] = res;
                for i in 0..lanes {
                    let p = f64::from(ybuf[i]).atan2(f64::from(xbuf[i])) as f32;
                    let w = if p < 0.0 {
                        (f64::from(p) + TWO_PI_F64) as f32
                    } else {
                        p
                    };
                    let ref_ph = if w >= (TWO_PI_F64 as f32) { 0.0 } else { w };
                    max_atan_ulp = max_atan_ulp.max(f32_ulp_diff(obuf[i], ref_ph));
                }
            }
            let limit = if USE_FMA { 1 } else { 2 };
            assert!(
                max_atan_ulp <= limit,
                "simd_fast_atan2_wrap::<{USE_FMA}> max_ulp={max_atan_ulp} > {limit}"
            );
        }
    }

    let arch = pulp::Arch::new();
    arch.dispatch(VerifyTranscendentals::<false>);
    if arch_has_fma(arch) {
        arch.dispatch(VerifyTranscendentals::<true>);
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(v3) = pulp::x86::V3::try_new() {
        pulp::Arch::V3(v3).dispatch(VerifyTranscendentals::<true>);
        pulp::Arch::V3(v3).dispatch(VerifyTranscendentals::<false>);
    }
    pulp::Arch::Scalar.dispatch(VerifyTranscendentals::<false>);
}

#[test]
fn unpack_subframe_row_lut_f32_matches_bit_addresses() {
    let lut11to16 = IrCameraTables::build_lookup_table();
    let lut_f32 = lut11to16.map(f32::from);
    let mut row = [0_u8; DEPTH_SUBFRAME_ROW_BYTES];
    let mut state = 0x1234_5678_9ABC_DEF0_u64;
    for byte in &mut row {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        *byte = (state >> 56) as u8;
    }
    let mut got = [0.0_f32; DEPTH_WIDTH];
    unpack_subframe_row_lut_f32(&row, &lut_f32, &mut got);

    assert_eq!(got[0].to_bits(), lut_f32[0].to_bits());
    assert_eq!(got[DEPTH_WIDTH - 1].to_bits(), lut_f32[0].to_bits());
    for x in 1..=(DEPTH_WIDTH - 2) {
        let addr = COLUMN_BIT_ADDRS[x];
        let word = u32::from_le_bytes([
            row[addr.byte_offset],
            row[addr.byte_offset + 1],
            row[addr.byte_offset + 2],
            row[addr.byte_offset + 3],
        ]);
        let code = ((word >> u32::from(addr.shift)) & COLUMN_MASK_11BIT) as usize;
        assert_eq!(
            got[x].to_bits(),
            lut_f32[code].to_bits(),
            "mismatch at column x={x}"
        );
    }
}
