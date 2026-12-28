#![forbid(unsafe_code)]

use crate::calibration::{P0_TABLES_RESPONSE_SIZE, P0Tables};
use crate::error::{Freenect2Error, MissingCalibration, ProtocolError};
use crate::tof_cpu::{
    CpuDepthPacketProcessor, DEPTH_LUT_SIZE, DEPTH_MIN_PACKET_BYTES, DepthProcessorConfig,
    IrCameraTables,
};
use crate::types::{DEPTH_HEIGHT, DEPTH_PIXELS, DEPTH_WIDTH, IrCameraParams};

use super::{WgpuDepthPacketProcessor, lock_gpu_test};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn gpu_or_skip<T>(
    test_name: &str,
    res: Result<T, Freenect2Error>,
) -> Result<Option<T>, Box<dyn std::error::Error>> {
    match res {
        Ok(v) => Ok(Some(v)),
        Err(Freenect2Error::GpuAdapterUnavailable(reason)) => {
            if std::env::var("OPENKINECT_REQUIRE_GPU").as_deref() == Ok("1") {
                Err(format!(
                    "GPU adapter required (OPENKINECT_REQUIRE_GPU=1) for {test_name}: {reason}"
                )
                .into())
            } else {
                eprintln!("SKIP {test_name}: no wgpu adapter available ({reason})");
                Ok(None)
            }
        }
        Err(err) => Err(err.into()),
    }
}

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
fn wgpu_negative_errors_and_basic_smoke() -> TestResult {
    let _gpu_lock = lock_gpu_test();
    let Some(mut proc) = gpu_or_skip(
        "wgpu_negative_errors_and_basic_smoke",
        WgpuDepthPacketProcessor::uninitialized(),
    )?
    else {
        return Ok(());
    };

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
            actual: DEPTH_MIN_PACKET_BYTES - 1,
        }))
    );
    assert_eq!(
        proc.process(&packet, &mut ir[..DEPTH_PIXELS - 1], &mut depth),
        Err(Freenect2Error::InvalidBufferLength {
            expected: DEPTH_PIXELS,
            actual: DEPTH_PIXELS - 1,
        })
    );
    assert_eq!(
        proc.process(&packet, &mut ir, &mut depth[..DEPTH_PIXELS - 1]),
        Err(Freenect2Error::InvalidBufferLength {
            expected: DEPTH_PIXELS,
            actual: DEPTH_PIXELS - 1,
        })
    );

    proc.process(&packet, &mut ir, &mut depth)?;
    let mut cpu = CpuDepthPacketProcessor::uninitialized();
    cpu.load_p0_tables_from_command_response(&p0_buf)?;
    cpu.load_ir_camera_params(test_ir_params())?;
    let mut cpu_ir = vec![0.0_f32; DEPTH_PIXELS];
    let mut cpu_depth = vec![0.0_f32; DEPTH_PIXELS];
    cpu.process(&packet, &mut cpu_ir, &mut cpu_depth)?;

    for ((&gi, &ci), (&gd, &cd)) in ir
        .iter()
        .zip(cpu_ir.iter())
        .zip(depth.iter().zip(cpu_depth.iter()))
    {
        assert!((gi - ci).abs() <= 1e-5, "ir mismatch: gpu={gi} cpu={ci}");
        assert!((gd - cd).abs() <= 1e-5, "depth mismatch: gpu={gd} cpu={cd}");
    }
    Ok(())
}

#[test]
fn from_tables_xz_lut_and_set_parameters_sync() -> TestResult {
    let _gpu_lock = lock_gpu_test();
    let ir_params = test_ir_params();
    let tables = IrCameraTables::new(ir_params)?;
    let p0 = P0Tables::from_command_response(&vec![0x11_u8; P0_TABLES_RESPONSE_SIZE])?;
    let Some(mut proc) = gpu_or_skip(
        "from_tables_xz_lut_and_set_parameters_sync",
        WgpuDepthPacketProcessor::from_tables(
            &tables,
            &p0,
            DepthProcessorConfig {
                min_depth: 0.8,
                max_depth: 3.5,
                enable_bilateral_filter: true,
                enable_edge_aware_filter: false,
            },
        ),
    )?
    else {
        return Ok(());
    };
    assert_eq!(proc.x_table(), Some(tables.x_table()));
    assert_eq!(proc.z_table(), Some(tables.z_table()));
    assert_eq!(proc.parameters().min_depth.to_bits(), 800.0_f32.to_bits());
    assert_eq!(proc.parameters().max_depth.to_bits(), 3500.0_f32.to_bits());

    assert_eq!(
        proc.load_xz_tables(&vec![0.0_f32; DEPTH_PIXELS - 1], tables.z_table()),
        Err(Freenect2Error::InvalidBufferLength {
            expected: DEPTH_PIXELS,
            actual: DEPTH_PIXELS - 1,
        })
    );
    assert_eq!(
        proc.load_lookup_table(&[0_i16; DEPTH_LUT_SIZE - 1]),
        Err(Freenect2Error::InvalidBufferLength {
            expected: DEPTH_LUT_SIZE,
            actual: DEPTH_LUT_SIZE - 1,
        })
    );

    let mut custom_params = *proc.parameters();
    custom_params.phase_in_rad = [0.1, 2.2, 4.3];
    custom_params.min_depth = 1200.0;
    custom_params.max_depth = 4000.0;
    proc.set_parameters(custom_params);
    assert!((proc.configuration().min_depth - 1.2).abs() < 1e-6);
    assert!((proc.configuration().max_depth - 4.0).abs() < 1e-6);
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn wgpu_matches_cpu_across_all_filter_modes_on_step_packet() -> TestResult {
    let _gpu_lock = lock_gpu_test();
    let ir_params = test_ir_params();
    let p0 = P0Tables::allocated();
    let mut lut = [0_i16; DEPTH_LUT_SIZE];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = if i < 1024 {
            i16::try_from(i).unwrap_or(0)
        } else {
            -i16::try_from(i - 1024).unwrap_or(0)
        };
    }
    lut[1024] = 32_767;

    let freqs = [3.0_f64, 15.0, 2.0];
    let phase_p = [
        0.0_f64,
        2.0 * std::f64::consts::PI / 3.0,
        4.0 * std::f64::consts::PI / 3.0,
    ];
    let two_pi = 2.0 * std::f64::consts::PI;
    let mut pkt = vec![0_u8; DEPTH_MIN_PACKET_BYTES];
    for y in 0..DEPTH_HEIGHT {
        let depth_mm = if y < DEPTH_HEIGHT / 2 { 1550.0 } else { 2950.0 };
        let s_val = depth_mm / 625.0;
        for (f, &freq) in freqs.iter().enumerate() {
            let phi_f = ((s_val % freq) / freq) * two_pi;
            for (p, &pp) in phase_p.iter().enumerate() {
                let sf = f * 3 + p;
                let sample = (115.0_f64 * (phi_f + pp).cos()).round();
                #[allow(clippy::cast_possible_truncation)]
                let s_i16 = sample as i16;
                let code = if s_i16 >= 0 {
                    u16::try_from(s_i16).unwrap_or(0)
                } else {
                    1024_u16 + u16::try_from(-s_i16).unwrap_or(0)
                };
                let row_base = sf * crate::tof_cpu::DEPTH_SUBFRAME_BYTES
                    + y * crate::tof_cpu::DEPTH_SUBFRAME_ROW_BYTES;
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

    let Some(mut gpu) = gpu_or_skip(
        "wgpu_matches_cpu_across_all_filter_modes_on_step_packet",
        WgpuDepthPacketProcessor::new(ir_params, &p0, DepthProcessorConfig::default()),
    )?
    else {
        return Ok(());
    };
    let mut cpu = CpuDepthPacketProcessor::new(ir_params, &p0, DepthProcessorConfig::default())?;
    let mut params = *cpu.parameters();
    params.ab_multiplier_per_frq = [1.0, 1.0, 1.0];
    gpu.set_parameters(params);
    cpu.set_parameters(params);
    gpu.load_lookup_table(&lut)?;
    cpu.load_lookup_table(&lut)?;

    let mut g_ir = vec![0.0_f32; DEPTH_PIXELS];
    let mut g_d = vec![0.0_f32; DEPTH_PIXELS];
    let mut c_ir = vec![0.0_f32; DEPTH_PIXELS];
    let mut c_d = vec![0.0_f32; DEPTH_PIXELS];

    for (bilat, edge) in [(true, true), (true, false), (false, true), (false, false)] {
        let cfg = DepthProcessorConfig {
            enable_bilateral_filter: bilat,
            enable_edge_aware_filter: edge,
            ..DepthProcessorConfig::default()
        };
        gpu.set_configuration(cfg);
        cpu.set_configuration(cfg);
        gpu.process(&pkt, &mut g_ir, &mut g_d)?;
        cpu.process(&pkt, &mut c_ir, &mut c_d)?;

        let mut max_ir = 0.0_f32;
        let mut max_d = 0.0_f32;
        let mut valid_d = 0_usize;
        for i in 0..DEPTH_PIXELS {
            assert!(g_ir[i].is_finite() && g_d[i].is_finite());
            max_ir = max_ir.max((g_ir[i] - c_ir[i]).abs());
            max_d = max_d.max((g_d[i] - c_d[i]).abs());
            if g_d[i] > 1000.0 {
                valid_d += 1;
            }
        }
        assert!(
            valid_d > 150_000,
            "expected valid step depths (bilat={bilat}, edge={edge})"
        );
        assert!(
            max_ir <= 5e-2,
            "wgpu vs cpu IR drift (bilat={bilat}, edge={edge}): max_ir={max_ir}"
        );
        assert!(
            max_d <= 5e-2,
            "wgpu vs cpu depth drift (bilat={bilat}, edge={edge}): max_d={max_d}"
        );
    }
    Ok(())
}

#[test]
fn wgpu_pipelined_readback_matches_sync_bit_for_bit_and_validates_state() -> TestResult {
    let _gpu_lock = lock_gpu_test();
    let ir_params = test_ir_params();
    let p0 = P0Tables::allocated();
    let Some(mut gpu) = gpu_or_skip(
        "wgpu_pipelined_readback_matches_sync_bit_for_bit_and_validates_state",
        WgpuDepthPacketProcessor::new(ir_params, &p0, DepthProcessorConfig::default()),
    )?
    else {
        return Ok(());
    };

    // Build two distinct synthetic packets (A and B) so slot aliasing or cross-frame leaks
    // would immediately show up as bit mismatches.
    let mut pkt_a = vec![0_u8; DEPTH_MIN_PACKET_BYTES];
    let mut pkt_b = vec![0_u8; DEPTH_MIN_PACKET_BYTES];
    for (i, b) in pkt_a.iter_mut().enumerate() {
        *b = u8::try_from((i.wrapping_mul(31).wrapping_add(7)) & 0xFF).unwrap_or(0);
    }
    for (i, b) in pkt_b.iter_mut().enumerate() {
        *b = u8::try_from((i.wrapping_mul(17).wrapping_add(113)) & 0xFF).unwrap_or(0);
    }

    let mut ref_ir_a = vec![0.0_f32; DEPTH_PIXELS];
    let mut ref_d_a = vec![0.0_f32; DEPTH_PIXELS];
    let mut ref_ir_b = vec![0.0_f32; DEPTH_PIXELS];
    let mut ref_d_b = vec![0.0_f32; DEPTH_PIXELS];
    gpu.process(&pkt_a, &mut ref_ir_a, &mut ref_d_a)?;
    gpu.process(&pkt_b, &mut ref_ir_b, &mut ref_d_b)?;

    let mut out_ir = vec![0.0_f32; DEPTH_PIXELS];
    let mut out_d = vec![0.0_f32; DEPTH_PIXELS];

    // Collect/submit_and_collect without a pending frame fail cleanly.
    assert!(!gpu.has_pending_frame());
    assert!(gpu.collect_frame(&mut out_ir, &mut out_d).is_err());
    assert!(
        gpu.submit_and_collect(&pkt_a, &mut out_ir, &mut out_d)
            .is_err()
    );

    // Prime frame 0 (A) -> pipeline B, A, B -> drain final B.
    gpu.submit_frame(&pkt_a)?;
    assert!(gpu.has_pending_frame());
    assert!(gpu.submit_frame(&pkt_b).is_err());
    assert!(gpu.process(&pkt_b, &mut out_ir, &mut out_d).is_err());

    // Bad output slice must not clobber the pending frame.
    assert!(matches!(
        gpu.collect_frame(&mut out_ir[..DEPTH_PIXELS - 1], &mut out_d),
        Err(Freenect2Error::InvalidBufferLength { .. })
    ));
    assert!(gpu.has_pending_frame());

    gpu.submit_and_collect(&pkt_b, &mut out_ir, &mut out_d)?;
    assert_eq!(out_ir, ref_ir_a);
    assert_eq!(out_d, ref_d_a);

    gpu.submit_and_collect(&pkt_a, &mut out_ir, &mut out_d)?;
    assert_eq!(out_ir, ref_ir_b);
    assert_eq!(out_d, ref_d_b);

    gpu.submit_and_collect(&pkt_b, &mut out_ir, &mut out_d)?;
    assert_eq!(out_ir, ref_ir_a);
    assert_eq!(out_d, ref_d_a);

    gpu.collect_frame(&mut out_ir, &mut out_d)?;
    assert!(!gpu.has_pending_frame());
    assert_eq!(out_ir, ref_ir_b);
    assert_eq!(out_d, ref_d_b);

    // Depth-only readback must match full process depth bit-for-bit.
    let mut depth_only = vec![0.0_f32; DEPTH_PIXELS];
    gpu.process_depth_only(&pkt_a, &mut depth_only)?;
    assert_eq!(depth_only, ref_d_a);
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn wgpu_adversarial_prng_all_0xff_and_custom_phase_matches_cpu_within_contract() -> TestResult {
    let _gpu_lock = lock_gpu_test();
    let ir_params = test_ir_params();
    // Exercise the entire u16 p0 range [0, 65535] to verify compensated Cody-Waite cos/sin parity.
    let mut p0_resp = vec![0_u8; P0_TABLES_RESPONSE_SIZE];
    let mut state = 0x1234_5678_9ABC_DEF0_u64;
    for chunk in p0_resp[32..].chunks_exact_mut(2) {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let v = u16::try_from((state >> 48) & 0xFFFF).unwrap_or(0);
        chunk.copy_from_slice(&v.to_le_bytes());
    }
    let p0 = P0Tables::from_command_response(&p0_resp)?;

    let Some(mut gpu) = gpu_or_skip(
        "wgpu_adversarial_prng_all_0xff_and_custom_phase_matches_cpu_within_contract",
        WgpuDepthPacketProcessor::new(ir_params, &p0, DepthProcessorConfig::default()),
    )?
    else {
        return Ok(());
    };
    let mut cpu = CpuDepthPacketProcessor::new(ir_params, &p0, DepthProcessorConfig::default())?;

    // 1. Deterministic adversarial PRNG packet with realistic + saturated 11-bit codes.
    let mut pkt = vec![0_u8; DEPTH_MIN_PACKET_BYTES];
    for b in &mut pkt {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *b = u8::try_from((state >> 56) & 0xFF).unwrap_or(0);
    }

    let mut g_ir = vec![0.0_f32; DEPTH_PIXELS];
    let mut g_d = vec![0.0_f32; DEPTH_PIXELS];
    let mut c_ir = vec![0.0_f32; DEPTH_PIXELS];
    let mut c_d = vec![0.0_f32; DEPTH_PIXELS];
    gpu.process(&pkt, &mut g_ir, &mut g_d)?;
    cpu.process(&pkt, &mut c_ir, &mut c_d)?;

    let mut max_ir = 0.0_f32;
    let mut max_d_both_valid = 0.0_f32;
    let mut flip_count = 0_usize;
    for i in 0..DEPTH_PIXELS {
        assert!(g_ir[i].is_finite() && g_d[i].is_finite());
        max_ir = max_ir.max((g_ir[i] - c_ir[i]).abs());
        if (g_d[i] == 0.0) == (c_d[i] == 0.0) {
            max_d_both_valid = max_d_both_valid.max((g_d[i] - c_d[i]).abs());
        } else {
            flip_count += 1;
        }
    }
    assert!(
        max_ir <= 0.05,
        "adversarial PRNG IR drift exceeded contract: max_ir={max_ir}"
    );
    assert!(
        max_d_both_valid <= 0.005,
        "adversarial PRNG depth drift exceeded 0.005 mm: max_d={max_d_both_valid}"
    );
    assert!(
        flip_count <= 32,
        "excessive boundary threshold flips on PRNG noise: flip_count={flip_count}"
    );

    // 2. Catastrophic-cancellation all_0xff packet (m0=m1=m2=-16320) across all u16 p0 values.
    let ones_pkt = vec![0xFF_u8; DEPTH_MIN_PACKET_BYTES];
    gpu.process(&ones_pkt, &mut g_ir, &mut g_d)?;
    cpu.process(&ones_pkt, &mut c_ir, &mut c_d)?;
    let max_ir_ones = g_ir
        .iter()
        .zip(&c_ir)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let max_d_ones = g_d
        .iter()
        .zip(&c_d)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_ir_ones <= 0.05,
        "all_0xff IR drift exceeded contract (0.05): max_ir_ones={max_ir_ones}"
    );
    assert!(
        max_d_ones <= 0.005,
        "all_0xff depth drift exceeded 0.005 mm: max_d_ones={max_d_ones}"
    );

    // 3. Custom phase_in_rad override without re-uploading p0 tables.
    let mut custom = *cpu.parameters();
    custom.phase_offset = 0.05;
    custom.phase_in_rad = [0.05, 2.15, 4.25];
    custom.min_depth = 700.0;
    custom.max_depth = 3800.0;
    gpu.set_parameters(custom);
    cpu.set_parameters(custom);
    gpu.process(&pkt, &mut g_ir, &mut g_d)?;
    cpu.process(&pkt, &mut c_ir, &mut c_d)?;
    let max_ir_custom = g_ir
        .iter()
        .zip(&c_ir)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let max_d_custom = g_d
        .iter()
        .zip(&c_d)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_ir_custom <= 0.05,
        "custom phase_in_rad IR drift exceeded 0.05: max_ir_custom={max_ir_custom}"
    );
    assert!(
        max_d_custom <= 0.005,
        "custom phase_in_rad depth drift exceeded 0.005: max_d_custom={max_d_custom}"
    );
    Ok(())
}
