#![forbid(unsafe_code)]

use crate::calibration::P0Tables;
use crate::error::Freenect2Error;
use crate::registration::{BIGDEPTH_PIXELS, REGISTERED_FRAME_BYTES, Registration};
use crate::tof_cpu::{DEPTH_MIN_PACKET_BYTES, DepthProcessorConfig};
use crate::tof_wgpu::WgpuDepthPacketProcessor;
use crate::types::{
    COLOR_FRAME_BYTES, COLOR_HEIGHT, COLOR_WIDTH, ColorCameraParams, DEPTH_HEIGHT, DEPTH_PIXELS,
    DEPTH_WIDTH, IrCameraParams,
};

use super::WgpuRegistration;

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

fn sample_ir() -> IrCameraParams {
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

fn sample_color() -> ColorCameraParams {
    ColorCameraParams {
        fx: 1_081.372_1,
        fy: 1_081.372_1,
        cx: 959.5,
        cy: 539.5,
        shift_d: 863.0,
        shift_m: 52.0,
        mx_x3y0: 0.000_25,
        mx_x0y3: -0.000_05,
        mx_x2y1: 0.000_02,
        mx_x1y2: 0.000_21,
        mx_x2y0: -0.000_4,
        mx_x0y2: -0.000_3,
        mx_x1y1: 0.000_1,
        mx_x1y0: 0.637,
        mx_x0y1: 0.005,
        mx_x0y0: 0.175,
        my_x3y0: 0.000_03,
        my_x0y3: 0.000_22,
        my_x2y1: 0.000_18,
        my_x1y2: -0.000_02,
        my_x2y0: 0.000_1,
        my_x0y2: -0.000_2,
        my_x1y1: 0.000_05,
        my_x1y0: -0.004,
        my_x0y1: 0.637,
        my_x0y0: -0.013,
    }
}

fn make_synthetic_scene() -> (Vec<u8>, Vec<f32>) {
    let mut rgb = vec![0_u8; COLOR_FRAME_BYTES];
    for y in 0..COLOR_HEIGHT {
        for x in 0..COLOR_WIDTH {
            let off = (y * COLOR_WIDTH + x) * 4;
            rgb[off] = u8::try_from((x * 7 + y * 3) & 0xFF).unwrap_or(0);
            rgb[off + 1] = u8::try_from((x * 5 + y * 11) & 0xFF).unwrap_or(0);
            rgb[off + 2] = u8::try_from((x * 13 + y * 2) & 0xFF).unwrap_or(0);
            rgb[off + 3] = 255;
        }
    }
    let mut depth = vec![0.0_f32; DEPTH_PIXELS];
    for y in 0..DEPTH_HEIGHT {
        for x in 0..DEPTH_WIDTH {
            let idx = y * DEPTH_WIDTH + x;
            depth[idx] = if x == 0 || y == 0 {
                0.0
            } else if (x > 200 && x < 280) && (y > 140 && y < 260) {
                // Foreground occluder creating sharp depth discontinuities.
                1150.0 + f32::from(u8::try_from(x % 17).unwrap_or(0)) * 0.5
            } else if x == 300 && y == 100 {
                // Small positive depth exercising cx >= 1920 wraparound.
                0.038
            } else {
                2600.0 + f32::from(u8::try_from(y % 29).unwrap_or(0)) * 3.0
            };
        }
    }
    (rgb, depth)
}

#[test]
#[allow(clippy::too_many_lines)]
fn wgpu_registration_matches_cpu_filtered_unfiltered_and_undistort() -> TestResult {
    let _gpu_lock = crate::tof_wgpu::lock_gpu_test();
    let ir = sample_ir();
    let color = sample_color();
    let (rgb, depth) = make_synthetic_scene();

    let mut cpu = Registration::new(ir, color)?;
    let Some(mut gpu) = gpu_or_skip(
        "wgpu_registration_matches_cpu_filtered_unfiltered_and_undistort",
        WgpuRegistration::new(ir, color),
    )?
    else {
        return Ok(());
    };

    // 1. Undistort exact match
    let mut cpu_undist = vec![0.0_f32; DEPTH_PIXELS];
    let mut gpu_undist = vec![0.0_f32; DEPTH_PIXELS];
    cpu.undistort_depth(&depth, &mut cpu_undist)?;
    gpu.undistort_depth(&depth, &mut gpu_undist)?;
    assert_eq!(gpu_undist, cpu_undist);

    // 2. Filtered apply (including bigdepth + color_depth_map + cx wraparound)
    let mut cpu_reg = vec![0_u8; REGISTERED_FRAME_BYTES];
    let mut gpu_reg = vec![0_u8; REGISTERED_FRAME_BYTES];
    let mut cpu_bd = vec![0.0_f32; BIGDEPTH_PIXELS];
    let mut gpu_bd = vec![0.0_f32; BIGDEPTH_PIXELS];
    let mut cpu_cdm = vec![0_i32; DEPTH_PIXELS];
    let mut gpu_cdm = vec![0_i32; DEPTH_PIXELS];

    cpu.apply(
        &rgb,
        &depth,
        &mut cpu_undist,
        &mut cpu_reg,
        true,
        Some(&mut cpu_bd),
        Some(&mut cpu_cdm),
    )?;
    gpu.apply(
        &rgb,
        &depth,
        &mut gpu_undist,
        &mut gpu_reg,
        true,
        Some(&mut gpu_bd),
        Some(&mut gpu_cdm),
    )?;

    assert_eq!(gpu_undist, cpu_undist);
    let cdm_diffs = gpu_cdm
        .iter()
        .zip(cpu_cdm.iter())
        .filter(|(a, b)| a != b)
        .count();
    let reg_pixel_diffs = gpu_reg
        .as_chunks::<4>()
        .0
        .iter()
        .zip(cpu_reg.as_chunks::<4>().0)
        .filter(|(a, b)| a != b)
        .count();
    let bd_diffs = gpu_bd
        .iter()
        .zip(cpu_bd.iter())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    // Allow at most negligible FMA rounding at exact integer pixel boundaries (< 0.01% of pixels).
    assert!(cdm_diffs <= 16, "unexpected cdm_diffs={cdm_diffs}");
    assert!(
        reg_pixel_diffs <= 16,
        "unexpected reg_pixel_diffs={reg_pixel_diffs}"
    );
    assert!(bd_diffs <= 64, "unexpected bd_diffs={bd_diffs}");

    // 3. Unfiltered apply must leave bigdepth untouched AND preserve sparse-clear state for
    //    subsequent filtered frames with a different depth map!
    let sentinel = 42.25_f32;
    cpu_bd.fill(sentinel);
    gpu_bd.fill(sentinel);
    cpu.apply(
        &rgb,
        &depth,
        &mut cpu_undist,
        &mut cpu_reg,
        false,
        Some(&mut cpu_bd),
        Some(&mut cpu_cdm),
    )?;
    gpu.apply(
        &rgb,
        &depth,
        &mut gpu_undist,
        &mut gpu_reg,
        false,
        Some(&mut gpu_bd),
        Some(&mut gpu_cdm),
    )?;
    assert_eq!(gpu_undist, cpu_undist);
    assert!(gpu_bd.iter().all(|&v| v.to_bits() == sentinel.to_bits()));
    let unf_diffs = gpu_reg
        .as_chunks::<4>()
        .0
        .iter()
        .zip(cpu_reg.as_chunks::<4>().0)
        .filter(|(a, b)| a != b)
        .count();
    assert!(unf_diffs <= 16, "unexpected unfiltered diffs={unf_diffs}");

    // 4. Subsequent filtered apply with a deeper uniform scene (no occluder!) must have ZERO
    //    stale foreground occlusion left behind in `point_min` after sparse clear!
    let far_depth = vec![3200.0_f32; DEPTH_PIXELS];
    cpu.apply(
        &rgb,
        &far_depth,
        &mut cpu_undist,
        &mut cpu_reg,
        true,
        Some(&mut cpu_bd),
        Some(&mut cpu_cdm),
    )?;
    gpu.apply(
        &rgb,
        &far_depth,
        &mut gpu_undist,
        &mut gpu_reg,
        true,
        Some(&mut gpu_bd),
        Some(&mut gpu_cdm),
    )?;
    assert_eq!(gpu_undist, cpu_undist);
    let far_reg_diffs = gpu_reg
        .as_chunks::<4>()
        .0
        .iter()
        .zip(cpu_reg.as_chunks::<4>().0)
        .filter(|(a, b)| a != b)
        .count();
    let far_bd_diffs = gpu_bd
        .iter()
        .zip(cpu_bd.iter())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert!(
        far_reg_diffs <= 16,
        "stale point_min after sparse clear: far_reg_diffs={far_reg_diffs}"
    );
    assert!(
        far_bd_diffs <= 64,
        "stale bigdepth after sparse clear: far_bd_diffs={far_bd_diffs}"
    );

    // 5. Negative buffer length checks
    assert!(matches!(
        gpu.apply(
            &rgb[..COLOR_FRAME_BYTES - 1],
            &depth,
            &mut gpu_undist,
            &mut gpu_reg,
            true,
            None,
            None,
        ),
        Err(Freenect2Error::InvalidBufferLength { .. })
    ));
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn wgpu_fused_process_and_register_matches_two_step_and_guards_device() -> TestResult {
    let _gpu_lock = crate::tof_wgpu::lock_gpu_test();
    let ir = sample_ir();
    let color = sample_color();
    let p0 = P0Tables::allocated();
    let (rgb, _) = make_synthetic_scene();

    let mut pkt = vec![0_u8; DEPTH_MIN_PACKET_BYTES];
    for (i, b) in pkt.iter_mut().enumerate() {
        *b = u8::try_from((i.wrapping_mul(29).wrapping_add(13)) & 0xFF).unwrap_or(0);
    }

    let Some(mut tof) = gpu_or_skip(
        "wgpu_fused_process_and_register_matches_two_step_and_guards_device",
        WgpuDepthPacketProcessor::new(ir, &p0, DepthProcessorConfig::default()),
    )?
    else {
        return Ok(());
    };
    let mut reg_shared = WgpuRegistration::from_depth_processor(&tof, ir, color)?;
    let mut reg_other = WgpuRegistration::new(ir, color)?;

    // Two-step reference: ToF GPU -> CPU readback -> GPU Registration
    let mut ref_ir = vec![0.0_f32; DEPTH_PIXELS];
    let mut ref_depth = vec![0.0_f32; DEPTH_PIXELS];
    tof.process(&pkt, &mut ref_ir, &mut ref_depth)?;
    let mut ref_undist = vec![0.0_f32; DEPTH_PIXELS];
    let mut ref_reg = vec![0_u8; REGISTERED_FRAME_BYTES];
    let mut ref_cdm = vec![0_i32; DEPTH_PIXELS];
    reg_shared.apply(
        &rgb,
        &ref_depth,
        &mut ref_undist,
        &mut ref_reg,
        true,
        None,
        Some(&mut ref_cdm),
    )?;

    // Fused single-submission GPU ToF + GPU Registration
    let mut fused_ir = vec![0.0_f32; DEPTH_PIXELS];
    let mut fused_undist = vec![0.0_f32; DEPTH_PIXELS];
    let mut fused_reg = vec![0_u8; REGISTERED_FRAME_BYTES];
    let mut fused_cdm = vec![0_i32; DEPTH_PIXELS];
    reg_shared.process_and_register(
        &mut tof,
        &pkt,
        &rgb,
        Some(&mut fused_ir),
        &mut fused_undist,
        &mut fused_reg,
        true,
        None,
        Some(&mut fused_cdm),
    )?;

    assert_eq!(fused_ir, ref_ir);
    assert_eq!(fused_undist, ref_undist);
    assert_eq!(fused_reg, ref_reg);
    assert_eq!(fused_cdm, ref_cdm);

    // Mismatched device must return typed error instead of panicking inside wgpu.
    assert!(matches!(
        reg_other.process_and_register(
            &mut tof,
            &pkt,
            &rgb,
            None,
            &mut fused_undist,
            &mut fused_reg,
            true,
            None,
            None,
        ),
        Err(Freenect2Error::GpuExecution(_))
    ));

    // Compact IR slot (ir = Some, cdm = None) must match full output bit-for-bit.
    let mut compact_ir = vec![0.0_f32; DEPTH_PIXELS];
    let mut compact_undist = vec![0.0_f32; DEPTH_PIXELS];
    let mut compact_reg = vec![0_u8; REGISTERED_FRAME_BYTES];
    reg_shared.process_and_register(
        &mut tof,
        &pkt,
        &rgb,
        Some(&mut compact_ir),
        &mut compact_undist,
        &mut compact_reg,
        true,
        None,
        None,
    )?;
    assert_eq!(compact_ir, ref_ir);
    assert_eq!(compact_undist, ref_undist);
    assert_eq!(compact_reg, ref_reg);

    // Zero-RGB-upload fused ToF + undistort (with and without IR).
    let mut u_only = vec![0.0_f32; DEPTH_PIXELS];
    let mut u_ir = vec![0.0_f32; DEPTH_PIXELS];
    reg_shared.process_tof_and_undistort(&mut tof, &pkt, Some(&mut u_ir), &mut u_only)?;
    assert_eq!(u_ir, ref_ir);
    assert_eq!(u_only, ref_undist);
    u_only.fill(0.0);
    reg_shared.process_tof_and_undistort(&mut tof, &pkt, None, &mut u_only)?;
    assert_eq!(u_only, ref_undist);

    // Zero-RGB-upload GPU occluded color_depth_map + CPU gather must match GPU & CPU
    // filtered registration bit-for-bit (with and without IR)!
    let mut occ_ir = vec![0.0_f32; DEPTH_PIXELS];
    let mut occ_undist = vec![0.0_f32; DEPTH_PIXELS];
    let mut occ_cdm = vec![0_i32; DEPTH_PIXELS];
    let mut gathered_reg = vec![0_u8; REGISTERED_FRAME_BYTES];
    reg_shared.process_tof_and_color_depth_map(
        &mut tof,
        &pkt,
        Some(&mut occ_ir),
        &mut occ_undist,
        &mut occ_cdm,
    )?;
    Registration::gather_registered_rgb_from_cdm(&occ_cdm, &rgb, &mut gathered_reg)?;
    assert_eq!(occ_ir, ref_ir);
    assert_eq!(occ_undist, ref_undist);
    assert_eq!(gathered_reg, ref_reg);

    occ_undist.fill(0.0);
    occ_cdm.fill(0);
    gathered_reg.fill(0);
    reg_shared.process_tof_and_color_depth_map(
        &mut tof,
        &pkt,
        None,
        &mut occ_undist,
        &mut occ_cdm,
    )?;
    Registration::gather_registered_rgb_from_cdm(&occ_cdm, &rgb, &mut gathered_reg)?;
    assert_eq!(occ_undist, ref_undist);
    assert_eq!(gathered_reg, ref_reg);

    // Also cross-check GPU-occluded cdm + CPU gather directly against CPU `Registration::apply`.
    let mut cpu_reg_engine = Registration::new(ir, color)?;
    let mut cpu_undist = vec![0.0_f32; DEPTH_PIXELS];
    let mut cpu_reg_out = vec![0_u8; REGISTERED_FRAME_BYTES];
    cpu_reg_engine.apply(
        &rgb,
        &ref_depth,
        &mut cpu_undist,
        &mut cpu_reg_out,
        true,
        None,
        None,
    )?;
    assert_eq!(occ_undist, cpu_undist);
    let gather_vs_cpu_diffs = gathered_reg
        .as_chunks::<4>()
        .0
        .iter()
        .zip(cpu_reg_out.as_chunks::<4>().0)
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        gather_vs_cpu_diffs <= 16,
        "GPU-occluded cdm + CPU gather vs CPU apply diffs={gather_vs_cpu_diffs}"
    );
    Ok(())
}
