#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::similar_names
)]

use std::env;
use std::error::Error;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

use freenect2::calibration::P0Tables;
use freenect2::registration::{BIGDEPTH_PIXELS, REGISTERED_FRAME_BYTES, Registration};
#[cfg(feature = "wgpu")]
use freenect2::registration_wgpu::WgpuRegistration;
use freenect2::rgb::decode_rgb_jpeg_into;
use freenect2::tof_cpu::{
    CpuDepthPacketProcessor, DEPTH_LUT_SIZE, DEPTH_PACKET_BYTES, DEPTH_SUBFRAME_BYTES,
    DEPTH_SUBFRAME_ROW_BYTES, DepthProcessorConfig,
};
use freenect2::tof_kde::{KdeDepthPacketProcessor, KdeParams};
#[cfg(feature = "wgpu")]
use freenect2::tof_wgpu::WgpuDepthPacketProcessor;
use freenect2::types::{
    COLOR_FRAME_BYTES, ColorCameraParams, DEPTH_HEIGHT, DEPTH_PIXELS, DEPTH_WIDTH, IrCameraParams,
};

fn read_le_f32s(src: &[u8]) -> Vec<f32> {
    src.as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}

fn read_le_i16s(src: &[u8]) -> Vec<i16> {
    src.as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(i16::from_le_bytes)
        .collect()
}

fn parse_ir_params(b: &[u8]) -> Result<IrCameraParams, Box<dyn Error>> {
    let vals = read_le_f32s(b);
    if vals.len() < 9 {
        return Err("short ir_params.bin".into());
    }
    Ok(IrCameraParams {
        fx: vals[0],
        fy: vals[1],
        cx: vals[2],
        cy: vals[3],
        k1: vals[4],
        k2: vals[5],
        k3: vals[6],
        p1: vals[7],
        p2: vals[8],
    })
}

fn parse_color_params(b: &[u8]) -> Result<ColorCameraParams, Box<dyn Error>> {
    let v = read_le_f32s(b);
    if v.len() < 26 {
        return Err("short color_params.bin".into());
    }
    Ok(ColorCameraParams {
        fx: v[0],
        fy: v[1],
        cx: v[2],
        cy: v[3],
        shift_d: v[4],
        shift_m: v[5],
        mx_x3y0: v[6],
        mx_x0y3: v[7],
        mx_x2y1: v[8],
        mx_x1y2: v[9],
        mx_x2y0: v[10],
        mx_x0y2: v[11],
        mx_x1y1: v[12],
        mx_x1y0: v[13],
        mx_x0y1: v[14],
        mx_x0y0: v[15],
        my_x3y0: v[16],
        my_x0y3: v[17],
        my_x2y1: v[18],
        my_x1y2: v[19],
        my_x2y0: v[20],
        my_x0y2: v[21],
        my_x1y1: v[22],
        my_x1y0: v[23],
        my_x0y1: v[24],
        my_x0y0: v[25],
    })
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> (f32, f32, f64, usize, usize) {
    let mut max_d = 0.0_f32;
    let mut sum_sq = 0.0_f64;
    let mut p99_buf = Vec::with_capacity(a.len());
    let mut gt_1e4 = 0_usize;
    let mut gt_1e5 = 0_usize;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        sum_sq += f64::from(d) * f64::from(d);
        if d > max_d {
            max_d = d;
        }
        if d > 1e-4 {
            gt_1e4 += 1;
        }
        if d > 1e-5 {
            gt_1e5 += 1;
        }
        p99_buf.push(d);
    }
    p99_buf.sort_unstable_by(f32::total_cmp);
    let p999 = p99_buf[(p99_buf.len() * 999) / 1000];
    let rmse = (sum_sq / (a.len() as f64)).sqrt();
    (max_d, p999, rmse, gt_1e4, gt_1e5)
}

fn run_bench<F>(name: &str, warmup: usize, iters: usize, mut f: F) -> Result<(), Box<dyn Error>>
where
    F: FnMut() -> Result<(), Box<dyn Error>>,
{
    for _ in 0..warmup {
        f()?;
    }
    let mut times_ns = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f()?;
        times_ns.push(u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX));
    }
    times_ns.sort_unstable();
    let min_ns = times_ns[0];
    let median_ns = times_ns[times_ns.len() / 2];
    let p95_ns = times_ns[(times_ns.len() * 95) / 100];
    let fps = 1_000_000_000.0 / (median_ns as f64);
    println!(
        "freenect2/{name:<32} median={:8.3} ms  min={:8.3} ms  p95={:8.3} ms  ({fps:7.2} FPS)",
        median_ns as f64 / 1e6,
        min_ns as f64 / 1e6,
        p95_ns as f64 / 1e6,
    );
    Ok(())
}

fn dump_dir() -> PathBuf {
    if let Ok(p) = env::var("OPENKINECT_DUMP_DIR") {
        return PathBuf::from(p).join("v2");
    }
    let local = Path::new("/tmp/openkinect_dumps/v2");
    if local.exists() {
        return local.to_path_buf();
    }
    env::var("HOME").map_or_else(
        |_| PathBuf::from("live_dumps/v2"),
        |h| PathBuf::from(h).join("live_dumps/v2"),
    )
}

fn build_synthetic_tof_packet() -> (Vec<u8>, Vec<i16>) {
    let mut lut = vec![0_i16; DEPTH_LUT_SIZE];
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
    let two_pi = 2.0 * std::f64::consts::PI;

    let mut pkt = vec![0_u8; DEPTH_PACKET_BYTES];
    for y in 0..DEPTH_HEIGHT {
        // Two realistic depth bands (<4.5m near band + 2.6m mid band) so bilateral & KDE
        // exercise both continuous surfaces and depth discontinuities.
        let depth_mm = if y < DEPTH_HEIGHT / 2 {
            1650.0_f64
        } else {
            2850.0_f64
        };
        let s_val = depth_mm / 625.0;
        for (f, &freq) in freqs.iter().enumerate() {
            let phi_f = ((s_val % freq) / freq) * two_pi;
            for (p, &pp) in phase_p.iter().enumerate() {
                let sf = f * 3 + p;
                let sample = (110.0_f64 * (phi_f + pp).cos()).round();
                #[allow(clippy::cast_possible_truncation)]
                let s_i16 = sample as i16;
                let code = if s_i16 >= 0 {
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
    (pkt, lut)
}

/// Build a noisy, slanted, multi-surface synthetic `ToF` packet spanning 0.9 m to 7.8 m with
/// foreground/background depth jumps and realistic measurement noise so KDE benchmarks exercise
/// the full phase range (not just flat synthetic bands).
fn build_noisy_slanted_tof_packet() -> (Vec<u8>, Vec<i16>) {
    let mut lut = vec![0_i16; DEPTH_LUT_SIZE];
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
    let two_pi = 2.0 * std::f64::consts::PI;

    let mut pkt = vec![0_u8; DEPTH_PACKET_BYTES];
    let mut rng = 0x5EED_C0DE_1234_5678_u64;
    for y in 0..DEPTH_HEIGHT {
        for x in 1..(DEPTH_WIDTH - 1) {
            let fx = (x as f64) / (DEPTH_WIDTH as f64);
            let fy = (y as f64) / (DEPTH_HEIGHT as f64);
            let depth_mm = if x > 140 && x < 260 && y > 110 && y < 290 {
                950.0 + fx * 1100.0 + fy * 450.0
            } else {
                2200.0 + fx * 3400.0 + fy * 2100.0
            };
            let s_val = depth_mm / 625.0;
            for (f, &freq) in freqs.iter().enumerate() {
                let phi_f = ((s_val % freq) / freq) * two_pi;
                for (p, &pp) in phase_p.iter().enumerate() {
                    rng = rng
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    let noise = ((rng >> 56) as f64 / 255.0 - 0.5) * 8.0;
                    let sf = f * 3 + p;
                    let sample = (105.0_f64 * (phi_f + pp).cos() + noise).round();
                    #[allow(clippy::cast_possible_truncation)]
                    let s_i16 = sample.clamp(-1023.0, 1023.0) as i16;
                    let code = if s_i16 >= 0 {
                        u16::try_from(s_i16).unwrap_or(0)
                    } else {
                        1024_u16 + u16::try_from(-s_i16).unwrap_or(0)
                    };
                    let row_base = sf * DEPTH_SUBFRAME_BYTES + y * DEPTH_SUBFRAME_ROW_BYTES;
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

fn run_synthetic_suite() -> Result<(), Box<dyn Error>> {
    let ir_params = IrCameraParams {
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
    let color_params = ColorCameraParams {
        fx: 1081.37,
        fy: 1081.37,
        cx: 959.5,
        cy: 539.5,
        shift_d: 863.0,
        shift_m: 52.0,
        mx_x3y0: 0.0,
        mx_x0y3: 0.0,
        mx_x2y1: 0.0,
        mx_x1y2: 0.0,
        mx_x2y0: 0.0,
        mx_x0y2: 0.0,
        mx_x1y1: 0.0,
        mx_x1y0: 0.002_6,
        mx_x0y1: 0.0,
        mx_x0y0: 0.635,
        my_x3y0: 0.0,
        my_x0y3: 0.0,
        my_x2y1: 0.0,
        my_x1y2: 0.0,
        my_x2y0: 0.0,
        my_x0y2: 0.0,
        my_x1y1: 0.0,
        my_x1y0: 0.0,
        my_x0y1: 0.002_6,
        my_x0y0: 0.42,
    };
    let p0 = P0Tables::allocated();
    let (pkt, lut) = build_synthetic_tof_packet();
    let (noisy_pkt, _) = build_noisy_slanted_tof_packet();
    let mut ir = vec![0.0_f32; DEPTH_PIXELS];
    let mut depth = vec![0.0_f32; DEPTH_PIXELS];

    let mut cpu = CpuDepthPacketProcessor::new(ir_params, &p0, DepthProcessorConfig::default())?;
    let mut params = *cpu.parameters();
    params.ab_multiplier_per_frq = [1.0, 1.0, 1.0];
    cpu.set_parameters(params);
    cpu.load_lookup_table(&lut)?;
    run_bench("tof_cpu_full_filters_synthetic", 3, 15, || {
        cpu.process(black_box(&pkt), black_box(&mut ir), black_box(&mut depth))?;
        Ok(())
    })?;

    let mut cpu_nf = CpuDepthPacketProcessor::new(
        ir_params,
        &p0,
        DepthProcessorConfig {
            enable_bilateral_filter: false,
            enable_edge_aware_filter: false,
            ..DepthProcessorConfig::default()
        },
    )?;
    cpu_nf.set_parameters(params);
    cpu_nf.load_lookup_table(&lut)?;
    run_bench("tof_cpu_no_filters_synthetic", 3, 15, || {
        cpu_nf.process(black_box(&pkt), black_box(&mut ir), black_box(&mut depth))?;
        Ok(())
    })?;

    let mut kde2 = KdeDepthPacketProcessor::new(ir_params, &p0, DepthProcessorConfig::default())?;
    kde2.set_parameters(params);
    kde2.load_lookup_table(&lut)?;
    run_bench("tof_kde_cpu_process_synthetic", 3, 15, || {
        kde2.process(black_box(&pkt), black_box(&mut ir), black_box(&mut depth))?;
        Ok(())
    })?;

    let mut kde3 = KdeDepthPacketProcessor::new(ir_params, &p0, DepthProcessorConfig::default())?;
    kde3.set_parameters(params);
    kde3.set_kde_parameters(KdeParams {
        num_hypotheses: 3,
        ..KdeParams::default()
    });
    kde3.load_lookup_table(&lut)?;
    run_bench("tof_kde_cpu_3hyp_synthetic", 3, 15, || {
        kde3.process(black_box(&pkt), black_box(&mut ir), black_box(&mut depth))?;
        Ok(())
    })?;
    run_bench("tof_kde_cpu_noisy_slanted", 3, 15, || {
        kde2.process(
            black_box(&noisy_pkt),
            black_box(&mut ir),
            black_box(&mut depth),
        )?;
        Ok(())
    })?;
    run_bench("tof_kde_cpu_noisy_3hyp", 3, 15, || {
        kde3.process(
            black_box(&noisy_pkt),
            black_box(&mut ir),
            black_box(&mut depth),
        )?;
        Ok(())
    })?;

    let mut reg = Registration::new(ir_params, color_params)?;
    let mut undist = vec![0.0_f32; DEPTH_PIXELS];
    let mut registered = vec![0_u8; REGISTERED_FRAME_BYTES];
    let mut bigdepth = vec![0.0_f32; BIGDEPTH_PIXELS];
    let mut xyz_out = vec![[0.0_f32; 3]; DEPTH_PIXELS];
    let rgb_buf = vec![0x80_u8; COLOR_FRAME_BYTES];
    run_bench("registration_undistort_synthetic", 3, 30, || {
        reg.undistort_depth(black_box(&depth), black_box(&mut undist))?;
        Ok(())
    })?;
    run_bench("registration_apply_filtered_synthetic", 3, 20, || {
        reg.apply(
            black_box(&rgb_buf),
            black_box(&depth),
            black_box(&mut undist),
            black_box(&mut registered),
            true,
            Some(black_box(&mut bigdepth)),
            None,
        )?;
        Ok(())
    })?;
    run_bench("registration_apply_filt_nobd_synth", 3, 20, || {
        reg.apply(
            black_box(&rgb_buf),
            black_box(&depth),
            black_box(&mut undist),
            black_box(&mut registered),
            true,
            None,
            None,
        )?;
        Ok(())
    })?;
    run_bench("registration_apply_unfiltered_synthetic", 3, 20, || {
        reg.apply(
            black_box(&rgb_buf),
            black_box(&depth),
            black_box(&mut undist),
            black_box(&mut registered),
            false,
            None,
            None,
        )?;
        Ok(())
    })?;
    run_bench("registration_points_xyz_synth", 3, 30, || {
        reg.get_points_xyz_into(black_box(&undist), black_box(&mut xyz_out))?;
        Ok(())
    })?;

    #[cfg(feature = "wgpu")]
    {
        match WgpuDepthPacketProcessor::new(ir_params, &p0, DepthProcessorConfig::default()) {
            Ok(mut gpu) => {
                println!(
                    "wgpu adapter: {} ({:?})",
                    gpu.adapter_info().name,
                    gpu.adapter_info().backend
                );
                gpu.set_parameters(params);
                gpu.load_lookup_table(&lut)?;
                run_bench("tof_wgpu_process_synthetic", 3, 15, || {
                    gpu.process(black_box(&pkt), black_box(&mut ir), black_box(&mut depth))?;
                    Ok(())
                })?;
                run_bench("tof_wgpu_depth_only_synthetic", 3, 15, || {
                    gpu.process_depth_only(black_box(&pkt), black_box(&mut depth))?;
                    Ok(())
                })?;

                // Double-buffered pipelined throughput (overlapping frame N+1 GPU with frame N readback).
                gpu.submit_frame(&pkt)?;
                run_bench("tof_wgpu_pipelined_synthetic", 3, 20, || {
                    gpu.submit_and_collect(
                        black_box(&pkt),
                        black_box(&mut ir),
                        black_box(&mut depth),
                    )?;
                    Ok(())
                })?;
                gpu.collect_frame(&mut ir, &mut depth)?;

                let mut gpu_reg =
                    WgpuRegistration::from_depth_processor(&gpu, ir_params, color_params)?;
                run_bench("wgpu_reg_apply_filtered_synth", 3, 20, || {
                    gpu_reg.apply(
                        black_box(&rgb_buf),
                        black_box(&depth),
                        black_box(&mut undist),
                        black_box(&mut registered),
                        true,
                        None,
                        None,
                    )?;
                    Ok(())
                })?;
                run_bench("wgpu_fused_tof_and_reg_synth", 3, 20, || {
                    gpu_reg.process_and_register(
                        &mut gpu,
                        black_box(&pkt),
                        black_box(&rgb_buf),
                        Some(black_box(&mut ir)),
                        black_box(&mut undist),
                        black_box(&mut registered),
                        true,
                        None,
                        None,
                    )?;
                    Ok(())
                })?;
                run_bench("wgpu_fused_tof_undist_synth", 3, 20, || {
                    gpu_reg.process_tof_and_undistort(
                        &mut gpu,
                        black_box(&pkt),
                        None,
                        black_box(&mut undist),
                    )?;
                    Ok(())
                })?;
                let mut cdm = vec![0_i32; DEPTH_PIXELS];
                run_bench("wgpu_fused_tof_cdm_gather_synth", 3, 20, || {
                    gpu_reg.process_tof_and_color_depth_map(
                        &mut gpu,
                        black_box(&pkt),
                        None,
                        black_box(&mut undist),
                        black_box(&mut cdm),
                    )?;
                    Registration::gather_registered_rgb_from_cdm(
                        black_box(&cdm),
                        black_box(&rgb_buf),
                        black_box(&mut registered),
                    )?;
                    Ok(())
                })?;

                gpu_reg.upload_rgb_bgrx(&rgb_buf)?;
                run_bench("wgpu_reg_gpu_resident_synth", 5, 30, || {
                    let mut enc =
                        gpu.device()
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("bench-gpu-resident-reg"),
                            });
                    gpu_reg.encode_apply_gpu_resident(&mut enc, gpu.depth_buffer(), true, false);
                    let sub = gpu.queue().submit([enc.finish()]);
                    gpu.device().poll(wgpu::PollType::Wait {
                        submission_index: sub,
                        timeout: None,
                    })?;
                    Ok(())
                })?;
            }
            Err(e) => println!("NOTE: wgpu synthetic bench skipped ({e})"),
        }
    }

    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let dir = dump_dir();
    if !dir.join("ir_packet_0.bin").exists() {
        println!(
            "NOTE: v2 dumps not found at {}, running synthetic calibrated benchmark suite",
            dir.display()
        );
        return run_synthetic_suite();
    }

    let ir_params = parse_ir_params(&fs::read(dir.join("ir_params.bin"))?)?;
    let color_params = parse_color_params(&fs::read(dir.join("color_params.bin"))?)?;
    let p0 = P0Tables::from_command_response(&fs::read(dir.join("p0_tables.bin"))?)?;
    let lut = read_le_i16s(&fs::read(dir.join("lut.i16"))?);
    if lut.len() != DEPTH_LUT_SIZE {
        return Err("unexpected lut.i16 length".into());
    }
    let ir_pkt = fs::read(dir.join("ir_packet_0.bin"))?;
    let rgb_jpg = fs::read(dir.join("rgb_packet_0.jpg"))?;
    let ref_depth = read_le_f32s(&fs::read(dir.join("ref_depth_0.f32"))?);
    let ref_ir = read_le_f32s(&fs::read(dir.join("ref_ir_0.f32"))?);
    let ref_rgb = fs::read(dir.join("ref_rgb_0.bgrx"))?;
    let ref_undist = read_le_f32s(&fs::read(dir.join("ref_undistorted_0.f32"))?);
    let ref_reg = fs::read(dir.join("ref_registered_0.bgrx"))?;

    let mut cpu = CpuDepthPacketProcessor::new(ir_params, &p0, DepthProcessorConfig::default())?;
    cpu.load_lookup_table(&lut)?;

    let mut ir_out = vec![0.0_f32; DEPTH_PIXELS];
    let mut depth_out = vec![0.0_f32; DEPTH_PIXELS];
    cpu.process(&ir_pkt, &mut ir_out, &mut depth_out)?;
    let (d_max, d_p999, d_rmse, d_gt, d_gt5) = max_abs_diff(&depth_out, &ref_depth);
    let (i_max, i_p999, i_rmse, i_gt, _) = max_abs_diff(&ir_out, &ref_ir);
    println!(
        "parity cpu: depth(max={d_max:.6}, rmse={d_rmse:.2e}, p99.9={d_p999:.6}, >1e-4={d_gt}, >1e-5={d_gt5}), ir(max={i_max:.6}, rmse={i_rmse:.2e}, p99.9={i_p999:.6}, >1e-4={i_gt})"
    );

    run_bench("tof_cpu_full_filters", 5, 40, || {
        cpu.process(
            black_box(&ir_pkt),
            black_box(&mut ir_out),
            black_box(&mut depth_out),
        )?;
        Ok(())
    })?;

    cpu.set_configuration(DepthProcessorConfig {
        enable_bilateral_filter: false,
        enable_edge_aware_filter: false,
        ..DepthProcessorConfig::default()
    });
    cpu.process(&ir_pkt, &mut ir_out, &mut depth_out)?;
    run_bench("tof_cpu_no_filters", 5, 40, || {
        cpu.process(
            black_box(&ir_pkt),
            black_box(&mut ir_out),
            black_box(&mut depth_out),
        )?;
        Ok(())
    })?;
    cpu.set_configuration(DepthProcessorConfig::default());

    let mut rgb_out = vec![0_u8; COLOR_FRAME_BYTES];
    decode_rgb_jpeg_into(&rgb_jpg, &mut rgb_out)?;
    let rgb_diffs = rgb_out.iter().zip(&ref_rgb).filter(|(a, b)| a != b).count();
    println!("parity rgb_decode byte_diffs vs ref = {rgb_diffs}");
    run_bench("rgb_jpeg_decode_1080p", 5, 60, || {
        decode_rgb_jpeg_into(black_box(&rgb_jpg), black_box(&mut rgb_out))?;
        Ok(())
    })?;

    let mut reg = Registration::new(ir_params, color_params)?;
    let mut undist = vec![0.0_f32; DEPTH_PIXELS];
    let mut reg_bgrx = vec![0_u8; REGISTERED_FRAME_BYTES];
    let mut bigdepth = vec![0.0_f32; BIGDEPTH_PIXELS];
    let mut color_depth_map = vec![0_i32; DEPTH_PIXELS];

    reg.undistort_depth(&ref_depth, &mut undist)?;
    let (u_max, _, _, u_gt, _) = max_abs_diff(&undist, &ref_undist);
    reg.apply(
        &ref_rgb,
        &ref_depth,
        &mut undist,
        &mut reg_bgrx,
        true,
        Some(&mut bigdepth),
        Some(&mut color_depth_map),
    )?;
    let reg_diffs = reg_bgrx
        .iter()
        .zip(&ref_reg)
        .filter(|(a, b)| a != b)
        .count();
    println!("parity reg: undist(max={u_max:.6}, >1e-4={u_gt}), reg_bgrx_byte_diffs={reg_diffs}");

    run_bench("registration_undistort", 20, 200, || {
        reg.undistort_depth(black_box(&ref_depth), black_box(&mut undist))?;
        Ok(())
    })?;
    run_bench("registration_apply_filtered", 10, 80, || {
        reg.apply(
            black_box(&ref_rgb),
            black_box(&ref_depth),
            black_box(&mut undist),
            black_box(&mut reg_bgrx),
            true,
            Some(black_box(&mut bigdepth)),
            Some(black_box(&mut color_depth_map)),
        )?;
        Ok(())
    })?;
    run_bench("registration_apply_filt_nobd", 10, 80, || {
        reg.apply(
            black_box(&ref_rgb),
            black_box(&ref_depth),
            black_box(&mut undist),
            black_box(&mut reg_bgrx),
            true,
            None,
            None,
        )?;
        Ok(())
    })?;
    run_bench("registration_apply_unfiltered", 10, 80, || {
        reg.apply(
            black_box(&ref_rgb),
            black_box(&ref_depth),
            black_box(&mut undist),
            black_box(&mut reg_bgrx),
            false,
            None,
            None,
        )?;
        Ok(())
    })?;
    let mut xyz_out = vec![[0.0_f32; 3]; DEPTH_PIXELS];
    run_bench("registration_points_xyz", 10, 80, || {
        reg.get_points_xyz_into(black_box(&undist), black_box(&mut xyz_out))?;
        Ok(())
    })?;

    #[cfg(feature = "wgpu")]
    {
        match WgpuDepthPacketProcessor::new(ir_params, &p0, DepthProcessorConfig::default()) {
            Ok(mut gpu) => {
                gpu.load_lookup_table(&lut)?;
                println!("wgpu adapter: {:?}", gpu.adapter_info());
                gpu.process(&ir_pkt, &mut ir_out, &mut depth_out)?;
                let (wd_max, wd_p999, wd_rmse, wd_gt, _) = max_abs_diff(&depth_out, &ref_depth);
                let (wi_max, wi_p999, wi_rmse, wi_gt, _) = max_abs_diff(&ir_out, &ref_ir);
                println!(
                    "parity wgpu: depth(max={wd_max:.6}, rmse={wd_rmse:.2e}, p99.9={wd_p999:.6}, >1e-4={wd_gt}), ir(max={wi_max:.6}, rmse={wi_rmse:.2e}, p99.9={wi_p999:.6}, >1e-4={wi_gt})"
                );
                run_bench("tof_wgpu_process", 10, 100, || {
                    gpu.process(
                        black_box(&ir_pkt),
                        black_box(&mut ir_out),
                        black_box(&mut depth_out),
                    )?;
                    Ok(())
                })?;
                run_bench("tof_wgpu_depth_only", 10, 100, || {
                    gpu.process_depth_only(black_box(&ir_pkt), black_box(&mut depth_out))?;
                    Ok(())
                })?;
                let mut gpu_reg =
                    WgpuRegistration::from_depth_processor(&gpu, ir_params, color_params)?;
                run_bench("wgpu_fused_tof_undist", 10, 80, || {
                    gpu_reg.process_tof_and_undistort(
                        &mut gpu,
                        black_box(&ir_pkt),
                        None,
                        black_box(&mut undist),
                    )?;
                    Ok(())
                })?;
                run_bench("wgpu_fused_tof_cdm_gather", 10, 80, || {
                    gpu_reg.process_tof_and_color_depth_map(
                        &mut gpu,
                        black_box(&ir_pkt),
                        None,
                        black_box(&mut undist),
                        black_box(&mut color_depth_map),
                    )?;
                    Registration::gather_registered_rgb_from_cdm(
                        black_box(&color_depth_map),
                        black_box(&ref_rgb),
                        black_box(&mut reg_bgrx),
                    )?;
                    Ok(())
                })?;
            }
            Err(err) => println!("wgpu init skipped: {err}"),
        }
    }

    let mut kde = KdeDepthPacketProcessor::new(ir_params, &p0, DepthProcessorConfig::default())?;
    kde.load_lookup_table(&lut)?;
    kde.process(&ir_pkt, &mut ir_out, &mut depth_out)?;
    let (mut valid_both, mut within_5cm, mut within_2cm) = (0_usize, 0_usize, 0_usize);
    for (&k, &r) in depth_out.iter().zip(&ref_depth) {
        if r > 500.0 && r < 4500.0 && k > 0.0 {
            valid_both += 1;
            let diff = (k - r).abs();
            if diff <= 50.0 {
                within_5cm += 1;
            }
            if diff <= 20.0 {
                within_2cm += 1;
            }
        }
    }
    println!(
        "parity kde (<4.5m valid_both={valid_both}): within_20mm={within_2cm}, within_50mm={within_5cm}"
    );
    run_bench("tof_kde_cpu_process", 3, 20, || {
        kde.process(
            black_box(&ir_pkt),
            black_box(&mut ir_out),
            black_box(&mut depth_out),
        )?;
        Ok(())
    })?;

    kde.set_kde_parameters(KdeParams {
        num_hypotheses: 3,
        ..KdeParams::default()
    });
    run_bench("tof_kde_cpu_3hyp", 3, 15, || {
        kde.process(
            black_box(&ir_pkt),
            black_box(&mut ir_out),
            black_box(&mut depth_out),
        )?;
        Ok(())
    })?;

    Ok(())
}
