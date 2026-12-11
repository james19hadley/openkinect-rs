#![forbid(unsafe_code)]
#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::similar_names
)]

use std::error::Error;
use std::hint::black_box;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use openkinect::{
    ColorPixels, DepthIntrinsics, DepthPixels, DepthSource, FrameDimensions, FrameTimestamp,
    IrPixels, MockColorBuffer, MockDepthBuffer, MockDepthSource, MockFrame, MockIrBuffer,
    SensorGeneration,
};

fn bench_us(
    name: &str,
    warmup: usize,
    iters: usize,
    mut f: impl FnMut() -> Result<(), Box<dyn Error>>,
) -> Result<(), Box<dyn Error>> {
    for _ in 0..warmup {
        f()?;
    }
    let mut samples_us = Vec::with_capacity(iters);
    let total_start = Instant::now();
    for _ in 0..iters {
        let t0 = Instant::now();
        f()?;
        samples_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let total_us = total_start.elapsed().as_secs_f64() * 1e6;
    samples_us.sort_by(f64::total_cmp);
    let mean_us = total_us / (iters as f64);
    let median_us = samples_us[iters / 2];
    let p95_us = samples_us[(iters * 95) / 100];
    let fps = 1e6 / median_us;
    println!(
        "{name:<44} median={median_us:8.1} us  mean={mean_us:8.1} us  p95={p95_us:8.1} us  ({fps:8.1} fps)"
    );
    Ok(())
}

fn make_v1_depth(n: usize) -> Vec<u16> {
    let mut out = vec![0_u16; n];
    for (i, slot) in out.iter_mut().enumerate() {
        // Pseudo-random mix (~20% invalid zeros like real Kinect depth edges).
        let hash = (i.wrapping_mul(2_654_435_761)) >> 24;
        *slot = if hash < 51 {
            0
        } else {
            u16::try_from(500 + (i % 4000)).unwrap_or(1000)
        };
    }
    out
}

fn make_v2_depth_f32(n: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; n];
    for (i, slot) in out.iter_mut().enumerate() {
        let hash = (i.wrapping_mul(2_654_435_761)) >> 24;
        *slot = if hash < 35 {
            0.0
        } else if hash < 45 {
            f32::NAN
        } else if hash < 50 {
            f32::INFINITY
        } else {
            500.25 + ((i % 4000) as f32) * 0.9375
        };
    }
    out
}

fn make_bytes(n: usize) -> Vec<u8> {
    (0..n)
        .map(|i| u8::try_from((i * 131 + 17) & 0xFF).unwrap_or(0))
        .collect()
}

fn main() -> Result<(), Box<dyn Error>> {
    println!("=== openkinect facade offline benchmarks ===");

    let v1_dims = FrameDimensions::new(640, 480);
    let v1_pixels = 640 * 480;
    let v2_dims = FrameDimensions::new(512, 424);
    let v2_pixels = 512 * 424;
    let color_1080p_pixels = 1920 * 1080;

    let v1_intr = DepthIntrinsics {
        fx: 575.8157,
        fy: 575.8157,
        cx: 320.0,
        cy: 240.0,
        k1: 0.0,
        k2: 0.0,
        k3: 0.0,
        p1: 0.0,
        p2: 0.0,
    };
    let v2_intr = DepthIntrinsics {
        fx: 365.7293,
        fy: 365.7293,
        cx: 257.6038,
        cy: 206.867,
        k1: 0.0,
        k2: 0.0,
        k3: 0.0,
        p1: 0.0,
        p2: 0.0,
    };

    let v1_depth_u16 = make_v1_depth(v1_pixels);
    let v2_depth_f32 = make_v2_depth_f32(v2_pixels);
    let v2_ir_f32 = make_v2_depth_f32(v2_pixels);
    let v1_rgb24 = make_bytes(v1_pixels * 3);
    let v2_bgrx32 = make_bytes(color_1080p_pixels * 4);

    let mut xyz_v1 = vec![0.0_f32; v1_pixels * 3];
    let mut xyz_v2 = vec![0.0_f32; v2_pixels * 3];
    let mut depth_u16_out = vec![0_u16; v2_pixels];
    let mut depth_f32_out = vec![0.0_f32; v1_pixels];
    let mut ir_u16_out = vec![0_u16; v2_pixels];
    let mut rgba_v1_out = vec![0_u8; v1_pixels * 4];
    let mut rgba_1080p_out = vec![0_u8; color_1080p_pixels * 4];
    let mut rgb_1080p_out = vec![0_u8; color_1080p_pixels * 3];

    bench_us("depth_u16_to_xyz (640x480)", 20, 200, || {
        v1_intr.project_depth_to_xyz_into(
            v1_dims,
            DepthPixels::MillimetersU16(black_box(&v1_depth_u16)),
            &mut xyz_v1,
        )?;
        black_box(&xyz_v1);
        Ok(())
    })?;

    bench_us("depth_f32_to_xyz (512x424)", 20, 200, || {
        v2_intr.project_depth_to_xyz_into(
            v2_dims,
            DepthPixels::MillimetersF32(black_box(&v2_depth_f32)),
            &mut xyz_v2,
        )?;
        black_box(&xyz_v2);
        Ok(())
    })?;

    bench_us("depth_f32_to_u16 (512x424)", 20, 200, || {
        DepthPixels::MillimetersF32(black_box(&v2_depth_f32))
            .write_mm_u16_into(&mut depth_u16_out)?;
        black_box(&depth_u16_out);
        Ok(())
    })?;

    bench_us("depth_u16_to_f32 (640x480)", 20, 200, || {
        DepthPixels::MillimetersU16(black_box(&v1_depth_u16))
            .write_mm_f32_into(&mut depth_f32_out)?;
        black_box(&depth_f32_out);
        Ok(())
    })?;

    bench_us("ir_f32_to_u16 (512x424)", 20, 200, || {
        IrPixels::F32(black_box(&v2_ir_f32)).write_u16_into(&mut ir_u16_out)?;
        black_box(&ir_u16_out);
        Ok(())
    })?;

    bench_us("color_rgb24_to_rgba8 (640x480)", 20, 200, || {
        ColorPixels::Rgb24(black_box(&v1_rgb24)).write_rgba_into(&mut rgba_v1_out)?;
        black_box(&rgba_v1_out);
        Ok(())
    })?;

    bench_us("color_bgrx32_to_rgba8 (1920x1080)", 10, 100, || {
        ColorPixels::Bgrx32(black_box(&v2_bgrx32)).write_rgba_into(&mut rgba_1080p_out)?;
        black_box(&rgba_1080p_out);
        Ok(())
    })?;

    bench_us("color_bgrx32_to_rgb24 (1920x1080)", 10, 100, || {
        ColorPixels::Bgrx32(black_box(&v2_bgrx32)).write_rgb_into(&mut rgb_1080p_out)?;
        black_box(&rgb_1080p_out);
        Ok(())
    })?;

    // Mock streaming push+poll loop (v1: 640x480 depth+RGB24, v2: 512x424 depth+IR + 1080p BGRX32)
    {
        let mut mock = MockDepthSource::new(
            SensorGeneration::V1,
            "bench-v1",
            Some(v1_intr),
            Some(v1_dims),
        );
        let xyz_cb = Arc::new(Mutex::new(vec![0.0_f32; v1_pixels * 3]));
        let rgba_cb = Arc::new(Mutex::new(vec![0_u8; v1_pixels * 4]));
        let xyz_c = Arc::clone(&xyz_cb);
        mock.set_depth_callback(Box::new(move |frame| {
            if let Ok(mut dst) = xyz_c.lock() {
                let _ = frame.project_to_xyz_into(&v1_intr, &mut dst);
                black_box(dst.as_ptr());
            }
        }));
        let rgba_c = Arc::clone(&rgba_cb);
        mock.set_color_callback(Box::new(move |frame| {
            if let Ok(mut dst) = rgba_c.lock() {
                let _ = frame.pixels.write_rgba_into(&mut dst);
                black_box(dst.as_ptr());
            }
        }));
        mock.start()?;
        let mut seq = 0_u32;
        bench_us("mock_push_poll_v1 (640x480 depth+rgb24)", 10, 100, || {
            mock.push_frame(MockFrame {
                depth_dimensions: v1_dims,
                depth: MockDepthBuffer::U16(v1_depth_u16.clone()),
                ir: None,
                color: Some((v1_dims, MockColorBuffer::Rgb24(v1_rgb24.clone()))),
                timestamp: FrameTimestamp {
                    device_ticks: u64::from(seq) * 33,
                    monotonic_ns: Some(u64::from(seq) * 33_333_333),
                    sequence: Some(seq),
                },
            });
            seq = seq.wrapping_add(1);
            mock.poll_events(Some(Duration::ZERO))?;
            Ok(())
        })?;
        mock.stop()?;
    }

    {
        let cdims = FrameDimensions::new(1920, 1080);
        let mut mock =
            MockDepthSource::new(SensorGeneration::V2, "bench-v2", Some(v2_intr), Some(cdims));
        let u16_cb = Arc::new(Mutex::new(vec![0_u16; v2_pixels]));
        let rgba_cb = Arc::new(Mutex::new(vec![0_u8; color_1080p_pixels * 4]));
        let u16_c = Arc::clone(&u16_cb);
        mock.set_depth_callback(Box::new(move |frame| {
            if let Ok(mut dst) = u16_c.lock() {
                let _ = frame.pixels.write_mm_u16_into(&mut dst);
                black_box(dst.as_ptr());
            }
        }));
        let rgba_c = Arc::clone(&rgba_cb);
        mock.set_color_callback(Box::new(move |frame| {
            if let Ok(mut dst) = rgba_c.lock() {
                let _ = frame.pixels.write_rgba_into(&mut dst);
                black_box(dst.as_ptr());
            }
        }));
        mock.start()?;
        let mut seq = 0_u32;
        bench_us("mock_push_poll_v2 (512x424+1080p bgrx)", 5, 50, || {
            mock.push_frame(MockFrame {
                depth_dimensions: v2_dims,
                depth: MockDepthBuffer::F32(v2_depth_f32.clone()),
                ir: Some(MockIrBuffer::F32(v2_ir_f32.clone())),
                color: Some((cdims, MockColorBuffer::Bgrx32(v2_bgrx32.clone()))),
                timestamp: FrameTimestamp {
                    device_ticks: u64::from(seq) * 33,
                    monotonic_ns: Some(u64::from(seq) * 33_333_333),
                    sequence: Some(seq),
                },
            });
            seq = seq.wrapping_add(1);
            mock.poll_events(Some(Duration::ZERO))?;
            Ok(())
        })?;
        mock.stop()?;
    }

    // Zero-alloc streaming mock replay via `push_frame_from_slices` (recycled buffer pool).
    {
        let mut mock = MockDepthSource::new(
            SensorGeneration::V1,
            "bench-v1-recycled",
            Some(v1_intr),
            Some(v1_dims),
        );
        let xyz_cb = Arc::new(Mutex::new(vec![0.0_f32; v1_pixels * 3]));
        let rgba_cb = Arc::new(Mutex::new(vec![0_u8; v1_pixels * 4]));
        let xyz_c = Arc::clone(&xyz_cb);
        mock.set_depth_callback(Box::new(move |frame| {
            if let Ok(mut dst) = xyz_c.lock() {
                let _ = frame.project_to_xyz_into(&v1_intr, &mut dst);
                black_box(dst.as_ptr());
            }
        }));
        let rgba_c = Arc::clone(&rgba_cb);
        mock.set_color_callback(Box::new(move |frame| {
            if let Ok(mut dst) = rgba_c.lock() {
                let _ = frame.pixels.write_rgba_into(&mut dst);
                black_box(dst.as_ptr());
            }
        }));
        mock.start()?;
        let mut seq = 0_u32;
        bench_us("mock_push_slices_v1 (recycled, 640x480)", 10, 100, || {
            mock.push_frame_from_slices(
                v1_dims,
                DepthPixels::MillimetersU16(black_box(&v1_depth_u16)),
                None,
                Some((v1_dims, ColorPixels::Rgb24(black_box(&v1_rgb24)))),
                FrameTimestamp {
                    device_ticks: u64::from(seq) * 33,
                    monotonic_ns: Some(u64::from(seq) * 33_333_333),
                    sequence: Some(seq),
                },
            )?;
            seq = seq.wrapping_add(1);
            mock.poll_events(Some(Duration::ZERO))?;
            Ok(())
        })?;
        mock.stop()?;
    }

    {
        let cdims = FrameDimensions::new(1920, 1080);
        let mut mock = MockDepthSource::new(
            SensorGeneration::V2,
            "bench-v2-recycled",
            Some(v2_intr),
            Some(cdims),
        );
        let u16_cb = Arc::new(Mutex::new(vec![0_u16; v2_pixels]));
        let rgba_cb = Arc::new(Mutex::new(vec![0_u8; color_1080p_pixels * 4]));
        let u16_c = Arc::clone(&u16_cb);
        mock.set_depth_callback(Box::new(move |frame| {
            if let Ok(mut dst) = u16_c.lock() {
                let _ = frame.pixels.write_mm_u16_into(&mut dst);
                black_box(dst.as_ptr());
            }
        }));
        let rgba_c = Arc::clone(&rgba_cb);
        mock.set_color_callback(Box::new(move |frame| {
            if let Ok(mut dst) = rgba_c.lock() {
                let _ = frame.pixels.write_rgba_into(&mut dst);
                black_box(dst.as_ptr());
            }
        }));
        mock.start()?;
        let mut seq = 0_u32;
        bench_us("mock_push_slices_v2 (recycled, 1080p)", 5, 50, || {
            mock.push_frame_from_slices(
                v2_dims,
                DepthPixels::MillimetersF32(black_box(&v2_depth_f32)),
                Some(IrPixels::F32(black_box(&v2_ir_f32))),
                Some((cdims, ColorPixels::Bgrx32(black_box(&v2_bgrx32)))),
                FrameTimestamp {
                    device_ticks: u64::from(seq) * 33,
                    monotonic_ns: Some(u64::from(seq) * 33_333_333),
                    sequence: Some(seq),
                },
            )?;
            seq = seq.wrapping_add(1);
            mock.poll_events(Some(Duration::ZERO))?;
            Ok(())
        })?;
        mock.stop()?;
    }

    Ok(())
}
