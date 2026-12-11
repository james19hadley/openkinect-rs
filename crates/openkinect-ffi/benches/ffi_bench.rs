#![allow(
    unsafe_code,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::similar_names
)]

use core::ffi::c_void;
use std::error::Error;
use std::hint::black_box;
use std::ptr;
use std::time::Instant;

use openkinect_ffi::{
    OK_COLOR_BGRX32, OK_COLOR_RGB24, OK_DEPTH_MM_F32, OK_DEPTH_MM_U16, OK_GENERATION_V1,
    OK_GENERATION_V2, OK_IR_NONE, OkColorFrameView, OkDepthFrameView, OkIntrinsics, OkSource,
    OkStatus, ok_color_view_to_rgb24, ok_color_view_to_rgba8, ok_depth_view_to_f32,
    ok_depth_view_to_u16, ok_depth_view_to_xyz, ok_mock_push_frame_f32, ok_mock_push_frame_u16,
    ok_source_create_mock, ok_source_destroy, ok_source_poll_events, ok_source_set_color_callback,
    ok_source_set_depth_callback, ok_source_start, ok_source_stop,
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

struct ReplaySink {
    intr: OkIntrinsics,
    f32_buf: Vec<f32>,
    u16_buf: Vec<u16>,
    xyz_buf: Vec<f32>,
    rgba_buf: Vec<u8>,
}

unsafe extern "C" fn on_depth_v1(view: *const OkDepthFrameView, ctx: *mut c_void) {
    // SAFETY: Caller passes valid `&mut ReplaySink` synchronously during `poll_events`.
    let sink = unsafe { &mut *ctx.cast::<ReplaySink>() };
    let _ = unsafe { ok_depth_view_to_f32(view, sink.f32_buf.as_mut_ptr(), sink.f32_buf.len()) };
    let _ = unsafe {
        ok_depth_view_to_xyz(
            view,
            &raw const sink.intr,
            sink.xyz_buf.as_mut_ptr(),
            sink.xyz_buf.len(),
        )
    };
    black_box(sink.xyz_buf.as_ptr());
}

unsafe extern "C" fn on_depth_v2(view: *const OkDepthFrameView, ctx: *mut c_void) {
    // SAFETY: Caller passes valid `&mut ReplaySink` synchronously during `poll_events`.
    let sink = unsafe { &mut *ctx.cast::<ReplaySink>() };
    let _ = unsafe { ok_depth_view_to_u16(view, sink.u16_buf.as_mut_ptr(), sink.u16_buf.len()) };
    let _ = unsafe {
        ok_depth_view_to_xyz(
            view,
            &raw const sink.intr,
            sink.xyz_buf.as_mut_ptr(),
            sink.xyz_buf.len(),
        )
    };
    black_box(sink.xyz_buf.as_ptr());
}

unsafe extern "C" fn on_color(view: *const OkColorFrameView, ctx: *mut c_void) {
    // SAFETY: Caller passes valid `&mut ReplaySink` synchronously during `poll_events`.
    let sink = unsafe { &mut *ctx.cast::<ReplaySink>() };
    let _ =
        unsafe { ok_color_view_to_rgba8(view, sink.rgba_buf.as_mut_ptr(), sink.rgba_buf.len()) };
    black_box(sink.rgba_buf.as_ptr());
}

fn main() -> Result<(), Box<dyn Error>> {
    println!("=== openkinect-ffi C-ABI offline benchmarks ===");

    let v1_pixels = 640 * 480;
    let v2_pixels = 512 * 424;
    let c1080_pixels = 1920 * 1080;

    let v1_depth: Vec<u16> = (0..v1_pixels)
        .map(|i: usize| {
            if ((i.wrapping_mul(2_654_435_761)) >> 24) < 51 {
                0
            } else {
                (500 + (i % 4000)) as u16
            }
        })
        .collect();
    let v2_depth: Vec<f32> = (0..v2_pixels)
        .map(|i: usize| {
            let h = (i.wrapping_mul(2_654_435_761)) >> 24;
            if h < 35 {
                0.0
            } else if h < 45 {
                f32::NAN
            } else {
                500.25 + ((i % 4000) as f32) * 0.9375
            }
        })
        .collect();
    let v2_ir = v2_depth.clone();
    let v1_rgb: Vec<u8> = (0..v1_pixels * 3).map(|i| (i * 131 + 17) as u8).collect();
    let v2_bgrx: Vec<u8> = (0..c1080_pixels * 4)
        .map(|i| (i * 131 + 17) as u8)
        .collect();

    let v1_intr = OkIntrinsics {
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
    let v2_intr = OkIntrinsics {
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

    let mut xyz_v1 = vec![0.0_f32; v1_pixels * 3];
    let mut u16_v2 = vec![0_u16; v2_pixels];
    let mut rgba_1080 = vec![0_u8; c1080_pixels * 4];
    let mut rgb_1080 = vec![0_u8; c1080_pixels * 3];

    let v1_view = OkDepthFrameView {
        depth_format: OK_DEPTH_MM_U16,
        ir_format: OK_IR_NONE,
        width: 640,
        height: 480,
        device_ticks: 0,
        monotonic_ns: 0,
        sequence: 0,
        has_monotonic_ns: 0,
        has_sequence: 0,
        reserved: 0,
        depth_ptr: v1_depth.as_ptr().cast::<c_void>(),
        depth_len: v1_depth.len(),
        ir_ptr: ptr::null(),
        ir_len: 0,
    };
    let v2_view = OkDepthFrameView {
        depth_format: OK_DEPTH_MM_F32,
        ir_format: OK_IR_NONE,
        width: 512,
        height: 424,
        device_ticks: 0,
        monotonic_ns: 0,
        sequence: 0,
        has_monotonic_ns: 0,
        has_sequence: 0,
        reserved: 0,
        depth_ptr: v2_depth.as_ptr().cast::<c_void>(),
        depth_len: v2_depth.len(),
        ir_ptr: ptr::null(),
        ir_len: 0,
    };
    let c_view = OkColorFrameView {
        format: OK_COLOR_BGRX32,
        width: 1920,
        height: 1080,
        device_ticks: 0,
        monotonic_ns: 0,
        sequence: 0,
        has_monotonic_ns: 0,
        has_sequence: 0,
        reserved: 0,
        data_ptr: v2_bgrx.as_ptr(),
        data_len: v2_bgrx.len(),
    };

    bench_us("ffi_depth_u16_to_xyz (640x480)", 20, 200, || {
        let st = unsafe {
            ok_depth_view_to_xyz(
                &raw const v1_view,
                &raw const v1_intr,
                xyz_v1.as_mut_ptr(),
                xyz_v1.len(),
            )
        };
        assert_eq!(st, OkStatus::Ok);
        black_box(&xyz_v1);
        Ok(())
    })?;

    bench_us("ffi_depth_f32_to_u16 (512x424)", 20, 200, || {
        let st =
            unsafe { ok_depth_view_to_u16(&raw const v2_view, u16_v2.as_mut_ptr(), u16_v2.len()) };
        assert_eq!(st, OkStatus::Ok);
        black_box(&u16_v2);
        Ok(())
    })?;

    bench_us("ffi_color_bgrx32_to_rgba8 (1920x1080)", 10, 100, || {
        let st = unsafe {
            ok_color_view_to_rgba8(&raw const c_view, rgba_1080.as_mut_ptr(), rgba_1080.len())
        };
        assert_eq!(st, OkStatus::Ok);
        black_box(&rgba_1080);
        Ok(())
    })?;

    bench_us("ffi_color_bgrx32_to_rgb24 (1920x1080)", 10, 100, || {
        let st = unsafe {
            ok_color_view_to_rgb24(&raw const c_view, rgb_1080.as_mut_ptr(), rgb_1080.len())
        };
        assert_eq!(st, OkStatus::Ok);
        black_box(&rgb_1080);
        Ok(())
    })?;

    // End-to-end FFI streaming mock push + poll loop (v1: 640x480 depth + RGB24).
    {
        let mut src: *mut OkSource = ptr::null_mut();
        let mut sink = ReplaySink {
            intr: v1_intr,
            f32_buf: vec![0.0; v1_pixels],
            u16_buf: Vec::new(),
            xyz_buf: vec![0.0; v1_pixels * 3],
            rgba_buf: vec![0; v1_pixels * 4],
        };
        unsafe {
            assert_eq!(
                ok_source_create_mock(
                    OK_GENERATION_V1,
                    c"bench-ffi-v1".as_ptr(),
                    &raw const v1_intr,
                    640,
                    480,
                    &raw mut src,
                ),
                OkStatus::Ok
            );
            assert_eq!(
                ok_source_set_depth_callback(
                    src,
                    Some(on_depth_v1),
                    (&raw mut sink).cast::<c_void>()
                ),
                OkStatus::Ok
            );
            assert_eq!(
                ok_source_set_color_callback(src, Some(on_color), (&raw mut sink).cast::<c_void>()),
                OkStatus::Ok
            );
            assert_eq!(ok_source_start(src), OkStatus::Ok);
        }
        let mut seq = 0_u32;
        bench_us("ffi_mock_push_poll_v1 (640x480+rgb24)", 10, 100, || {
            unsafe {
                let st = ok_mock_push_frame_u16(
                    src,
                    640,
                    480,
                    v1_depth.as_ptr(),
                    v1_depth.len(),
                    ptr::null(),
                    0,
                    OK_COLOR_RGB24,
                    640,
                    480,
                    v1_rgb.as_ptr(),
                    v1_rgb.len(),
                    u64::from(seq) * 33,
                    u64::from(seq) * 33_333_333,
                    seq,
                );
                assert_eq!(st, OkStatus::Ok);
                assert_eq!(ok_source_poll_events(src, 0), OkStatus::Ok);
            }
            seq = seq.wrapping_add(1);
            Ok(())
        })?;
        unsafe {
            assert_eq!(ok_source_stop(src), OkStatus::Ok);
            ok_source_destroy(src);
        }
    }

    // End-to-end FFI streaming mock push + poll loop (v2: 512x424 depth+IR + 1080p BGRX32).
    {
        let mut src: *mut OkSource = ptr::null_mut();
        let mut sink = ReplaySink {
            intr: v2_intr,
            f32_buf: Vec::new(),
            u16_buf: vec![0; v2_pixels],
            xyz_buf: vec![0.0; v2_pixels * 3],
            rgba_buf: vec![0; c1080_pixels * 4],
        };
        unsafe {
            assert_eq!(
                ok_source_create_mock(
                    OK_GENERATION_V2,
                    c"bench-ffi-v2".as_ptr(),
                    &raw const v2_intr,
                    1920,
                    1080,
                    &raw mut src,
                ),
                OkStatus::Ok
            );
            assert_eq!(
                ok_source_set_depth_callback(
                    src,
                    Some(on_depth_v2),
                    (&raw mut sink).cast::<c_void>()
                ),
                OkStatus::Ok
            );
            assert_eq!(
                ok_source_set_color_callback(src, Some(on_color), (&raw mut sink).cast::<c_void>()),
                OkStatus::Ok
            );
            assert_eq!(ok_source_start(src), OkStatus::Ok);
        }
        let mut seq = 0_u32;
        bench_us("ffi_mock_push_poll_v2 (512x424+1080p)", 5, 60, || {
            unsafe {
                let st = ok_mock_push_frame_f32(
                    src,
                    512,
                    424,
                    v2_depth.as_ptr(),
                    v2_depth.len(),
                    v2_ir.as_ptr(),
                    v2_ir.len(),
                    OK_COLOR_BGRX32,
                    1920,
                    1080,
                    v2_bgrx.as_ptr(),
                    v2_bgrx.len(),
                    u64::from(seq) * 33,
                    u64::from(seq) * 33_333_333,
                    seq,
                );
                assert_eq!(st, OkStatus::Ok);
                assert_eq!(ok_source_poll_events(src, 0), OkStatus::Ok);
            }
            seq = seq.wrapping_add(1);
            Ok(())
        })?;
        unsafe {
            assert_eq!(ok_source_stop(src), OkStatus::Ok);
            ok_source_destroy(src);
        }
    }

    Ok(())
}
