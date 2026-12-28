#![allow(unsafe_code, clippy::cast_possible_truncation)]

use core::cell::UnsafeCell;
use core::ffi::{CStr, c_void};
use core::mem::{MaybeUninit, align_of, offset_of, size_of};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr;

use openkinect_ffi::{
    OK_COLOR_BGRX32, OK_COLOR_RAW, OK_COLOR_RGB24, OK_COLOR_RGBA8, OK_DEPTH_COMPUTE_AUTO,
    OK_DEPTH_COMPUTE_CPU, OK_DEPTH_COMPUTE_KDE, OK_DEPTH_COMPUTE_WGPU, OK_DEPTH_MM_F32,
    OK_DEPTH_MM_U16, OK_DEPTH_PACKED_U8, OK_GENERATION_V1, OK_GENERATION_V2, OK_IR_F32, OK_IR_NONE,
    OK_IR_U8, OK_IR_U16, OK_USB_DEFAULT, OK_USB_NUSB, OK_USB_RUSB, OkColorFrameView,
    OkDepthFrameView, OkDeviceInfo, OkDimensions, OkIntrinsics, OkMetadata, OkOptions, OkSource,
    OkStatus, ok_clear_error, ok_color_view_to_rgb24, ok_color_view_to_rgba8,
    ok_depth_view_ir_to_f32, ok_depth_view_ir_to_u16, ok_depth_view_to_f32, ok_depth_view_to_u16,
    ok_depth_view_to_xyz, ok_discover_devices, ok_host_monotonic_ns, ok_last_error,
    ok_mock_push_depth_f32, ok_mock_push_depth_u16, ok_mock_push_frame_f32, ok_mock_push_frame_u16,
    ok_options_default, ok_project_pixel_to_3d, ok_source_create_mock, ok_source_destroy,
    ok_source_is_streaming, ok_source_metadata, ok_source_open_by_index, ok_source_open_by_serial,
    ok_source_open_default, ok_source_poll_events, ok_source_set_color_callback,
    ok_source_set_depth_callback, ok_source_start, ok_source_stop,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[derive(Default)]
struct CaptureState {
    frames: usize,
    last_width: u32,
    last_height: u32,
    last_format: u32,
    last_ir_format: u32,
    last_first_f32: f32,
    last_first_u16: u16,
}

unsafe extern "C" fn on_depth_frame(view_ptr: *const OkDepthFrameView, user_data: *mut c_void) {
    if view_ptr.is_null() || user_data.is_null() {
        return;
    }
    // SAFETY: Guaranteed non-null by `openkinect-ffi` callback contract & test caller.
    let view = unsafe { &*view_ptr };
    // SAFETY: Caller passes `&mut CaptureState` while poll_events runs synchronously.
    let state = unsafe { &mut *user_data.cast::<CaptureState>() };
    state.frames += 1;
    state.last_width = view.width;
    state.last_height = view.height;
    state.last_format = view.depth_format;
    state.last_ir_format = view.ir_format;

    let mut f32_buf = vec![0.0_f32; view.depth_len];
    let st_f = unsafe { ok_depth_view_to_f32(view_ptr, f32_buf.as_mut_ptr(), f32_buf.len()) };
    assert_eq!(st_f, OkStatus::Ok);
    state.last_first_f32 = f32_buf[0];

    let mut u16_buf = vec![0_u16; view.depth_len];
    let st_u = unsafe { ok_depth_view_to_u16(view_ptr, u16_buf.as_mut_ptr(), u16_buf.len()) };
    assert_eq!(st_u, OkStatus::Ok);
    state.last_first_u16 = u16_buf[0];
}

#[test]
fn ffi_mock_errors_and_projection() {
    let opts = ok_options_default();
    assert_eq!(opts.enable_color, 1);
    let _ = ok_host_monotonic_ns();

    unsafe {
        assert_eq!(
            ok_source_create_mock(
                OK_GENERATION_V2,
                ptr::null(),
                ptr::null(),
                0,
                0,
                ptr::null_mut()
            ),
            OkStatus::NullPointer
        );
        let msg = CStr::from_ptr(ok_last_error())
            .to_string_lossy()
            .into_owned();
        assert_ne!(msg, "");
        ok_clear_error();
        assert_eq!(CStr::from_ptr(ok_last_error()).to_bytes(), b"");
    }

    let intr = OkIntrinsics {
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
    let mut xyz = [0.0_f32; 3];
    unsafe {
        assert_eq!(
            ok_project_pixel_to_3d(&raw const intr, 255.5, 211.5, 1000.0, xyz.as_mut_ptr()),
            OkStatus::Ok
        );
    }
    assert!((xyz[2] - 1000.0).abs() < 1e-4);
}

#[test]
fn ffi_mock_v2_f32_roundtrip() {
    let intr = OkIntrinsics {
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
    let mut src_v2: *mut OkSource = ptr::null_mut();
    unsafe {
        assert_eq!(
            ok_source_create_mock(
                OK_GENERATION_V2,
                c"ffi-test-v2".as_ptr(),
                &raw const intr,
                1920,
                1080,
                &raw mut src_v2,
            ),
            OkStatus::Ok
        );
        assert!(!src_v2.is_null());

        let mut meta = MaybeUninit::<OkMetadata>::uninit();
        assert_eq!(ok_source_metadata(src_v2, meta.as_mut_ptr()), OkStatus::Ok);
        let meta = meta.assume_init();
        assert_eq!(meta.generation, OK_GENERATION_V2);
        assert_eq!(meta.has_intrinsics, 1);
        assert_eq!(meta.color_dimensions.width, 1920);
        assert_eq!(
            CStr::from_ptr(meta.serial.as_ptr()).to_str().ok(),
            Some("ffi-test-v2")
        );

        let mut state = CaptureState::default();
        assert_eq!(
            ok_source_set_depth_callback(
                src_v2,
                Some(on_depth_frame),
                (&raw mut state).cast::<c_void>(),
            ),
            OkStatus::Ok
        );
        assert_eq!(ok_source_is_streaming(src_v2), 0);
        assert_eq!(ok_source_start(src_v2), OkStatus::Ok);
        assert_eq!(ok_source_is_streaming(src_v2), 1);

        let depth_f32 = [1525.0_f32; 16];
        let ir_f32 = [250.0_f32; 16];
        assert_eq!(
            ok_mock_push_depth_f32(
                src_v2,
                4,
                4,
                depth_f32.as_ptr(),
                depth_f32.len(),
                ir_f32.as_ptr(),
                ir_f32.len(),
                1234,
            ),
            OkStatus::Ok
        );
        assert_eq!(ok_source_poll_events(src_v2, 0), OkStatus::Ok);
        assert_eq!(state.frames, 1);
        assert_eq!(state.last_width, 4);
        assert_eq!(state.last_height, 4);
        assert_eq!(state.last_format, OK_DEPTH_MM_F32);
        assert_eq!(state.last_ir_format, OK_IR_F32);
        assert!((state.last_first_f32 - 1525.0).abs() < 1e-4);
        assert_eq!(state.last_first_u16, 1525);

        assert_eq!(ok_source_stop(src_v2), OkStatus::Ok);
        assert_eq!(ok_source_is_streaming(src_v2), 0);
        ok_source_destroy(src_v2);
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn ffi_mock_v1_u16_and_color_roundtrip() {
    let mut src_v1: *mut OkSource = ptr::null_mut();
    unsafe {
        assert_eq!(
            ok_source_create_mock(
                OK_GENERATION_V1,
                c"ffi-test-v1".as_ptr(),
                ptr::null(),
                0,
                0,
                &raw mut src_v1,
            ),
            OkStatus::Ok
        );
        let mut state = CaptureState::default();
        assert_eq!(
            ok_source_set_depth_callback(
                src_v1,
                Some(on_depth_frame),
                (&raw mut state).cast::<c_void>(),
            ),
            OkStatus::Ok
        );
        assert_eq!(ok_source_start(src_v1), OkStatus::Ok);
        let depth_u16 = [890_u16; 12];
        let ir_u16 = [77_u16; 12];
        assert_eq!(
            ok_mock_push_depth_u16(
                src_v1,
                4,
                3,
                depth_u16.as_ptr(),
                depth_u16.len(),
                ir_u16.as_ptr(),
                ir_u16.len(),
                5678,
            ),
            OkStatus::Ok
        );
        assert_eq!(ok_source_poll_events(src_v1, -1), OkStatus::Ok);
        assert_eq!(state.last_format, OK_DEPTH_MM_U16);
        assert_eq!(state.last_ir_format, OK_IR_U16);
        assert!((state.last_first_f32 - 890.0).abs() < 1e-4);
        assert_eq!(state.last_first_u16, 890);
        ok_source_destroy(src_v1);
        ok_source_destroy(ptr::null_mut());
    }

    let bgrx = [10_u8, 20, 30, 0, 40, 50, 60, 0];
    let mut rgba = [0_u8; 8];
    let cview = OkColorFrameView {
        format: OK_COLOR_BGRX32,
        width: 2,
        height: 1,
        device_ticks: 0,
        monotonic_ns: 0,
        sequence: 0,
        has_monotonic_ns: 0,
        has_sequence: 0,
        reserved: 0,
        data_ptr: bgrx.as_ptr(),
        data_len: bgrx.len(),
    };
    unsafe {
        assert_eq!(
            ok_color_view_to_rgba8(&raw const cview, rgba.as_mut_ptr(), rgba.len()),
            OkStatus::Ok
        );
    }
    assert_eq!(rgba, [30, 20, 10, 255, 60, 50, 40, 255]);

    // OK_COLOR_RGBA8 pass-through copy and RGB24 packing.
    let rgba_in = [11_u8, 22, 33, 255, 44, 55, 66, 0];
    let mut rgba_out = [0_u8; 8];
    let mut rgb24_out = [0_u8; 6];
    let rgba_view = OkColorFrameView {
        format: OK_COLOR_RGBA8,
        width: 2,
        height: 1,
        device_ticks: 0,
        monotonic_ns: 0,
        sequence: 0,
        has_monotonic_ns: 0,
        has_sequence: 0,
        reserved: 0,
        data_ptr: rgba_in.as_ptr(),
        data_len: rgba_in.len(),
    };
    unsafe {
        assert_eq!(
            ok_color_view_to_rgba8(&raw const rgba_view, rgba_out.as_mut_ptr(), rgba_out.len()),
            OkStatus::Ok
        );
        assert_eq!(
            ok_color_view_to_rgb24(
                &raw const rgba_view,
                rgb24_out.as_mut_ptr(),
                rgb24_out.len()
            ),
            OkStatus::Ok
        );
    }
    assert_eq!(rgba_out, rgba_in);
    assert_eq!(rgb24_out, [11, 22, 33, 44, 55, 66]);
    assert!(size_of::<OkDepthFrameView>() >= 48);
}

#[test]
fn c_and_cpp20_headers_compile_cleanly_under_pedantic_warnings() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let include_dir = manifest_dir.join("include");

    if Command::new("gcc").arg("--version").output().is_ok() {
        let out = Command::new("gcc")
            .args([
                "-std=c11",
                "-x",
                "c",
                "-fsyntax-only",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-pedantic",
                "-I",
            ])
            .arg(&include_dir)
            .arg(include_dir.join("openkinect.h"))
            .output();
        if let Ok(res) = out {
            assert!(
                res.status.success(),
                "C11 header check failed: {}",
                String::from_utf8_lossy(&res.stderr)
            );
        }
    }

    if Command::new("g++").arg("--version").output().is_ok() {
        let out = Command::new("g++")
            .args([
                "-std=c++20",
                "-x",
                "c++-header",
                "-fsyntax-only",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-pedantic",
                "-I",
            ])
            .arg(&include_dir)
            .arg(include_dir.join("openkinect.hpp"))
            .output();
        if let Ok(res) = out {
            assert!(
                res.status.success(),
                "C++20 header check failed: {}",
                String::from_utf8_lossy(&res.stderr)
            );
        }
    }
}

struct DualCap {
    depth_frames: usize,
    color_frames: usize,
    last_monotonic: u64,
    last_seq: u32,
    intr: OkIntrinsics,
    ir_f32: [f32; 4],
    ir_u16: [u16; 4],
    xyz: [f32; 12],
    rgb24: [u8; 12],
    rgba8: [u8; 16],
}

unsafe extern "C" fn dual_depth_cb(view_ptr: *const OkDepthFrameView, ctx: *mut c_void) {
    if view_ptr.is_null() || ctx.is_null() {
        return;
    }
    // SAFETY: Valid pointers guaranteed by FFI callback contract.
    let view = unsafe { &*view_ptr };
    // SAFETY: Caller passes valid `&mut DualCap` for synchronous `poll_events`.
    let cap = unsafe { &mut *ctx.cast::<DualCap>() };
    cap.depth_frames += 1;
    cap.last_monotonic = if view.has_monotonic_ns != 0 {
        view.monotonic_ns
    } else {
        0
    };
    cap.last_seq = if view.has_sequence != 0 {
        view.sequence
    } else {
        0
    };
    assert_eq!(
        unsafe { ok_depth_view_ir_to_f32(view_ptr, cap.ir_f32.as_mut_ptr(), 4) },
        OkStatus::Ok
    );
    assert_eq!(
        unsafe { ok_depth_view_ir_to_u16(view_ptr, cap.ir_u16.as_mut_ptr(), 4) },
        OkStatus::Ok
    );
    assert_eq!(
        unsafe { ok_depth_view_to_xyz(view_ptr, &raw const cap.intr, cap.xyz.as_mut_ptr(), 12) },
        OkStatus::Ok
    );
}

unsafe extern "C" fn dual_color_cb(view_ptr: *const OkColorFrameView, ctx: *mut c_void) {
    if view_ptr.is_null() || ctx.is_null() {
        return;
    }
    // SAFETY: Caller passes valid `&mut DualCap` for synchronous `poll_events`.
    let cap = unsafe { &mut *ctx.cast::<DualCap>() };
    cap.color_frames += 1;
    assert_eq!(
        unsafe { ok_color_view_to_rgb24(view_ptr, cap.rgb24.as_mut_ptr(), 12) },
        OkStatus::Ok
    );
    assert_eq!(
        unsafe { ok_color_view_to_rgba8(view_ptr, cap.rgba8.as_mut_ptr(), 16) },
        OkStatus::Ok
    );
}

unsafe fn verify_float_push_roundtrip(src: *mut OkSource, cap: &UnsafeCell<DualCap>) {
    let float_depth = [f32::NAN, 1000.0, -5.0, 4000.0];
    let float_ir = [1.2_f32, 2.8, 3.0, 4.0];
    let rgb24 = [5_u8, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    unsafe {
        assert_eq!(
            ok_mock_push_frame_f32(
                src,
                2,
                2,
                float_depth.as_ptr(),
                4,
                float_ir.as_ptr(),
                4,
                OK_COLOR_RGB24,
                2,
                2,
                rgb24.as_ptr(),
                12,
                22,
                1_000_000,
                4
            ),
            OkStatus::Ok
        );
        assert_eq!(ok_source_poll_events(src, 0), OkStatus::Ok);
        let snap = &*cap.get();
        assert_eq!(snap.depth_frames, 2);
        assert_eq!(snap.color_frames, 2);
        assert_eq!(snap.ir_u16, [1, 3, 3, 4]);
        assert_eq!(snap.rgb24, rgb24);
    }
}

#[test]
fn ffi_ir_rgb24_xyz_and_frame_push_helpers() {
    let intr = OkIntrinsics {
        fx: 2.0,
        fy: 4.0,
        cx: 1.0,
        cy: 0.5,
        k1: 0.0,
        k2: 0.0,
        k3: 0.0,
        p1: 0.0,
        p2: 0.0,
    };
    let mut src: *mut OkSource = ptr::null_mut();
    let cap = UnsafeCell::new(DualCap {
        depth_frames: 0,
        color_frames: 0,
        last_monotonic: 0,
        last_seq: 0,
        intr,
        ir_f32: [0.0; 4],
        ir_u16: [0; 4],
        xyz: [0.0; 12],
        rgb24: [0; 12],
        rgba8: [0; 16],
    });

    unsafe {
        assert_eq!(
            ok_source_create_mock(
                OK_GENERATION_V2,
                c"ffi-dual".as_ptr(),
                &raw const intr,
                2,
                2,
                &raw mut src
            ),
            OkStatus::Ok
        );
        assert_eq!(
            ok_source_set_depth_callback(src, Some(dual_depth_cb), cap.get().cast::<c_void>()),
            OkStatus::Ok
        );
        assert_eq!(
            ok_source_set_color_callback(src, Some(dual_color_cb), cap.get().cast::<c_void>()),
            OkStatus::Ok
        );
        assert_eq!(ok_source_start(src), OkStatus::Ok);

        let int_depth = [0_u16, 1000, 2000, 4000];
        let int_ir = [10_u16, 20, 30, 40];
        let bgrx = [3_u8, 2, 1, 0, 6, 5, 4, 0, 9, 8, 7, 0, 12, 11, 10, 0];
        assert_eq!(
            ok_mock_push_frame_u16(
                src,
                2,
                2,
                int_depth.as_ptr(),
                4,
                int_ir.as_ptr(),
                4,
                OK_COLOR_BGRX32,
                2,
                2,
                bgrx.as_ptr(),
                16,
                11,
                999_000,
                3
            ),
            OkStatus::Ok
        );
        assert_eq!(ok_source_poll_events(src, 0), OkStatus::Ok);
        {
            let snap = &*cap.get();
            assert_eq!(snap.depth_frames, 1);
            assert_eq!(snap.color_frames, 1);
            assert_eq!(snap.last_monotonic, 999_000);
            assert_eq!(snap.last_seq, 3);
            assert_eq!(snap.ir_u16, [10, 20, 30, 40]);
            assert!((snap.ir_f32[2] - 30.0).abs() < 1e-4);
            assert!((snap.xyz[4] + 125.0).abs() < 1e-3);
            assert!((snap.xyz[5] - 1000.0).abs() < 1e-4);
            assert_eq!(&snap.rgb24[0..3], &[1, 2, 3]);
            assert_eq!(&snap.rgba8[0..4], &[1, 2, 3, 255]);
        }

        verify_float_push_roundtrip(src, &cap);
        ok_source_destroy(src);
    }
}

#[test]
fn ffi_error_and_alignment_checks() {
    #[repr(align(8))]
    struct AlignedBytes([u8; 10]);

    let int_depth = [0_u16, 1000, 2000, 4000];
    let ir_u8 = [12_u8, 34, 56, 78];
    let rgb24 = [5_u8, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let mut ir_words = [0_u16; 4];
    let mut ir_floats = [0.0_f32; 4];
    let mut rgb_out = [0_u8; 12];

    let u8_ir_view = OkDepthFrameView {
        depth_format: OK_DEPTH_MM_U16,
        ir_format: OK_IR_U8,
        width: 2,
        height: 2,
        device_ticks: 0,
        monotonic_ns: 0,
        sequence: 0,
        has_monotonic_ns: 0,
        has_sequence: 0,
        reserved: 0,
        depth_ptr: int_depth.as_ptr().cast::<c_void>(),
        depth_len: 4,
        ir_ptr: ir_u8.as_ptr().cast::<c_void>(),
        ir_len: 4,
    };

    unsafe {
        assert_eq!(
            ok_depth_view_ir_to_u16(&raw const u8_ir_view, ir_words.as_mut_ptr(), 4),
            OkStatus::Ok
        );
        assert_eq!(ir_words, [12, 34, 56, 78]);

        let no_ir_view = OkDepthFrameView {
            ir_format: OK_IR_NONE,
            ir_ptr: ptr::null(),
            ir_len: 0,
            ..u8_ir_view
        };
        assert_eq!(
            ok_depth_view_ir_to_f32(&raw const no_ir_view, ir_floats.as_mut_ptr(), 4),
            OkStatus::InvalidArgument
        );

        let raw_cview = OkColorFrameView {
            format: OK_COLOR_RAW,
            width: 2,
            height: 2,
            device_ticks: 0,
            monotonic_ns: 0,
            sequence: 0,
            has_monotonic_ns: 0,
            has_sequence: 0,
            reserved: 0,
            data_ptr: rgb24.as_ptr(),
            data_len: rgb24.len(),
        };
        assert_eq!(
            ok_color_view_to_rgb24(&raw const raw_cview, rgb_out.as_mut_ptr(), 12),
            OkStatus::UnsupportedBackend
        );

        let mut aligned_bytes = AlignedBytes([0_u8; 10]);
        #[allow(clippy::cast_ptr_alignment)]
        let misaligned_u16 = aligned_bytes.0.as_mut_ptr().add(1).cast::<u16>();
        assert_eq!(
            ok_depth_view_to_u16(&raw const u8_ir_view, misaligned_u16, 4),
            OkStatus::InvalidArgument
        );

        let auto_opts = OkOptions {
            usb_backend: OK_USB_DEFAULT,
            depth_compute: OK_DEPTH_COMPUTE_AUTO,
            ..ok_options_default()
        };
        let mut dummy_src: *mut OkSource = ptr::null_mut();
        let st = ok_source_open_by_serial(
            OK_GENERATION_V2,
            c"NONEXISTENT-AUTO".as_ptr(),
            &raw const auto_opts,
            &raw mut dummy_src,
        );
        assert!(matches!(
            st,
            OkStatus::DeviceNotFound | OkStatus::UnsupportedBackend | OkStatus::Driver
        ));
    }
}

#[test]
fn ffi_options_v2_color_format_validation() {
    let base_opts = ok_options_default();
    assert_eq!(base_opts.v2_color_format, 0);

    unsafe {
        let mut dummy_src: *mut OkSource = ptr::null_mut();
        for valid_fmt in [
            0_u8,
            u8::try_from(OK_COLOR_BGRX32).unwrap_or(2),
            u8::try_from(OK_COLOR_RGBA8).unwrap_or(4),
        ] {
            let opts = OkOptions {
                v2_color_format: valid_fmt,
                ..base_opts
            };
            let st = ok_source_open_by_serial(
                OK_GENERATION_V2,
                c"NONEXISTENT-COLOR-FMT".as_ptr(),
                &raw const opts,
                &raw mut dummy_src,
            );
            assert!(
                matches!(
                    st,
                    OkStatus::DeviceNotFound | OkStatus::UnsupportedBackend | OkStatus::Driver
                ),
                "unexpected status for valid v2_color_format={valid_fmt}: {st:?}"
            );
            assert!(dummy_src.is_null());
        }

        for invalid_fmt in [
            u8::try_from(OK_COLOR_RGB24).unwrap_or(1),
            u8::try_from(OK_COLOR_RAW).unwrap_or(3),
            99_u8,
        ] {
            let opts = OkOptions {
                v2_color_format: invalid_fmt,
                ..base_opts
            };
            let mut sentinel: *mut OkSource = ptr::dangling_mut::<OkSource>();
            let st = ok_source_open_by_serial(
                OK_GENERATION_V2,
                c"NONEXISTENT-COLOR-FMT".as_ptr(),
                &raw const opts,
                &raw mut sentinel,
            );
            assert_eq!(st, OkStatus::InvalidArgument);
            assert!(sentinel.is_null());
        }
    }
}

fn read_u32_le(r: &mut impl Read) -> Result<u32, Box<dyn std::error::Error>> {
    let mut b = [0_u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le(r: &mut impl Read) -> Result<u64, Box<dyn std::error::Error>> {
    let mut b = [0_u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

struct CdumpRawFrame {
    timestamp_ns: u64,
    dw: u32,
    dh: u32,
    depth_u16: Vec<u16>,
    cw: u32,
    ch: u32,
    color_rgb: Vec<u8>,
}

fn read_cdump_prefix(
    path: &Path,
    max_frames: usize,
) -> Result<Vec<CdumpRawFrame>, Box<dyn std::error::Error>> {
    let mut f = File::open(path)?;
    assert_eq!(read_u32_le(&mut f)?, 0x4B49_4E54);
    assert_eq!(read_u32_le(&mut f)?, 1);
    let total_frames = read_u32_le(&mut f)? as usize;
    let mut reserved = [0_u8; 20];
    f.read_exact(&mut reserved)?;

    let take_n = total_frames.min(max_frames);
    let mut frames = Vec::with_capacity(take_n);
    for _ in 0..take_n {
        let timestamp_ns = read_u64_le(&mut f)?;
        let dw = read_u32_le(&mut f)?;
        let dh = read_u32_le(&mut f)?;
        let dsize = read_u32_le(&mut f)? as usize;
        let mut dbytes = vec![0_u8; dsize * 2];
        f.read_exact(&mut dbytes)?;
        let depth_u16: Vec<u16> = dbytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| u16::from_le_bytes(*p))
            .collect();
        let cw = read_u32_le(&mut f)?;
        let ch = read_u32_le(&mut f)?;
        let csize = read_u32_le(&mut f)? as usize;
        let mut color_rgb = vec![0_u8; csize];
        if csize > 0 {
            f.read_exact(&mut color_rgb)?;
        }
        frames.push(CdumpRawFrame {
            timestamp_ns,
            dw,
            dh,
            depth_u16,
            cw,
            ch,
            color_rgb,
        });
    }
    Ok(frames)
}

struct ReplayState {
    depth_count: usize,
    color_count: usize,
    intr: OkIntrinsics,
    f32_buf: Vec<f32>,
    xyz_buf: Vec<f32>,
    rgb_buf: Vec<u8>,
}

unsafe extern "C" fn replay_on_depth(view_ptr: *const OkDepthFrameView, ctx: *mut c_void) {
    // SAFETY: Valid pointers guaranteed by FFI callback & synchronous poll_events.
    let view = unsafe { &*view_ptr };
    // SAFETY: Caller passes valid `&mut ReplayState`.
    let st = unsafe { &mut *ctx.cast::<ReplayState>() };
    assert_eq!(
        unsafe { ok_depth_view_to_f32(view_ptr, st.f32_buf.as_mut_ptr(), st.f32_buf.len()) },
        OkStatus::Ok
    );
    assert_eq!(
        unsafe {
            ok_depth_view_to_xyz(
                view_ptr,
                &raw const st.intr,
                st.xyz_buf.as_mut_ptr(),
                st.xyz_buf.len(),
            )
        },
        OkStatus::Ok
    );
    assert_eq!(view.has_monotonic_ns, 1);
    st.depth_count += 1;
}

unsafe extern "C" fn replay_on_color(view_ptr: *const OkColorFrameView, ctx: *mut c_void) {
    // SAFETY: Caller passes valid `&mut ReplayState`.
    let st = unsafe { &mut *ctx.cast::<ReplayState>() };
    assert_eq!(
        unsafe { ok_color_view_to_rgb24(view_ptr, st.rgb_buf.as_mut_ptr(), st.rgb_buf.len()) },
        OkStatus::Ok
    );
    st.color_count += 1;
}

fn cdump_default_intrinsics(width: u32) -> OkIntrinsics {
    if width == 640 {
        OkIntrinsics {
            fx: 580.0,
            fy: 580.0,
            cx: 320.0,
            cy: 240.0,
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
        }
    } else {
        OkIntrinsics {
            fx: 365.7293,
            fy: 365.7293,
            cx: 257.6038,
            cy: 206.867,
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
        }
    }
}

fn replay_one_cdump_ffi(path: &Path, sensor_gen: u32) -> TestResult {
    let frames = read_cdump_prefix(path, 4)?;
    let first = frames.first().ok_or("empty cdump")?;
    let npix = (first.dw as usize) * (first.dh as usize);
    let intr = cdump_default_intrinsics(first.dw);

    let has_color = first.cw > 0 && first.ch > 0;
    let state = UnsafeCell::new(ReplayState {
        depth_count: 0,
        color_count: 0,
        intr,
        f32_buf: vec![0.0; npix],
        xyz_buf: vec![0.0; npix * 3],
        rgb_buf: if has_color {
            vec![0; (first.cw as usize) * (first.ch as usize) * 3]
        } else {
            Vec::new()
        },
    });
    let (f32_ptr, xyz_ptr) = {
        // SAFETY: No callbacks registered or running yet.
        let s = unsafe { &*state.get() };
        (s.f32_buf.as_ptr(), s.xyz_buf.as_ptr())
    };

    let mut src: *mut OkSource = ptr::null_mut();
    unsafe {
        assert_eq!(
            ok_source_create_mock(
                sensor_gen,
                c"cdump-ffi".as_ptr(),
                &raw const intr,
                first.cw,
                first.ch,
                &raw mut src
            ),
            OkStatus::Ok
        );
        assert_eq!(
            ok_source_set_depth_callback(src, Some(replay_on_depth), state.get().cast::<c_void>()),
            OkStatus::Ok
        );
        if has_color {
            assert_eq!(
                ok_source_set_color_callback(
                    src,
                    Some(replay_on_color),
                    state.get().cast::<c_void>()
                ),
                OkStatus::Ok
            );
        }
        assert_eq!(ok_source_start(src), OkStatus::Ok);
        for (seq, fr) in frames.iter().enumerate() {
            let c_ptr = if fr.color_rgb.is_empty() {
                ptr::null()
            } else {
                fr.color_rgb.as_ptr()
            };
            assert_eq!(
                ok_mock_push_frame_u16(
                    src,
                    fr.dw,
                    fr.dh,
                    fr.depth_u16.as_ptr(),
                    fr.depth_u16.len(),
                    ptr::null(),
                    0,
                    if fr.color_rgb.is_empty() {
                        0
                    } else {
                        OK_COLOR_RGB24
                    },
                    fr.cw,
                    fr.ch,
                    c_ptr,
                    fr.color_rgb.len(),
                    u64::try_from(seq)? * 33,
                    fr.timestamp_ns,
                    u32::try_from(seq)?,
                ),
                OkStatus::Ok
            );
            assert_eq!(ok_source_poll_events(src, 0), OkStatus::Ok);
        }
        assert_eq!(ok_source_stop(src), OkStatus::Ok);
        ok_source_destroy(src);
    }

    let state = state.into_inner();
    assert_eq!(state.depth_count, frames.len());
    if has_color {
        assert_eq!(state.color_count, frames.len());
    }
    assert_eq!(state.f32_buf.as_ptr(), f32_ptr);
    assert_eq!(state.xyz_buf.as_ptr(), xyz_ptr);
    assert!(state.xyz_buf.iter().any(|&v| v > 100.0));
    Ok(())
}

#[test]
fn ffi_replays_caldera_cdump_recordings_when_present() -> TestResult {
    let Some(recordings_dir) = std::env::var_os("OPENKINECT_RECORDINGS_DIR")
        .or_else(|| std::env::var_os("CALDERA_RECORDINGS_DIR"))
        .map(PathBuf::from)
    else {
        eprintln!(
            "SKIP ffi_replays_caldera_cdump_recordings_when_present: set OPENKINECT_RECORDINGS_DIR or CALDERA_RECORDINGS_DIR to run"
        );
        return Ok(());
    };
    if !recordings_dir.exists() {
        eprintln!(
            "SKIP ffi_replays_caldera_cdump_recordings_when_present: missing {}",
            recordings_dir.display()
        );
        return Ok(());
    }

    let clips = [
        ("01_static_flat.cdump", OK_GENERATION_V2),
        (
            "office_2026_11_25/dual_06_charuco_rgb_v1.cdump",
            OK_GENERATION_V1,
        ),
        ("office_2026_12_07/01_flat_v2.cdump", OK_GENERATION_V2),
    ];

    let mut replayed_clips = 0_usize;
    for (rel, sensor_gen) in clips {
        let path = recordings_dir.join(rel);
        if path.exists() {
            replay_one_cdump_ffi(&path, sensor_gen)?;
            replayed_clips += 1;
        }
    }

    assert!(
        replayed_clips > 0,
        "expected at least one .cdump clip in {}",
        recordings_dir.display()
    );
    Ok(())
}

fn find_cdylib_near_test_exe() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let deps_dir = exe.parent()?;
    let lib_name = format!(
        "{}openkinect_ffi{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    let in_deps = deps_dir.join(&lib_name);
    if in_deps.exists() {
        return Some(in_deps);
    }
    let in_profile = deps_dir.parent()?.join(&lib_name);
    in_profile.exists().then_some(in_profile)
}

#[test]
fn c_and_cpp20_binaries_compile_link_and_run_cleanly() -> TestResult {
    let Some(lib_path) = find_cdylib_near_test_exe() else {
        eprintln!("SKIP c_and_cpp20_binaries_compile_link_and_run_cleanly: cdylib not found");
        return Ok(());
    };
    let lib_dir = lib_path.parent().ok_or("cdylib missing parent dir")?;
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let include_dir = manifest_dir.join("include");
    let tests_dir = manifest_dir.join("tests");
    let out_dir = std::env::temp_dir();
    let pid = std::process::id();

    let rpath_arg = format!("-Wl,-rpath,{}", lib_dir.display());

    if Command::new("gcc").arg("--version").output().is_ok() {
        let bin_path = out_dir.join(format!("openkinect_c11_smoke_{pid}"));
        let compile = Command::new("gcc")
            .args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic", "-I"])
            .arg(&include_dir)
            .arg(tests_dir.join("c11_smoke.c"))
            .arg(&lib_path)
            .args(["-lm", &rpath_arg, "-o"])
            .arg(&bin_path)
            .output()?;
        assert!(
            compile.status.success(),
            "C11 compile/link failed: {}",
            String::from_utf8_lossy(&compile.stderr)
        );

        let run = Command::new(&bin_path).output()?;
        let _ = std::fs::remove_file(&bin_path);
        assert!(
            run.status.success(),
            "C11 smoke executable failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
    }

    if Command::new("g++").arg("--version").output().is_ok() {
        let bin_path = out_dir.join(format!("openkinect_cpp20_replay_{pid}"));
        let compile = Command::new("g++")
            .args([
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-pedantic",
                "-I",
            ])
            .arg(&include_dir)
            .arg(tests_dir.join("cpp20_replay.cpp"))
            .arg(&lib_path)
            .args([&rpath_arg, "-o"])
            .arg(&bin_path)
            .output()?;
        assert!(
            compile.status.success(),
            "C++20 compile/link failed: {}",
            String::from_utf8_lossy(&compile.stderr)
        );

        let run = Command::new(&bin_path).output()?;
        let _ = std::fs::remove_file(&bin_path);
        assert!(
            run.status.success(),
            "C++20 replay executable failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
    }

    let _ = Path::new("");
    Ok(())
}

#[test]
fn ffi_abi_struct_layout_invariants() {
    assert_eq!(size_of::<OkDimensions>(), 8);
    assert_eq!(align_of::<OkDimensions>(), 4);
    assert_eq!(offset_of!(OkDimensions, height), 4);

    assert_eq!(size_of::<OkIntrinsics>(), 36);
    assert_eq!(align_of::<OkIntrinsics>(), 4);
    assert_eq!(offset_of!(OkIntrinsics, p2), 32);

    assert_eq!(size_of::<OkOptions>(), 24);
    assert_eq!(align_of::<OkOptions>(), 4);
    assert_eq!(offset_of!(OkOptions, v2_color_format), 15);
    assert_eq!(offset_of!(OkOptions, min_depth_mm), 16);
    assert_eq!(offset_of!(OkOptions, max_depth_mm), 20);

    assert_eq!(size_of::<OkDeviceInfo>(), 76);
    assert_eq!(align_of::<OkDeviceInfo>(), 4);
    assert_eq!(offset_of!(OkDeviceInfo, serial), 12);

    assert_eq!(size_of::<OkMetadata>(), 188);
    assert_eq!(align_of::<OkMetadata>(), 4);
    assert_eq!(offset_of!(OkMetadata, intrinsics), 24);
    assert_eq!(offset_of!(OkMetadata, serial), 60);
    assert_eq!(offset_of!(OkMetadata, firmware_version), 124);

    assert_eq!(offset_of!(OkDepthFrameView, device_ticks), 16);
    assert_eq!(offset_of!(OkDepthFrameView, depth_ptr), 40);
    assert_eq!(offset_of!(OkColorFrameView, device_ticks), 16);
    assert_eq!(offset_of!(OkColorFrameView, data_ptr), 40);
}

#[test]
fn ffi_rejects_overlapping_buffers() {
    let mut int_depth = [1000_u16, 1100, 1200, 1300];
    let mut float_depth = [
        1000.0_f32, 1100.0, 1200.0, 1300.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let mut color_buf = [10_u8; 32];
    let intr = OkIntrinsics {
        fx: 2.0,
        fy: 2.0,
        cx: 1.0,
        cy: 1.0,
        ..OkIntrinsics::default()
    };

    let u16_view = OkDepthFrameView {
        depth_format: OK_DEPTH_MM_U16,
        ir_format: OK_IR_U16,
        width: 2,
        height: 2,
        device_ticks: 0,
        monotonic_ns: 0,
        sequence: 0,
        has_monotonic_ns: 0,
        has_sequence: 0,
        reserved: 0,
        depth_ptr: int_depth.as_ptr().cast::<c_void>(),
        depth_len: 4,
        ir_ptr: int_depth.as_ptr().cast::<c_void>(),
        ir_len: 4,
    };
    let f32_view = OkDepthFrameView {
        depth_format: OK_DEPTH_MM_F32,
        ir_format: OK_IR_F32,
        depth_ptr: float_depth.as_ptr().cast::<c_void>(),
        ir_ptr: float_depth.as_ptr().cast::<c_void>(),
        ..u16_view
    };
    let cview = OkColorFrameView {
        format: OK_COLOR_BGRX32,
        width: 2,
        height: 2,
        device_ticks: 0,
        monotonic_ns: 0,
        sequence: 0,
        has_monotonic_ns: 0,
        has_sequence: 0,
        reserved: 0,
        data_ptr: color_buf.as_ptr(),
        data_len: 16,
    };

    unsafe {
        // Exact and partial overlap must be rejected before forming Rust slices.
        assert_eq!(
            ok_depth_view_to_u16(&raw const u16_view, int_depth.as_mut_ptr(), 4),
            OkStatus::InvalidArgument
        );
        assert_eq!(
            ok_depth_view_to_f32(&raw const f32_view, float_depth.as_mut_ptr().add(1), 4),
            OkStatus::InvalidArgument
        );
        assert_eq!(
            ok_depth_view_ir_to_u16(&raw const u16_view, int_depth.as_mut_ptr(), 4),
            OkStatus::InvalidArgument
        );
        assert_eq!(
            ok_depth_view_ir_to_f32(&raw const f32_view, float_depth.as_mut_ptr(), 4),
            OkStatus::InvalidArgument
        );
        assert_eq!(
            ok_depth_view_to_xyz(
                &raw const f32_view,
                &raw const intr,
                float_depth.as_mut_ptr(),
                12
            ),
            OkStatus::InvalidArgument
        );
        assert_eq!(
            ok_color_view_to_rgba8(&raw const cview, color_buf.as_mut_ptr(), 16),
            OkStatus::InvalidArgument
        );
        assert_eq!(
            ok_color_view_to_rgb24(&raw const cview, color_buf.as_mut_ptr().add(4), 12),
            OkStatus::InvalidArgument
        );

        // Overlapping out_count and out_devices in ok_discover_devices must be rejected.
        let mut aligned_buf = [0_usize; 16];
        let count_ptr = aligned_buf.as_mut_ptr();
        let dev_ptr = count_ptr.cast::<OkDeviceInfo>();
        assert_eq!(
            ok_discover_devices(OK_USB_DEFAULT, dev_ptr, 1, count_ptr),
            OkStatus::InvalidArgument
        );
    }
}

#[test]
fn ffi_rejects_excessive_slice_lengths_without_ub() {
    let int_depth = [1000_u16, 1100, 1200, 1300];
    let color_buf = [10_u8; 16];
    let u16_view = OkDepthFrameView {
        depth_format: OK_DEPTH_MM_U16,
        ir_format: OK_IR_NONE,
        width: 2,
        height: 2,
        device_ticks: 0,
        monotonic_ns: 0,
        sequence: 0,
        has_monotonic_ns: 0,
        has_sequence: 0,
        reserved: 0,
        depth_ptr: int_depth.as_ptr().cast::<c_void>(),
        depth_len: 4,
        ir_ptr: ptr::null(),
        ir_len: 0,
    };
    let cview = OkColorFrameView {
        format: OK_COLOR_BGRX32,
        width: 2,
        height: 2,
        device_ticks: 0,
        monotonic_ns: 0,
        sequence: 0,
        has_monotonic_ns: 0,
        has_sequence: 0,
        reserved: 0,
        data_ptr: color_buf.as_ptr(),
        data_len: 16,
    };

    unsafe {
        let mut dst_words = [0_u16; 4];
        let mut dst_floats = [0.0_f32; 4];
        let mut dst_rgb = [0_u8; 12];
        let huge_depth = OkDepthFrameView {
            depth_len: usize::MAX,
            ..u16_view
        };
        assert_eq!(
            ok_depth_view_to_u16(&raw const huge_depth, dst_words.as_mut_ptr(), 4),
            OkStatus::InvalidArgument
        );
        assert_eq!(
            ok_depth_view_to_f32(&raw const u16_view, dst_floats.as_mut_ptr(), usize::MAX),
            OkStatus::InvalidArgument
        );
        let huge_color = OkColorFrameView {
            data_len: (isize::MAX as usize) + 1,
            ..cview
        };
        assert_eq!(
            ok_color_view_to_rgb24(&raw const huge_color, dst_rgb.as_mut_ptr(), 12),
            OkStatus::InvalidArgument
        );
    }
}

#[test]
fn ffi_rejects_invalid_tags_and_clears_callbacks() {
    let int_depth = [1000_u16, 1100, 1200, 1300];
    let color_buf = [10_u8; 16];
    let mut dst_words = [0_u16; 4];
    let mut dst_rgb = [0_u8; 12];

    unsafe {
        // Invalid discriminants return InvalidArgument and zero out_source on failure.
        let mut sentinel_src: *mut OkSource = ptr::dangling_mut::<OkSource>();
        assert_eq!(
            ok_source_create_mock(999, ptr::null(), ptr::null(), 0, 0, &raw mut sentinel_src),
            OkStatus::InvalidArgument
        );
        assert!(sentinel_src.is_null());

        let invalid_color = OkColorFrameView {
            format: 99,
            width: 2,
            height: 2,
            device_ticks: 0,
            monotonic_ns: 0,
            sequence: 0,
            has_monotonic_ns: 0,
            has_sequence: 0,
            reserved: 0,
            data_ptr: color_buf.as_ptr(),
            data_len: 16,
        };
        assert_eq!(
            ok_color_view_to_rgba8(&raw const invalid_color, dst_rgb.as_mut_ptr(), 12),
            OkStatus::InvalidArgument
        );
        let invalid_depth = OkDepthFrameView {
            depth_format: 99,
            ir_format: OK_IR_NONE,
            width: 2,
            height: 2,
            device_ticks: 0,
            monotonic_ns: 0,
            sequence: 0,
            has_monotonic_ns: 0,
            has_sequence: 0,
            reserved: 0,
            depth_ptr: int_depth.as_ptr().cast::<c_void>(),
            depth_len: 4,
            ir_ptr: ptr::null(),
            ir_len: 0,
        };
        assert_eq!(
            ok_depth_view_to_u16(&raw const invalid_depth, dst_words.as_mut_ptr(), 4),
            OkStatus::InvalidArgument
        );

        // Clearing callbacks stops further invocation cleanly.
        let mut src: *mut OkSource = ptr::null_mut();
        assert_eq!(
            ok_source_create_mock(
                OK_GENERATION_V1,
                c"clear-cb".as_ptr(),
                ptr::null(),
                2,
                2,
                &raw mut src
            ),
            OkStatus::Ok
        );
        let state = UnsafeCell::new(CaptureState::default());
        assert_eq!(
            ok_source_set_depth_callback(src, Some(on_depth_frame), state.get().cast::<c_void>()),
            OkStatus::Ok
        );
        assert_eq!(ok_source_start(src), OkStatus::Ok);
        assert_eq!(
            ok_mock_push_depth_u16(src, 2, 2, int_depth.as_ptr(), 4, ptr::null(), 0, 1),
            OkStatus::Ok
        );
        assert_eq!(ok_source_poll_events(src, 0), OkStatus::Ok);
        assert_eq!((*state.get()).frames, 1);

        assert_eq!(
            ok_source_set_depth_callback(src, None, ptr::null_mut()),
            OkStatus::Ok
        );
        assert_eq!(
            ok_source_set_color_callback(src, None, ptr::null_mut()),
            OkStatus::Ok
        );
        assert_eq!(
            ok_mock_push_depth_u16(src, 2, 2, int_depth.as_ptr(), 4, ptr::null(), 0, 2),
            OkStatus::Ok
        );
        assert_eq!(ok_source_poll_events(src, 0), OkStatus::Ok);
        assert_eq!(ok_source_poll_events(src, -1), OkStatus::Ok);
        assert_eq!((*state.get()).frames, 1);

        ok_source_destroy(src);
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn ffi_options_exhaustive_v2_color_format_and_depth_bounds() {
    let base = ok_options_default();
    assert_eq!(base.v2_color_format, 0);

    unsafe {
        // Valid v2_color_format values: 0, OK_COLOR_BGRX32 (2), OK_COLOR_RGBA8 (4).
        for valid_fmt in [
            0_u8,
            u8::try_from(OK_COLOR_BGRX32).unwrap_or(2),
            u8::try_from(OK_COLOR_RGBA8).unwrap_or(4),
        ] {
            let opts = OkOptions {
                v2_color_format: valid_fmt,
                ..base
            };
            let mut src: *mut OkSource = ptr::null_mut();
            let st = ok_source_open_by_serial(
                OK_GENERATION_V2,
                c"NONEXISTENT-FMT".as_ptr(),
                &raw const opts,
                &raw mut src,
            );
            assert!(matches!(
                st,
                OkStatus::DeviceNotFound | OkStatus::UnsupportedBackend | OkStatus::Driver
            ));
            assert!(src.is_null());
        }

        // Invalid v2_color_format values: 1, 3, 5, 255 -> always InvalidArgument.
        for invalid_fmt in [1_u8, 3, 5, 255] {
            let opts = OkOptions {
                v2_color_format: invalid_fmt,
                ..base
            };
            let mut sentinel: *mut OkSource = ptr::dangling_mut::<OkSource>();
            assert_eq!(
                ok_source_open_by_serial(
                    OK_GENERATION_V2,
                    c"NONEXISTENT-FMT".as_ptr(),
                    &raw const opts,
                    &raw mut sentinel,
                ),
                OkStatus::InvalidArgument
            );
            assert!(sentinel.is_null());
        }

        // Invalid usb_backend and depth_compute discriminants -> always InvalidArgument.
        for bad_opts in [
            OkOptions {
                usb_backend: 99,
                ..base
            },
            OkOptions {
                depth_compute: 99,
                ..base
            },
        ] {
            let mut src: *mut OkSource = ptr::null_mut();
            assert_eq!(
                ok_source_open_by_index(OK_GENERATION_V2, 0, &raw const bad_opts, &raw mut src),
                OkStatus::InvalidArgument
            );
            assert!(src.is_null());
        }

        // Valid usb_backend and depth_compute discriminants + NULL options (uses defaults).
        for usb in [OK_USB_DEFAULT, OK_USB_RUSB, OK_USB_NUSB] {
            for compute in [
                OK_DEPTH_COMPUTE_CPU,
                OK_DEPTH_COMPUTE_WGPU,
                OK_DEPTH_COMPUTE_KDE,
                OK_DEPTH_COMPUTE_AUTO,
            ] {
                let opts = OkOptions {
                    usb_backend: usb,
                    depth_compute: compute,
                    ..base
                };
                let mut src: *mut OkSource = ptr::null_mut();
                let st =
                    ok_source_open_by_index(OK_GENERATION_V2, 999, &raw const opts, &raw mut src);
                assert!(matches!(
                    st,
                    OkStatus::DeviceNotFound | OkStatus::UnsupportedBackend | OkStatus::Driver
                ));
            }
        }
        let mut src_default: *mut OkSource = ptr::null_mut();
        let st_null_opts =
            ok_source_open_by_index(OK_GENERATION_V1, 999, ptr::null(), &raw mut src_default);
        assert!(matches!(
            st_null_opts,
            OkStatus::DeviceNotFound | OkStatus::UnsupportedBackend | OkStatus::Driver
        ));
        let st_open_def = ok_source_open_default(ptr::null(), &raw mut src_default);
        assert!(matches!(
            st_open_def,
            OkStatus::DeviceNotFound | OkStatus::UnsupportedBackend | OkStatus::Driver
        ));

        // Invalid depth range bounds: NaN, Inf, -Inf, 0.0, negative, min >= max, and color conflict.
        for bad_bounds in [
            OkOptions {
                min_depth_mm: f32::NAN,
                ..base
            },
            OkOptions {
                min_depth_mm: f32::INFINITY,
                ..base
            },
            OkOptions {
                min_depth_mm: f32::NEG_INFINITY,
                ..base
            },
            OkOptions {
                min_depth_mm: -1.0,
                ..base
            },
            OkOptions {
                min_depth_mm: 0.0,
                ..base
            },
            OkOptions {
                max_depth_mm: f32::NAN,
                ..base
            },
            OkOptions {
                max_depth_mm: f32::INFINITY,
                ..base
            },
            OkOptions {
                max_depth_mm: -10.0,
                ..base
            },
            OkOptions {
                min_depth_mm: 2000.0,
                max_depth_mm: 2000.0,
                ..base
            },
            OkOptions {
                min_depth_mm: 4000.0,
                max_depth_mm: 1000.0,
                ..base
            },
            OkOptions {
                enable_color: 0,
                v2_register_color_to_depth: 1,
                ..base
            },
        ] {
            let mut src: *mut OkSource = ptr::null_mut();
            let st = ok_source_open_by_serial(
                OK_GENERATION_V2,
                c"NONEXISTENT-BOUNDS".as_ptr(),
                &raw const bad_bounds,
                &raw mut src,
            );
            #[cfg(any(feature = "rusb", feature = "nusb"))]
            assert_eq!(st, OkStatus::InvalidArgument);
            #[cfg(not(any(feature = "rusb", feature = "nusb")))]
            assert_eq!(st, OkStatus::UnsupportedBackend);
            assert!(src.is_null());
        }
    }
}

#[test]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn ffi_null_pointer_checks_all_entrypoints() {
    let valid_intr = OkIntrinsics {
        fx: 365.0,
        fy: 365.0,
        cx: 255.5,
        cy: 211.5,
        ..OkIntrinsics::default()
    };
    let bad_intr = OkIntrinsics {
        fx: f32::NAN,
        ..valid_intr
    };
    let mut xyz = [0.0_f32; 3];
    let mut meta = MaybeUninit::<OkMetadata>::uninit();
    let mut count = 0_usize;
    let mut out_u16 = [0_u16; 4];
    let mut out_f32 = [0.0_f32; 4];
    let mut out_xyz = [0.0_f32; 12];
    let mut out_rgba = [0_u8; 16];
    let mut out_rgb = [0_u8; 12];
    let depth_u16 = [1000_u16; 4];
    let depth_f32 = [1000.0_f32; 4];
    let packed_u8 = [0xAA_u8; 8];
    let color_bytes = [0x11_u8; 16];
    let bad_utf8: [core::ffi::c_char; 2] = [-1, 0];

    unsafe {
        // Source open / create / destroy / metadata / lifecycle NULL checks.
        assert_eq!(
            ok_source_open_default(ptr::null(), ptr::null_mut()),
            OkStatus::NullPointer
        );
        assert_eq!(
            ok_source_open_by_index(OK_GENERATION_V2, 0, ptr::null(), ptr::null_mut()),
            OkStatus::NullPointer
        );
        let mut dummy: *mut OkSource = ptr::null_mut();
        assert_eq!(
            ok_source_open_by_index(99, 0, ptr::null(), &raw mut dummy),
            OkStatus::InvalidArgument
        );
        assert_eq!(
            ok_source_open_by_serial(
                OK_GENERATION_V2,
                c"x".as_ptr(),
                ptr::null(),
                ptr::null_mut()
            ),
            OkStatus::NullPointer
        );
        assert_eq!(
            ok_source_open_by_serial(OK_GENERATION_V2, ptr::null(), ptr::null(), &raw mut dummy),
            OkStatus::NullPointer
        );
        assert_eq!(
            ok_source_open_by_serial(
                OK_GENERATION_V2,
                bad_utf8.as_ptr(),
                ptr::null(),
                &raw mut dummy
            ),
            OkStatus::InvalidArgument
        );
        assert_eq!(
            ok_source_create_mock(
                OK_GENERATION_V2,
                ptr::null(),
                ptr::null(),
                640,
                0,
                &raw mut dummy
            ),
            OkStatus::InvalidArgument
        );
        assert_eq!(
            ok_source_create_mock(
                OK_GENERATION_V2,
                bad_utf8.as_ptr(),
                ptr::null(),
                0,
                0,
                &raw mut dummy
            ),
            OkStatus::InvalidArgument
        );
        assert_eq!(
            ok_source_create_mock(
                OK_GENERATION_V2,
                ptr::null(),
                &raw const bad_intr,
                0,
                0,
                &raw mut dummy
            ),
            OkStatus::InvalidIntrinsics
        );
        assert_eq!(
            ok_source_metadata(ptr::null(), meta.as_mut_ptr()),
            OkStatus::NullPointer
        );
        assert_eq!(
            ok_source_set_depth_callback(ptr::null_mut(), None, ptr::null_mut()),
            OkStatus::NullPointer
        );
        assert_eq!(
            ok_source_set_color_callback(ptr::null_mut(), None, ptr::null_mut()),
            OkStatus::NullPointer
        );
        assert_eq!(ok_source_start(ptr::null_mut()), OkStatus::NullPointer);
        assert_eq!(ok_source_stop(ptr::null_mut()), OkStatus::NullPointer);
        assert_eq!(ok_source_is_streaming(ptr::null()), 0);
        assert_eq!(
            ok_source_poll_events(ptr::null_mut(), 0),
            OkStatus::NullPointer
        );

        // Discovery NULL & invalid backend checks.
        assert_eq!(
            ok_discover_devices(OK_USB_DEFAULT, ptr::null_mut(), 0, ptr::null_mut()),
            OkStatus::NullPointer
        );
        assert_eq!(
            ok_discover_devices(OK_USB_DEFAULT, ptr::null_mut(), 1, &raw mut count),
            OkStatus::NullPointer
        );
        assert_eq!(
            ok_discover_devices(99, ptr::null_mut(), 0, &raw mut count),
            OkStatus::InvalidArgument
        );
        for usb in [OK_USB_DEFAULT, OK_USB_RUSB, OK_USB_NUSB] {
            let st = ok_discover_devices(usb, ptr::null_mut(), 0, &raw mut count);
            assert!(matches!(
                st,
                OkStatus::Ok | OkStatus::UnsupportedBackend | OkStatus::Driver
            ));
        }

        // Projection NULL & invalid intrinsics checks.
        assert_eq!(
            ok_project_pixel_to_3d(ptr::null(), 0.0, 0.0, 1000.0, xyz.as_mut_ptr()),
            OkStatus::NullPointer
        );
        assert_eq!(
            ok_project_pixel_to_3d(&raw const valid_intr, 0.0, 0.0, 1000.0, ptr::null_mut()),
            OkStatus::NullPointer
        );
        assert_eq!(
            ok_project_pixel_to_3d(&raw const bad_intr, 0.0, 0.0, 1000.0, xyz.as_mut_ptr()),
            OkStatus::InvalidIntrinsics
        );

        // Depth & color view helper NULL, PackedU8, and invalid ir_format checks.
        assert_eq!(
            ok_depth_view_to_f32(ptr::null(), out_f32.as_mut_ptr(), 4),
            OkStatus::NullPointer
        );
        assert_eq!(
            ok_depth_view_to_u16(ptr::null(), out_u16.as_mut_ptr(), 4),
            OkStatus::NullPointer
        );
        assert_eq!(
            ok_depth_view_ir_to_f32(ptr::null(), out_f32.as_mut_ptr(), 4),
            OkStatus::NullPointer
        );
        assert_eq!(
            ok_depth_view_ir_to_u16(ptr::null(), out_u16.as_mut_ptr(), 4),
            OkStatus::NullPointer
        );
        assert_eq!(
            ok_depth_view_to_xyz(ptr::null(), &raw const valid_intr, out_xyz.as_mut_ptr(), 12),
            OkStatus::NullPointer
        );
        assert_eq!(
            ok_color_view_to_rgba8(ptr::null(), out_rgba.as_mut_ptr(), 16),
            OkStatus::NullPointer
        );
        assert_eq!(
            ok_color_view_to_rgb24(ptr::null(), out_rgb.as_mut_ptr(), 12),
            OkStatus::NullPointer
        );

        let packed_view = OkDepthFrameView {
            depth_format: OK_DEPTH_PACKED_U8,
            ir_format: 99,
            width: 2,
            height: 2,
            device_ticks: 0,
            monotonic_ns: 0,
            sequence: 0,
            has_monotonic_ns: 0,
            has_sequence: 0,
            reserved: 0,
            depth_ptr: packed_u8.as_ptr().cast::<c_void>(),
            depth_len: packed_u8.len(),
            ir_ptr: packed_u8.as_ptr().cast::<c_void>(),
            ir_len: 4,
        };
        assert_eq!(
            ok_depth_view_to_f32(&raw const packed_view, out_f32.as_mut_ptr(), 4),
            OkStatus::UnsupportedBackend
        );
        assert_eq!(
            ok_depth_view_to_u16(&raw const packed_view, out_u16.as_mut_ptr(), 4),
            OkStatus::UnsupportedBackend
        );
        assert_eq!(
            ok_depth_view_to_xyz(
                &raw const packed_view,
                &raw const valid_intr,
                out_xyz.as_mut_ptr(),
                12
            ),
            OkStatus::UnsupportedBackend
        );
        assert_eq!(
            ok_depth_view_ir_to_f32(&raw const packed_view, out_f32.as_mut_ptr(), 4),
            OkStatus::InvalidArgument
        );
        assert_eq!(
            ok_depth_view_ir_to_u16(&raw const packed_view, out_u16.as_mut_ptr(), 4),
            OkStatus::InvalidArgument
        );
        assert_eq!(
            ok_depth_view_to_xyz(
                &raw const packed_view,
                ptr::null(),
                out_xyz.as_mut_ptr(),
                12
            ),
            OkStatus::NullPointer
        );

        // Mock push NULL / invalid argument / unsupported format edge cases.
        assert_eq!(
            ok_mock_push_depth_u16(
                ptr::null_mut(),
                2,
                2,
                depth_u16.as_ptr(),
                4,
                ptr::null(),
                0,
                0
            ),
            OkStatus::NullPointer
        );
        assert_eq!(
            ok_mock_push_depth_f32(
                ptr::null_mut(),
                2,
                2,
                depth_f32.as_ptr(),
                4,
                ptr::null(),
                0,
                0
            ),
            OkStatus::NullPointer
        );
        let mut src: *mut OkSource = ptr::null_mut();
        assert_eq!(
            ok_source_create_mock(
                OK_GENERATION_V1,
                ptr::null(),
                ptr::null(),
                0,
                0,
                &raw mut src
            ),
            OkStatus::Ok
        );
        assert_eq!(
            ok_source_metadata(src, ptr::null_mut()),
            OkStatus::NullPointer
        );
        assert_eq!(ok_source_metadata(src, meta.as_mut_ptr()), OkStatus::Ok);
        let v1_meta = meta.assume_init();
        assert_eq!(v1_meta.generation, OK_GENERATION_V1);
        assert_eq!(
            ok_mock_push_depth_u16(src, 2, 2, ptr::null(), 4, ptr::null(), 0, 0),
            OkStatus::NullPointer
        );
        assert_eq!(
            ok_mock_push_depth_u16(src, 0, 2, depth_u16.as_ptr(), 4, ptr::null(), 0, 0),
            OkStatus::InvalidArgument
        );
        assert_eq!(
            ok_mock_push_depth_u16(src, 2, 2, depth_u16.as_ptr(), 2, ptr::null(), 0, 0),
            OkStatus::InvalidArgument
        );
        assert_eq!(
            ok_mock_push_depth_u16(src, 2, 2, depth_u16.as_ptr(), 4, depth_u16.as_ptr(), 2, 0),
            OkStatus::InvalidArgument
        );
        // `ok_mock_push_frame_u16` color edge cases: zero dims, RAW, invalid format, short bytes, NULL.
        assert_eq!(
            ok_mock_push_frame_u16(
                src,
                2,
                2,
                depth_u16.as_ptr(),
                4,
                ptr::null(),
                0,
                OK_COLOR_RGBA8,
                0,
                2,
                color_bytes.as_ptr(),
                16,
                1,
                0,
                1
            ),
            OkStatus::InvalidArgument
        );
        assert_eq!(
            ok_mock_push_frame_u16(
                src,
                2,
                2,
                depth_u16.as_ptr(),
                4,
                ptr::null(),
                0,
                OK_COLOR_RAW,
                2,
                2,
                color_bytes.as_ptr(),
                16,
                1,
                0,
                1
            ),
            OkStatus::UnsupportedBackend
        );
        assert_eq!(
            ok_mock_push_frame_u16(
                src,
                2,
                2,
                depth_u16.as_ptr(),
                4,
                ptr::null(),
                0,
                99,
                2,
                2,
                color_bytes.as_ptr(),
                16,
                1,
                0,
                1
            ),
            OkStatus::InvalidArgument
        );
        assert_eq!(
            ok_mock_push_frame_u16(
                src,
                2,
                2,
                depth_u16.as_ptr(),
                4,
                ptr::null(),
                0,
                OK_COLOR_RGBA8,
                2,
                2,
                color_bytes.as_ptr(),
                8,
                1,
                0,
                1
            ),
            OkStatus::InvalidArgument
        );
        assert_eq!(
            ok_mock_push_frame_f32(
                src,
                2,
                2,
                depth_f32.as_ptr(),
                4,
                ptr::null(),
                0,
                0,
                0,
                0,
                ptr::null(),
                0,
                1,
                0,
                1
            ),
            OkStatus::Ok
        );
        ok_source_destroy(src);
    }
}

#[test]
fn ffi_last_error_thread_isolation_and_status_codes() {
    // Verify stable C-ABI status discriminant values including OK_STATUS_PANIC (-99).
    assert_eq!(OkStatus::Ok as i32, 0);
    assert_eq!(OkStatus::NullPointer as i32, -1);
    assert_eq!(OkStatus::InvalidArgument as i32, -2);
    assert_eq!(OkStatus::DeviceNotFound as i32, -3);
    assert_eq!(OkStatus::UnsupportedBackend as i32, -4);
    assert_eq!(OkStatus::InvalidState as i32, -5);
    assert_eq!(OkStatus::InvalidIntrinsics as i32, -6);
    assert_eq!(OkStatus::Driver as i32, -7);
    assert_eq!(OkStatus::Panic as i32, -99);

    unsafe {
        ok_clear_error();
        assert_eq!(CStr::from_ptr(ok_last_error()).to_bytes(), b"");

        assert_eq!(ok_source_start(ptr::null_mut()), OkStatus::NullPointer);
        let main_msg = CStr::from_ptr(ok_last_error())
            .to_string_lossy()
            .into_owned();
        assert!(main_msg.contains("NULL"));

        let handle = std::thread::spawn(|| {
            // Worker thread has an isolated thread-local error slot starting empty.
            let initial = CStr::from_ptr(ok_last_error()).to_bytes();
            assert_eq!(initial, b"");

            let mut cnt = 0_usize;
            assert_eq!(
                ok_discover_devices(99, ptr::null_mut(), 0, &raw mut cnt),
                OkStatus::InvalidArgument
            );
            let worker_msg = CStr::from_ptr(ok_last_error())
                .to_string_lossy()
                .into_owned();
            assert!(worker_msg.contains("OkUsbBackend"));

            ok_clear_error();
            assert_eq!(CStr::from_ptr(ok_last_error()).to_bytes(), b"");
        });
        assert!(handle.join().is_ok());

        // Main thread's error message is untouched by the worker thread.
        let main_after = CStr::from_ptr(ok_last_error())
            .to_string_lossy()
            .into_owned();
        assert_eq!(main_after, main_msg);

        ok_clear_error();
        assert_eq!(CStr::from_ptr(ok_last_error()).to_bytes(), b"");
    }
}

unsafe extern "C" fn swap_depth_cb_a(_view: *const OkDepthFrameView, ctx: *mut c_void) {
    if !ctx.is_null() {
        // SAFETY: Caller passes valid `&mut [usize; 2]` while polling synchronously.
        let counts = unsafe { &mut *ctx.cast::<[usize; 2]>() };
        counts[0] += 1;
    }
}

unsafe extern "C" fn swap_depth_cb_b(_view: *const OkDepthFrameView, ctx: *mut c_void) {
    if !ctx.is_null() {
        // SAFETY: Caller passes valid `&mut [usize; 2]` while polling synchronously.
        let counts = unsafe { &mut *ctx.cast::<[usize; 2]>() };
        counts[1] += 1;
    }
}

unsafe extern "C" fn swap_color_cb_rgba(view_ptr: *const OkColorFrameView, ctx: *mut c_void) {
    if !view_ptr.is_null() && !ctx.is_null() {
        // SAFETY: Valid pointers guaranteed by FFI callback contract.
        let view = unsafe { &*view_ptr };
        // SAFETY: Caller passes valid `&mut u32` while polling synchronously.
        let last_fmt = unsafe { &mut *ctx.cast::<u32>() };
        *last_fmt = view.format;
    }
}

#[test]
fn ffi_mock_lifecycle_double_stop_restart_and_callback_swap() {
    let mut src: *mut OkSource = ptr::null_mut();
    let depth_counts = UnsafeCell::new([0_usize; 2]);
    let color_fmt = UnsafeCell::new(0_u32);
    let depth_f32 = [1200.0_f32; 4];
    let rgba_bytes = [1_u8, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255];

    unsafe {
        assert_eq!(
            ok_source_create_mock(
                OK_GENERATION_V2,
                c"lifecycle".as_ptr(),
                ptr::null(),
                2,
                2,
                &raw mut src
            ),
            OkStatus::Ok
        );

        // `stop` before `start` is Ok; `poll_events` before `start` is InvalidState.
        assert_eq!(ok_source_stop(src), OkStatus::Ok);
        assert_eq!(ok_source_poll_events(src, 0), OkStatus::InvalidState);

        // `start` -> double `start` fails with InvalidState.
        assert_eq!(ok_source_start(src), OkStatus::Ok);
        assert_eq!(ok_source_start(src), OkStatus::InvalidState);

        // Register callback A, push + poll -> A increments.
        assert_eq!(
            ok_source_set_depth_callback(
                src,
                Some(swap_depth_cb_a),
                depth_counts.get().cast::<c_void>()
            ),
            OkStatus::Ok
        );
        assert_eq!(
            ok_mock_push_depth_f32(src, 2, 2, depth_f32.as_ptr(), 4, ptr::null(), 0, 1),
            OkStatus::Ok
        );
        assert_eq!(ok_source_poll_events(src, 0), OkStatus::Ok);
        assert_eq!(*depth_counts.get(), [1, 0]);

        // Double `stop`, then restart (`start` after `stop`) and swap to callback B + RGBA8 color.
        assert_eq!(ok_source_stop(src), OkStatus::Ok);
        assert_eq!(ok_source_stop(src), OkStatus::Ok);
        assert_eq!(ok_source_is_streaming(src), 0);

        assert_eq!(ok_source_start(src), OkStatus::Ok);
        assert_eq!(ok_source_is_streaming(src), 1);
        assert_eq!(
            ok_source_set_depth_callback(
                src,
                Some(swap_depth_cb_b),
                depth_counts.get().cast::<c_void>()
            ),
            OkStatus::Ok
        );
        assert_eq!(
            ok_source_set_color_callback(
                src,
                Some(swap_color_cb_rgba),
                color_fmt.get().cast::<c_void>()
            ),
            OkStatus::Ok
        );
        assert_eq!(
            ok_mock_push_frame_f32(
                src,
                2,
                2,
                depth_f32.as_ptr(),
                4,
                ptr::null(),
                0,
                OK_COLOR_RGBA8,
                2,
                2,
                rgba_bytes.as_ptr(),
                rgba_bytes.len(),
                2,
                555_000,
                9
            ),
            OkStatus::Ok
        );
        assert_eq!(ok_source_poll_events(src, 0), OkStatus::Ok);
        assert_eq!(*depth_counts.get(), [1, 1]);
        assert_eq!(*color_fmt.get(), OK_COLOR_RGBA8);

        // Destroy while streaming exercises auto-stop inside `ok_source_destroy`.
        ok_source_destroy(src);
    }
}
