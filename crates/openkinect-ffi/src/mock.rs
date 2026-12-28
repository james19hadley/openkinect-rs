use core::ffi::c_char;
use std::slice;

use openkinect::{
    ColorPixels, DepthPixels, FrameDimensions, FrameTimestamp, IrPixels, MockDepthSource,
};

use crate::error::{checked_byte_range, ffi_status, map_error, parse_optional_c_str};
use crate::options::{intrinsics_from_c, parse_generation};
use crate::source::{prepare_out_source, source_mut, write_out_source};
use crate::types::{
    InnerSource, OK_COLOR_BGRX32, OK_COLOR_RAW, OK_COLOR_RGB24, OK_COLOR_RGBA8, OkColorFormat,
    OkGeneration, OkIntrinsics, OkSource, OkStatus,
};

/// Create an offline `MockDepthSource` handle for deterministic C/C++ integration & testing.
///
/// # Safety
///
/// - If `serial` is non-null, it must point to a valid NUL-terminated C string.
/// - If `intrinsics_opt` is non-null, it must point to a valid, aligned [`OkIntrinsics`].
/// - `out_source` must be non-null, properly aligned, and writable for one `*mut OkSource`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ok_source_create_mock(
    generation: OkGeneration,
    serial: *const c_char,
    intrinsics_opt: *const OkIntrinsics,
    color_width: u32,
    color_height: u32,
    out_source: *mut *mut OkSource,
) -> OkStatus {
    ffi_status(|| {
        prepare_out_source(out_source)?;
        if (color_width > 0) != (color_height > 0) {
            return Err((
                OkStatus::InvalidArgument,
                "color_width and color_height must both be zero or both be non-zero".into(),
            ));
        }
        let sensor_gen = parse_generation(generation)?;
        let serial_str = parse_optional_c_str(serial, "serial")?.unwrap_or("mock");
        let intr = if intrinsics_opt.is_null() {
            None
        } else {
            let _ = checked_byte_range(intrinsics_opt, 1, "intrinsics_opt")?;
            // SAFETY: Verified non-null, aligned, non-wrapping `intrinsics_opt`.
            let c_intr = unsafe { *intrinsics_opt };
            let parsed = intrinsics_from_c(c_intr);
            parsed.validate().map_err(|e| map_error(&e))?;
            Some(parsed)
        };
        let color_dims = if color_width > 0 && color_height > 0 {
            let dims = FrameDimensions::new(color_width as usize, color_height as usize);
            if dims.pixel_count().is_none() {
                return Err((
                    OkStatus::InvalidArgument,
                    "color dimensions overflow".into(),
                ));
            }
            Some(dims)
        } else {
            None
        };
        let mock = Box::new(MockDepthSource::new(
            sensor_gen, serial_str, intr, color_dims,
        ));
        write_out_source(out_source, InnerSource::Mock(mock))
    })
}

struct MockColorParams {
    format: OkColorFormat,
    width: u32,
    height: u32,
    ptr: *const u8,
    bytes: usize,
}

fn parse_mock_color_slice<'a>(
    color: &MockColorParams,
) -> Result<Option<(FrameDimensions, ColorPixels<'a>)>, (OkStatus, String)> {
    if color.ptr.is_null() {
        return Ok(None);
    }
    if color.width == 0 || color.height == 0 {
        return Err((
            OkStatus::InvalidArgument,
            "color_width and color_height must be non-zero when color_opt is non-NULL".into(),
        ));
    }
    let pixels = (color.width as usize)
        .checked_mul(color.height as usize)
        .ok_or_else(|| {
            (
                OkStatus::InvalidArgument,
                "color dimensions overflow".into(),
            )
        })?;
    let bpp = match color.format {
        OK_COLOR_RGB24 => 3_usize,
        OK_COLOR_BGRX32 | OK_COLOR_RGBA8 => 4_usize,
        OK_COLOR_RAW => {
            return Err((
                OkStatus::UnsupportedBackend,
                "mock color frames require OK_COLOR_RGB24, OK_COLOR_BGRX32, or OK_COLOR_RGBA8"
                    .into(),
            ));
        }
        other => {
            return Err((
                OkStatus::InvalidArgument,
                format!("invalid OkColorFormat value: {other}"),
            ));
        }
    };
    let required_bytes = pixels
        .checked_mul(bpp)
        .ok_or_else(|| (OkStatus::InvalidArgument, "color byte size overflow".into()))?;
    if color.bytes < required_bytes {
        return Err((
            OkStatus::InvalidArgument,
            format!(
                "color_bytes ({}) smaller than required {required_bytes} bytes",
                color.bytes
            ),
        ));
    }
    let _ = checked_byte_range(color.ptr, required_bytes, "color_opt")?;
    // SAFETY: Verified non-null, non-wrapping, <= isize::MAX `color.ptr` for `required_bytes`.
    let bytes = unsafe { slice::from_raw_parts(color.ptr, required_bytes) };
    let px = match color.format {
        OK_COLOR_RGB24 => ColorPixels::Rgb24(bytes),
        OK_COLOR_BGRX32 => ColorPixels::Bgrx32(bytes),
        OK_COLOR_RGBA8 => ColorPixels::Rgba8(bytes),
        _ => {
            return Err((
                OkStatus::InvalidArgument,
                format!("invalid OkColorFormat value: {}", color.format),
            ));
        }
    };
    Ok(Some((
        FrameDimensions::new(color.width as usize, color.height as usize),
        px,
    )))
}

#[allow(clippy::too_many_arguments)]
fn push_mock_depth_and_color<T: Copy>(
    source: *mut OkSource,
    width: u32,
    height: u32,
    depth_ptr: *const T,
    depth_len: usize,
    ir_ptr: *const T,
    ir_len: usize,
    color: Option<&MockColorParams>,
    device_ticks: u64,
    monotonic_ns: Option<u64>,
    sequence: Option<u32>,
    caller_name: &str,
    wrap_depth: for<'a> fn(&'a [T]) -> DepthPixels<'a>,
    wrap_ir: for<'a> fn(&'a [T]) -> IrPixels<'a>,
) -> Result<(), (OkStatus, String)> {
    let src = source_mut(source)?;
    let InnerSource::Mock(mock) = &mut src.inner else {
        return Err((
            OkStatus::InvalidState,
            format!("{caller_name} requires a mock OkSource"),
        ));
    };
    if depth_ptr.is_null() {
        return Err((
            OkStatus::NullPointer,
            "depth_mm pointer must not be NULL".into(),
        ));
    }
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| (OkStatus::InvalidArgument, "dimensions overflow".into()))?;
    if pixels == 0 || depth_len < pixels {
        return Err((
            OkStatus::InvalidArgument,
            "depth_len smaller than width * height".into(),
        ));
    }
    let _ = checked_byte_range(depth_ptr, pixels, "depth_mm")?;
    // SAFETY: Verified non-null, aligned, <= isize::MAX, non-wrapping `depth_ptr` for `pixels`.
    let depth_slice = unsafe { slice::from_raw_parts(depth_ptr, pixels) };
    let ir_slice = if ir_ptr.is_null() {
        None
    } else {
        if ir_len < pixels {
            return Err((
                OkStatus::InvalidArgument,
                "ir_len smaller than width * height".into(),
            ));
        }
        let _ = checked_byte_range(ir_ptr, pixels, "ir_opt")?;
        // SAFETY: Verified non-null, aligned, <= isize::MAX, non-wrapping `ir_ptr` for `pixels`.
        Some(unsafe { slice::from_raw_parts(ir_ptr, pixels) })
    };
    let parsed_color = match color {
        Some(c) => parse_mock_color_slice(c)?,
        None => None,
    };
    let ts_ns = match monotonic_ns {
        Some(0) | None => openkinect::host_monotonic_ns(),
        Some(ns) => ns,
    };
    mock.push_frame_from_slices(
        FrameDimensions::new(width as usize, height as usize),
        wrap_depth(depth_slice),
        ir_slice.map(wrap_ir),
        parsed_color,
        FrameTimestamp {
            device_ticks,
            monotonic_ns: Some(ts_ns),
            sequence,
        },
    )
    .map_err(|e| map_error(&e))
}

/// Push a `u16` millimeter depth frame (+ optional `u16` IR) into a mock `OkSource`.
///
/// # Safety
///
/// - `source` must be a valid mock [`OkSource`] handle created by [`ok_source_create_mock`].
/// - `depth_mm` must be non-null, aligned for `u16`, and readable for `depth_len` elements
///   (`depth_len >= width * height`).
/// - If `ir_opt` is non-null, it must be aligned for `u16` and readable for `ir_len` elements
///   (`ir_len >= width * height`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ok_mock_push_depth_u16(
    source: *mut OkSource,
    width: u32,
    height: u32,
    depth_mm: *const u16,
    depth_len: usize,
    ir_opt: *const u16,
    ir_len: usize,
    device_ticks: u64,
) -> OkStatus {
    ffi_status(|| {
        push_mock_depth_and_color(
            source,
            width,
            height,
            depth_mm,
            depth_len,
            ir_opt,
            ir_len,
            None,
            device_ticks,
            None,
            None,
            "ok_mock_push_depth_u16",
            |s| DepthPixels::MillimetersU16(s),
            |s| IrPixels::U16(s),
        )
    })
}

/// Push an `f32` millimeter depth frame (+ optional `f32` IR) into a mock `OkSource`.
///
/// # Safety
///
/// - `source` must be a valid mock [`OkSource`] handle created by [`ok_source_create_mock`].
/// - `depth_mm` must be non-null, aligned for `f32`, and readable for `depth_len` elements
///   (`depth_len >= width * height`).
/// - If `ir_opt` is non-null, it must be aligned for `f32` and readable for `ir_len` elements
///   (`ir_len >= width * height`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ok_mock_push_depth_f32(
    source: *mut OkSource,
    width: u32,
    height: u32,
    depth_mm: *const f32,
    depth_len: usize,
    ir_opt: *const f32,
    ir_len: usize,
    device_ticks: u64,
) -> OkStatus {
    ffi_status(|| {
        push_mock_depth_and_color(
            source,
            width,
            height,
            depth_mm,
            depth_len,
            ir_opt,
            ir_len,
            None,
            device_ticks,
            None,
            None,
            "ok_mock_push_depth_f32",
            |s| DepthPixels::MillimetersF32(s),
            |s| IrPixels::F32(s),
        )
    })
}

/// Push a `u16` millimeter depth frame (+ optional `u16` IR and optional `RGB24`/`BGRX32` color)
/// into a mock `OkSource`.
///
/// # Safety
///
/// - `source` must be a valid mock [`OkSource`] handle created by [`ok_source_create_mock`].
/// - `depth_mm` must be non-null, aligned for `u16`, and readable for `depth_len` elements.
/// - If `ir_opt` is non-null, it must be aligned for `u16` and readable for `ir_len` elements.
/// - If `color_opt` is non-null, it must be readable for `color_bytes` bytes matching
///   `color_format`, `color_width`, and `color_height`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ok_mock_push_frame_u16(
    source: *mut OkSource,
    depth_width: u32,
    depth_height: u32,
    depth_mm: *const u16,
    depth_len: usize,
    ir_opt: *const u16,
    ir_len: usize,
    color_format: OkColorFormat,
    color_width: u32,
    color_height: u32,
    color_opt: *const u8,
    color_bytes: usize,
    device_ticks: u64,
    monotonic_ns: u64,
    sequence: u32,
) -> OkStatus {
    ffi_status(|| {
        let color = MockColorParams {
            format: color_format,
            width: color_width,
            height: color_height,
            ptr: color_opt,
            bytes: color_bytes,
        };
        push_mock_depth_and_color(
            source,
            depth_width,
            depth_height,
            depth_mm,
            depth_len,
            ir_opt,
            ir_len,
            Some(&color),
            device_ticks,
            Some(monotonic_ns),
            Some(sequence),
            "ok_mock_push_frame_u16",
            |s| DepthPixels::MillimetersU16(s),
            |s| IrPixels::U16(s),
        )
    })
}

/// Push an `f32` millimeter depth frame (+ optional `f32` IR and optional `RGB24`/`BGRX32` color)
/// into a mock `OkSource`.
///
/// # Safety
///
/// - `source` must be a valid mock [`OkSource`] handle created by [`ok_source_create_mock`].
/// - `depth_mm` must be non-null, aligned for `f32`, and readable for `depth_len` elements.
/// - If `ir_opt` is non-null, it must be aligned for `f32` and readable for `ir_len` elements.
/// - If `color_opt` is non-null, it must be readable for `color_bytes` bytes matching
///   `color_format`, `color_width`, and `color_height`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ok_mock_push_frame_f32(
    source: *mut OkSource,
    depth_width: u32,
    depth_height: u32,
    depth_mm: *const f32,
    depth_len: usize,
    ir_opt: *const f32,
    ir_len: usize,
    color_format: OkColorFormat,
    color_width: u32,
    color_height: u32,
    color_opt: *const u8,
    color_bytes: usize,
    device_ticks: u64,
    monotonic_ns: u64,
    sequence: u32,
) -> OkStatus {
    ffi_status(|| {
        let color = MockColorParams {
            format: color_format,
            width: color_width,
            height: color_height,
            ptr: color_opt,
            bytes: color_bytes,
        };
        push_mock_depth_and_color(
            source,
            depth_width,
            depth_height,
            depth_mm,
            depth_len,
            ir_opt,
            ir_len,
            Some(&color),
            device_ticks,
            Some(monotonic_ns),
            Some(sequence),
            "ok_mock_push_frame_f32",
            |s| DepthPixels::MillimetersF32(s),
            |s| IrPixels::F32(s),
        )
    })
}
