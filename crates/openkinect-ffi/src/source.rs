use core::ffi::{c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::time::Duration;

use openkinect::{ColorPixels, DepthPixels, IrPixels};

use crate::error::{
    checked_byte_range, ensure_aligned, ffi_status, map_error, parse_optional_c_str,
};
use crate::options::{metadata_to_c, parse_generation, parse_options};
use crate::types::{
    InnerSource, OK_COLOR_BGRX32, OK_COLOR_RAW, OK_COLOR_RGB24, OK_COLOR_RGBA8, OK_DEPTH_MM_F32,
    OK_DEPTH_MM_U16, OK_DEPTH_PACKED_U8, OK_IR_F32, OK_IR_NONE, OK_IR_U8, OK_IR_U16,
    OkColorCallback, OkColorFrameView, OkDepthCallback, OkDepthFrameView, OkGeneration, OkMetadata,
    OkOptions, OkSource, OkStatus, SendColorCb, SendDepthCb,
};

pub(crate) fn prepare_out_source(out_source: *mut *mut OkSource) -> Result<(), (OkStatus, String)> {
    let _ = checked_byte_range(out_source, 1, "out_source")?;
    // SAFETY: `out_source` checked non-null, aligned, and non-wrapping for one pointer write.
    unsafe {
        *out_source = ptr::null_mut();
    }
    Ok(())
}

pub(crate) fn write_out_source(
    out_source: *mut *mut OkSource,
    inner: InnerSource,
) -> Result<(), (OkStatus, String)> {
    if out_source.is_null() {
        return Err((
            OkStatus::NullPointer,
            "out_source pointer must not be NULL".into(),
        ));
    }
    ensure_aligned(out_source, "out_source")?;
    let boxed = Box::new(OkSource { inner });
    // SAFETY: `out_source` checked non-null and aligned; caller owns resulting heap allocation
    // until `ok_source_destroy`.
    unsafe {
        *out_source = Box::into_raw(boxed);
    }
    Ok(())
}

pub(crate) fn source_ref<'a>(ptr: *const OkSource) -> Result<&'a OkSource, (OkStatus, String)> {
    if ptr.is_null() {
        return Err((
            OkStatus::NullPointer,
            "source handle pointer must not be NULL".into(),
        ));
    }
    ensure_aligned(ptr, "source")?;
    // SAFETY: Non-null, aligned handle created by `ok_source_*` and not yet destroyed.
    Ok(unsafe { &*ptr })
}

pub(crate) fn source_mut<'a>(ptr: *mut OkSource) -> Result<&'a mut OkSource, (OkStatus, String)> {
    if ptr.is_null() {
        return Err((
            OkStatus::NullPointer,
            "source handle pointer must not be NULL".into(),
        ));
    }
    ensure_aligned(ptr, "source")?;
    // SAFETY: Non-null, aligned mutable handle created by `ok_source_*` and not yet destroyed.
    Ok(unsafe { &mut *ptr })
}

/// Open the first connected Kinect sensor across enabled generations (`V2`, then `V1`).
///
/// # Safety
///
/// - If `options` is non-null, it must point to a valid, properly aligned [`OkOptions`].
/// - `out_source` must be non-null, properly aligned, and writable for one `*mut OkSource`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ok_source_open_default(
    options: *const OkOptions,
    out_source: *mut *mut OkSource,
) -> OkStatus {
    ffi_status(|| {
        prepare_out_source(out_source)?;
        let opts = parse_options(options)?;
        let src = openkinect::open_default_source(opts).map_err(|e| map_error(&e))?;
        write_out_source(out_source, InnerSource::Dyn(src))
    })
}

/// Open a connected Kinect sensor by `generation` and per-generation enumeration `index`.
///
/// # Safety
///
/// - If `options` is non-null, it must point to a valid, properly aligned [`OkOptions`].
/// - `out_source` must be non-null, properly aligned, and writable for one `*mut OkSource`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ok_source_open_by_index(
    generation: OkGeneration,
    index: usize,
    options: *const OkOptions,
    out_source: *mut *mut OkSource,
) -> OkStatus {
    ffi_status(|| {
        prepare_out_source(out_source)?;
        let sensor_gen = parse_generation(generation)?;
        let opts = parse_options(options)?;
        let src =
            openkinect::open_source_by_index(sensor_gen, index, opts).map_err(|e| map_error(&e))?;
        write_out_source(out_source, InnerSource::Dyn(src))
    })
}

/// Open a connected Kinect sensor matching `generation` and NUL-terminated USB `serial`.
///
/// # Safety
///
/// - `serial` must be non-null and point to a valid NUL-terminated C string.
/// - If `options` is non-null, it must point to a valid, properly aligned [`OkOptions`].
/// - `out_source` must be non-null, properly aligned, and writable for one `*mut OkSource`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ok_source_open_by_serial(
    generation: OkGeneration,
    serial: *const c_char,
    options: *const OkOptions,
    out_source: *mut *mut OkSource,
) -> OkStatus {
    ffi_status(|| {
        prepare_out_source(out_source)?;
        let Some(serial_str) = parse_optional_c_str(serial, "serial")? else {
            return Err((
                OkStatus::NullPointer,
                "serial pointer must not be NULL".into(),
            ));
        };
        let sensor_gen = parse_generation(generation)?;
        let opts = parse_options(options)?;
        let src = openkinect::open_source_by_serial(sensor_gen, serial_str, opts)
            .map_err(|e| map_error(&e))?;
        write_out_source(out_source, InnerSource::Dyn(src))
    })
}

/// Destroy an `OkSource` handle cleanly (`NULL` is a safe no-op).
///
/// # Safety
///
/// - `source` must either be `NULL` or a valid handle previously returned by `ok_source_*` that
///   has not yet been destroyed, and must not be used concurrently or after this call returns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ok_source_destroy(source: *mut OkSource) {
    if source.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !source.is_aligned() {
            return;
        }
        // SAFETY: Caller transfers ownership of valid, aligned `Box::into_raw` handle back to us.
        let mut boxed = unsafe { Box::from_raw(source) };
        if boxed.inner.as_source().is_streaming() {
            let _ = boxed.inner.as_source_mut().stop();
        }
    }));
}

/// Read current device & calibration metadata from `source` into `*out_meta`.
///
/// # Safety
///
/// - `source` must be a valid non-null [`OkSource`] handle.
/// - `out_meta` must be non-null, properly aligned, and writable for one [`OkMetadata`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ok_source_metadata(
    source: *const OkSource,
    out_meta: *mut OkMetadata,
) -> OkStatus {
    ffi_status(|| {
        let src = source_ref(source)?;
        let _ = checked_byte_range(out_meta, 1, "out_meta")?;
        let meta = metadata_to_c(src.inner.as_source().metadata());
        // SAFETY: `out_meta` checked non-null, aligned, and non-wrapping for write.
        unsafe {
            *out_meta = meta;
        }
        Ok(())
    })
}

/// Register or clear (`cb == NULL`) the depth frame callback on `source`.
///
/// # Safety
///
/// - `source` must be a valid non-null [`OkSource`] handle.
/// - When `cb` is non-null, both `cb` and `user_data` must remain valid and thread-safe for the
///   duration of any callbacks invoked until cleared, replaced, or `ok_source_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ok_source_set_depth_callback(
    source: *mut OkSource,
    cb: OkDepthCallback,
    user_data: *mut c_void,
) -> OkStatus {
    ffi_status(|| {
        let src = source_mut(source)?;
        match cb {
            Some(func) => {
                let send_cb = SendDepthCb(func, user_data);
                src.inner
                    .as_source_mut()
                    .set_depth_callback(Box::new(move |frame| {
                        let cb = send_cb;
                        let (depth_format, depth_ptr, depth_len) = match frame.pixels {
                            DepthPixels::MillimetersU16(s) => {
                                (OK_DEPTH_MM_U16, s.as_ptr().cast::<c_void>(), s.len())
                            }
                            DepthPixels::MillimetersF32(s) => {
                                (OK_DEPTH_MM_F32, s.as_ptr().cast::<c_void>(), s.len())
                            }
                            DepthPixels::PackedU8(s) => {
                                (OK_DEPTH_PACKED_U8, s.as_ptr().cast::<c_void>(), s.len())
                            }
                        };
                        let (ir_format, ir_ptr, ir_len) = match frame.ir {
                            None => (OK_IR_NONE, core::ptr::null(), 0),
                            Some(IrPixels::U16(s)) => {
                                (OK_IR_U16, s.as_ptr().cast::<c_void>(), s.len())
                            }
                            Some(IrPixels::F32(s)) => {
                                (OK_IR_F32, s.as_ptr().cast::<c_void>(), s.len())
                            }
                            Some(IrPixels::U8(s)) => {
                                (OK_IR_U8, s.as_ptr().cast::<c_void>(), s.len())
                            }
                        };
                        let view = OkDepthFrameView {
                            depth_format,
                            ir_format,
                            width: u32::try_from(frame.dimensions.width).unwrap_or(u32::MAX),
                            height: u32::try_from(frame.dimensions.height).unwrap_or(u32::MAX),
                            device_ticks: frame.timestamp.device_ticks,
                            monotonic_ns: frame.timestamp.monotonic_ns.unwrap_or(0),
                            sequence: frame.timestamp.sequence.unwrap_or(0),
                            has_monotonic_ns: u8::from(frame.timestamp.monotonic_ns.is_some()),
                            has_sequence: u8::from(frame.timestamp.sequence.is_some()),
                            reserved: 0,
                            depth_ptr,
                            depth_len,
                            ir_ptr,
                            ir_len,
                        };
                        // SAFETY: Caller guarantees `func` and `user_data` remain valid for callbacks;
                        // `view` and its pointers live strictly for the duration of this call.
                        unsafe {
                            (cb.0)(&raw const view, cb.1);
                        }
                    }));
            }
            None => {
                src.inner.as_source_mut().clear_depth_callback();
            }
        }
        Ok(())
    })
}

/// Register or clear (`cb == NULL`) the color frame callback on `source`.
///
/// # Safety
///
/// - `source` must be a valid non-null [`OkSource`] handle.
/// - When `cb` is non-null, both `cb` and `user_data` must remain valid and thread-safe for the
///   duration of any callbacks invoked until cleared, replaced, or `ok_source_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ok_source_set_color_callback(
    source: *mut OkSource,
    cb: OkColorCallback,
    user_data: *mut c_void,
) -> OkStatus {
    ffi_status(|| {
        let src = source_mut(source)?;
        match cb {
            Some(func) => {
                let send_cb = SendColorCb(func, user_data);
                src.inner
                    .as_source_mut()
                    .set_color_callback(Box::new(move |frame| {
                        let cb = send_cb;
                        let (format, data_ptr, data_len) = match frame.pixels {
                            ColorPixels::Rgb24(b) => (OK_COLOR_RGB24, b.as_ptr(), b.len()),
                            ColorPixels::Bgrx32(b) => (OK_COLOR_BGRX32, b.as_ptr(), b.len()),
                            ColorPixels::Rgba8(b) => (OK_COLOR_RGBA8, b.as_ptr(), b.len()),
                            ColorPixels::Raw(b) => (OK_COLOR_RAW, b.as_ptr(), b.len()),
                        };
                        let view = OkColorFrameView {
                            format,
                            width: u32::try_from(frame.dimensions.width).unwrap_or(u32::MAX),
                            height: u32::try_from(frame.dimensions.height).unwrap_or(u32::MAX),
                            device_ticks: frame.timestamp.device_ticks,
                            monotonic_ns: frame.timestamp.monotonic_ns.unwrap_or(0),
                            sequence: frame.timestamp.sequence.unwrap_or(0),
                            has_monotonic_ns: u8::from(frame.timestamp.monotonic_ns.is_some()),
                            has_sequence: u8::from(frame.timestamp.sequence.is_some()),
                            reserved: 0,
                            data_ptr,
                            data_len,
                        };
                        // SAFETY: Caller guarantees `func` and `user_data` remain valid for callbacks;
                        // `view` and `data_ptr` live strictly for the duration of this call.
                        unsafe {
                            (cb.0)(&raw const view, cb.1);
                        }
                    }));
            }
            None => {
                src.inner.as_source_mut().clear_color_callback();
            }
        }
        Ok(())
    })
}

/// Configure calibration and start streaming on `source`.
///
/// # Safety
///
/// - `source` must be a valid non-null [`OkSource`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ok_source_start(source: *mut OkSource) -> OkStatus {
    ffi_status(|| {
        let src = source_mut(source)?;
        src.inner.as_source_mut().start().map_err(|e| map_error(&e))
    })
}

/// Stop active streaming on `source`.
///
/// # Safety
///
/// - `source` must be a valid non-null [`OkSource`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ok_source_stop(source: *mut OkSource) -> OkStatus {
    ffi_status(|| {
        let src = source_mut(source)?;
        src.inner.as_source_mut().stop().map_err(|e| map_error(&e))
    })
}

/// Returns `1` if streaming is active on `source`, `0` otherwise.
///
/// # Safety
///
/// - `source` must either be `NULL` or a valid [`OkSource`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ok_source_is_streaming(source: *const OkSource) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        source_ref(source).map_or(0, |s| i32::from(s.inner.as_source().is_streaming()))
    }))
    .unwrap_or(0)
}

#[inline]
fn poll_timeout_from_ms(timeout_ms: i32) -> Duration {
    u64::try_from(timeout_ms).map_or(Duration::ZERO, Duration::from_millis)
}

/// Pump driver events (`timeout_ms <= 0` => non-blocking `Duration::ZERO`, `> 0` => milliseconds timeout).
///
/// # Safety
///
/// - `source` must be a valid non-null [`OkSource`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ok_source_poll_events(source: *mut OkSource, timeout_ms: i32) -> OkStatus {
    ffi_status(|| {
        let src = source_mut(source)?;
        let timeout = Some(poll_timeout_from_ms(timeout_ms));
        src.inner
            .as_source_mut()
            .poll_events(timeout)
            .map_err(|e| map_error(&e))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poll_timeout_from_ms_maps_non_positive_to_non_blocking_zero() {
        assert_eq!(poll_timeout_from_ms(i32::MIN), Duration::ZERO);
        assert_eq!(poll_timeout_from_ms(-1), Duration::ZERO);
        assert_eq!(poll_timeout_from_ms(0), Duration::ZERO);
        assert_eq!(poll_timeout_from_ms(1), Duration::from_millis(1));
        assert_eq!(poll_timeout_from_ms(20), Duration::from_millis(20));
    }
}
