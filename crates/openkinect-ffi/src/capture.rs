use std::slice;

use openkinect::{ColorPixels, DepthPixels, FrameDimensions, IrPixels};

use crate::error::{ByteRange, checked_byte_range, ensure_disjoint, ffi_status, map_error};
use crate::options::intrinsics_from_c;
use crate::types::{
    OK_COLOR_BGRX32, OK_COLOR_RAW, OK_COLOR_RGB24, OK_COLOR_RGBA8, OK_DEPTH_MM_F32,
    OK_DEPTH_MM_U16, OK_DEPTH_PACKED_U8, OK_IR_F32, OK_IR_NONE, OK_IR_U8, OK_IR_U16,
    OkColorFrameView, OkDepthFrameView, OkIntrinsics, OkStatus,
};

/// Project pixel `(x, y)` with `depth_mm` into pinhole camera space `[X, Y, Z]` (mm).
///
/// # Safety
///
/// - `intrinsics` must be non-null, aligned, and point to a valid [`OkIntrinsics`].
/// - `out_xyz` must be non-null, aligned for `f32`, and writable for at least 3 `f32` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ok_project_pixel_to_3d(
    intrinsics: *const OkIntrinsics,
    x: f32,
    y: f32,
    depth_mm: f32,
    out_xyz: *mut f32,
) -> OkStatus {
    ffi_status(|| {
        let _ = checked_byte_range(intrinsics, 1, "intrinsics")?;
        let _ = checked_byte_range(out_xyz, 3, "out_xyz")?;
        // SAFETY: Valid non-null, aligned, non-wrapping intrinsics struct pointer copied by value.
        let intr = intrinsics_from_c(unsafe { *intrinsics });
        intr.validate().map_err(|e| map_error(&e))?;
        let xyz = intr.project_pixel_to_3d(x, y, depth_mm);
        // SAFETY: Caller guarantees `out_xyz` is aligned, non-wrapping, and writable for 3 `f32`s.
        let out = unsafe { slice::from_raw_parts_mut(out_xyz, 3) };
        out.copy_from_slice(&xyz);
        Ok(())
    })
}

fn view_depth_range(view: &OkDepthFrameView) -> Result<ByteRange, (OkStatus, String)> {
    match view.depth_format {
        OK_DEPTH_MM_U16 => checked_byte_range(
            view.depth_ptr.cast::<u16>(),
            view.depth_len,
            "OkDepthFrameView::depth_ptr",
        ),
        OK_DEPTH_MM_F32 => checked_byte_range(
            view.depth_ptr.cast::<f32>(),
            view.depth_len,
            "OkDepthFrameView::depth_ptr",
        ),
        OK_DEPTH_PACKED_U8 => checked_byte_range(
            view.depth_ptr.cast::<u8>(),
            view.depth_len,
            "OkDepthFrameView::depth_ptr",
        ),
        other => Err((
            OkStatus::InvalidArgument,
            format!("invalid OkDepthFormat value: {other}"),
        )),
    }
}

fn view_to_depth_pixels_disjoint<'a>(
    view: &OkDepthFrameView,
    dst_range: ByteRange,
    op_label: &str,
) -> Result<DepthPixels<'a>, (OkStatus, String)> {
    let src_range = view_depth_range(view)?;
    ensure_disjoint(src_range, dst_range, op_label)?;
    match view.depth_format {
        OK_DEPTH_MM_U16 => {
            // SAFETY: Range checked non-null, aligned, <= isize::MAX, non-wrapping, and disjoint from dst.
            let s = unsafe { slice::from_raw_parts(view.depth_ptr.cast::<u16>(), view.depth_len) };
            Ok(DepthPixels::MillimetersU16(s))
        }
        OK_DEPTH_MM_F32 => {
            // SAFETY: Range checked non-null, aligned, <= isize::MAX, non-wrapping, and disjoint from dst.
            let s = unsafe { slice::from_raw_parts(view.depth_ptr.cast::<f32>(), view.depth_len) };
            Ok(DepthPixels::MillimetersF32(s))
        }
        OK_DEPTH_PACKED_U8 => {
            // SAFETY: Range checked non-null, <= isize::MAX, non-wrapping, and disjoint from dst.
            let s = unsafe { slice::from_raw_parts(view.depth_ptr.cast::<u8>(), view.depth_len) };
            Ok(DepthPixels::PackedU8(s))
        }
        other => Err((
            OkStatus::InvalidArgument,
            format!("invalid OkDepthFormat value: {other}"),
        )),
    }
}

fn view_ir_range(view: &OkDepthFrameView) -> Result<ByteRange, (OkStatus, String)> {
    match view.ir_format {
        OK_IR_NONE => Err((
            OkStatus::InvalidArgument,
            "OkDepthFrameView has no IR buffer (ir_format == OK_IR_NONE)".into(),
        )),
        OK_IR_U16 => checked_byte_range(
            view.ir_ptr.cast::<u16>(),
            view.ir_len,
            "OkDepthFrameView::ir_ptr",
        ),
        OK_IR_F32 => checked_byte_range(
            view.ir_ptr.cast::<f32>(),
            view.ir_len,
            "OkDepthFrameView::ir_ptr",
        ),
        OK_IR_U8 => checked_byte_range(
            view.ir_ptr.cast::<u8>(),
            view.ir_len,
            "OkDepthFrameView::ir_ptr",
        ),
        other => Err((
            OkStatus::InvalidArgument,
            format!("invalid OkIrFormat value: {other}"),
        )),
    }
}

fn view_to_ir_pixels_disjoint<'a>(
    view: &OkDepthFrameView,
    dst_range: ByteRange,
    op_label: &str,
) -> Result<IrPixels<'a>, (OkStatus, String)> {
    let src_range = view_ir_range(view)?;
    ensure_disjoint(src_range, dst_range, op_label)?;
    match view.ir_format {
        OK_IR_U16 => {
            // SAFETY: Range checked non-null, aligned, <= isize::MAX, non-wrapping, and disjoint from dst.
            let s = unsafe { slice::from_raw_parts(view.ir_ptr.cast::<u16>(), view.ir_len) };
            Ok(IrPixels::U16(s))
        }
        OK_IR_F32 => {
            // SAFETY: Range checked non-null, aligned, <= isize::MAX, non-wrapping, and disjoint from dst.
            let s = unsafe { slice::from_raw_parts(view.ir_ptr.cast::<f32>(), view.ir_len) };
            Ok(IrPixels::F32(s))
        }
        OK_IR_U8 => {
            // SAFETY: Range checked non-null, <= isize::MAX, non-wrapping, and disjoint from dst.
            let s = unsafe { slice::from_raw_parts(view.ir_ptr.cast::<u8>(), view.ir_len) };
            Ok(IrPixels::U8(s))
        }
        other => Err((
            OkStatus::InvalidArgument,
            format!("invalid OkIrFormat value: {other}"),
        )),
    }
}

fn view_to_color_pixels_disjoint<'a>(
    view: &OkColorFrameView,
    dst_range: ByteRange,
    op_label: &str,
) -> Result<ColorPixels<'a>, (OkStatus, String)> {
    let src_range = checked_byte_range(view.data_ptr, view.data_len, "OkColorFrameView::data_ptr")?;
    ensure_disjoint(src_range, dst_range, op_label)?;
    // SAFETY: Range checked non-null, <= isize::MAX, non-wrapping, and disjoint from dst.
    let src_bytes = unsafe { slice::from_raw_parts(view.data_ptr, view.data_len) };
    match view.format {
        OK_COLOR_RGB24 => Ok(ColorPixels::Rgb24(src_bytes)),
        OK_COLOR_BGRX32 => Ok(ColorPixels::Bgrx32(src_bytes)),
        OK_COLOR_RGBA8 => Ok(ColorPixels::Rgba8(src_bytes)),
        OK_COLOR_RAW => Ok(ColorPixels::Raw(src_bytes)),
        other => Err((
            OkStatus::InvalidArgument,
            format!("invalid OkColorFormat value: {other}"),
        )),
    }
}

/// Batch-project an `OkDepthFrameView` (`OK_DEPTH_MM_U16` or `OK_DEPTH_MM_F32`) into tightly packed
/// interleaved `[X, Y, Z]` camera-space coordinates (`out_floats == 3 * width * height`).
///
/// # Safety
///
/// - `view` must be non-null, aligned, and point to a valid [`OkDepthFrameView`] whose
///   `depth_ptr` is valid for `depth_len` elements of `depth_format`.
/// - `intrinsics` must be non-null, aligned, and point to a valid [`OkIntrinsics`].
/// - `out_xyz` must be non-null, aligned for `f32`, writable for `out_floats` `f32` values, and
///   must not overlap `view->depth_ptr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ok_depth_view_to_xyz(
    view: *const OkDepthFrameView,
    intrinsics: *const OkIntrinsics,
    out_xyz: *mut f32,
    out_floats: usize,
) -> OkStatus {
    ffi_status(|| {
        let _ = checked_byte_range(view, 1, "view")?;
        let _ = checked_byte_range(intrinsics, 1, "intrinsics")?;
        let dst_range = checked_byte_range(out_xyz, out_floats, "out_xyz")?;
        // SAFETY: Valid non-null, aligned, non-wrapping structs copied by value before mut borrow.
        let v = unsafe { *view };
        let intr = intrinsics_from_c(unsafe { *intrinsics });
        let px = view_to_depth_pixels_disjoint(&v, dst_range, "ok_depth_view_to_xyz")?;
        let dims = FrameDimensions::new(v.width as usize, v.height as usize);
        // SAFETY: `out_xyz` checked non-null, aligned, <= isize::MAX, non-wrapping, and disjoint from input.
        let dst = unsafe { slice::from_raw_parts_mut(out_xyz, out_floats) };
        intr.project_depth_to_xyz_into(dims, px, dst)
            .map_err(|e| map_error(&e))
    })
}

/// Convert `OkDepthFrameView` into a caller-supplied `f32` millimeter slice (`out_len` elements).
///
/// # Safety
///
/// - `view` must be non-null, aligned, and point to a valid [`OkDepthFrameView`].
/// - `out_mm` must be non-null, aligned for `f32`, writable for `out_len` `f32` elements, and
///   must not overlap `view->depth_ptr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ok_depth_view_to_f32(
    view: *const OkDepthFrameView,
    out_mm: *mut f32,
    out_len: usize,
) -> OkStatus {
    ffi_status(|| {
        let _ = checked_byte_range(view, 1, "view")?;
        let dst_range = checked_byte_range(out_mm, out_len, "out_mm")?;
        // SAFETY: Valid non-null, aligned, non-wrapping `view` copied by value before mut borrow.
        let v = unsafe { *view };
        let px = view_to_depth_pixels_disjoint(&v, dst_range, "ok_depth_view_to_f32")?;
        // SAFETY: `out_mm` checked non-null, aligned, <= isize::MAX, non-wrapping, and disjoint from input.
        let dst = unsafe { slice::from_raw_parts_mut(out_mm, out_len) };
        px.write_mm_f32_into(dst).map_err(|e| map_error(&e))
    })
}

/// Convert `OkDepthFrameView` into a caller-supplied `u16` millimeter slice (`out_len` elements).
///
/// # Safety
///
/// - `view` must be non-null, aligned, and point to a valid [`OkDepthFrameView`].
/// - `out_mm` must be non-null, aligned for `u16`, writable for `out_len` `u16` elements, and
///   must not overlap `view->depth_ptr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ok_depth_view_to_u16(
    view: *const OkDepthFrameView,
    out_mm: *mut u16,
    out_len: usize,
) -> OkStatus {
    ffi_status(|| {
        let _ = checked_byte_range(view, 1, "view")?;
        let dst_range = checked_byte_range(out_mm, out_len, "out_mm")?;
        // SAFETY: Valid non-null, aligned, non-wrapping `view` copied by value before mut borrow.
        let v = unsafe { *view };
        let px = view_to_depth_pixels_disjoint(&v, dst_range, "ok_depth_view_to_u16")?;
        // SAFETY: `out_mm` checked non-null, aligned, <= isize::MAX, non-wrapping, and disjoint from input.
        let dst = unsafe { slice::from_raw_parts_mut(out_mm, out_len) };
        px.write_mm_u16_into(dst).map_err(|e| map_error(&e))
    })
}

/// Convert `OkDepthFrameView` attached IR buffer into a caller-supplied `f32` slice (`out_len` elements).
///
/// # Safety
///
/// - `view` must be non-null, aligned, and point to a valid [`OkDepthFrameView`].
/// - `out_ir` must be non-null, aligned for `f32`, writable for `out_len` `f32` elements, and
///   must not overlap `view->ir_ptr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ok_depth_view_ir_to_f32(
    view: *const OkDepthFrameView,
    out_ir: *mut f32,
    out_len: usize,
) -> OkStatus {
    ffi_status(|| {
        let _ = checked_byte_range(view, 1, "view")?;
        let dst_range = checked_byte_range(out_ir, out_len, "out_ir")?;
        // SAFETY: Valid non-null, aligned, non-wrapping `view` copied by value before mut borrow.
        let v = unsafe { *view };
        let ir = view_to_ir_pixels_disjoint(&v, dst_range, "ok_depth_view_ir_to_f32")?;
        // SAFETY: `out_ir` checked non-null, aligned, <= isize::MAX, non-wrapping, and disjoint from input.
        let dst = unsafe { slice::from_raw_parts_mut(out_ir, out_len) };
        ir.write_f32_into(dst).map_err(|e| map_error(&e))
    })
}

/// Convert `OkDepthFrameView` attached IR buffer into a caller-supplied `u16` slice (`out_len` elements).
///
/// # Safety
///
/// - `view` must be non-null, aligned, and point to a valid [`OkDepthFrameView`].
/// - `out_ir` must be non-null, aligned for `u16`, writable for `out_len` `u16` elements, and
///   must not overlap `view->ir_ptr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ok_depth_view_ir_to_u16(
    view: *const OkDepthFrameView,
    out_ir: *mut u16,
    out_len: usize,
) -> OkStatus {
    ffi_status(|| {
        let _ = checked_byte_range(view, 1, "view")?;
        let dst_range = checked_byte_range(out_ir, out_len, "out_ir")?;
        // SAFETY: Valid non-null, aligned, non-wrapping `view` copied by value before mut borrow.
        let v = unsafe { *view };
        let ir = view_to_ir_pixels_disjoint(&v, dst_range, "ok_depth_view_ir_to_u16")?;
        // SAFETY: `out_ir` checked non-null, aligned, <= isize::MAX, non-wrapping, and disjoint from input.
        let dst = unsafe { slice::from_raw_parts_mut(out_ir, out_len) };
        ir.write_u16_into(dst).map_err(|e| map_error(&e))
    })
}

/// Convert `OkColorFrameView` into a caller-supplied `RGBA8` buffer (`out_bytes` bytes).
///
/// # Safety
///
/// - `view` must be non-null, aligned, and point to a valid [`OkColorFrameView`].
/// - `out_rgba` must be non-null, writable for `out_bytes` bytes, and must not overlap
///   `view->data_ptr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ok_color_view_to_rgba8(
    view: *const OkColorFrameView,
    out_rgba: *mut u8,
    out_bytes: usize,
) -> OkStatus {
    ffi_status(|| {
        let _ = checked_byte_range(view, 1, "view")?;
        let dst_range = checked_byte_range(out_rgba, out_bytes, "out_rgba")?;
        // SAFETY: Valid non-null, aligned, non-wrapping `view` copied by value before mut borrow.
        let v = unsafe { *view };
        let px = view_to_color_pixels_disjoint(&v, dst_range, "ok_color_view_to_rgba8")?;
        // SAFETY: `out_rgba` checked non-null, <= isize::MAX, non-wrapping, and disjoint from input.
        let dst = unsafe { slice::from_raw_parts_mut(out_rgba, out_bytes) };
        px.write_rgba_into(dst).map_err(|e| map_error(&e))
    })
}

/// Convert `OkColorFrameView` into a caller-supplied `RGB24` buffer (`out_bytes` bytes).
///
/// # Safety
///
/// - `view` must be non-null, aligned, and point to a valid [`OkColorFrameView`].
/// - `out_rgb` must be non-null, writable for `out_bytes` bytes, and must not overlap
///   `view->data_ptr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ok_color_view_to_rgb24(
    view: *const OkColorFrameView,
    out_rgb: *mut u8,
    out_bytes: usize,
) -> OkStatus {
    ffi_status(|| {
        let _ = checked_byte_range(view, 1, "view")?;
        let dst_range = checked_byte_range(out_rgb, out_bytes, "out_rgb")?;
        // SAFETY: Valid non-null, aligned, non-wrapping `view` copied by value before mut borrow.
        let v = unsafe { *view };
        let px = view_to_color_pixels_disjoint(&v, dst_range, "ok_color_view_to_rgb24")?;
        // SAFETY: `out_rgb` checked non-null, <= isize::MAX, non-wrapping, and disjoint from input.
        let dst = unsafe { slice::from_raw_parts_mut(out_rgb, out_bytes) };
        px.write_rgb_into(dst).map_err(|e| map_error(&e))
    })
}
