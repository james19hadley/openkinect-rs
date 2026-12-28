use std::panic::{AssertUnwindSafe, catch_unwind};
use std::slice;

use openkinect::{
    ColorFormat, DepthComputeMode, DepthIntrinsics, DepthSourceOptions, FrameDimensions,
    SensorGeneration, SensorMetadata, UsbDriverBackend,
};

use crate::error::{checked_byte_range, copy_c_str, ensure_disjoint, ffi_status, map_error};
use crate::types::{
    OK_COLOR_BGRX32, OK_COLOR_RGBA8, OK_DEPTH_COMPUTE_AUTO, OK_DEPTH_COMPUTE_CPU,
    OK_DEPTH_COMPUTE_KDE, OK_DEPTH_COMPUTE_WGPU, OK_GENERATION_V1, OK_GENERATION_V2,
    OK_STRING_BUF_LEN, OK_USB_DEFAULT, OK_USB_NUSB, OK_USB_RUSB, OkDepthCompute, OkDeviceInfo,
    OkDimensions, OkGeneration, OkIntrinsics, OkMetadata, OkOptions, OkStatus, OkUsbBackend,
};

pub(crate) fn parse_generation(
    sensor_gen: OkGeneration,
) -> Result<SensorGeneration, (OkStatus, String)> {
    match sensor_gen {
        OK_GENERATION_V1 => Ok(SensorGeneration::V1),
        OK_GENERATION_V2 => Ok(SensorGeneration::V2),
        _ => Err((
            OkStatus::InvalidArgument,
            format!("invalid OkGeneration value: {sensor_gen}"),
        )),
    }
}

pub(crate) fn parse_usb_backend(
    backend: OkUsbBackend,
) -> Result<UsbDriverBackend, (OkStatus, String)> {
    match backend {
        OK_USB_DEFAULT => Ok(UsbDriverBackend::Default),
        OK_USB_RUSB => Ok(UsbDriverBackend::Rusb),
        OK_USB_NUSB => Ok(UsbDriverBackend::Nusb),
        _ => Err((
            OkStatus::InvalidArgument,
            format!("invalid OkUsbBackend value: {backend}"),
        )),
    }
}

pub(crate) fn parse_depth_compute(
    mode: OkDepthCompute,
) -> Result<DepthComputeMode, (OkStatus, String)> {
    match mode {
        OK_DEPTH_COMPUTE_CPU => Ok(DepthComputeMode::Cpu),
        OK_DEPTH_COMPUTE_WGPU => Ok(DepthComputeMode::Wgpu),
        OK_DEPTH_COMPUTE_KDE => Ok(DepthComputeMode::Kde),
        OK_DEPTH_COMPUTE_AUTO => Ok(DepthComputeMode::Auto),
        _ => Err((
            OkStatus::InvalidArgument,
            format!("invalid OkDepthCompute value: {mode}"),
        )),
    }
}

pub(crate) fn parse_v2_color_format(fmt: u8) -> Result<ColorFormat, (OkStatus, String)> {
    match u32::from(fmt) {
        0 | OK_COLOR_BGRX32 => Ok(ColorFormat::Bgrx32),
        OK_COLOR_RGBA8 => Ok(ColorFormat::Rgba8),
        _ => Err((
            OkStatus::InvalidArgument,
            format!("invalid OkOptions::v2_color_format value: {fmt}"),
        )),
    }
}

pub(crate) fn parse_options(
    opt_ptr: *const OkOptions,
) -> Result<DepthSourceOptions, (OkStatus, String)> {
    if opt_ptr.is_null() {
        return Ok(DepthSourceOptions::default());
    }
    let _ = checked_byte_range(opt_ptr, 1, "options")?;
    // SAFETY: Non-null, aligned, non-wrapping `opt_ptr` checked above; caller guarantees valid read.
    let opts = unsafe { *opt_ptr };
    Ok(DepthSourceOptions {
        usb_backend: parse_usb_backend(opts.usb_backend)?,
        depth_compute: parse_depth_compute(opts.depth_compute)?,
        enable_color: opts.enable_color != 0,
        enable_ir: opts.enable_ir != 0,
        min_depth_mm: opts.min_depth_mm,
        max_depth_mm: opts.max_depth_mm,
        enable_bilateral_filter: opts.enable_bilateral_filter != 0,
        enable_edge_aware_filter: opts.enable_edge_aware_filter != 0,
        v1_registered_depth: opts.v1_registered_depth != 0,
        v2_undistort_depth: opts.v2_undistort_depth != 0,
        v2_register_color_to_depth: opts.v2_register_color_to_depth != 0,
        v2_color_format: parse_v2_color_format(opts.v2_color_format)?,
    })
}

pub(crate) const fn generation_to_c(sensor_gen: SensorGeneration) -> OkGeneration {
    match sensor_gen {
        SensorGeneration::V1 => OK_GENERATION_V1,
        SensorGeneration::V2 => OK_GENERATION_V2,
    }
}

pub(crate) const fn intrinsics_to_c(i: DepthIntrinsics) -> OkIntrinsics {
    OkIntrinsics {
        fx: i.fx,
        fy: i.fy,
        cx: i.cx,
        cy: i.cy,
        k1: i.k1,
        k2: i.k2,
        k3: i.k3,
        p1: i.p1,
        p2: i.p2,
    }
}

pub(crate) const fn intrinsics_from_c(i: OkIntrinsics) -> DepthIntrinsics {
    DepthIntrinsics {
        fx: i.fx,
        fy: i.fy,
        cx: i.cx,
        cy: i.cy,
        k1: i.k1,
        k2: i.k2,
        k3: i.k3,
        p1: i.p1,
        p2: i.p2,
    }
}

pub(crate) fn dims_to_c(d: FrameDimensions) -> OkDimensions {
    OkDimensions {
        width: u32::try_from(d.width).unwrap_or(u32::MAX),
        height: u32::try_from(d.height).unwrap_or(u32::MAX),
    }
}

pub(crate) fn metadata_to_c(meta: &SensorMetadata) -> OkMetadata {
    let mut out = OkMetadata {
        generation: generation_to_c(meta.generation),
        depth_dimensions: dims_to_c(meta.depth_dimensions),
        color_dimensions: meta
            .color_dimensions
            .map_or_else(OkDimensions::default, dims_to_c),
        has_color: u8::from(meta.color_dimensions.is_some()),
        has_intrinsics: u8::from(meta.depth_intrinsics.is_some()),
        reserved: 0,
        intrinsics: meta
            .depth_intrinsics
            .map_or_else(OkIntrinsics::default, intrinsics_to_c),
        serial: [0; OK_STRING_BUF_LEN],
        firmware_version: [0; OK_STRING_BUF_LEN],
    };
    copy_c_str(&meta.serial, &mut out.serial);
    if let Some(fw) = &meta.firmware_version {
        copy_c_str(fw, &mut out.firmware_version);
    }
    out
}

fn build_default_options() -> OkOptions {
    let d = DepthSourceOptions::default();
    OkOptions {
        usb_backend: OK_USB_DEFAULT,
        depth_compute: OK_DEPTH_COMPUTE_CPU,
        enable_color: u8::from(d.enable_color),
        enable_ir: u8::from(d.enable_ir),
        enable_bilateral_filter: u8::from(d.enable_bilateral_filter),
        enable_edge_aware_filter: u8::from(d.enable_edge_aware_filter),
        v1_registered_depth: u8::from(d.v1_registered_depth),
        v2_undistort_depth: u8::from(d.v2_undistort_depth),
        v2_register_color_to_depth: u8::from(d.v2_register_color_to_depth),
        v2_color_format: 0,
        min_depth_mm: d.min_depth_mm,
        max_depth_mm: d.max_depth_mm,
    }
}

/// Returns default `OkOptions` (`Cpu`, `500..4500 mm`, color & IR enabled).
#[unsafe(no_mangle)]
pub extern "C" fn ok_options_default() -> OkOptions {
    catch_unwind(AssertUnwindSafe(build_default_options)).unwrap_or(OkOptions {
        usb_backend: OK_USB_DEFAULT,
        depth_compute: OK_DEPTH_COMPUTE_CPU,
        enable_color: 1,
        enable_ir: 1,
        enable_bilateral_filter: 1,
        enable_edge_aware_filter: 1,
        v1_registered_depth: 0,
        v2_undistort_depth: 0,
        v2_register_color_to_depth: 0,
        v2_color_format: 0,
        min_depth_mm: 500.0,
        max_depth_mm: 4500.0,
    })
}

/// Returns nanoseconds elapsed since the shared `openkinect` monotonic clock epoch.
#[unsafe(no_mangle)]
pub extern "C" fn ok_host_monotonic_ns() -> u64 {
    catch_unwind(AssertUnwindSafe(openkinect::host_monotonic_ns)).unwrap_or(0)
}

/// Enumerate connected Kinect USB devices into `out_devices[..max_devices]` and store total count
/// in `*out_count`.
///
/// # Safety
///
/// - `out_count` must be non-null, properly aligned, and writable for one `usize`.
/// - When `max_devices > 0`, `out_devices` must be non-null, aligned, and writable for
///   `max_devices` [`OkDeviceInfo`] elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ok_discover_devices(
    backend: OkUsbBackend,
    out_devices: *mut OkDeviceInfo,
    max_devices: usize,
    out_count: *mut usize,
) -> OkStatus {
    ffi_status(|| {
        let count_range = checked_byte_range(out_count, 1, "out_count")?;
        if max_devices > 0 {
            let devs_range = checked_byte_range(out_devices, max_devices, "out_devices")?;
            ensure_disjoint(count_range, devs_range, "ok_discover_devices")?;
        }
        let usb = parse_usb_backend(backend)?;
        let devs = openkinect::discover_devices(usb).map_err(|e| map_error(&e))?;
        // SAFETY: `out_count` verified non-null, aligned, non-wrapping, and disjoint from `out_devices`.
        unsafe {
            *out_count = devs.len();
        }
        if max_devices > 0 {
            // SAFETY: `out_devices` verified non-null, aligned, <= isize::MAX, and disjoint from `out_count`.
            let dst = unsafe { slice::from_raw_parts_mut(out_devices, max_devices) };
            for (slot, dev) in dst.iter_mut().zip(&devs) {
                *slot = OkDeviceInfo {
                    generation: generation_to_c(dev.generation),
                    index: u32::try_from(dev.index).unwrap_or(u32::MAX),
                    vendor_id: dev.vendor_id.unwrap_or(0),
                    product_id: dev.product_id.unwrap_or(0),
                    serial: [0; OK_STRING_BUF_LEN],
                };
                copy_c_str(&dev.serial, &mut slot.serial);
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use openkinect::ColorFormat;

    use super::{ok_options_default, parse_options};
    use crate::types::{OK_COLOR_BGRX32, OK_COLOR_RAW, OK_COLOR_RGB24, OK_COLOR_RGBA8, OkStatus};

    #[test]
    fn parse_options_v2_color_format_variants() {
        let mut opts = ok_options_default();
        assert_eq!(opts.v2_color_format, 0);
        assert_eq!(
            parse_options(&raw const opts).map(|o| o.v2_color_format),
            Ok(ColorFormat::Bgrx32)
        );

        opts.v2_color_format = u8::try_from(OK_COLOR_BGRX32).unwrap_or(0);
        assert_eq!(
            parse_options(&raw const opts).map(|o| o.v2_color_format),
            Ok(ColorFormat::Bgrx32)
        );

        opts.v2_color_format = u8::try_from(OK_COLOR_RGBA8).unwrap_or(0);
        assert_eq!(
            parse_options(&raw const opts).map(|o| o.v2_color_format),
            Ok(ColorFormat::Rgba8)
        );

        for invalid in [
            u8::try_from(OK_COLOR_RGB24).unwrap_or(1),
            u8::try_from(OK_COLOR_RAW).unwrap_or(3),
            99,
        ] {
            opts.v2_color_format = invalid;
            assert_eq!(
                parse_options(&raw const opts).map_err(|(s, _)| s),
                Err(OkStatus::InvalidArgument)
            );
        }
    }
}
