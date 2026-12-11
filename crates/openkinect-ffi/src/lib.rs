//! C11 and C++20 FFI bindings for `openkinect` (`Kinect v1` and `Kinect v2`).
//!
//! Exposes a zero-copy C-ABI facade matching `crates/openkinect-ffi/include/openkinect.h` and
//! an optional header-only C++20 RAII wrapper (`openkinect.hpp`).

use core::ffi::{CStr, c_char, c_void};
use core::mem::size_of;
use std::cell::{Cell, RefCell};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::slice;
use std::time::Duration;

use openkinect::{
    ColorPixels, DepthComputeMode, DepthIntrinsics, DepthPixels, DepthSource, DepthSourceOptions,
    FrameDimensions, FrameTimestamp, IrPixels, MockDepthSource, OpenKinectError, SensorGeneration,
    SensorMetadata, UsbDriverBackend,
};

/// Fixed byte length (including NUL terminator) of string buffers in C structs.
pub const OK_STRING_BUF_LEN: usize = 64;

/// C-ABI return status codes (`0` = success, negative = error).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OkStatus {
    /// Operation completed successfully.
    Ok = 0,
    /// A required pointer argument was `NULL`.
    NullPointer = -1,
    /// An option, dimension, buffer size, or numeric constant was invalid.
    InvalidArgument = -2,
    /// No matching Kinect device was attached.
    DeviceNotFound = -3,
    /// The requested sensor generation or USB/compute backend is not compiled in or supported.
    UnsupportedBackend = -4,
    /// Invalid stream lifecycle transition (e.g., `start()` while already running).
    InvalidState = -5,
    /// Calibration intrinsics contained non-finite or non-positive focal lengths.
    InvalidIntrinsics = -6,
    /// Underlying USB, firmware, or frame-processing driver error.
    Driver = -7,
    /// A Rust panic was caught at the FFI boundary.
    Panic = -99,
}

/// Kinect sensor generation (`1` = v1, `2` = v2).
pub type OkGeneration = u32;
/// Kinect v1 (`640x480` structured light).
pub const OK_GENERATION_V1: OkGeneration = 1;
/// Kinect v2 (`512x424` Time-of-Flight).
pub const OK_GENERATION_V2: OkGeneration = 2;

/// USB transport backend selector.
pub type OkUsbBackend = u32;
/// Prefer default compiled backend (`rusb` if enabled, otherwise `nusb`).
pub const OK_USB_DEFAULT: OkUsbBackend = 0;
/// Force `rusb` / `libusb` backend.
pub const OK_USB_RUSB: OkUsbBackend = 1;
/// Force pure-Rust `nusb` backend.
pub const OK_USB_NUSB: OkUsbBackend = 2;

/// Kinect v2 `ToF` depth processor backend selector.
pub type OkDepthCompute = u32;
/// Multi-threaded CPU SIMD `ToF` pipeline (up to 4.5 m).
pub const OK_DEPTH_COMPUTE_CPU: OkDepthCompute = 0;
/// GPU WGPU/Vulkan compute shader `ToF` pipeline (up to 4.5 m).
pub const OK_DEPTH_COMPUTE_WGPU: OkDepthCompute = 1;
/// Extended-range KDE multi-frequency phase unwrapping CPU pipeline (> 4.5 m).
pub const OK_DEPTH_COMPUTE_KDE: OkDepthCompute = 2;
/// Prefer `wgpu` GPU compute when available, falling back automatically to CPU.
pub const OK_DEPTH_COMPUTE_AUTO: OkDepthCompute = 3;

/// Pixel format tag inside [`OkDepthFrameView::depth_ptr`].
pub type OkDepthFormat = u32;
/// Tightly packed `uint16_t` millimeters (`0` = invalid).
pub const OK_DEPTH_MM_U16: OkDepthFormat = 1;
/// Tightly packed `float` millimeters (`0.0` / non-finite = invalid).
pub const OK_DEPTH_MM_F32: OkDepthFormat = 2;
/// Packed sensor bits without unpacking.
pub const OK_DEPTH_PACKED_U8: OkDepthFormat = 3;

/// Pixel format tag inside [`OkDepthFrameView::ir_ptr`].
pub type OkIrFormat = u32;
/// No IR buffer attached to this depth frame.
pub const OK_IR_NONE: OkIrFormat = 0;
/// Tightly packed `uint16_t` IR samples.
pub const OK_IR_U16: OkIrFormat = 1;
/// Tightly packed `float` IR samples.
pub const OK_IR_F32: OkIrFormat = 2;
/// Tightly packed `uint8_t` IR samples.
pub const OK_IR_U8: OkIrFormat = 3;

/// Pixel format tag inside [`OkColorFrameView::data_ptr`].
pub type OkColorFormat = u32;
/// Tightly packed `R, G, B` 24-bit bytes (`3 * width * height`).
pub const OK_COLOR_RGB24: OkColorFormat = 1;
/// Tightly packed `B, G, R, X` 32-bit bytes (`4 * width * height`).
pub const OK_COLOR_BGRX32: OkColorFormat = 2;
/// Raw unconverted sensor bytes.
pub const OK_COLOR_RAW: OkColorFormat = 3;

/// Frame dimensions in pixels.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OkDimensions {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
}

/// Pinhole + Brown-Conrady distortion camera intrinsics.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct OkIntrinsics {
    /// Horizontal focal length in pixels.
    pub fx: f32,
    /// Vertical focal length in pixels.
    pub fy: f32,
    /// Principal point X coordinate in pixels.
    pub cx: f32,
    /// Principal point Y coordinate in pixels.
    pub cy: f32,
    /// Radial distortion coefficient `k1`.
    pub k1: f32,
    /// Radial distortion coefficient `k2`.
    pub k2: f32,
    /// Radial distortion coefficient `k3`.
    pub k3: f32,
    /// Tangential distortion coefficient `p1`.
    pub p1: f32,
    /// Tangential distortion coefficient `p2`.
    pub p2: f32,
}

/// Runtime options passed when opening a live sensor (`ok_options_default()`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OkOptions {
    /// USB driver backend (`OK_USB_*`).
    pub usb_backend: OkUsbBackend,
    /// Kinect v2 `ToF` compute backend (`OK_DEPTH_COMPUTE_*`).
    pub depth_compute: OkDepthCompute,
    /// Non-zero to enable color stream.
    pub enable_color: u8,
    /// Non-zero to enable IR stream (Kinect v2).
    pub enable_ir: u8,
    /// Non-zero to enable stage-2 bilateral `ToF` filter.
    pub enable_bilateral_filter: u8,
    /// Non-zero to enable stage-2 edge-aware `ToF` filter.
    pub enable_edge_aware_filter: u8,
    /// Non-zero to request Kinect v1 RGB-registered millimeter depth.
    pub v1_registered_depth: u8,
    /// Non-zero to undistort Kinect v2 depth frames (`Registration::undistort_depth`).
    pub v2_undistort_depth: u8,
    /// Non-zero to register Kinect v2 color to depth (`Registration::apply`).
    pub v2_register_color_to_depth: u8,
    /// Reserved alignment padding (must be `0`).
    pub reserved: u8,
    /// Minimum valid depth threshold in millimeters.
    pub min_depth_mm: f32,
    /// Maximum valid depth threshold in millimeters.
    pub max_depth_mm: f32,
}

/// Discovered USB Kinect device entry populated by [`ok_discover_devices`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OkDeviceInfo {
    /// Hardware generation (`OK_GENERATION_V1` / `OK_GENERATION_V2`).
    pub generation: OkGeneration,
    /// Per-generation enumeration index.
    pub index: u32,
    /// USB Vendor ID (`0x045E`), or `0` if unavailable.
    pub vendor_id: u16,
    /// USB Product ID, or `0` if unavailable.
    pub product_id: u16,
    /// NUL-terminated USB serial string (truncated to `63` bytes if longer).
    pub serial: [c_char; OK_STRING_BUF_LEN],
}

/// Device and calibration metadata populated by [`ok_source_metadata`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OkMetadata {
    /// Hardware generation (`OK_GENERATION_V1` / `OK_GENERATION_V2`).
    pub generation: OkGeneration,
    /// Native depth resolution in pixels.
    pub depth_dimensions: OkDimensions,
    /// Native color resolution in pixels (valid when `has_color != 0`).
    pub color_dimensions: OkDimensions,
    /// Non-zero when color streaming is enabled.
    pub has_color: u8,
    /// Non-zero when `intrinsics` contains valid calibrated parameters.
    pub has_intrinsics: u8,
    /// Reserved padding bytes.
    pub reserved: u16,
    /// Depth/IR camera intrinsics.
    pub intrinsics: OkIntrinsics,
    /// NUL-terminated serial string.
    pub serial: [c_char; OK_STRING_BUF_LEN],
    /// NUL-terminated firmware version string (empty if unavailable).
    pub firmware_version: [c_char; OK_STRING_BUF_LEN],
}

/// Borrowed zero-copy view over one depth (+ optional IR) frame delivered to [`OkDepthCallback`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct OkDepthFrameView {
    /// Depth sample format (`OK_DEPTH_*`).
    pub depth_format: OkDepthFormat,
    /// Attached IR format (`OK_IR_*`).
    pub ir_format: OkIrFormat,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Sensor hardware timestamp ticks.
    pub device_ticks: u64,
    /// Host monotonic timestamp in nanoseconds (valid when `has_monotonic_ns != 0`).
    pub monotonic_ns: u64,
    /// Stream sequence number (valid when `has_sequence != 0`).
    pub sequence: u32,
    /// Non-zero when `monotonic_ns` is populated.
    pub has_monotonic_ns: u8,
    /// Non-zero when `sequence` is populated.
    pub has_sequence: u8,
    /// Reserved padding bytes.
    pub reserved: u16,
    /// Pointer to depth elements (`depth_len` elements of `u16`, `f32`, or `u8`).
    pub depth_ptr: *const c_void,
    /// Number of depth elements in `depth_ptr`.
    pub depth_len: usize,
    /// Pointer to IR elements (`NULL` when `ir_format == OK_IR_NONE`).
    pub ir_ptr: *const c_void,
    /// Number of IR elements in `ir_ptr` (`0` when `ir_format == OK_IR_NONE`).
    pub ir_len: usize,
}

/// Borrowed zero-copy view over one color frame delivered to [`OkColorCallback`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct OkColorFrameView {
    /// Color pixel layout (`OK_COLOR_*`).
    pub format: OkColorFormat,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Sensor hardware timestamp ticks.
    pub device_ticks: u64,
    /// Host monotonic timestamp in nanoseconds (valid when `has_monotonic_ns != 0`).
    pub monotonic_ns: u64,
    /// Stream sequence number (valid when `has_sequence != 0`).
    pub sequence: u32,
    /// Non-zero when `monotonic_ns` is populated.
    pub has_monotonic_ns: u8,
    /// Non-zero when `sequence` is populated.
    pub has_sequence: u8,
    /// Reserved padding bytes.
    pub reserved: u16,
    /// Pointer to tightly packed color bytes (`data_len` bytes).
    pub data_ptr: *const u8,
    /// Number of bytes at `data_ptr`.
    pub data_len: usize,
}

/// Callback invoked synchronously or on driver worker threads with a borrowed depth frame.
pub type OkDepthCallback =
    Option<unsafe extern "C" fn(frame: *const OkDepthFrameView, user_data: *mut c_void)>;

/// Callback invoked synchronously or on driver worker threads with a borrowed color frame.
pub type OkColorCallback =
    Option<unsafe extern "C" fn(frame: *const OkColorFrameView, user_data: *mut c_void)>;

enum InnerSource {
    Dyn(Box<dyn DepthSource>),
    Mock(Box<MockDepthSource>),
}

impl InnerSource {
    fn as_source(&self) -> &dyn DepthSource {
        match self {
            Self::Dyn(src) => src.as_ref(),
            Self::Mock(src) => src.as_ref(),
        }
    }

    fn as_source_mut(&mut self) -> &mut dyn DepthSource {
        match self {
            Self::Dyn(src) => src.as_mut(),
            Self::Mock(src) => src.as_mut(),
        }
    }
}

/// Opaque C handle owning an open hardware or mock [`DepthSource`].
pub struct OkSource {
    inner: InnerSource,
}

#[derive(Clone, Copy)]
struct SendDepthCb(
    unsafe extern "C" fn(*const OkDepthFrameView, *mut c_void),
    *mut c_void,
);
// SAFETY: `ok_source_set_depth_callback` contract requires the caller's callback and context
// pointer to remain valid and thread-safe while registered (frame delivery per stream is serialized).
unsafe impl Send for SendDepthCb {}

#[derive(Clone, Copy)]
struct SendColorCb(
    unsafe extern "C" fn(*const OkColorFrameView, *mut c_void),
    *mut c_void,
);
// SAFETY: Same thread-safety contract as `SendDepthCb`.
unsafe impl Send for SendColorCb {}

thread_local! {
    static HAS_LAST_ERROR: Cell<bool> = const { Cell::new(false) };
    static LAST_ERROR: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn set_last_error(msg: &str) {
    let _ = LAST_ERROR.try_with(|cell| {
        if let Ok(mut buf) = cell.try_borrow_mut() {
            buf.clear();
            buf.reserve(msg.len() + 1);
            for &b in msg.as_bytes() {
                buf.push(if b == 0 { b'?' } else { b });
            }
            buf.push(0);
            let _ = HAS_LAST_ERROR.try_with(|flag| flag.set(true));
        }
    });
}

fn clear_last_error() {
    let has_err = HAS_LAST_ERROR.try_with(Cell::get).unwrap_or(false);
    if !has_err {
        return;
    }
    let _ = HAS_LAST_ERROR.try_with(|flag| flag.set(false));
    let _ = LAST_ERROR.try_with(|cell| {
        if let Ok(mut buf) = cell.try_borrow_mut() {
            buf.clear();
        }
    });
}

fn ffi_status(f: impl FnOnce() -> Result<(), (OkStatus, String)>) -> OkStatus {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => {
            clear_last_error();
            OkStatus::Ok
        }
        Ok(Err((status, msg))) => {
            set_last_error(&msg);
            status
        }
        Err(_) => {
            set_last_error("Rust panic crossed openkinect-ffi boundary");
            OkStatus::Panic
        }
    }
}

fn map_error(err: &OpenKinectError) -> (OkStatus, String) {
    let status = match err {
        #[cfg(feature = "v1")]
        OpenKinectError::V1(_) => OkStatus::Driver,
        #[cfg(feature = "v2")]
        OpenKinectError::V2(_) => OkStatus::Driver,
        OpenKinectError::InvalidBufferLength { .. } | OpenKinectError::InvalidOption(_) => {
            OkStatus::InvalidArgument
        }
        OpenKinectError::InvalidIntrinsics { .. } => OkStatus::InvalidIntrinsics,
        OpenKinectError::DeviceNotFound(_) => OkStatus::DeviceNotFound,
        OpenKinectError::UnsupportedBackend(_) => OkStatus::UnsupportedBackend,
        OpenKinectError::InvalidState(_) => OkStatus::InvalidState,
    };
    (status, err.to_string())
}

fn copy_c_str<const N: usize>(src: &str, dst: &mut [c_char; N]) {
    dst.fill(0);
    let max_bytes = N.saturating_sub(1);
    for (slot, &byte) in dst.iter_mut().take(max_bytes).zip(src.as_bytes()) {
        *slot = (if byte == 0 { b'?' } else { byte }).cast_signed();
    }
}

fn parse_generation(sensor_gen: OkGeneration) -> Result<SensorGeneration, (OkStatus, String)> {
    match sensor_gen {
        OK_GENERATION_V1 => Ok(SensorGeneration::V1),
        OK_GENERATION_V2 => Ok(SensorGeneration::V2),
        _ => Err((
            OkStatus::InvalidArgument,
            format!("invalid OkGeneration value: {sensor_gen}"),
        )),
    }
}

fn parse_usb_backend(backend: OkUsbBackend) -> Result<UsbDriverBackend, (OkStatus, String)> {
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

fn parse_depth_compute(mode: OkDepthCompute) -> Result<DepthComputeMode, (OkStatus, String)> {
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

#[derive(Clone, Copy)]
struct ByteRange {
    start: usize,
    end: usize,
}

impl ByteRange {
    const fn overlaps(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }
}

fn ensure_aligned<T>(ptr: *const T, label: &str) -> Result<(), (OkStatus, String)> {
    if !ptr.is_aligned() {
        return Err((
            OkStatus::InvalidArgument,
            format!("{label} pointer is misaligned"),
        ));
    }
    Ok(())
}

fn checked_byte_range<T>(
    ptr: *const T,
    len: usize,
    label: &str,
) -> Result<ByteRange, (OkStatus, String)> {
    if ptr.is_null() {
        return Err((
            OkStatus::NullPointer,
            format!("{label} pointer must not be NULL"),
        ));
    }
    ensure_aligned(ptr, label)?;
    let byte_len = len.checked_mul(size_of::<T>()).ok_or_else(|| {
        (
            OkStatus::InvalidArgument,
            format!("{label} length overflow"),
        )
    })?;
    if byte_len > isize::MAX as usize {
        return Err((
            OkStatus::InvalidArgument,
            format!("{label} byte length exceeds isize::MAX"),
        ));
    }
    let start = ptr.addr();
    let end = start.checked_add(byte_len).ok_or_else(|| {
        (
            OkStatus::InvalidArgument,
            format!("{label} pointer range wraps address space"),
        )
    })?;
    Ok(ByteRange { start, end })
}

fn ensure_disjoint(src: ByteRange, dst: ByteRange, label: &str) -> Result<(), (OkStatus, String)> {
    if src.overlaps(dst) {
        return Err((
            OkStatus::InvalidArgument,
            format!("{label} input and output buffers must not overlap"),
        ));
    }
    Ok(())
}

fn prepare_out_source(out_source: *mut *mut OkSource) -> Result<(), (OkStatus, String)> {
    let _ = checked_byte_range(out_source, 1, "out_source")?;
    // SAFETY: `out_source` checked non-null, aligned, and non-wrapping for one pointer write.
    unsafe {
        *out_source = ptr::null_mut();
    }
    Ok(())
}

fn parse_options(opt_ptr: *const OkOptions) -> Result<DepthSourceOptions, (OkStatus, String)> {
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
    })
}

fn parse_optional_c_str<'a>(
    ptr: *const c_char,
    label: &str,
) -> Result<Option<&'a str>, (OkStatus, String)> {
    if ptr.is_null() {
        return Ok(None);
    }
    // SAFETY: Caller guarantees NUL-terminated C string when pointer is non-NULL.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    let text = cstr.to_str().map_err(|_| {
        (
            OkStatus::InvalidArgument,
            format!("{label} is not valid UTF-8"),
        )
    })?;
    Ok(Some(text))
}

const fn generation_to_c(sensor_gen: SensorGeneration) -> OkGeneration {
    match sensor_gen {
        SensorGeneration::V1 => OK_GENERATION_V1,
        SensorGeneration::V2 => OK_GENERATION_V2,
    }
}

const fn intrinsics_to_c(i: DepthIntrinsics) -> OkIntrinsics {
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

const fn intrinsics_from_c(i: OkIntrinsics) -> DepthIntrinsics {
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

fn dims_to_c(d: FrameDimensions) -> OkDimensions {
    OkDimensions {
        width: u32::try_from(d.width).unwrap_or(u32::MAX),
        height: u32::try_from(d.height).unwrap_or(u32::MAX),
    }
}

fn metadata_to_c(meta: &SensorMetadata) -> OkMetadata {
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

fn write_out_source(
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

fn source_ref<'a>(ptr: *const OkSource) -> Result<&'a OkSource, (OkStatus, String)> {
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

fn source_mut<'a>(ptr: *mut OkSource) -> Result<&'a mut OkSource, (OkStatus, String)> {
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

/// Returns the thread-local error message from the most recent failed `ok_*` call,
/// or `""` if no error occurred.
#[unsafe(no_mangle)]
pub extern "C" fn ok_last_error() -> *const c_char {
    catch_unwind(AssertUnwindSafe(|| {
        LAST_ERROR
            .try_with(|cell| {
                if let Ok(buf) = cell.try_borrow()
                    && !buf.is_empty()
                    && buf.last() == Some(&0)
                {
                    return buf.as_ptr().cast::<c_char>();
                }
                c"".as_ptr()
            })
            .unwrap_or(c"".as_ptr())
    }))
    .unwrap_or(c"".as_ptr())
}

/// Clears the thread-local error message on the current thread.
#[unsafe(no_mangle)]
pub extern "C" fn ok_clear_error() {
    let _ = catch_unwind(AssertUnwindSafe(clear_last_error));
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
        reserved: 0,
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
        reserved: 0,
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
        OK_COLOR_BGRX32 => 4_usize,
        OK_COLOR_RAW => {
            return Err((
                OkStatus::UnsupportedBackend,
                "mock color frames require OK_COLOR_RGB24 or OK_COLOR_BGRX32".into(),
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

/// Pump driver events (`timeout_ms < 0` => non-blocking `None`, `>= 0` => milliseconds timeout).
///
/// # Safety
///
/// - `source` must be a valid non-null [`OkSource`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ok_source_poll_events(source: *mut OkSource, timeout_ms: i32) -> OkStatus {
    ffi_status(|| {
        let src = source_mut(source)?;
        let timeout = u64::try_from(timeout_ms).ok().map(Duration::from_millis);
        src.inner
            .as_source_mut()
            .poll_events(timeout)
            .map_err(|e| map_error(&e))
    })
}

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
