use core::ffi::{c_char, c_void};

use openkinect::{DepthSource, MockDepthSource};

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
/// Tightly packed `R, G, B, A` 32-bit bytes (`4 * width * height`).
pub const OK_COLOR_RGBA8: OkColorFormat = 4;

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
    /// Preferred Kinect v2 color output format (`0` or [`OK_COLOR_BGRX32`] = `BGRX32`,
    /// [`OK_COLOR_RGBA8`] = `RGBA8`; other values return [`OkStatus::InvalidArgument`]).
    /// Ignored by Kinect v1.
    pub v2_color_format: u8,
    /// Minimum valid depth threshold in millimeters.
    pub min_depth_mm: f32,
    /// Maximum valid depth threshold in millimeters.
    pub max_depth_mm: f32,
}

/// Discovered USB Kinect device entry populated by [`ok_discover_devices`](crate::ok_discover_devices).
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

/// Device and calibration metadata populated by [`ok_source_metadata`](crate::ok_source_metadata).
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

pub(crate) enum InnerSource {
    Dyn(Box<dyn DepthSource>),
    Mock(Box<MockDepthSource>),
}

impl InnerSource {
    pub(crate) fn as_source(&self) -> &dyn DepthSource {
        match self {
            Self::Dyn(src) => src.as_ref(),
            Self::Mock(src) => src.as_ref(),
        }
    }

    pub(crate) fn as_source_mut(&mut self) -> &mut dyn DepthSource {
        match self {
            Self::Dyn(src) => src.as_mut(),
            Self::Mock(src) => src.as_mut(),
        }
    }
}

/// Opaque C handle owning an open hardware or mock [`DepthSource`].
pub struct OkSource {
    pub(crate) inner: InnerSource,
}

#[derive(Clone, Copy)]
pub(crate) struct SendDepthCb(
    pub(crate) unsafe extern "C" fn(*const OkDepthFrameView, *mut c_void),
    pub(crate) *mut c_void,
);
// SAFETY: `ok_source_set_depth_callback` contract requires the caller's callback and context
// pointer to remain valid and thread-safe while registered (frame delivery per stream is serialized).
unsafe impl Send for SendDepthCb {}

#[derive(Clone, Copy)]
pub(crate) struct SendColorCb(
    pub(crate) unsafe extern "C" fn(*const OkColorFrameView, *mut c_void),
    pub(crate) *mut c_void,
);
// SAFETY: Same thread-safety contract as `SendDepthCb`.
unsafe impl Send for SendColorCb {}
