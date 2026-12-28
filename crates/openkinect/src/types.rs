#![forbid(unsafe_code)]

use core::fmt;
use std::sync::OnceLock;
use std::time::Instant;

use crate::error::OpenKinectError;

static MONOTONIC_EPOCH: OnceLock<Instant> = OnceLock::new();

/// Returns nanoseconds elapsed since this process's shared monotonic clock epoch.
///
/// Both `V1KinectSource` and `V2KinectSource` stamp emitted [`DepthFrame`] and [`ColorFrame`]
/// payloads with this clock in [`FrameTimestamp::monotonic_ns`] so multi-sensor pipelines (such as
/// `Caldera` dual-sensor fusion) share a single nanosecond timebase across Kinect v1 and v2.
#[must_use]
pub fn host_monotonic_ns() -> u64 {
    let epoch = MONOTONIC_EPOCH.get_or_init(Instant::now);
    u64::try_from(epoch.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// Hardware generation of a Kinect depth sensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SensorGeneration {
    /// Kinect v1 (`OpenKinect/libfreenect` structured-light sensor, `640x480` depth).
    V1,
    /// Kinect v2 (`OpenKinect/libfreenect2` Time-of-Flight sensor, `512x424` depth).
    V2,
}

impl SensorGeneration {
    /// Short lowercase identifier matching `Caldera` clip metadata (`"kinectv1"` / `"kinectv2"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::V1 => "kinectv1",
            Self::V2 => "kinectv2",
        }
    }

    /// Default depth frame dimensions for this sensor generation.
    #[must_use]
    pub const fn default_depth_dimensions(self) -> FrameDimensions {
        match self {
            Self::V1 => FrameDimensions {
                width: 640,
                height: 480,
            },
            Self::V2 => FrameDimensions {
                width: 512,
                height: 424,
            },
        }
    }

    /// Default color frame dimensions for this sensor generation.
    #[must_use]
    pub const fn default_color_dimensions(self) -> FrameDimensions {
        match self {
            Self::V1 => FrameDimensions {
                width: 640,
                height: 480,
            },
            Self::V2 => FrameDimensions {
                width: 1920,
                height: 1080,
            },
        }
    }
}

impl fmt::Display for SensorGeneration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// USB transport backend selection exposed across Kinect v1 and v2.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum UsbDriverBackend {
    /// Prefer crate default (`rusb` if enabled, otherwise `nusb`).
    #[default]
    Default,
    /// Force `rusb` / `libusb` backend (requires `--features rusb`).
    Rusb,
    /// Force pure-Rust `nusb` backend (requires `--features nusb`).
    Nusb,
}

impl UsbDriverBackend {
    /// Validate that this USB backend is enabled in the current build's feature set.
    ///
    /// # Errors
    ///
    /// Returns [`OpenKinectError::UnsupportedBackend`] if neither `rusb` nor `nusb` is enabled
    /// (for [`Self::Default`]), or if the specifically requested backend feature is disabled.
    pub fn validate_available(self) -> Result<(), OpenKinectError> {
        match self {
            Self::Default => {
                if cfg!(any(feature = "rusb", feature = "nusb")) {
                    Ok(())
                } else {
                    Err(OpenKinectError::UnsupportedBackend(
                        "USB transport requires `rusb` or `nusb` feature".into(),
                    ))
                }
            }
            Self::Rusb => {
                if cfg!(feature = "rusb") {
                    Ok(())
                } else {
                    Err(OpenKinectError::UnsupportedBackend(
                        "UsbDriverBackend::Rusb requires `rusb` feature".into(),
                    ))
                }
            }
            Self::Nusb => {
                if cfg!(feature = "nusb") {
                    Ok(())
                } else {
                    Err(OpenKinectError::UnsupportedBackend(
                        "UsbDriverBackend::Nusb requires `nusb` feature".into(),
                    ))
                }
            }
        }
    }
}

#[cfg(all(
    any(feature = "v1", feature = "v2"),
    any(feature = "rusb", feature = "nusb")
))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResolvedUsbDriver {
    Default,
    #[cfg(feature = "rusb")]
    Rusb,
    #[cfg(feature = "nusb")]
    Nusb,
}

#[cfg(all(
    any(feature = "v1", feature = "v2"),
    any(feature = "rusb", feature = "nusb")
))]
impl UsbDriverBackend {
    #[cfg_attr(
        all(feature = "rusb", feature = "nusb"),
        allow(clippy::unnecessary_wraps)
    )]
    pub(crate) fn resolve(self) -> Result<ResolvedUsbDriver, OpenKinectError> {
        match self {
            Self::Default => Ok(ResolvedUsbDriver::Default),
            Self::Rusb => {
                #[cfg(feature = "rusb")]
                {
                    Ok(ResolvedUsbDriver::Rusb)
                }
                #[cfg(not(feature = "rusb"))]
                {
                    Err(OpenKinectError::UnsupportedBackend(
                        "UsbDriverBackend::Rusb requires `rusb` feature".into(),
                    ))
                }
            }
            Self::Nusb => {
                #[cfg(feature = "nusb")]
                {
                    Ok(ResolvedUsbDriver::Nusb)
                }
                #[cfg(not(feature = "nusb"))]
                {
                    Err(OpenKinectError::UnsupportedBackend(
                        "UsbDriverBackend::Nusb requires `nusb` feature".into(),
                    ))
                }
            }
        }
    }
}

/// Depth computation backend selection for Kinect v2 Time-of-Flight processing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DepthComputeMode {
    /// SIMD CPU Time-of-Flight processing (always available).
    #[default]
    Cpu,
    /// Extended-range (`> 4.5 m`) CPU Kernel Density Estimation phase unwrapping.
    Kde,
    /// `wgpu` WGSL GPU compute processing (requires `--features wgpu`; Kinect v1 ignores this).
    Wgpu,
    /// Prefer `wgpu` GPU compute when compiled with `--features wgpu` and a compatible GPU adapter
    /// is available, automatically falling back to [`Self::Cpu`] otherwise.
    Auto,
}

/// Preferred decoded color pixel layout for Kinect v2 color streams.
///
/// Kinect v1 always emits native `RGB24` ([`ColorPixels::Rgb24`]) and ignores this setting.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ColorFormat {
    /// Packed 32-bit `B, G, R, X` bytes (default, matching `libfreenect2` `BGRX`).
    #[default]
    Bgrx32,
    /// Packed 32-bit `R, G, B, 0xFF` bytes (`wgpu::TextureFormat::Rgba8Unorm`-native).
    ///
    /// On the pure-Rust `zune-jpeg` backend this eliminates the `8.29 MiB` `RGBA -> BGRA`
    /// swizzle pass per frame; when `v2_register_color_to_depth` is enabled, registered
    /// `512x424` color frames are also emitted directly as [`ColorPixels::Rgba8`] with zero
    /// swizzle.
    Rgba8,
}

/// Configuration options when opening a [`DepthSource`](crate::DepthSource).
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct DepthSourceOptions {
    /// USB transport backend (`Default`, `Rusb`, or `Nusb`).
    pub usb_backend: UsbDriverBackend,
    /// Kinect v2 `ToF` computation backend (`Cpu`, `Wgpu`, or `Auto`).
    pub depth_compute: DepthComputeMode,
    /// Enable RGB color stream alongside depth (`false` disables color stream startup).
    pub enable_color: bool,
    /// Enable IR frame attachment when supported by the backend (`v2` attaches `512x424` IR `f32`).
    pub enable_ir: bool,
    /// Minimum Kinect v2 `ToF` depth cutoff in millimeters (`default: 500.0`).
    pub min_depth_mm: f32,
    /// Maximum Kinect v2 `ToF` depth cutoff in millimeters (`default: 4500.0`).
    pub max_depth_mm: f32,
    /// Enable Kinect v2 stage-1 bilateral `ToF` filter (`default: true`).
    pub enable_bilateral_filter: bool,
    /// Enable Kinect v2 stage-2 edge-aware `ToF` filter (`default: true`).
    pub enable_edge_aware_filter: bool,
    /// Request Kinect v1 RGB-registered millimeter depth (`DepthFormat::Registered`) instead of
    /// unaligned `DepthFormat::Mm` (`default: false`).
    pub v1_registered_depth: bool,
    /// Undistort Kinect v2 `512x424` depth frames via `freenect2::Registration::undistort_depth`
    /// using pre-allocated buffers (`default: false`).
    pub v2_undistort_depth: bool,
    /// Enable decoupled Kinect v2 depth-to-color registration via `freenect2::Registration::apply`
    /// (`default: false`).
    ///
    /// When `true`, `V2KinectSource` pairs the latest `1920x1080` RGB frame non-blockingly with
    /// each 30 FPS depth frame, emitting undistorted `512x424` depth and `512x424` depth-aligned
    /// color in [`Self::v2_color_format`] (falling back to depth undistortion until the first
    /// color frame arrives).
    pub v2_register_color_to_depth: bool,
    /// Preferred decoded color pixel layout for Kinect v2 (`default: ColorFormat::Bgrx32`).
    ///
    /// Set to [`ColorFormat::Rgba8`] to decode Kinect v2 frames directly into `[R, G, B, 0xFF]`
    /// ([`ColorPixels::Rgba8`]) without an `8.29 MiB` `RGBA -> BGRA` swizzle pass on the
    /// pure-Rust `zune-jpeg` backend (both raw `1920x1080` and depth-registered `512x424`).
    /// Ignored by Kinect v1.
    pub v2_color_format: ColorFormat,
}

impl DepthSourceOptions {
    /// Validate depth range bounds and cross-option constraints.
    ///
    /// # Errors
    ///
    /// Returns [`OpenKinectError::InvalidOption`] if `min_depth_mm` or `max_depth_mm` is
    /// non-finite, non-positive, or `min_depth_mm >= max_depth_mm`, or if
    /// `v2_register_color_to_depth` is enabled while `enable_color` is `false`.
    pub fn validate(&self) -> Result<(), OpenKinectError> {
        if !self.min_depth_mm.is_finite() || self.min_depth_mm <= 0.0 {
            return Err(OpenKinectError::InvalidOption(
                "min_depth_mm must be finite and positive",
            ));
        }
        if !self.max_depth_mm.is_finite() || self.max_depth_mm <= 0.0 {
            return Err(OpenKinectError::InvalidOption(
                "max_depth_mm must be finite and positive",
            ));
        }
        if self.min_depth_mm >= self.max_depth_mm {
            return Err(OpenKinectError::InvalidOption(
                "min_depth_mm must be strictly less than max_depth_mm",
            ));
        }
        if self.v2_register_color_to_depth && !self.enable_color {
            return Err(OpenKinectError::InvalidOption(
                "v2_register_color_to_depth requires enable_color = true",
            ));
        }
        Ok(())
    }
}

impl Default for DepthSourceOptions {
    fn default() -> Self {
        Self {
            usb_backend: UsbDriverBackend::Default,
            depth_compute: DepthComputeMode::Cpu,
            enable_color: true,
            enable_ir: true,
            min_depth_mm: 500.0,
            max_depth_mm: 4500.0,
            enable_bilateral_filter: true,
            enable_edge_aware_filter: true,
            v1_registered_depth: false,
            v2_undistort_depth: false,
            v2_register_color_to_depth: false,
            v2_color_format: ColorFormat::Bgrx32,
        }
    }
}

/// Width and height of a sensor image frame in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FrameDimensions {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
}

impl FrameDimensions {
    /// Construct frame dimensions `(width, height)`.
    #[must_use]
    pub const fn new(width: usize, height: usize) -> Self {
        Self { width, height }
    }

    /// Total number of pixels (`width * height`), returning `None` on overflow.
    #[must_use]
    pub const fn pixel_count(self) -> Option<usize> {
        self.width.checked_mul(self.height)
    }
}

/// Unified per-frame timestamp metadata across Kinect generations and offline fixtures.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FrameTimestamp {
    /// Sensor-reported hardware clock tick (`u32` extended to `u64`).
    pub device_ticks: u64,
    /// Optional host monotonic capture timestamp in nanoseconds (e.g., from `KINT` `.cdump`).
    pub monotonic_ns: Option<u64>,
    /// Optional driver sequence counter (populated by Kinect v2 and synthetic streams).
    pub sequence: Option<u32>,
}

/// Unified pinhole + Brown-Conrady distortion intrinsics for depth/IR projection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DepthIntrinsics {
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

impl DepthIntrinsics {
    /// Validate that focal lengths and distortion coefficients are finite and non-zero.
    ///
    /// # Errors
    ///
    /// Returns [`OpenKinectError::InvalidIntrinsics`] when any field is non-finite or focal lengths
    /// are not strictly positive.
    pub fn validate(&self) -> Result<(), OpenKinectError> {
        let vals = [
            self.fx, self.fy, self.cx, self.cy, self.k1, self.k2, self.k3, self.p1, self.p2,
        ];
        if vals.iter().any(|v| !v.is_finite()) {
            return Err(OpenKinectError::InvalidIntrinsics {
                reason: "intrinsics contain NaN or infinity",
            });
        }
        if self.fx <= 0.0 || self.fy <= 0.0 {
            return Err(OpenKinectError::InvalidIntrinsics {
                reason: "focal lengths fx and fy must be positive",
            });
        }
        Ok(())
    }

    /// Derive effective pinhole intrinsics from Kinect v1 `ZeroPlaneInfo` calibration:
    /// `fx = fy = reference_distance / (2.0 * reference_pixel_size)`, `cx = 320.0`, `cy = 240.0`.
    ///
    /// # Errors
    ///
    /// Returns [`OpenKinectError::InvalidIntrinsics`] if `reference_distance` or
    /// `reference_pixel_size` is non-finite or non-positive.
    #[cfg(feature = "v1")]
    pub fn from_v1_zero_plane(info: &freenect::ZeroPlaneInfo) -> Result<Self, OpenKinectError> {
        let dist = f64::from(info.reference_distance);
        let px = f64::from(info.reference_pixel_size);
        if !dist.is_finite() || !px.is_finite() || dist <= 0.0 || px <= 0.0 {
            return Err(OpenKinectError::InvalidIntrinsics {
                reason: "ZeroPlaneInfo reference distance and pixel size must be positive",
            });
        }
        #[allow(clippy::cast_possible_truncation)]
        let focal = (dist / (2.0 * px)) as f32;
        let out = Self {
            fx: focal,
            fy: focal,
            cx: 320.0,
            cy: 240.0,
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
        };
        out.validate()?;
        Ok(out)
    }

    /// Convert Kinect v2 [`freenect2::IrCameraParams`] into [`DepthIntrinsics`].
    ///
    /// # Errors
    ///
    /// Returns [`OpenKinectError::InvalidIntrinsics`] if focal lengths are non-positive or fields
    /// are non-finite.
    #[cfg(feature = "v2")]
    pub fn from_v2_ir(params: &freenect2::IrCameraParams) -> Result<Self, OpenKinectError> {
        let out = Self {
            fx: params.fx,
            fy: params.fy,
            cx: params.cx,
            cy: params.cy,
            k1: params.k1,
            k2: params.k2,
            k3: params.k3,
            p1: params.p1,
            p2: params.p2,
        };
        out.validate()?;
        Ok(out)
    }

    /// Project a depth sample `(x, y, depth_mm)` into pinhole camera space `[X, Y, Z]` in mm.
    #[must_use]
    pub fn project_pixel_to_3d(&self, x: f32, y: f32, depth_mm: f32) -> [f32; 3] {
        if !(depth_mm > 0.0 && depth_mm.is_finite()) {
            return [0.0, 0.0, 0.0];
        }
        [
            (x - self.cx) * depth_mm / self.fx,
            (y - self.cy) * depth_mm / self.fy,
            depth_mm,
        ]
    }

    /// Batch-project a depth frame `(dimensions.width x dimensions.height)` into tightly packed
    /// interleaved `[X, Y, Z]` camera-space coordinates (in millimeters) in `dst_xyz` with zero
    /// heap allocations.
    ///
    /// Invalid depth samples (`0` for `u16`, or non-positive / non-finite for `f32`) produce
    /// `[0.0, 0.0, 0.0]`.
    ///
    /// # Errors
    ///
    /// Returns [`OpenKinectError::InvalidIntrinsics`] if intrinsics are invalid,
    /// [`OpenKinectError::UnsupportedBackend`] on [`DepthPixels::PackedU8`],
    /// [`OpenKinectError::InvalidOption`] if `dimensions` overflow or exceed exact `f32`
    /// coordinate precision (`16_777_216`), or [`OpenKinectError::InvalidBufferLength`] if
    /// `depth.len()` or `dst_xyz.len()` does not match `dimensions`.
    pub fn project_depth_to_xyz_into(
        &self,
        dimensions: FrameDimensions,
        depth: DepthPixels<'_>,
        dst_xyz: &mut [f32],
    ) -> Result<(), OpenKinectError> {
        self.validate()?;
        let pixels = dimensions
            .pixel_count()
            .ok_or(OpenKinectError::InvalidOption(
                "frame dimensions overflow pixel count",
            ))?;
        let expected_xyz = pixels.checked_mul(3).ok_or(OpenKinectError::InvalidOption(
            "frame dimensions overflow XYZ coordinate buffer length",
        ))?;
        if dimensions.width > (1 << 24) || dimensions.height > (1 << 24) {
            return Err(OpenKinectError::InvalidOption(
                "frame dimensions exceed exact f32 coordinate range",
            ));
        }

        let x_scale = 1.0_f32 / self.fx;
        let y_scale = 1.0_f32 / self.fy;
        let cx = self.cx;
        let cy = self.cy;
        let width = dimensions.width;

        match depth {
            DepthPixels::MillimetersU16(src) => {
                checked_dst_len(pixels, src.len())?;
                checked_dst_len(expected_xyz, dst_xyz.len())?;
                project_depth_rows_u16(src, dst_xyz, width, cx, cy, x_scale, y_scale);
                Ok(())
            }
            DepthPixels::MillimetersF32(src) => {
                checked_dst_len(pixels, src.len())?;
                checked_dst_len(expected_xyz, dst_xyz.len())?;
                project_depth_rows_f32(src, dst_xyz, width, cx, cy, x_scale, y_scale);
                Ok(())
            }
            DepthPixels::PackedU8(_) => Err(OpenKinectError::UnsupportedBackend(
                "cannot project packed depth bytes directly to XYZ without unpacker".into(),
            )),
        }
    }
}

/// Static + calibration metadata exposed by an opened [`DepthSource`](crate::DepthSource).
#[derive(Debug, Clone, PartialEq)]
pub struct SensorMetadata {
    /// Hardware generation (`V1` or `V2`).
    pub generation: SensorGeneration,
    /// USB descriptor or recording device serial string.
    pub serial: String,
    /// Firmware version string if reported (`Kinect v2` after stream startup).
    pub firmware_version: Option<String>,
    /// Native depth stream resolution.
    pub depth_dimensions: FrameDimensions,
    /// Native color stream resolution (`None` if color is disabled).
    pub color_dimensions: Option<FrameDimensions>,
    /// Depth/IR intrinsics (populated at open on v1 / after `start()` on v2).
    pub depth_intrinsics: Option<DepthIntrinsics>,
    /// Raw Kinect v1 `ZeroPlaneInfo` calibration (when compiled with `--features v1`).
    #[cfg(feature = "v1")]
    pub v1_zero_plane: Option<freenect::ZeroPlaneInfo>,
    /// Raw Kinect v1 `RegInfo` polynomial registration table parameters (when compiled with `--features v1`).
    #[cfg(feature = "v1")]
    pub v1_reg_info: Option<freenect::RegInfo>,
    /// Raw Kinect v1 `RegPadInfo` line padding metadata (when compiled with `--features v1`).
    #[cfg(feature = "v1")]
    pub v1_reg_pad_info: Option<freenect::RegPadInfo>,
    /// Raw Kinect v2 `IrCameraParams` depth/IR intrinsics & distortion (when compiled with `--features v2`).
    #[cfg(feature = "v2")]
    pub v2_ir_params: Option<freenect2::IrCameraParams>,
    /// Raw Kinect v2 `ColorCameraParams` registration calibration (when compiled with `--features v2`).
    #[cfg(feature = "v2")]
    pub v2_color_params: Option<freenect2::ColorCameraParams>,
}

/// Zero-copy borrowed view over depth pixels emitted by [`DepthSource`](crate::DepthSource).
#[derive(Debug, Clone, Copy)]
pub enum DepthPixels<'a> {
    /// Unaligned integer depth in millimeters (`Kinect v1` `640x480`, `KINT` `.cdump`, `0` = invalid).
    MillimetersU16(&'a [u16]),
    /// Floating-point depth in millimeters (`Kinect v2` `512x424`, `0.0` / `NaN` = invalid).
    MillimetersF32(&'a [f32]),
    /// Packed sensor bits without unpacking (when requested explicitly on v1).
    PackedU8(&'a [u8]),
}

impl<'a> DepthPixels<'a> {
    /// Borrow `u16` millimeter slice zero-copy when variant is [`Self::MillimetersU16`].
    #[must_use]
    pub const fn as_mm_u16(self) -> Option<&'a [u16]> {
        match self {
            Self::MillimetersU16(s) => Some(s),
            Self::MillimetersF32(_) | Self::PackedU8(_) => None,
        }
    }

    /// Borrow `f32` millimeter slice zero-copy when variant is [`Self::MillimetersF32`].
    #[must_use]
    pub const fn as_mm_f32(self) -> Option<&'a [f32]> {
        match self {
            Self::MillimetersF32(s) => Some(s),
            Self::MillimetersU16(_) | Self::PackedU8(_) => None,
        }
    }

    /// Borrow packed bytes zero-copy when variant is [`Self::PackedU8`].
    #[must_use]
    pub const fn as_packed_u8(self) -> Option<&'a [u8]> {
        match self {
            Self::PackedU8(s) => Some(s),
            Self::MillimetersU16(_) | Self::MillimetersF32(_) => None,
        }
    }

    /// Element count of the underlying slice (`pixels` for `U16`/`F32`, `bytes` for `PackedU8`).
    #[must_use]
    pub const fn len(self) -> usize {
        match self {
            Self::MillimetersU16(s) => s.len(),
            Self::MillimetersF32(s) => s.len(),
            Self::PackedU8(s) => s.len(),
        }
    }

    /// Returns `true` if the pixel slice is empty.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Convert/copy millimeters into a caller-supplied `u16` buffer (`0` = invalid) with zero heap
    /// allocations.
    ///
    /// # Errors
    ///
    /// Returns [`OpenKinectError::InvalidBufferLength`] if `dst.len()` mismatches or
    /// [`OpenKinectError::UnsupportedBackend`] on [`Self::PackedU8`].
    pub fn write_mm_u16_into(self, dst: &mut [u16]) -> Result<(), OpenKinectError> {
        match self {
            Self::MillimetersU16(src) => {
                checked_dst_len(src.len(), dst.len())?;
                dst.copy_from_slice(src);
                Ok(())
            }
            Self::MillimetersF32(src) => write_f32_slice_as_u16(src, dst),
            Self::PackedU8(_) => Err(OpenKinectError::UnsupportedBackend(
                "cannot convert packed depth bytes directly to u16 mm without unpacker".into(),
            )),
        }
    }

    /// Convert/copy millimeters into a caller-supplied `f32` buffer with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`OpenKinectError::InvalidBufferLength`] if `dst.len()` mismatches or
    /// [`OpenKinectError::UnsupportedBackend`] on [`Self::PackedU8`].
    pub fn write_mm_f32_into(self, dst: &mut [f32]) -> Result<(), OpenKinectError> {
        match self {
            Self::MillimetersF32(src) => {
                checked_dst_len(src.len(), dst.len())?;
                dst.copy_from_slice(src);
                Ok(())
            }
            Self::MillimetersU16(src) => {
                checked_dst_len(src.len(), dst.len())?;
                write_u16_slice_as_f32(src, dst);
                Ok(())
            }
            Self::PackedU8(_) => Err(OpenKinectError::UnsupportedBackend(
                "cannot convert packed depth bytes directly to f32 mm without unpacker".into(),
            )),
        }
    }
}

/// Zero-copy borrowed view over IR amplitude pixels.
#[derive(Debug, Clone, Copy)]
pub enum IrPixels<'a> {
    /// 16-bit integer IR samples.
    U16(&'a [u16]),
    /// 32-bit float IR samples (`Kinect v2` amplitude).
    F32(&'a [f32]),
    /// 8-bit IR samples (`Kinect v1` `Ir8Bit`).
    U8(&'a [u8]),
}

impl<'a> IrPixels<'a> {
    /// Borrow `u16` IR slice zero-copy when variant is [`Self::U16`].
    #[must_use]
    pub const fn as_u16(self) -> Option<&'a [u16]> {
        match self {
            Self::U16(s) => Some(s),
            Self::F32(_) | Self::U8(_) => None,
        }
    }

    /// Borrow `f32` IR slice zero-copy when variant is [`Self::F32`].
    #[must_use]
    pub const fn as_f32(self) -> Option<&'a [f32]> {
        match self {
            Self::F32(s) => Some(s),
            Self::U16(_) | Self::U8(_) => None,
        }
    }

    /// Borrow `u8` IR slice zero-copy when variant is [`Self::U8`].
    #[must_use]
    pub const fn as_u8(self) -> Option<&'a [u8]> {
        match self {
            Self::U8(s) => Some(s),
            Self::U16(_) | Self::F32(_) => None,
        }
    }

    /// Sample count of the IR pixel slice.
    #[must_use]
    pub const fn len(self) -> usize {
        match self {
            Self::U16(s) => s.len(),
            Self::F32(s) => s.len(),
            Self::U8(s) => s.len(),
        }
    }

    /// Returns `true` if the IR slice is empty.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Copy/convert IR samples into caller-owned `&mut [f32]` with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`OpenKinectError::InvalidBufferLength`] if `dst.len()` mismatches.
    pub fn write_f32_into(self, dst: &mut [f32]) -> Result<(), OpenKinectError> {
        checked_dst_len(self.len(), dst.len())?;
        match self {
            Self::F32(src) => dst.copy_from_slice(src),
            Self::U16(src) => write_u16_slice_as_f32(src, dst),
            Self::U8(src) => write_u8_slice_as_f32(src, dst),
        }
        Ok(())
    }

    /// Copy/convert IR samples into caller-owned `&mut [u16]` with zero heap allocations.
    ///
    /// For [`Self::F32`], finite positive values are rounded and clamped to `0..=65535`, while
    /// non-positive or non-finite values map to `0`.
    ///
    /// # Errors
    ///
    /// Returns [`OpenKinectError::InvalidBufferLength`] if `dst.len()` mismatches.
    pub fn write_u16_into(self, dst: &mut [u16]) -> Result<(), OpenKinectError> {
        match self {
            Self::U16(src) => {
                checked_dst_len(src.len(), dst.len())?;
                dst.copy_from_slice(src);
                Ok(())
            }
            Self::F32(src) => write_f32_slice_as_u16(src, dst),
            Self::U8(src) => {
                checked_dst_len(src.len(), dst.len())?;
                write_u8_slice_as_u16(src, dst);
                Ok(())
            }
        }
    }
}

/// Zero-copy borrowed view over color pixels (`RGB24` from v1, `BGRX32` or `RGBA8` from v2).
#[derive(Debug, Clone, Copy)]
pub enum ColorPixels<'a> {
    /// Packed 24-bit `R, G, B` bytes (`3 * pixels`).
    Rgb24(&'a [u8]),
    /// Packed 32-bit `B, G, R, X` bytes (`4 * pixels`, default `libfreenect2` layout).
    Bgrx32(&'a [u8]),
    /// Packed 32-bit `R, G, B, A` bytes (`4 * pixels`, direct `zune-jpeg` / `wgpu` layout).
    Rgba8(&'a [u8]),
    /// Unconverted sensor bytes (for example raw Bayer).
    Raw(&'a [u8]),
}

impl<'a> ColorPixels<'a> {
    /// Borrow tightly packed `RGB24` bytes zero-copy when variant is [`Self::Rgb24`].
    #[must_use]
    pub const fn as_rgb24(self) -> Option<&'a [u8]> {
        match self {
            Self::Rgb24(b) => Some(b),
            Self::Bgrx32(_) | Self::Rgba8(_) | Self::Raw(_) => None,
        }
    }

    /// Borrow tightly packed `BGRX32` bytes zero-copy when variant is [`Self::Bgrx32`].
    #[must_use]
    pub const fn as_bgrx32(self) -> Option<&'a [u8]> {
        match self {
            Self::Bgrx32(b) => Some(b),
            Self::Rgb24(_) | Self::Rgba8(_) | Self::Raw(_) => None,
        }
    }

    /// Borrow tightly packed `RGBA8` bytes zero-copy when variant is [`Self::Rgba8`].
    #[must_use]
    pub const fn as_rgba8(self) -> Option<&'a [u8]> {
        match self {
            Self::Rgba8(b) => Some(b),
            Self::Rgb24(_) | Self::Bgrx32(_) | Self::Raw(_) => None,
        }
    }

    /// Borrow raw unconverted color bytes zero-copy when variant is [`Self::Raw`].
    #[must_use]
    pub const fn as_raw(self) -> Option<&'a [u8]> {
        match self {
            Self::Raw(b) => Some(b),
            Self::Rgb24(_) | Self::Bgrx32(_) | Self::Rgba8(_) => None,
        }
    }

    /// Pixel count represented by [`Self::Rgb24`] / [`Self::Bgrx32`] / [`Self::Rgba8`], or byte
    /// length for [`Self::Raw`].
    #[must_use]
    pub const fn pixel_count(self) -> usize {
        match self {
            Self::Rgb24(b) => b.len() / 3,
            Self::Bgrx32(b) | Self::Rgba8(b) => b.len() / 4,
            Self::Raw(b) => b.len(),
        }
    }

    /// Convert/copy into caller-owned tightly packed `RGBA8` (`4 * pixel_count`) with zero heap
    /// allocations.
    ///
    /// For [`Self::Rgba8`], bytes are copied verbatim (preserving existing alpha values such as
    /// `0x00` on occluded registered pixels). For [`Self::Rgb24`] and [`Self::Bgrx32`], alpha is
    /// set to `0xFF`.
    ///
    /// # Errors
    ///
    /// Returns [`OpenKinectError::InvalidBufferLength`] if the source byte length is not a whole
    /// multiple of its pixel stride or `dst.len() != pixel_count * 4`, or
    /// [`OpenKinectError::UnsupportedBackend`] on [`Self::Raw`].
    pub fn write_rgba_into(self, dst: &mut [u8]) -> Result<(), OpenKinectError> {
        match self {
            Self::Rgb24(src) => {
                checked_color_dst(src.len(), 3, dst.len(), 4)?;
                convert_rgb24_to_rgba8(src, dst);
                Ok(())
            }
            Self::Bgrx32(src) => {
                checked_color_dst(src.len(), 4, dst.len(), 4)?;
                convert_bgrx32_to_rgba8(src, dst);
                Ok(())
            }
            Self::Rgba8(src) => {
                checked_color_dst(src.len(), 4, dst.len(), 4)?;
                dst.copy_from_slice(src);
                Ok(())
            }
            Self::Raw(_) => Err(OpenKinectError::UnsupportedBackend(
                "cannot convert raw color bytes directly to RGBA8".into(),
            )),
        }
    }

    /// Convert/copy into caller-owned tightly packed `RGB24` (`3 * pixel_count`) with zero heap
    /// allocations.
    ///
    /// # Errors
    ///
    /// Returns [`OpenKinectError::InvalidBufferLength`] if the source byte length is not a whole
    /// multiple of its pixel stride or `dst.len() != pixel_count * 3`, or
    /// [`OpenKinectError::UnsupportedBackend`] on [`Self::Raw`].
    pub fn write_rgb_into(self, dst: &mut [u8]) -> Result<(), OpenKinectError> {
        match self {
            Self::Rgb24(src) => {
                checked_color_dst(src.len(), 3, dst.len(), 3)?;
                dst.copy_from_slice(src);
                Ok(())
            }
            Self::Bgrx32(src) => {
                checked_color_dst(src.len(), 4, dst.len(), 3)?;
                convert_bgrx32_to_rgb24(src, dst);
                Ok(())
            }
            Self::Rgba8(src) => {
                checked_color_dst(src.len(), 4, dst.len(), 3)?;
                convert_rgba8_to_rgb24(src, dst);
                Ok(())
            }
            Self::Raw(_) => Err(OpenKinectError::UnsupportedBackend(
                "cannot convert raw color bytes directly to RGB24".into(),
            )),
        }
    }
}

#[inline]
fn convert_rgb24_to_rgba8(src: &[u8], dst: &mut [u8]) {
    struct ConvertRgb24ToRgba8<'a> {
        src: &'a [u8],
        dst: &'a mut [u8],
    }

    impl pulp::WithSimd for ConvertRgb24ToRgba8<'_> {
        type Output = ();

        #[inline(always)]
        #[allow(clippy::inline_always)]
        fn with_simd<Simd: pulp::Simd>(self, _simd: Simd) {
            let (src_blocks, src_rem) = self.src.as_chunks::<12>();
            let (dst_blocks, dst_rem) = self.dst.as_chunks_mut::<16>();
            for (s, d) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
                // Read 4 RGB24 pixels (12 bytes) as 3 little-endian u32 words and emit 4 RGBA8 u32 words.
                let w0 = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                let w1 = u32::from_le_bytes([s[4], s[5], s[6], s[7]]);
                let w2 = u32::from_le_bytes([s[8], s[9], s[10], s[11]]);

                let o0 = (w0 | 0xFF00_0000).to_le_bytes();
                let o1 = ((w0 >> 24) | (w1 << 8) | 0xFF00_0000).to_le_bytes();
                let o2 = ((w1 >> 16) | (w2 << 16) | 0xFF00_0000).to_le_bytes();
                let o3 = ((w2 >> 8) | 0xFF00_0000).to_le_bytes();

                d[0..4].copy_from_slice(&o0);
                d[4..8].copy_from_slice(&o1);
                d[8..12].copy_from_slice(&o2);
                d[12..16].copy_from_slice(&o3);
            }
            for (px, out) in src_rem
                .as_chunks::<3>()
                .0
                .iter()
                .zip(dst_rem.as_chunks_mut::<4>().0.iter_mut())
            {
                out[0] = px[0];
                out[1] = px[1];
                out[2] = px[2];
                out[3] = 0xFF;
            }
        }
    }

    pulp::Arch::new().dispatch(ConvertRgb24ToRgba8 { src, dst });
}

#[inline]
fn convert_bgrx32_to_rgba8(src: &[u8], dst: &mut [u8]) {
    struct ConvertBgrx32ToRgba8<'a> {
        src: &'a [u8],
        dst: &'a mut [u8],
    }

    impl pulp::WithSimd for ConvertBgrx32ToRgba8<'_> {
        type Output = ();

        #[inline(always)]
        #[allow(clippy::inline_always)]
        fn with_simd<Simd: pulp::Simd>(self, _simd: Simd) {
            for (px, out) in self
                .src
                .as_chunks::<4>()
                .0
                .iter()
                .zip(self.dst.as_chunks_mut::<4>().0.iter_mut())
            {
                let w = u32::from_le_bytes(*px);
                let rgba = (w & 0x0000_FF00)
                    | ((w & 0x0000_00FF) << 16)
                    | ((w >> 16) & 0x0000_00FF)
                    | 0xFF00_0000;
                *out = rgba.to_le_bytes();
            }
        }
    }

    pulp::Arch::new().dispatch(ConvertBgrx32ToRgba8 { src, dst });
}

#[inline]
fn convert_bgrx32_to_rgb24(src: &[u8], dst: &mut [u8]) {
    struct ConvertBgrx32ToRgb24<'a> {
        src: &'a [u8],
        dst: &'a mut [u8],
    }

    impl pulp::WithSimd for ConvertBgrx32ToRgb24<'_> {
        type Output = ();

        #[inline(always)]
        #[allow(clippy::inline_always)]
        fn with_simd<Simd: pulp::Simd>(self, _simd: Simd) {
            let (src_blocks, src_rem) = self.src.as_chunks::<16>();
            let (dst_blocks, dst_rem) = self.dst.as_chunks_mut::<12>();
            for (s, d) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
                // Pack 4 BGRX32 pixels (16 bytes) into 3 little-endian u32 words (12 RGB24 bytes).
                let c0 = u32::from_be_bytes([s[0], s[1], s[2], s[3]]) >> 8;
                let c1 = u32::from_be_bytes([s[4], s[5], s[6], s[7]]) >> 8;
                let c2 = u32::from_be_bytes([s[8], s[9], s[10], s[11]]) >> 8;
                let c3 = u32::from_be_bytes([s[12], s[13], s[14], s[15]]) >> 8;

                let o0 = (c0 | (c1 << 24)).to_le_bytes();
                let o1 = ((c1 >> 8) | (c2 << 16)).to_le_bytes();
                let o2 = ((c2 >> 16) | (c3 << 8)).to_le_bytes();

                d[0..4].copy_from_slice(&o0);
                d[4..8].copy_from_slice(&o1);
                d[8..12].copy_from_slice(&o2);
            }
            for (px, out) in src_rem
                .as_chunks::<4>()
                .0
                .iter()
                .zip(dst_rem.as_chunks_mut::<3>().0.iter_mut())
            {
                out[0] = px[2];
                out[1] = px[1];
                out[2] = px[0];
            }
        }
    }

    pulp::Arch::new().dispatch(ConvertBgrx32ToRgb24 { src, dst });
}

#[inline]
fn convert_rgba8_to_rgb24(src: &[u8], dst: &mut [u8]) {
    struct ConvertRgba8ToRgb24<'a> {
        src: &'a [u8],
        dst: &'a mut [u8],
    }

    impl pulp::WithSimd for ConvertRgba8ToRgb24<'_> {
        type Output = ();

        #[inline(always)]
        #[allow(clippy::inline_always)]
        fn with_simd<Simd: pulp::Simd>(self, _simd: Simd) {
            let (src_blocks, src_rem) = self.src.as_chunks::<16>();
            let (dst_blocks, dst_rem) = self.dst.as_chunks_mut::<12>();
            for (s, d) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
                // Pack 4 RGBA8 pixels (16 bytes) into 3 little-endian u32 words (12 RGB24 bytes).
                let c0 = u32::from_le_bytes([s[0], s[1], s[2], s[3]]) & 0x00FF_FFFF;
                let c1 = u32::from_le_bytes([s[4], s[5], s[6], s[7]]) & 0x00FF_FFFF;
                let c2 = u32::from_le_bytes([s[8], s[9], s[10], s[11]]) & 0x00FF_FFFF;
                let c3 = u32::from_le_bytes([s[12], s[13], s[14], s[15]]) & 0x00FF_FFFF;

                let o0 = (c0 | (c1 << 24)).to_le_bytes();
                let o1 = ((c1 >> 8) | (c2 << 16)).to_le_bytes();
                let o2 = ((c2 >> 16) | (c3 << 8)).to_le_bytes();

                d[0..4].copy_from_slice(&o0);
                d[4..8].copy_from_slice(&o1);
                d[8..12].copy_from_slice(&o2);
            }
            for (px, out) in src_rem
                .as_chunks::<4>()
                .0
                .iter()
                .zip(dst_rem.as_chunks_mut::<3>().0.iter_mut())
            {
                out[0] = px[0];
                out[1] = px[1];
                out[2] = px[2];
            }
        }
    }

    pulp::Arch::new().dispatch(ConvertRgba8ToRgb24 { src, dst });
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn f32_round_to_u16(val: f32) -> u16 {
    // Exact bit-for-bit match with:
    //   if val > 0.0 && val.is_finite() { val.round().clamp(0.0, 65535.0) as u16 } else { 0 }
    // Adding MAGIC = 2^23 (ULP = 1.0) places the tie-to-even rounded integer in the low 16 bits
    // of the IEEE-754 mantissa without any scalar `fptosi.sat` / `libm::roundf` instruction; exact
    // half-integers with even integer part (`v - rounded_even == 0.5`) are bumped by 1 to match
    // round-half-away-from-zero identically across every binary32 value.
    const MAGIC: f32 = 8_388_608.0;
    let valid = (0.5..f32::INFINITY).contains(&val);
    let clamped = if val < 65_534.5 { val } else { 65_534.5 };
    let mask = 0_u32.wrapping_sub(u32::from(valid));
    let v = f32::from_bits(clamped.to_bits() & mask);
    let biased = v + MAGIC;
    let rounded_even = biased - MAGIC;
    let bump = u32::from((v - rounded_even) >= 0.5_f32);
    // `v` is in `[0.0, 65534.5]`, so the low 16 bits hold the exact integer in `0..=65535`.
    #[allow(clippy::cast_possible_truncation)]
    {
        (biased.to_bits().wrapping_add(bump) & 0xFFFF) as u16
    }
}

fn write_f32_slice_as_u16(src: &[f32], dst: &mut [u16]) -> Result<(), OpenKinectError> {
    struct WriteF32ToU16<'a> {
        src: &'a [f32],
        dst: &'a mut [u16],
    }

    impl pulp::WithSimd for WriteF32ToU16<'_> {
        type Output = ();

        #[inline(always)]
        #[allow(clippy::inline_always)]
        fn with_simd<Simd: pulp::Simd>(self, _simd: Simd) {
            for (&val, out) in self.src.iter().zip(self.dst.iter_mut()) {
                *out = f32_round_to_u16(val);
            }
        }
    }

    checked_dst_len(src.len(), dst.len())?;
    pulp::Arch::new().dispatch(WriteF32ToU16 { src, dst });
    Ok(())
}

fn write_u16_slice_as_f32(src: &[u16], dst: &mut [f32]) {
    struct WriteU16ToF32<'a> {
        src: &'a [u16],
        dst: &'a mut [f32],
    }

    impl pulp::WithSimd for WriteU16ToF32<'_> {
        type Output = ();

        #[inline(always)]
        #[allow(clippy::inline_always)]
        fn with_simd<Simd: pulp::Simd>(self, _simd: Simd) {
            for (&val, out) in self.src.iter().zip(self.dst.iter_mut()) {
                *out = f32::from(val);
            }
        }
    }

    pulp::Arch::new().dispatch(WriteU16ToF32 { src, dst });
}

fn write_u8_slice_as_f32(src: &[u8], dst: &mut [f32]) {
    struct WriteU8ToF32<'a> {
        src: &'a [u8],
        dst: &'a mut [f32],
    }

    impl pulp::WithSimd for WriteU8ToF32<'_> {
        type Output = ();

        #[inline(always)]
        #[allow(clippy::inline_always)]
        fn with_simd<Simd: pulp::Simd>(self, _simd: Simd) {
            for (&val, out) in self.src.iter().zip(self.dst.iter_mut()) {
                *out = f32::from(val);
            }
        }
    }

    pulp::Arch::new().dispatch(WriteU8ToF32 { src, dst });
}

fn write_u8_slice_as_u16(src: &[u8], dst: &mut [u16]) {
    struct WriteU8ToU16<'a> {
        src: &'a [u8],
        dst: &'a mut [u16],
    }

    impl pulp::WithSimd for WriteU8ToU16<'_> {
        type Output = ();

        #[inline(always)]
        #[allow(clippy::inline_always)]
        fn with_simd<Simd: pulp::Simd>(self, _simd: Simd) {
            for (&val, out) in self.src.iter().zip(self.dst.iter_mut()) {
                *out = u16::from(val);
            }
        }
    }

    pulp::Arch::new().dispatch(WriteU8ToU16 { src, dst });
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
#[allow(clippy::inline_always)]
fn store_aos3_x8_avx(
    avx: pulp::core_arch::x86::Avx,
    x: pulp::f32x8,
    y: pulp::f32x8,
    z: pulp::f32x8,
    dst: &mut [f32; 24],
) {
    // 3 in-lane `vpermilps` (3 Port-5 uops total for 8 pixels, ZERO cross-lane `vpermpd`)
    // place every lane into its target position mod 4, followed by 6 `vblendps` (Ports 0/1/5)
    // and 6 128-bit stores (`vmovups` + `vextractf128 mem` -> 0 Port-5 uops).
    #[cfg(target_arch = "x86")]
    use core::arch::x86 as arch;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64 as arch;

    let xv: arch::__m256 = pulp::cast(x);
    let yv: arch::__m256 = pulp::cast(y);
    let zv: arch::__m256 = pulp::cast(z);

    // [x0, x3, x2, x1 | x4, x7, x6, x5]
    let xp = avx._mm256_permute_ps::<0b01_10_11_00>(xv);
    // [y1, y0, y3, y2 | y5, y4, y7, y6]
    let yp = avx._mm256_permute_ps::<0b10_11_00_01>(yv);
    // [z2, z1, z0, z3 | z6, z5, z4, z7]
    let zp = avx._mm256_permute_ps::<0b11_00_01_10>(zv);

    // r0 = [x0, y0, z0, x1 | x4, y4, z4, x5]
    let r0 = avx._mm256_blend_ps::<0x44>(avx._mm256_blend_ps::<0x22>(xp, yp), zp);
    // r1 = [y1, z1, x2, y2 | y5, z5, x6, y6]
    let r1 = avx._mm256_blend_ps::<0x44>(avx._mm256_blend_ps::<0x22>(yp, zp), xp);
    // r2 = [z2, x3, y3, z3 | z6, x7, y7, z7]
    let r2 = avx._mm256_blend_ps::<0x44>(avx._mm256_blend_ps::<0x22>(zp, xp), yp);

    let lo0: [f32; 4] = pulp::cast(avx._mm256_castps256_ps128(r0));
    let lo1: [f32; 4] = pulp::cast(avx._mm256_castps256_ps128(r1));
    let lo2: [f32; 4] = pulp::cast(avx._mm256_castps256_ps128(r2));
    let hi0: [f32; 4] = pulp::cast(avx._mm256_extractf128_ps::<1>(r0));
    let hi1: [f32; 4] = pulp::cast(avx._mm256_extractf128_ps::<1>(r1));
    let hi2: [f32; 4] = pulp::cast(avx._mm256_extractf128_ps::<1>(r2));

    dst[0..4].copy_from_slice(&lo0);
    dst[4..8].copy_from_slice(&lo1);
    dst[8..12].copy_from_slice(&lo2);
    dst[12..16].copy_from_slice(&hi0);
    dst[16..20].copy_from_slice(&hi1);
    dst[20..24].copy_from_slice(&hi2);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
#[allow(clippy::inline_always, clippy::too_many_arguments)]
fn project_depth_rows_u16_avx2(
    avx: pulp::core_arch::x86::Avx,
    avx2: pulp::core_arch::x86::Avx2,
    src: &[u16],
    dst_xyz: &mut [f32],
    width: usize,
    cx: f32,
    cy: f32,
    x_scale: f32,
    y_scale: f32,
) {
    #[cfg(target_arch = "x86")]
    use core::arch::x86 as arch;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64 as arch;

    if width == 0 {
        return;
    }
    let row_floats = width * 3;
    let cx_v = avx._mm256_set1_ps(cx);
    let x_scale_v = avx._mm256_set1_ps(x_scale);
    let zero_v = avx._mm256_setzero_ps();
    let step8 = avx._mm256_set1_ps(8.0);
    let init_x: arch::__m256 = pulp::cast([0.0_f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);

    for (y, (src_row, dst_row)) in src
        .chunks_exact(width)
        .zip(dst_xyz.chunks_exact_mut(row_floats))
        .enumerate()
    {
        #[allow(clippy::cast_precision_loss)]
        let y_factor = (y as f32 - cy) * y_scale;
        let y_fac_v = avx._mm256_set1_ps(y_factor);
        let mut x_idx = init_x;

        let (src_chunks, src_rem) = src_row.as_chunks::<8>();
        let (dst_chunks, dst_rem) = dst_row.as_chunks_mut::<24>();
        for (s8, d24) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let raw128: arch::__m128i = pulp::cast(*s8);
            let z = avx._mm256_cvtepi32_ps(avx2._mm256_cvtepu16_epi32(raw128));
            let xf = avx._mm256_mul_ps(avx._mm256_sub_ps(x_idx, cx_v), x_scale_v);
            let x = avx._mm256_add_ps(avx._mm256_mul_ps(xf, z), zero_v);
            let y_out = avx._mm256_add_ps(avx._mm256_mul_ps(y_fac_v, z), zero_v);
            store_aos3_x8_avx(avx, pulp::cast(x), pulp::cast(y_out), pulp::cast(z), d24);
            x_idx = avx._mm256_add_ps(x_idx, step8);
        }

        let x_base = src_chunks.len() * 8;
        for (i, (&raw, out)) in src_rem
            .iter()
            .zip(dst_rem.as_chunks_mut::<3>().0.iter_mut())
            .enumerate()
        {
            let z = f32::from(raw);
            #[allow(clippy::cast_precision_loss)]
            let xf = ((x_base + i) as f32 - cx) * x_scale;
            out[0] = xf * z + 0.0;
            out[1] = y_factor * z + 0.0;
            out[2] = z;
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
#[allow(clippy::inline_always, clippy::too_many_arguments)]
fn project_depth_rows_f32_avx2(
    avx: pulp::core_arch::x86::Avx,
    avx2: pulp::core_arch::x86::Avx2,
    src: &[f32],
    dst_xyz: &mut [f32],
    width: usize,
    cx: f32,
    cy: f32,
    x_scale: f32,
    y_scale: f32,
) {
    #[cfg(target_arch = "x86")]
    use core::arch::x86 as arch;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64 as arch;

    if width == 0 {
        return;
    }
    let row_floats = width * 3;
    let cx_v = avx._mm256_set1_ps(cx);
    let x_scale_v = avx._mm256_set1_ps(x_scale);
    let zero_v = avx._mm256_setzero_ps();
    let step8 = avx._mm256_set1_ps(8.0);
    let init_x: arch::__m256 = pulp::cast([0.0_f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    let one_i = avx._mm256_set1_epi32(1);
    let sign_bias = avx._mm256_set1_epi32(i32::MIN);
    // `0x7F7F_FFFF ^ 0x8000_0000` as signed `i32` (`-8_388_609`).
    let upper_biased = avx._mm256_set1_epi32(-8_388_609_i32);

    for (y, (src_row, dst_row)) in src
        .chunks_exact(width)
        .zip(dst_xyz.chunks_exact_mut(row_floats))
        .enumerate()
    {
        #[allow(clippy::cast_precision_loss)]
        let y_factor = (y as f32 - cy) * y_scale;
        let y_fac_v = avx._mm256_set1_ps(y_factor);
        let mut x_idx = init_x;

        let (src_chunks, src_rem) = src_row.as_chunks::<8>();
        let (dst_chunks, dst_rem) = dst_row.as_chunks_mut::<24>();
        for (s8, d24) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let raw_v: arch::__m256 = pulp::cast(*s8);
            let bits = avx._mm256_castps_si256(raw_v);
            let sub1 = avx2._mm256_sub_epi32(bits, one_i);
            let biased = avx2._mm256_xor_si256(sub1, sign_bias);
            let mask = avx2._mm256_cmpgt_epi32(upper_biased, biased);
            let z = avx._mm256_castsi256_ps(avx2._mm256_and_si256(bits, mask));
            let xf = avx._mm256_mul_ps(avx._mm256_sub_ps(x_idx, cx_v), x_scale_v);
            let x = avx._mm256_add_ps(avx._mm256_mul_ps(xf, z), zero_v);
            let y_out = avx._mm256_add_ps(avx._mm256_mul_ps(y_fac_v, z), zero_v);
            store_aos3_x8_avx(avx, pulp::cast(x), pulp::cast(y_out), pulp::cast(z), d24);
            x_idx = avx._mm256_add_ps(x_idx, step8);
        }

        let x_base = src_chunks.len() * 8;
        for (i, (&raw, out)) in src_rem
            .iter()
            .zip(dst_rem.as_chunks_mut::<3>().0.iter_mut())
            .enumerate()
        {
            let bits = raw.to_bits();
            let valid = bits.wrapping_sub(1) < 0x7F7F_FFFF;
            let mask = 0_u32.wrapping_sub(u32::from(valid));
            let z = f32::from_bits(bits & mask);
            #[allow(clippy::cast_precision_loss)]
            let xf = ((x_base + i) as f32 - cx) * x_scale;
            out[0] = xf * z + 0.0;
            out[1] = y_factor * z + 0.0;
            out[2] = z;
        }
    }
}

const PROJECT_X_TILE: usize = 1024;

#[inline(always)]
#[allow(clippy::inline_always, clippy::cast_precision_loss)]
fn fill_x_factors(out: &mut [f32], x_start: usize, cx: f32, x_scale: f32) {
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = ((x_start + i) as f32 - cx) * x_scale;
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn project_tile_u16(src: &[u16], x_factors: &[f32], dst: &mut [[f32; 3]], y_factor: f32) {
    for ((&raw, &xf), out) in src.iter().zip(x_factors.iter()).zip(dst.iter_mut()) {
        let z = f32::from(raw);
        out[0] = xf * z + 0.0;
        out[1] = y_factor * z + 0.0;
        out[2] = z;
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn project_tile_f32(src: &[f32], x_factors: &[f32], dst: &mut [[f32; 3]], y_factor: f32) {
    for ((&raw, &xf), out) in src.iter().zip(x_factors.iter()).zip(dst.iter_mut()) {
        // Single unsigned range check matches `raw > 0.0 && raw.is_finite()` across all 2^32 f32s:
        // finite positives have bit patterns `0x0000_0001..=0x7F7F_FFFF`.
        let bits = raw.to_bits();
        let valid = bits.wrapping_sub(1) < 0x7F7F_FFFF;
        let mask = 0_u32.wrapping_sub(u32::from(valid));
        let z = f32::from_bits(bits & mask);
        out[0] = xf * z + 0.0;
        out[1] = y_factor * z + 0.0;
        out[2] = z;
    }
}

struct ProjectDepthRowsU16<'a> {
    src: &'a [u16],
    dst_xyz: &'a mut [[f32; 3]],
    width: usize,
    cx: f32,
    cy: f32,
    x_scale: f32,
    y_scale: f32,
}

impl pulp::WithSimd for ProjectDepthRowsU16<'_> {
    type Output = ();

    #[inline(always)]
    #[allow(clippy::inline_always, clippy::cast_precision_loss)]
    fn with_simd<Simd: pulp::Simd>(self, _simd: Simd) {
        if self.width == 0 {
            return;
        }
        let mut x_tile = [0.0_f32; PROJECT_X_TILE];
        if self.width <= PROJECT_X_TILE {
            let x_factors = &mut x_tile[..self.width];
            fill_x_factors(x_factors, 0, self.cx, self.x_scale);
            for (y, (src_row, dst_row)) in self
                .src
                .chunks_exact(self.width)
                .zip(self.dst_xyz.chunks_exact_mut(self.width))
                .enumerate()
            {
                let y_factor = (y as f32 - self.cy) * self.y_scale;
                project_tile_u16(src_row, x_factors, dst_row, y_factor);
            }
        } else {
            for (y, (src_row, dst_row)) in self
                .src
                .chunks_exact(self.width)
                .zip(self.dst_xyz.chunks_exact_mut(self.width))
                .enumerate()
            {
                let y_factor = (y as f32 - self.cy) * self.y_scale;
                for (tile_idx, (src_chunk, dst_chunk)) in src_row
                    .chunks(PROJECT_X_TILE)
                    .zip(dst_row.chunks_mut(PROJECT_X_TILE))
                    .enumerate()
                {
                    let x_factors = &mut x_tile[..src_chunk.len()];
                    fill_x_factors(x_factors, tile_idx * PROJECT_X_TILE, self.cx, self.x_scale);
                    project_tile_u16(src_chunk, x_factors, dst_chunk, y_factor);
                }
            }
        }
    }
}

struct ProjectDepthRowsF32<'a> {
    src: &'a [f32],
    dst_xyz: &'a mut [[f32; 3]],
    width: usize,
    cx: f32,
    cy: f32,
    x_scale: f32,
    y_scale: f32,
}

impl pulp::WithSimd for ProjectDepthRowsF32<'_> {
    type Output = ();

    #[inline(always)]
    #[allow(clippy::inline_always, clippy::cast_precision_loss)]
    fn with_simd<Simd: pulp::Simd>(self, _simd: Simd) {
        if self.width == 0 {
            return;
        }
        let mut x_tile = [0.0_f32; PROJECT_X_TILE];
        if self.width <= PROJECT_X_TILE {
            let x_factors = &mut x_tile[..self.width];
            fill_x_factors(x_factors, 0, self.cx, self.x_scale);
            for (y, (src_row, dst_row)) in self
                .src
                .chunks_exact(self.width)
                .zip(self.dst_xyz.chunks_exact_mut(self.width))
                .enumerate()
            {
                let y_factor = (y as f32 - self.cy) * self.y_scale;
                project_tile_f32(src_row, x_factors, dst_row, y_factor);
            }
        } else {
            for (y, (src_row, dst_row)) in self
                .src
                .chunks_exact(self.width)
                .zip(self.dst_xyz.chunks_exact_mut(self.width))
                .enumerate()
            {
                let y_factor = (y as f32 - self.cy) * self.y_scale;
                for (tile_idx, (src_chunk, dst_chunk)) in src_row
                    .chunks(PROJECT_X_TILE)
                    .zip(dst_row.chunks_mut(PROJECT_X_TILE))
                    .enumerate()
                {
                    let x_factors = &mut x_tile[..src_chunk.len()];
                    fill_x_factors(x_factors, tile_idx * PROJECT_X_TILE, self.cx, self.x_scale);
                    project_tile_f32(src_chunk, x_factors, dst_chunk, y_factor);
                }
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn project_depth_rows_u16_with_arch(
    arch: pulp::Arch,
    src: &[u16],
    dst_xyz: &mut [f32],
    width: usize,
    cx: f32,
    cy: f32,
    x_scale: f32,
    y_scale: f32,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if let Some(v3) = match arch {
        pulp::Arch::V3(v3) => Some(v3),
        pulp::Arch::V4(v4) => Some(*v4),
        _ => None,
    } {
        v3.vectorize(
            #[inline(always)]
            move || {
                project_depth_rows_u16_avx2(
                    v3.avx, v3.avx2, src, dst_xyz, width, cx, cy, x_scale, y_scale,
                );
            },
        );
        return;
    }
    let (xyz_chunks, _) = dst_xyz.as_chunks_mut::<3>();
    arch.dispatch(ProjectDepthRowsU16 {
        src,
        dst_xyz: xyz_chunks,
        width,
        cx,
        cy,
        x_scale,
        y_scale,
    });
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn project_depth_rows_f32_with_arch(
    arch: pulp::Arch,
    src: &[f32],
    dst_xyz: &mut [f32],
    width: usize,
    cx: f32,
    cy: f32,
    x_scale: f32,
    y_scale: f32,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if let Some(v3) = match arch {
        pulp::Arch::V3(v3) => Some(v3),
        pulp::Arch::V4(v4) => Some(*v4),
        _ => None,
    } {
        v3.vectorize(
            #[inline(always)]
            move || {
                project_depth_rows_f32_avx2(
                    v3.avx, v3.avx2, src, dst_xyz, width, cx, cy, x_scale, y_scale,
                );
            },
        );
        return;
    }
    let (xyz_chunks, _) = dst_xyz.as_chunks_mut::<3>();
    arch.dispatch(ProjectDepthRowsF32 {
        src,
        dst_xyz: xyz_chunks,
        width,
        cx,
        cy,
        x_scale,
        y_scale,
    });
}

#[inline]
fn project_depth_rows_u16(
    src: &[u16],
    dst_xyz: &mut [f32],
    width: usize,
    cx: f32,
    cy: f32,
    x_scale: f32,
    y_scale: f32,
) {
    project_depth_rows_u16_with_arch(
        pulp::Arch::new(),
        src,
        dst_xyz,
        width,
        cx,
        cy,
        x_scale,
        y_scale,
    );
}

#[inline]
fn project_depth_rows_f32(
    src: &[f32],
    dst_xyz: &mut [f32],
    width: usize,
    cx: f32,
    cy: f32,
    x_scale: f32,
    y_scale: f32,
) {
    project_depth_rows_f32_with_arch(
        pulp::Arch::new(),
        src,
        dst_xyz,
        width,
        cx,
        cy,
        x_scale,
        y_scale,
    );
}

#[inline]
fn checked_dst_len(expected: usize, actual: usize) -> Result<(), OpenKinectError> {
    if actual == expected {
        Ok(())
    } else {
        Err(OpenKinectError::InvalidBufferLength { expected, actual })
    }
}

#[inline]
fn checked_color_dst(
    src_len: usize,
    src_stride: usize,
    dst_len: usize,
    dst_stride: usize,
) -> Result<(), OpenKinectError> {
    let rem = src_len % src_stride;
    if rem != 0 {
        return Err(OpenKinectError::InvalidBufferLength {
            expected: src_len - rem,
            actual: src_len,
        });
    }
    let expected =
        (src_len / src_stride)
            .checked_mul(dst_stride)
            .ok_or(OpenKinectError::InvalidOption(
                "color buffer length overflow",
            ))?;
    checked_dst_len(expected, dst_len)
}

/// Borrowed depth (+ optional IR) frame delivered on [`DepthSource`](crate::DepthSource) callback.
#[derive(Debug, Clone, Copy)]
pub struct DepthFrame<'a> {
    /// Frame dimensions in pixels (`640x480` on v1, `512x424` on v2).
    pub dimensions: FrameDimensions,
    /// Borrowed depth samples (zero-copy slice of driver output buffer).
    pub pixels: DepthPixels<'a>,
    /// Optional aligned IR samples (populated by Kinect v2).
    pub ir: Option<IrPixels<'a>>,
    /// Unified frame timing & sequence info.
    pub timestamp: FrameTimestamp,
}

impl DepthFrame<'_> {
    /// Batch-project this depth frame into tightly packed interleaved `[X, Y, Z]` camera-space
    /// coordinates (in millimeters) in `dst_xyz` with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Propagates validation and buffer length errors from
    /// [`DepthIntrinsics::project_depth_to_xyz_into`].
    pub fn project_to_xyz_into(
        &self,
        intrinsics: &DepthIntrinsics,
        dst_xyz: &mut [f32],
    ) -> Result<(), OpenKinectError> {
        intrinsics.project_depth_to_xyz_into(self.dimensions, self.pixels, dst_xyz)
    }
}

/// Borrowed color frame delivered on [`DepthSource`](crate::DepthSource) callback.
#[derive(Debug, Clone, Copy)]
pub struct ColorFrame<'a> {
    /// Frame dimensions in pixels (`640x480` on v1, `1920x1080` on v2).
    pub dimensions: FrameDimensions,
    /// Borrowed color bytes (zero-copy slice of driver output buffer).
    pub pixels: ColorPixels<'a>,
    /// Unified frame timing & sequence info.
    pub timestamp: FrameTimestamp,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_f32_slice_bits_eq(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected.iter()) {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "mismatch: actual={a}, expected={e}"
            );
        }
    }

    #[test]
    fn depth_pixels_zero_copy_views_and_zero_alloc_conversions()
    -> Result<(), Box<dyn std::error::Error>> {
        let u16_src = [0_u16, 400, 1234, 65535];
        let int_view = DepthPixels::MillimetersU16(&u16_src);
        assert_eq!(
            int_view.as_mm_u16().map(<[u16]>::as_ptr),
            Some(u16_src.as_ptr())
        );
        assert!(int_view.as_mm_f32().is_none());

        let mut f32_dst = [0.0_f32; 4];
        int_view.write_mm_f32_into(&mut f32_dst)?;
        assert_f32_slice_bits_eq(&f32_dst, &[0.0, 400.0, 1234.0, 65535.0]);

        let f32_src = [0.0_f32, -10.0, f32::NAN, 799.6];
        let float_view = DepthPixels::MillimetersF32(&f32_src);
        let mut u16_dst = [99_u16; 4];
        float_view.write_mm_u16_into(&mut u16_dst)?;
        assert_eq!(u16_dst, [0, 0, 0, 800]);

        // Mismatched lengths return typed error.
        let mut short = [0_u16; 2];
        assert!(matches!(
            float_view.write_mm_u16_into(&mut short),
            Err(OpenKinectError::InvalidBufferLength {
                expected: 4,
                actual: 2
            })
        ));
        assert!(matches!(
            DepthPixels::PackedU8(&[1, 2]).write_mm_u16_into(&mut short),
            Err(OpenKinectError::UnsupportedBackend(_))
        ));
        Ok(())
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn color_and_ir_pixel_conversions_match_expected_byte_layouts()
    -> Result<(), Box<dyn std::error::Error>> {
        let rgb = [10_u8, 20, 30, 40, 50, 60];
        let rgb_view = ColorPixels::Rgb24(&rgb);
        assert_eq!(rgb_view.as_rgb24().map(<[u8]>::as_ptr), Some(rgb.as_ptr()));
        assert!(rgb_view.as_bgrx32().is_none());
        assert!(rgb_view.as_raw().is_none());

        let mut rgba = [0_u8; 8];
        rgb_view.write_rgba_into(&mut rgba)?;
        assert_eq!(rgba, [10, 20, 30, 255, 40, 50, 60, 255]);

        let bgrx = [30_u8, 20, 10, 0, 60, 50, 40, 128];
        let bgrx_view = ColorPixels::Bgrx32(&bgrx);
        assert_eq!(
            bgrx_view.as_bgrx32().map(<[u8]>::as_ptr),
            Some(bgrx.as_ptr())
        );
        assert!(bgrx_view.as_rgb24().is_none());

        let mut out_rgb = [0_u8; 6];
        bgrx_view.write_rgb_into(&mut out_rgb)?;
        assert_eq!(out_rgb, rgb);

        let mut out_rgba = [0_u8; 8];
        bgrx_view.write_rgba_into(&mut out_rgba)?;
        assert_eq!(out_rgba, [10, 20, 30, 255, 40, 50, 60, 255]);

        let rgba_src = [10_u8, 20, 30, 255, 40, 50, 60, 0];
        let direct_rgba_view = ColorPixels::Rgba8(&rgba_src);
        assert_eq!(
            direct_rgba_view.as_rgba8().map(<[u8]>::as_ptr),
            Some(rgba_src.as_ptr())
        );
        assert!(direct_rgba_view.as_rgb24().is_none());
        assert!(direct_rgba_view.as_bgrx32().is_none());
        assert_eq!(direct_rgba_view.pixel_count(), 2);

        let mut rgba_copy = [0_u8; 8];
        direct_rgba_view.write_rgba_into(&mut rgba_copy)?;
        assert_eq!(rgba_copy, rgba_src);

        let mut rgb_from_rgba = [0_u8; 6];
        direct_rgba_view.write_rgb_into(&mut rgb_from_rgba)?;
        assert_eq!(rgb_from_rgba, rgb);

        // Unaligned source byte lengths report accurate source length mismatch (expected != actual).
        let unaligned_rgb = [1_u8, 2, 3, 4, 5];
        let mut rgba_4 = [0_u8; 4];
        assert!(matches!(
            ColorPixels::Rgb24(&unaligned_rgb).write_rgba_into(&mut rgba_4),
            Err(OpenKinectError::InvalidBufferLength {
                expected: 3,
                actual: 5
            })
        ));
        let mut rgb_5 = [0_u8; 5];
        assert!(matches!(
            ColorPixels::Rgb24(&unaligned_rgb).write_rgb_into(&mut rgb_5),
            Err(OpenKinectError::InvalidBufferLength {
                expected: 3,
                actual: 5
            })
        ));

        let unaligned_bgrx = [1_u8, 2, 3, 4, 5, 6];
        let mut rgb_3 = [0_u8; 3];
        assert!(matches!(
            ColorPixels::Bgrx32(&unaligned_bgrx).write_rgb_into(&mut rgb_3),
            Err(OpenKinectError::InvalidBufferLength {
                expected: 4,
                actual: 6
            })
        ));
        assert!(matches!(
            ColorPixels::Bgrx32(&unaligned_bgrx).write_rgba_into(&mut rgba_4),
            Err(OpenKinectError::InvalidBufferLength {
                expected: 4,
                actual: 6
            })
        ));

        let ir_samples = [0_u16, 1024, 65535];
        let ir_view = IrPixels::U16(&ir_samples);
        assert_eq!(
            ir_view.as_u16().map(<[u16]>::as_ptr),
            Some(ir_samples.as_ptr())
        );
        assert!(ir_view.as_f32().is_none());
        assert!(ir_view.as_u8().is_none());

        let mut ir_floats = [0.0_f32; 3];
        ir_view.write_f32_into(&mut ir_floats)?;
        assert_f32_slice_bits_eq(&ir_floats, &[0.0, 1024.0, 65535.0]);
        assert_eq!(
            IrPixels::F32(&ir_floats).as_f32().map(<[f32]>::as_ptr),
            Some(ir_floats.as_ptr())
        );

        let mut ir_u16 = [9_u16; 3];
        ir_view.write_u16_into(&mut ir_u16)?;
        assert_eq!(ir_u16, [0, 1024, 65535]);

        let ir_f32_samples = [-5.0_f32, f32::NAN, 321.6, 70_000.0];
        let mut ir_u16_from_f32 = [0_u16; 4];
        IrPixels::F32(&ir_f32_samples).write_u16_into(&mut ir_u16_from_f32)?;
        assert_eq!(ir_u16_from_f32, [0, 0, 322, 65535]);

        let ir_u8_samples = [0_u8, 42, 255];
        IrPixels::U8(&ir_u8_samples).write_u16_into(&mut ir_u16)?;
        assert_eq!(ir_u16, [0, 42, 255]);
        assert!(matches!(
            IrPixels::U8(&ir_u8_samples).write_u16_into(&mut ir_u16_from_f32),
            Err(OpenKinectError::InvalidBufferLength {
                expected: 3,
                actual: 4
            })
        ));
        Ok(())
    }

    #[test]
    fn intrinsics_validation_and_projection_behave_safely() -> Result<(), Box<dyn std::error::Error>>
    {
        let intr = DepthIntrinsics {
            fx: 365.0,
            fy: 365.0,
            cx: 256.0,
            cy: 212.0,
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
        };
        intr.validate()?;
        assert_f32_slice_bits_eq(
            &intr.project_pixel_to_3d(256.0, 212.0, 1000.0),
            &[0.0, 0.0, 1000.0],
        );
        assert_f32_slice_bits_eq(
            &intr.project_pixel_to_3d(100.0, 100.0, f32::NAN),
            &[0.0, 0.0, 0.0],
        );

        let bad = DepthIntrinsics { fx: 0.0, ..intr };
        assert!(matches!(
            bad.validate(),
            Err(OpenKinectError::InvalidIntrinsics { .. })
        ));
        Ok(())
    }

    #[test]
    fn batch_xyz_projection_validates_and_matches_scalar() -> Result<(), Box<dyn std::error::Error>>
    {
        let batch_intr = DepthIntrinsics {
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
        let dims = FrameDimensions::new(2, 2);
        let int_depths = [0_u16, 1000, 2000, 4000];
        let mut int_xyz = [0.0_f32; 12];
        batch_intr.project_depth_to_xyz_into(
            dims,
            DepthPixels::MillimetersU16(&int_depths),
            &mut int_xyz,
        )?;
        assert_f32_slice_bits_eq(
            &int_xyz,
            &[
                0.0, 0.0, 0.0, // (0,0) invalid
                0.0, -125.0, 1000.0, // (1,0): (1-1)/2*1000=0, (0-0.5)/4*1000=-125
                -1000.0, 250.0, 2000.0, // (0,1): (0-1)/2*2000=-1000, (1-0.5)/4*2000=250
                0.0, 500.0, 4000.0, // (1,1)
            ],
        );

        let float_depths = [f32::NAN, 1000.0, 2000.0, 4000.0];
        let mut float_xyz = [0.0_f32; 12];
        let frame = DepthFrame {
            dimensions: dims,
            pixels: DepthPixels::MillimetersF32(&float_depths),
            ir: None,
            timestamp: FrameTimestamp::default(),
        };
        frame.project_to_xyz_into(&batch_intr, &mut float_xyz)?;
        assert_f32_slice_bits_eq(&float_xyz, &int_xyz);

        let neg_depths = [-5.0_f32, 0.0, f32::INFINITY, 4000.0];
        batch_intr.project_depth_to_xyz_into(
            dims,
            DepthPixels::MillimetersF32(&neg_depths),
            &mut float_xyz,
        )?;
        assert_f32_slice_bits_eq(
            &float_xyz,
            &[
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 500.0, 4000.0,
            ],
        );

        assert!(matches!(
            batch_intr.project_depth_to_xyz_into(
                dims,
                DepthPixels::MillimetersU16(&int_depths[..3]),
                &mut int_xyz,
            ),
            Err(OpenKinectError::InvalidBufferLength {
                expected: 4,
                actual: 3
            })
        ));
        assert!(matches!(
            batch_intr.project_depth_to_xyz_into(
                dims,
                DepthPixels::MillimetersU16(&int_depths),
                &mut int_xyz[..11],
            ),
            Err(OpenKinectError::InvalidBufferLength {
                expected: 12,
                actual: 11
            })
        ));
        assert!(matches!(
            batch_intr.project_depth_to_xyz_into(
                dims,
                DepthPixels::PackedU8(&[1, 2, 3, 4]),
                &mut int_xyz,
            ),
            Err(OpenKinectError::UnsupportedBackend(_))
        ));

        let bad = DepthIntrinsics {
            fx: 0.0,
            ..batch_intr
        };
        assert!(matches!(
            bad.project_depth_to_xyz_into(
                dims,
                DepthPixels::MillimetersU16(&int_depths),
                &mut int_xyz
            ),
            Err(OpenKinectError::InvalidIntrinsics { .. })
        ));
        Ok(())
    }

    #[test]
    fn options_validation_and_shared_monotonic_clock() -> Result<(), Box<dyn std::error::Error>> {
        DepthSourceOptions::default().validate()?;

        let bad_range = DepthSourceOptions {
            min_depth_mm: 5000.0,
            max_depth_mm: 4500.0,
            ..Default::default()
        };
        assert!(matches!(
            bad_range.validate(),
            Err(OpenKinectError::InvalidOption(_))
        ));

        let equal_range = DepthSourceOptions {
            min_depth_mm: 1000.0,
            max_depth_mm: 1000.0,
            ..Default::default()
        };
        assert!(matches!(
            equal_range.validate(),
            Err(OpenKinectError::InvalidOption(_))
        ));

        let nan_range = DepthSourceOptions {
            min_depth_mm: f32::NAN,
            ..Default::default()
        };
        assert!(matches!(
            nan_range.validate(),
            Err(OpenKinectError::InvalidOption(_))
        ));

        let reg_without_color = DepthSourceOptions {
            enable_color: false,
            v2_register_color_to_depth: true,
            ..Default::default()
        };
        assert!(matches!(
            reg_without_color.validate(),
            Err(OpenKinectError::InvalidOption(_))
        ));

        let t0 = host_monotonic_ns();
        let t1 = host_monotonic_ns();
        assert!(t1 >= t0);
        Ok(())
    }

    #[test]
    fn f32_to_u16_matches_reference_round_at_all_rounding_boundaries()
    -> Result<(), Box<dyn std::error::Error>> {
        fn ref_round(val: f32) -> u16 {
            if val > 0.0 && val.is_finite() {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                {
                    val.round().clamp(0.0, f32::from(u16::MAX)) as u16
                }
            } else {
                0
            }
        }

        let mut samples = vec![
            0.0_f32,
            -0.0_f32,
            -1.0_f32,
            -0.5_f32,
            f32::NAN,
            f32::from_bits(0xFFC0_0001),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::from_bits(0x3EFF_FFFF), // 0.49999997
            0.5_f32,
            f32::from_bits(0x3F00_0001),
            f32::MAX,
            f32::MIN,
        ];
        // Sweep +-2 ULPs around every integer and half-integer boundary in 0..=65540.
        for n in 0_u32..=65_540 {
            #[allow(clippy::cast_precision_loss)]
            let base = n as f32;
            for center in [base, base + 0.5_f32] {
                let bits = center.to_bits();
                for delta in -2_i32..=2 {
                    let b = bits.wrapping_add_signed(delta);
                    samples.push(f32::from_bits(b));
                }
            }
        }

        let mut actual = vec![0_u16; samples.len()];
        DepthPixels::MillimetersF32(&samples).write_mm_u16_into(&mut actual)?;
        for (&val, &got) in samples.iter().zip(&actual) {
            let expected = ref_round(val);
            assert_eq!(
                got,
                expected,
                "mismatch for val={val} (0x{:08x})",
                val.to_bits()
            );
        }

        // Verify all tail lengths 0..=25.
        for len in 0..=25 {
            let mut out = vec![0_u16; len];
            IrPixels::F32(&samples[..len]).write_u16_into(&mut out)?;
            assert_eq!(&out[..], &actual[..len]);
        }
        Ok(())
    }

    #[test]
    fn color_conversions_match_scalar_across_all_remainders()
    -> Result<(), Box<dyn std::error::Error>> {
        for pixels in 0..=33_usize {
            let rgb: Vec<u8> = (0..pixels * 3)
                .map(|i| u8::try_from((i * 73 + 19) & 0xFF).unwrap_or(0))
                .collect();
            let bgrx: Vec<u8> = (0..pixels * 4)
                .map(|i| u8::try_from((i * 41 + 7) & 0xFF).unwrap_or(0))
                .collect();

            let mut rgba_from_rgb = vec![0_u8; pixels * 4];
            ColorPixels::Rgb24(&rgb).write_rgba_into(&mut rgba_from_rgb)?;
            for p in 0..pixels {
                assert_eq!(
                    &rgba_from_rgb[p * 4..p * 4 + 4],
                    &[rgb[p * 3], rgb[p * 3 + 1], rgb[p * 3 + 2], 0xFF]
                );
            }

            let mut rgba_from_bgrx = vec![0_u8; pixels * 4];
            ColorPixels::Bgrx32(&bgrx).write_rgba_into(&mut rgba_from_bgrx)?;
            let mut rgb_from_bgrx = vec![0_u8; pixels * 3];
            ColorPixels::Bgrx32(&bgrx).write_rgb_into(&mut rgb_from_bgrx)?;
            let mut direct_rgba_copy = vec![0_u8; pixels * 4];
            ColorPixels::Rgba8(&bgrx).write_rgba_into(&mut direct_rgba_copy)?;
            let mut packed_rgb_from_rgba = vec![0_u8; pixels * 3];
            ColorPixels::Rgba8(&bgrx).write_rgb_into(&mut packed_rgb_from_rgba)?;
            assert_eq!(direct_rgba_copy, bgrx);
            for p in 0..pixels {
                assert_eq!(
                    &rgba_from_bgrx[p * 4..p * 4 + 4],
                    &[bgrx[p * 4 + 2], bgrx[p * 4 + 1], bgrx[p * 4], 0xFF]
                );
                assert_eq!(
                    &rgb_from_bgrx[p * 3..p * 3 + 3],
                    &[bgrx[p * 4 + 2], bgrx[p * 4 + 1], bgrx[p * 4]]
                );
                assert_eq!(
                    &packed_rgb_from_rgba[p * 3..p * 3 + 3],
                    &[bgrx[p * 4], bgrx[p * 4 + 1], bgrx[p * 4 + 2]]
                );
            }
        }
        Ok(())
    }

    #[test]
    fn batch_xyz_projection_matches_scalar_bits_across_odd_widths()
    -> Result<(), Box<dyn std::error::Error>> {
        let intr = DepthIntrinsics {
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
        let x_scale = 1.0_f32 / intr.fx;
        let y_scale = 1.0_f32 / intr.fy;

        for width in [1_usize, 3, 7, 8, 9, 15, 16, 17, 31, 1025] {
            let height = 5_usize;
            let dims = FrameDimensions::new(width, height);
            let n = width * height;
            let u16_src: Vec<u16> = (0..n)
                .map(|i| {
                    if i % 3 == 0 {
                        0
                    } else {
                        u16::try_from(500 + i * 17).unwrap_or(1000)
                    }
                })
                .collect();
            let f32_src: Vec<f32> = (0..n)
                .map(|i| match i % 6 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => f32::NAN,
                    3 => f32::INFINITY,
                    4 => -12.5,
                    _ => 750.25 + f32::from(u16::try_from(i).unwrap_or(0)),
                })
                .collect();

            let mut u16_xyz = vec![0.0_f32; n * 3];
            intr.project_depth_to_xyz_into(
                dims,
                DepthPixels::MillimetersU16(&u16_src),
                &mut u16_xyz,
            )?;
            let mut f32_xyz = vec![0.0_f32; n * 3];
            intr.project_depth_to_xyz_into(
                dims,
                DepthPixels::MillimetersF32(&f32_src),
                &mut f32_xyz,
            )?;

            let mut int_expected = vec![0.0_f32; n * 3];
            let mut float_expected = vec![0.0_f32; n * 3];
            for y in 0..height {
                #[allow(clippy::cast_precision_loss)]
                let yf = (y as f32 - intr.cy) * y_scale;
                for x in 0..width {
                    let idx = y * width + x;
                    #[allow(clippy::cast_precision_loss)]
                    let xf = (x as f32 - intr.cx) * x_scale;
                    if u16_src[idx] > 0 {
                        let d = f32::from(u16_src[idx]);
                        int_expected[idx * 3] = xf * d;
                        int_expected[idx * 3 + 1] = yf * d;
                        int_expected[idx * 3 + 2] = d;
                    }
                    let df = f32_src[idx];
                    if df > 0.0 && df.is_finite() {
                        float_expected[idx * 3] = xf * df;
                        float_expected[idx * 3 + 1] = yf * df;
                        float_expected[idx * 3 + 2] = df;
                    }
                }
            }
            assert_f32_slice_bits_eq(&u16_xyz, &int_expected);
            assert_f32_slice_bits_eq(&f32_xyz, &float_expected);

            // Also verify the portable `Scalar` fallback matches bit-for-bit across all widths.
            let mut u16_scalar = vec![0.0_f32; n * 3];
            let mut f32_scalar = vec![0.0_f32; n * 3];
            project_depth_rows_u16_with_arch(
                pulp::Arch::Scalar,
                &u16_src,
                &mut u16_scalar,
                width,
                intr.cx,
                intr.cy,
                x_scale,
                y_scale,
            );
            project_depth_rows_f32_with_arch(
                pulp::Arch::Scalar,
                &f32_src,
                &mut f32_scalar,
                width,
                intr.cx,
                intr.cy,
                x_scale,
                y_scale,
            );
            assert_f32_slice_bits_eq(&u16_scalar, &int_expected);
            assert_f32_slice_bits_eq(&f32_scalar, &float_expected);
        }
        Ok(())
    }
}
