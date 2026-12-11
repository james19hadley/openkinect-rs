#![forbid(unsafe_code)]

//! Kinect v1 hardware constants, USB IDs, frame mode descriptors, and motor/LED types.

use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign};

/// Accelerometer ticks per 1g (Kionix KXSD9 datasheet, `FREENECT_COUNTS_PER_G`).
pub const COUNTS_PER_G: f64 = 819.0;

/// Standard gravitational acceleration in m/s^2 (`GRAVITY` in `tilt.c`).
pub const GRAVITY: f64 = 9.80665;

/// Maximum depth value in millimeters (`FREENECT_DEPTH_MM_MAX_VALUE`).
pub const DEPTH_MM_MAX_VALUE: u16 = 10_000;

/// Length of millimeter-indexed lookup tables (`FREENECT_DEPTH_MM_MAX_VALUE` as `usize`).
pub const DEPTH_MM_TABLE_LEN: usize = 10_000;

/// Sentinel depth value indicating no depth data in millimeter modes (`FREENECT_DEPTH_MM_NO_VALUE`).
pub const DEPTH_MM_NO_VALUE: u16 = 0;

/// Number of entries in the 11-bit raw disparity LUT (`FREENECT_DEPTH_RAW_MAX_VALUE`).
pub const DEPTH_RAW_MAX_VALUE: usize = 2048;

/// Sentinel raw disparity indicating no depth data (`FREENECT_DEPTH_RAW_NO_VALUE`).
pub const DEPTH_RAW_NO_VALUE: u16 = 2047;

/// Standard Kinect v1 depth frame width in pixels (`DEPTH_X_RES`).
pub const DEPTH_WIDTH: usize = 640;

/// Standard Kinect v1 depth frame height in pixels (`DEPTH_Y_RES`).
pub const DEPTH_HEIGHT: usize = 480;

/// Total pixel count of a standard 640x480 depth frame.
pub const DEPTH_PIXELS: usize = DEPTH_WIDTH * DEPTH_HEIGHT;

/// USB Vendor ID for Microsoft Kinect devices.
pub const VID_MICROSOFT: u16 = 0x045e;

/// USB Product ID for Xbox 360 Kinect audio subdevice.
pub const PID_NUI_AUDIO: u16 = 0x02ad;

/// USB Product ID for Xbox 360 Kinect camera subdevice.
pub const PID_NUI_CAMERA: u16 = 0x02ae;

/// USB Product ID for Xbox 360 Kinect tilt motor subdevice.
pub const PID_NUI_MOTOR: u16 = 0x02b0;

/// USB Product ID for Kinect for Windows v1 camera subdevice.
pub const PID_K4W_CAMERA: u16 = 0x02bf;

/// USB Product ID for Kinect v2 (skipped by `freenect`).
pub const PID_KV2_CAMERA: u16 = 0x02d9;

/// USB Product ID for K4W audio subdevice (primary).
pub const PID_K4W_AUDIO: u16 = 0x02be;

/// USB Product ID for K4W audio subdevice (alt 1).
pub const PID_K4W_AUDIO_ALT_1: u16 = 0x02c3;

/// USB Product ID for K4W audio subdevice (alt 2).
pub const PID_K4W_AUDIO_ALT_2: u16 = 0x02bb;

/// Total wire size of an isochronous depth packet including 12-byte header.
pub const DEPTH_PKTSIZE: usize = 1760;

/// Payload size of an isochronous depth packet excluding 12-byte header.
pub const DEPTH_PKTDSIZE: usize = DEPTH_PKTSIZE - 12;

/// Total wire size of an isochronous video packet including 12-byte header.
pub const VIDEO_PKTSIZE: usize = 1920;

/// Payload size of an isochronous video packet excluding 12-byte header.
pub const VIDEO_PKTDSIZE: usize = VIDEO_PKTSIZE - 12;

/// Stream packet header size in bytes (`struct pkt_hdr`).
pub const PKT_HDR_SIZE: usize = 12;

/// Minimum tilt angle supported by the Kinect motor in degrees.
pub const MIN_TILT_ANGLE: f64 = -31.0;

/// Maximum tilt angle supported by the Kinect motor in degrees.
pub const MAX_TILT_ANGLE: f64 = 31.0;

/// Shutter-width to exposure conversion factor for RGB/Bayer modes (microseconds/tick).
pub const SHUTTER_WIDTH_TO_EXP_RGB: f64 = 54.21;

/// Shutter-width to exposure conversion factor for YUV modes (microseconds/tick).
pub const SHUTTER_WIDTH_TO_EXP_YUV: f64 = 63.25;

/// Subdevice selection flags matching `freenect_device_flags`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceFlags(u8);

impl DeviceFlags {
    /// No subdevices selected.
    pub const NONE: Self = Self(0x00);
    /// Tilt motor and LED subdevice (`FREENECT_DEVICE_MOTOR`).
    pub const MOTOR: Self = Self(0x01);
    /// Depth and color/IR camera subdevice (`FREENECT_DEVICE_CAMERA`).
    pub const CAMERA: Self = Self(0x02);
    /// Microphone array / audio subdevice (`FREENECT_DEVICE_AUDIO`).
    pub const AUDIO: Self = Self(0x04);
    /// All supported subdevices.
    pub const ALL: Self = Self(0x07);

    /// Construct from raw flag bits, masking out unknown bits.
    #[must_use]
    pub const fn from_bits_truncate(bits: u8) -> Self {
        Self(bits & Self::ALL.0)
    }

    /// Raw bit representation.
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Returns `true` if all bits in `other` are set in `self`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `true` if any bit in `other` is set in `self`.
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Set the specified bits.
    pub const fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    /// Clear the specified bits.
    pub const fn remove(&mut self, other: Self) {
        self.0 &= !other.0;
    }
}

impl Default for DeviceFlags {
    /// Matches `freenect_init()` default: `MOTOR | CAMERA`.
    fn default() -> Self {
        Self(Self::MOTOR.0 | Self::CAMERA.0)
    }
}

impl BitOr for DeviceFlags {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for DeviceFlags {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for DeviceFlags {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for DeviceFlags {
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

/// Camera resolution preset (`freenect_resolution`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Resolution {
    /// QVGA (`320x240`).
    Low = 0,
    /// VGA (`640x480`, or `640x488` for IR modes).
    Medium = 1,
    /// SXGA (`1280x1024`).
    High = 2,
}

impl Resolution {
    /// Numeric wire representation matching `freenect_resolution`.
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self as u16
    }
}

/// Video stream pixel format (`freenect_video_format`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum VideoFormat {
    /// Demosaiced RGB24 (`3` bytes/pixel).
    Rgb = 0,
    /// Raw 8-bit GRBG Bayer (`1` byte/pixel).
    Bayer = 1,
    /// Unpacked 8-bit IR (`1` byte/pixel).
    Ir8Bit = 2,
    /// Unpacked 10-bit IR in little-endian `u16` (`2` bytes/pixel).
    Ir10Bit = 3,
    /// Packed 10-bit IR (`10` bits/pixel).
    Ir10BitPacked = 4,
    /// UYVY converted to RGB24 (`3` bytes/pixel).
    YuvRgb = 5,
    /// Raw UYVY (`2` bytes/pixel).
    YuvRaw = 6,
}

/// Depth stream pixel format (`freenect_depth_format`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DepthFormat {
    /// Unpacked 11-bit disparity in `u16` (`2` bytes/pixel).
    Depth11Bit = 0,
    /// Unpacked 10-bit disparity in `u16` (`2` bytes/pixel).
    Depth10Bit = 1,
    /// Packed 11-bit disparity (`11` bits/pixel).
    Depth11BitPacked = 2,
    /// Packed 10-bit disparity (`10` bits/pixel).
    Depth10BitPacked = 3,
    /// Depth in millimeters registered to the `640x480` RGB view (`2` bytes/pixel).
    Registered = 4,
    /// Depth in millimeters in the native IR view (`2` bytes/pixel).
    Mm = 5,
}

/// Descriptor for a supported video or depth frame mode (`freenect_frame_mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FrameMode<F> {
    /// Resolution preset.
    pub resolution: Resolution,
    /// Pixel format.
    pub format: F,
    /// Total output buffer size in bytes.
    pub bytes: usize,
    /// Frame width in pixels.
    pub width: u16,
    /// Frame height in pixels.
    pub height: u16,
    /// Useful bits per pixel.
    pub data_bits_per_pixel: u8,
    /// Padding bits per pixel in the output representation.
    pub padding_bits_per_pixel: u8,
    /// Approximate expected frame rate in Hz.
    pub framerate: u8,
}

impl<F> FrameMode<F> {
    /// Width as `usize`.
    #[must_use]
    pub const fn width_usize(&self) -> usize {
        self.width as usize
    }

    /// Height as `usize`.
    #[must_use]
    pub const fn height_usize(&self) -> usize {
        self.height as usize
    }

    /// Pixel count (`width * height`).
    #[must_use]
    pub const fn pixel_count(&self) -> usize {
        (self.width as usize) * (self.height as usize)
    }
}

/// Supported video frame modes matching `supported_video_modes` in `cameras.c`.
pub const SUPPORTED_VIDEO_MODES: [FrameMode<VideoFormat>; 12] = [
    FrameMode {
        resolution: Resolution::High,
        format: VideoFormat::Rgb,
        bytes: 1280 * 1024 * 3,
        width: 1280,
        height: 1024,
        data_bits_per_pixel: 24,
        padding_bits_per_pixel: 0,
        framerate: 10,
    },
    FrameMode {
        resolution: Resolution::Medium,
        format: VideoFormat::Rgb,
        bytes: 640 * 480 * 3,
        width: 640,
        height: 480,
        data_bits_per_pixel: 24,
        padding_bits_per_pixel: 0,
        framerate: 30,
    },
    FrameMode {
        resolution: Resolution::High,
        format: VideoFormat::Bayer,
        bytes: 1280 * 1024,
        width: 1280,
        height: 1024,
        data_bits_per_pixel: 8,
        padding_bits_per_pixel: 0,
        framerate: 10,
    },
    FrameMode {
        resolution: Resolution::Medium,
        format: VideoFormat::Bayer,
        bytes: 640 * 480,
        width: 640,
        height: 480,
        data_bits_per_pixel: 8,
        padding_bits_per_pixel: 0,
        framerate: 30,
    },
    FrameMode {
        resolution: Resolution::High,
        format: VideoFormat::Ir8Bit,
        bytes: 1280 * 1024,
        width: 1280,
        height: 1024,
        data_bits_per_pixel: 8,
        padding_bits_per_pixel: 0,
        framerate: 10,
    },
    FrameMode {
        resolution: Resolution::Medium,
        format: VideoFormat::Ir8Bit,
        bytes: 640 * 488,
        width: 640,
        height: 488,
        data_bits_per_pixel: 8,
        padding_bits_per_pixel: 0,
        framerate: 30,
    },
    FrameMode {
        resolution: Resolution::High,
        format: VideoFormat::Ir10Bit,
        bytes: 1280 * 1024 * 2,
        width: 1280,
        height: 1024,
        data_bits_per_pixel: 10,
        padding_bits_per_pixel: 6,
        framerate: 10,
    },
    FrameMode {
        resolution: Resolution::Medium,
        format: VideoFormat::Ir10Bit,
        bytes: 640 * 488 * 2,
        width: 640,
        height: 488,
        data_bits_per_pixel: 10,
        padding_bits_per_pixel: 6,
        framerate: 30,
    },
    FrameMode {
        resolution: Resolution::High,
        format: VideoFormat::Ir10BitPacked,
        bytes: 1280 * 1024 * 10 / 8,
        width: 1280,
        height: 1024,
        data_bits_per_pixel: 10,
        padding_bits_per_pixel: 0,
        framerate: 10,
    },
    FrameMode {
        resolution: Resolution::Medium,
        format: VideoFormat::Ir10BitPacked,
        bytes: 640 * 488 * 10 / 8,
        width: 640,
        height: 488,
        data_bits_per_pixel: 10,
        padding_bits_per_pixel: 0,
        framerate: 30,
    },
    FrameMode {
        resolution: Resolution::Medium,
        format: VideoFormat::YuvRgb,
        bytes: 640 * 480 * 3,
        width: 640,
        height: 480,
        data_bits_per_pixel: 24,
        padding_bits_per_pixel: 0,
        framerate: 15,
    },
    FrameMode {
        resolution: Resolution::Medium,
        format: VideoFormat::YuvRaw,
        bytes: 640 * 480 * 2,
        width: 640,
        height: 480,
        data_bits_per_pixel: 16,
        padding_bits_per_pixel: 0,
        framerate: 15,
    },
];

/// Supported depth frame modes matching `supported_depth_modes` in `cameras.c`.
pub const SUPPORTED_DEPTH_MODES: [FrameMode<DepthFormat>; 6] = [
    FrameMode {
        resolution: Resolution::Medium,
        format: DepthFormat::Depth11Bit,
        bytes: 640 * 480 * 2,
        width: 640,
        height: 480,
        data_bits_per_pixel: 11,
        padding_bits_per_pixel: 5,
        framerate: 30,
    },
    FrameMode {
        resolution: Resolution::Medium,
        format: DepthFormat::Depth10Bit,
        bytes: 640 * 480 * 2,
        width: 640,
        height: 480,
        data_bits_per_pixel: 10,
        padding_bits_per_pixel: 6,
        framerate: 30,
    },
    FrameMode {
        resolution: Resolution::Medium,
        format: DepthFormat::Depth11BitPacked,
        bytes: 640 * 480 * 11 / 8,
        width: 640,
        height: 480,
        data_bits_per_pixel: 11,
        padding_bits_per_pixel: 0,
        framerate: 30,
    },
    FrameMode {
        resolution: Resolution::Medium,
        format: DepthFormat::Depth10BitPacked,
        bytes: 640 * 480 * 10 / 8,
        width: 640,
        height: 480,
        data_bits_per_pixel: 10,
        padding_bits_per_pixel: 0,
        framerate: 30,
    },
    FrameMode {
        resolution: Resolution::Medium,
        format: DepthFormat::Registered,
        bytes: 640 * 480 * 2,
        width: 640,
        height: 480,
        data_bits_per_pixel: 16,
        padding_bits_per_pixel: 0,
        framerate: 30,
    },
    FrameMode {
        resolution: Resolution::Medium,
        format: DepthFormat::Mm,
        bytes: 640 * 480 * 2,
        width: 640,
        height: 480,
        data_bits_per_pixel: 16,
        padding_bits_per_pixel: 0,
        framerate: 30,
    },
];

/// Look up a supported video mode matching `res` and `fmt` (`freenect_find_video_mode`).
#[must_use]
pub fn find_video_mode(res: Resolution, fmt: VideoFormat) -> Option<FrameMode<VideoFormat>> {
    SUPPORTED_VIDEO_MODES
        .iter()
        .copied()
        .find(|m| m.resolution == res && m.format == fmt)
}

/// Look up a supported depth mode matching `res` and `fmt` (`freenect_find_depth_mode`).
#[must_use]
pub fn find_depth_mode(res: Resolution, fmt: DepthFormat) -> Option<FrameMode<DepthFormat>> {
    SUPPORTED_DEPTH_MODES
        .iter()
        .copied()
        .find(|m| m.resolution == res && m.format == fmt)
}

/// LED state options (`freenect_led_options`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum LedOption {
    /// Turn LED off.
    Off = 0,
    /// Solid green.
    Green = 1,
    /// Solid red.
    Red = 2,
    /// Solid yellow.
    Yellow = 3,
    /// Blink green (codes 4 and 5 are equivalent on hardware).
    BlinkGreen = 4,
    /// Blink red and yellow alternately.
    BlinkRedYellow = 6,
}

/// Tilt motor movement state (`freenect_tilt_status_code`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TiltStatusCode {
    /// Motor is stopped (`0x00`).
    Stopped,
    /// Motor has hit a physical travel limit (`0x01`).
    Limit,
    /// Motor is currently moving (`0x04`).
    Moving,
    /// Unrecognized status byte reported by firmware.
    Unknown(u8),
}

impl From<u8> for TiltStatusCode {
    fn from(raw: u8) -> Self {
        match raw {
            0x00 => Self::Stopped,
            0x01 => Self::Limit,
            0x04 => Self::Moving,
            other => Self::Unknown(other),
        }
    }
}

impl From<TiltStatusCode> for u8 {
    fn from(code: TiltStatusCode) -> Self {
        match code {
            TiltStatusCode::Stopped => 0x00,
            TiltStatusCode::Limit => 0x01,
            TiltStatusCode::Moving => 0x04,
            TiltStatusCode::Unknown(raw) => raw,
        }
    }
}

/// Decoded accelerometer and tilt motor status (`freenect_raw_tilt_state`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawTiltState {
    /// Raw X-axis accelerometer reading.
    pub accelerometer_x: i16,
    /// Raw Y-axis accelerometer reading.
    pub accelerometer_y: i16,
    /// Raw Z-axis accelerometer reading.
    pub accelerometer_z: i16,
    /// Raw tilt encoder value (half-degrees).
    pub tilt_angle: i8,
    /// Motor movement status code.
    pub tilt_status: TiltStatusCode,
}

impl RawTiltState {
    /// Current tilt angle in degrees relative to the horizon (`freenect_get_tilt_degs`).
    #[must_use]
    pub fn tilt_degs(&self) -> f64 {
        f64::from(self.tilt_angle) / 2.0
    }

    /// Gravity-scaled accelerometer vector `[x, y, z]` in m/s^2 (`freenect_get_mks_accel`).
    #[must_use]
    pub fn mks_accel(&self) -> [f64; 3] {
        [
            f64::from(self.accelerometer_x) / COUNTS_PER_G * GRAVITY,
            f64::from(self.accelerometer_y) / COUNTS_PER_G * GRAVITY,
            f64::from(self.accelerometer_z) / COUNTS_PER_G * GRAVITY,
        ]
    }
}

/// Camera feature flags (`freenect_flag`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Flag {
    /// CMOS register bit `1 << 14`.
    AutoExposure = 1 << 14,
    /// CMOS register bit `1 << 7`.
    AutoFlicker = 1 << 7,
    /// CMOS register bit `1 << 1`.
    AutoWhiteBalance = 1 << 1,
    /// CMOS register bit `1 << 4`.
    RawColor = 1 << 4,
    /// Horizontal mirror for depth stream (`0x17`).
    MirrorDepth = 1 << 16,
    /// Horizontal mirror for video stream (`0x47`).
    MirrorVideo = 1 << 17,
    /// Near mode (Kinect for Windows v1 only).
    NearMode = 1 << 18,
}

/// Device attributes discovered during USB enumeration (`freenect_device_attributes`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceAttributes {
    /// USB serial number string of the camera (or audio sibling for K4W/1473).
    pub camera_serial: String,
}
