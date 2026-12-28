#![forbid(unsafe_code)]

//! High-level Kinect v1 context, device handle, and zero-allocation streaming pipelines.

#[cfg(any(feature = "rusb", feature = "nusb"))]
mod context;
#[cfg(any(feature = "rusb", feature = "nusb"))]
mod control_ops;
#[cfg(any(feature = "rusb", feature = "nusb"))]
mod open;
#[cfg(any(feature = "rusb", feature = "nusb"))]
mod streams;
#[cfg(all(test, any(feature = "rusb", feature = "nusb")))]
mod tests;

#[cfg(any(feature = "rusb", feature = "nusb"))]
pub use context::{FreenectContext, UsbBackend};

/// Typed view over a completed depth frame passed to the depth stream callback.
#[derive(Debug, Clone, Copy)]
pub enum DepthFrame<'a> {
    /// Unpacked `u16` samples (`Depth11Bit`, `Depth10Bit`, `Mm`, `Registered`), `307_200` pixels.
    U16(&'a [u16]),
    /// Packed raw bytes (`Depth11BitPacked`, `Depth10BitPacked`).
    Packed(&'a [u8]),
}

impl<'a> DepthFrame<'a> {
    /// Returns the `u16` pixel slice if this frame is an unpacked or millimeter format.
    #[must_use]
    pub const fn as_u16(self) -> Option<&'a [u16]> {
        match self {
            Self::U16(slice) => Some(slice),
            Self::Packed(_) => None,
        }
    }

    /// Returns the raw byte slice if this frame is a packed format.
    #[must_use]
    pub const fn as_packed(self) -> Option<&'a [u8]> {
        match self {
            Self::Packed(slice) => Some(slice),
            Self::U16(_) => None,
        }
    }
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
use std::sync::{Arc, Mutex};

#[cfg(any(feature = "rusb", feature = "nusb"))]
use crate::lut::ZeroPlaneInfo;
#[cfg(any(feature = "rusb", feature = "nusb"))]
use crate::registration::{RegInfo, RegPadInfo, Registration};
#[cfg(any(feature = "rusb", feature = "nusb"))]
use crate::types::{DepthFormat, DeviceFlags, FrameMode, RawTiltState, VideoFormat};

#[cfg(any(feature = "rusb", feature = "nusb"))]
use self::context::{ContextBackend, LiveControl, LiveIso};
#[cfg(any(feature = "rusb", feature = "nusb"))]
use self::streams::{DepthCallback, DepthPipeline, VideoCallback, VideoPipeline};

/// An opened Kinect v1 device supporting streaming, motor tilt, LED, and accelerometer control.
#[cfg(any(feature = "rusb", feature = "nusb"))]
pub struct KinectDevice {
    ctx: ContextBackend,
    cam: Option<LiveControl>,
    cam_pid: u16,
    cam_tag: u16,
    #[cfg_attr(not(feature = "rusb"), allow(dead_code))]
    detached_cam_kernel_driver: bool,
    #[cfg(all(feature = "nusb", target_os = "linux"))]
    nusb_cam_sysfs: Option<std::path::PathBuf>,
    motor: Option<LiveControl>,
    audio: Option<LiveControl>,
    motor_control_with_audio_enabled: bool,
    alt_motor_tag: u32,
    enabled_subdevices: DeviceFlags,
    depth_mode: FrameMode<DepthFormat>,
    video_mode: FrameMode<VideoFormat>,
    reg_info: RegInfo,
    reg_pad_info: RegPadInfo,
    zero_plane_info: ZeroPlaneInfo,
    const_shift: f64,
    raw_state: RawTiltState,
    depth_cb: Option<DepthCallback>,
    video_cb: Option<VideoCallback>,
    depth_iso: Option<LiveIso>,
    video_iso: Option<LiveIso>,
    depth_pipeline: Option<Arc<Mutex<DepthPipeline>>>,
    video_pipeline: Option<Arc<Mutex<VideoPipeline>>>,
    #[cfg(test)]
    mock_iso_next: Mutex<Option<LiveIso>>,
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
impl KinectDevice {
    /// Subdevices successfully opened for this device (`freenect_enabled_subdevices`).
    #[must_use]
    pub const fn enabled_subdevices(&self) -> DeviceFlags {
        self.enabled_subdevices
    }

    /// Active depth stream mode.
    #[must_use]
    pub const fn depth_mode(&self) -> FrameMode<DepthFormat> {
        self.depth_mode
    }

    /// Active video stream mode.
    #[must_use]
    pub const fn video_mode(&self) -> FrameMode<VideoFormat> {
        self.video_mode
    }

    /// Build a standalone [`Registration`] instance from the device's fetched calibration.
    #[must_use]
    pub fn registration(&self) -> Registration {
        Registration::new(
            self.reg_info,
            self.reg_pad_info,
            self.zero_plane_info,
            self.const_shift,
        )
    }
}
