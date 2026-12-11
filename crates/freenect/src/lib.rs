//! Idiomatic Rust port of `OpenKinect/libfreenect` (Kinect v1, v0.6.4).

#![deny(unsafe_code)]
#![warn(missing_docs)]

pub mod bayer;
pub mod error;
pub mod lut;
pub mod protocol;
pub mod registration;
pub mod types;
pub mod unpack;
pub mod usb;
pub mod video;

pub use error::{FreenectError, ProtocolError, UsbError};
pub use lut::{DEFAULT_KINECT_RCMOS_DIST, DepthLut, ZeroPlaneInfo, raw_to_mm};
pub use protocol::{CompletedFrame, FirmwareHeader, PacketAssembler, StreamPacketHeader};
pub use registration::{RegInfo, RegPadInfo, Registration};
pub use types::{
    COUNTS_PER_G, DEPTH_HEIGHT, DEPTH_MM_MAX_VALUE, DEPTH_MM_NO_VALUE, DEPTH_MM_TABLE_LEN,
    DEPTH_PIXELS, DEPTH_PKTDSIZE, DEPTH_PKTSIZE, DEPTH_RAW_MAX_VALUE, DEPTH_RAW_NO_VALUE,
    DEPTH_WIDTH, DepthFormat, DeviceAttributes, DeviceFlags, Flag, FrameMode, GRAVITY, LedOption,
    MAX_TILT_ANGLE, MIN_TILT_ANGLE, PID_K4W_AUDIO, PID_K4W_AUDIO_ALT_1, PID_K4W_AUDIO_ALT_2,
    PID_K4W_CAMERA, PID_KV2_CAMERA, PID_NUI_AUDIO, PID_NUI_CAMERA, PID_NUI_MOTOR, PKT_HDR_SIZE,
    RawTiltState, Resolution, SUPPORTED_DEPTH_MODES, SUPPORTED_VIDEO_MODES, TiltStatusCode,
    VID_MICROSOFT, VIDEO_PKTDSIZE, VIDEO_PKTSIZE, VideoFormat, find_depth_mode, find_video_mode,
};
pub use usb::DepthFrame;
#[cfg(any(feature = "rusb", feature = "nusb"))]
pub use usb::{FreenectContext, KinectDevice, UsbBackend};
