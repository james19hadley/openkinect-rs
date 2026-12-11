//! USB transport layer for Kinect v1 (`camera`, `motor`, `audio`).

#[cfg(any(feature = "rusb", feature = "nusb"))]
pub mod control;
pub mod device;
pub mod discovery;
#[cfg(feature = "rusb")]
mod iso;
#[cfg(feature = "nusb")]
mod nusb_backend;
#[cfg(all(feature = "nusb", target_os = "linux"))]
mod nusb_iso;

pub use device::DepthFrame;
#[cfg(any(feature = "rusb", feature = "nusb"))]
pub use device::{FreenectContext, KinectDevice, UsbBackend};
#[cfg(feature = "rusb")]
pub use discovery::{count_devices, list_device_attributes};
pub use discovery::{is_audio_ids, is_camera_ids, is_motor_ids};
