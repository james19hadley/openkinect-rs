#![forbid(unsafe_code)]

#[cfg(any(feature = "rusb", feature = "nusb"))]
mod context;
mod controller;
#[cfg(any(feature = "rusb", feature = "nusb"))]
mod controls;
#[cfg(any(feature = "rusb", feature = "nusb"))]
mod handoff;
#[cfg(any(feature = "rusb", feature = "nusb"))]
mod processors;
#[cfg(any(feature = "rusb", feature = "nusb"))]
mod streams;
#[cfg(test)]
mod tests;
#[cfg(any(feature = "rusb", feature = "nusb"))]
mod transport;

#[cfg(any(feature = "rusb", feature = "nusb"))]
pub use context::Freenect2Context;
pub use controller::DeviceController;
#[cfg(any(feature = "rusb", feature = "nusb"))]
pub use streams::Freenect2Device;
#[cfg(any(feature = "rusb", feature = "nusb"))]
pub use transport::UsbBackend;

use crate::calibration::P0Tables;
use crate::depth_packet_stream_parser::DepthPacketStats;
use crate::rgb::RgbOutputFormat;
use crate::rgb_packet_stream_parser::RgbPacketStats;
#[cfg(feature = "wgpu")]
use crate::tof_wgpu::WgpuBackendOptions;
use crate::types::{ColorCameraParams, IrCameraParams};

/// Lifecycle state of a Kinect v2 device (`Freenect2DeviceImpl::State`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceState {
    /// USB handle opened, interfaces not yet claimed/configured.
    Created,
    /// Interfaces claimed, power/delay configured, transfer pools ready (`Open`).
    Open,
    /// Calibration read and USB transfer pools active (`Streaming`).
    Streaming,
    /// Interfaces released and handle closed (`Closed`).
    Closed,
}

impl DeviceState {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Created => "Created",
            Self::Open => "Open",
            Self::Streaming => "Streaming",
            Self::Closed => "Closed",
        }
    }
}

/// Decoded `512x424` IR + depth frame delivered to the user callback.
#[derive(Debug, Clone, Copy)]
pub struct DepthFrame<'a> {
    /// Hardware frame sequence number.
    pub sequence: u32,
    /// Hardware frame timestamp (from the triggering sub-packet footer).
    pub timestamp: u32,
    /// Decoded `512x424` IR amplitude image (`f32`).
    pub ir: &'a [f32],
    /// Decoded `512x424` depth image in millimeters (`f32`, `0.0` / `NaN` when invalid).
    pub depth: &'a [f32],
}

/// Decoded `512x424` IR + depth frame buffers delivered by mutable `Vec<f32>` reference so
/// callbacks can take ownership via `O(1)` [`std::mem::swap`] without copying `1.74 MiB`.
///
/// Swapping in a replacement `Vec<f32>` of length `512 * 424` (`217_088`) keeps subsequent frames
/// zero-allocation. When [`WgpuDepthOutputMode::UndistortAndColorDepthMap`] is active on a `wgpu`
/// depth processor, [`Self::depth`] is already undistorted and [`Self::color_depth_map`] provides
/// the occlusion-filtered `512x424` `i32` lookup table ready for
/// [`crate::Registration::gather_registered_rgb_from_cdm`].
#[derive(Debug)]
pub struct DepthFrameSwap<'a> {
    /// Hardware frame sequence number.
    pub sequence: u32,
    /// Hardware frame timestamp (from the triggering sub-packet footer).
    pub timestamp: u32,
    /// Reusable `512x424` IR amplitude buffer (`217_088` floats).
    pub ir: &'a mut Vec<f32>,
    /// Reusable `512x424` depth buffer in millimeters (`217_088` floats).
    pub depth: &'a mut Vec<f32>,
    /// Optional reusable `512x424` occlusion-filtered `color_depth_map` (`217_088` `i32`s)
    /// populated by fused `wgpu` registration (`WgpuDepthOutputMode::UndistortAndColorDepthMap`).
    pub color_depth_map: Option<&'a mut Vec<i32>>,
}

/// Decoded `1920x1080` `BGRX` color frame delivered to the user callback.
#[derive(Debug, Clone, Copy)]
pub struct ColorFrame<'a> {
    /// Hardware frame sequence number.
    pub sequence: u32,
    /// Hardware frame timestamp.
    pub timestamp: u32,
    /// Reported color camera exposure.
    pub exposure: f32,
    /// Reported color camera gain.
    pub gain: f32,
    /// Reported color camera gamma.
    pub gamma: f32,
    /// Decoded `1920x1080` `BGRX` pixels (`8_294_400` bytes).
    pub bgrx: &'a [u8],
}

/// Decoded `1920x1080` 4-byte-per-pixel color frame buffer delivered by mutable `Vec<u8>` reference
/// so callbacks can take ownership via `O(1)` [`std::mem::swap`] without copying `8.29 MiB`.
///
/// Pixel layout matches [`Self::format`] (default [`RgbOutputFormat::Bgrx`]). Swapping in a
/// replacement `Vec<u8>` of length `8_294_400` keeps subsequent frames zero-allocation.
#[derive(Debug)]
pub struct ColorFrameSwap<'a> {
    /// Hardware frame sequence number.
    pub sequence: u32,
    /// Hardware frame timestamp.
    pub timestamp: u32,
    /// Reported color camera exposure.
    pub exposure: f32,
    /// Reported color camera gain.
    pub gain: f32,
    /// Reported color camera gamma.
    pub gamma: f32,
    /// Output pixel format of [`Self::pixels`].
    pub format: RgbOutputFormat,
    /// Reusable `1920x1080` 4-byte-per-pixel color buffer (`8_294_400` bytes).
    pub pixels: &'a mut Vec<u8>,
}

/// Backpressure policy when a new USB frame completes while the async decode worker is still
/// processing the previous frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PacketDropPolicy {
    /// Latest-frame mailbox (default): stage the newly completed frame in the dedicated handoff
    /// slot in `O(1)` (overwriting any unconsumed earlier queued frame) so the worker immediately
    /// decodes the freshest frame upon finishing, eliminating transient 30 -> 15 FPS drop cliffs.
    #[default]
    OverwriteLatest,
    /// Legacy `libfreenect2` `ready()` gating: drop any incoming frame that completes while the
    /// worker thread is busy processing the previous frame.
    DropWhenBusy,
}

/// Aggregate USB stream assembly and decode telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StreamStats {
    /// Depth packet stream parser loss/error telemetry.
    pub depth: DepthPacketStats,
    /// RGB packet stream parser loss/error telemetry.
    pub rgb: RgbPacketStats,
    /// Depth `ToF` processing failures (`CpuDepthPacketProcessor::process`).
    pub depth_process_errors: u64,
    /// RGB JPEG decoding failures (`RgbPacketProcessor::process`).
    pub rgb_decode_errors: u64,
}

/// Output processing mode for the `wgpu` GPU `ToF` depth pipeline on [`Freenect2Device`].
#[cfg(feature = "wgpu")]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum WgpuDepthOutputMode {
    /// Raw `512x424` `ToF` depth (default, matching CPU/KDE backends).
    #[default]
    Raw,
    /// Single-submission fused GPU `ToF` + depth undistortion
    /// (`WgpuRegistration::process_tof_and_undistort`).
    Undistort,
    /// Single-submission fused GPU `ToF` + depth undistortion + occlusion-filtered
    /// `color_depth_map` (`WgpuRegistration::process_tof_and_color_depth_map`, zero `8.29 MiB`
    /// `PCIe` RGB upload).
    UndistortAndColorDepthMap,
}

/// Selection of the Kinect v2 `ToF` depth computation backend for `Freenect2Device`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DepthProcessorBackend {
    /// Reference scalar CPU `ToF` processor (`CpuDepthPacketProcessor`).
    #[default]
    Cpu,
    /// Extended-range (`> 4.5 m`) CPU Kernel Density Estimation phase unwrapping (`KdeDepthPacketProcessor`).
    Kde,
    /// GPU `wgpu` WGSL compute `ToF` processor (`WgpuDepthPacketProcessor`, requires `--features wgpu`).
    #[cfg(feature = "wgpu")]
    Wgpu(WgpuBackendOptions),
}

/// Calibration and firmware metadata retrieved from the device during `start_streams`.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceCalibration {
    /// Device firmware version string (`FirmwareVersionResponse`).
    pub firmware_version: String,
    /// Serial number reported by firmware command `0x22 / 0x01`.
    pub protocol_serial: String,
    /// IR camera intrinsic & distortion parameters.
    pub ir_params: IrCameraParams,
    /// Color camera intrinsic & depth-to-color mapping parameters.
    pub color_params: ColorCameraParams,
    /// Vertically-flipped `P0` phase-offset tables.
    pub p0_tables: P0Tables,
}
