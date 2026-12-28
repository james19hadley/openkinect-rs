//! Pure-Rust port of `OpenKinect/libfreenect2` (Kinect v2, v0.2.1).

#![deny(unsafe_code)]

pub mod calibration;
pub mod depth_packet_stream_parser;
pub mod error;
pub(crate) mod pool;
pub mod protocol;
pub mod registration;
#[cfg(feature = "wgpu")]
pub mod registration_wgpu;
pub mod rgb;
pub mod rgb_packet_stream_parser;
pub mod sync;
pub mod tof_cpu;
pub mod tof_kde;
#[cfg(feature = "wgpu")]
pub mod tof_wgpu;
pub mod types;
pub mod usb;

pub use calibration::{
    DEPTH_CAMERA_PARAMS_RESPONSE_SIZE, DepthCameraParamsResponse, P0_TABLES_HEADER_SIZE,
    P0_TABLES_RESPONSE_SIZE, P0Tables, P0TablesHeader, RGB_CAMERA_PARAMS_RESPONSE_SIZE,
    RgbCameraParamsResponse, parse_color_camera_params, parse_ir_camera_params,
    parse_p0_tables_into,
};
pub use depth_packet_stream_parser::{
    DEPTH_ALL_SUBSEQUENCES_MASK, DEPTH_PACKET_LOSS_INTERVAL, DEPTH_SUBPACKET_FOOTER_SIZE,
    DEPTH_SUBPACKET_FULL_SIZE, DepthPacketStats, DepthPacketStreamParser, DepthStreamPacket,
    DepthSubPacketFooter,
};
pub use error::{Freenect2Error, MissingCalibration, ProtocolError, UsbError};
pub use protocol::{
    COLOR_SETTING_RESPONSE_SIZE, COMMAND_HEADER_SIZE, COMMAND_MAGIC, COMMAND_MAX_PARAMS,
    COMMAND_MAX_SIZE, ColorSettingResponse, CommandWireSpec, FIRMWARE_MAIN_SUBSYSTEM_INDEX,
    FIRMWARE_SUBSYSTEM_MAX_COUNT, FIRMWARE_SUBSYSTEM_RECORD_SIZE,
    FIRMWARE_VERSION_MIN_RESPONSE_SIZE, FirmwareCommand, FirmwareSubsystemVersion,
    FirmwareVersionResponse, READ_DATA_PAGE_MAX_RESP, READ_FIRMWARE_VERSIONS_MAX_RESP,
    READ_HARDWARE_INFO_MAX_RESP, READ_SERIAL_NUMBER_MAX_RESP, RESPONSE_COMPLETE_LENGTH,
    RESPONSE_COMPLETE_MAGIC, RawCommand, ResponseComplete, STATUS_RESPONSE_SIZE,
    SerialNumberResponse, is_response_complete, parse_serial_number, parse_status_0x090000,
};
pub use registration::{
    BIGDEPTH_HEIGHT, BIGDEPTH_PIXELS, BIGDEPTH_WIDTH, REGISTERED_FRAME_BYTES, Registration,
};
#[cfg(feature = "wgpu")]
pub use registration_wgpu::WgpuRegistration;
pub use rgb::{
    RgbOutputFormat, RgbPacketProcessor, active_jpeg_backend, decode_rgb_jpeg_into,
    decode_rgb_jpeg_into_format, decode_rgb_jpeg_rgba_into,
};
pub use rgb_packet_stream_parser::{
    RGB_PACKET_FOOTER_SIZE, RGB_PACKET_MAGIC_9999, RGB_PACKET_MAGIC_BBBB,
    RGB_PACKET_MIN_TOTAL_SIZE, RGB_RAW_PACKET_HEADER_SIZE, RGB_STREAM_BUFFER_CAPACITY,
    RawRgbPacketHeader, RgbPacketFooter, RgbPacketStats, RgbPacketStreamParser, RgbStreamPacket,
};
pub use sync::{SyncMultiFrameReceiver, SyncedFramePair};
pub use tof_cpu::{
    CpuDepthPacketProcessor, DEPTH_LUT_SIZE, DEPTH_MIN_PACKET_BYTES, DEPTH_PACKET_BYTES,
    DEPTH_PACKET_SUBFRAMES, DEPTH_STAGE1_SUBFRAMES, DEPTH_SUBFRAME_BYTES, DEPTH_SUBFRAME_ROW_BYTES,
    DEPTH_SUBFRAME_ROW_WORDS, DepthProcessorConfig, DepthProcessorParams, IrCameraTables,
    decode_pixel_measurement,
};
pub use tof_kde::{KdeDepthPacketProcessor, KdeParams};
#[cfg(feature = "wgpu")]
pub use tof_wgpu::{WgpuBackendOptions, WgpuDepthPacketProcessor};
pub use types::{
    COLOR_BGRX_BYTES_PER_PIXEL, COLOR_FRAME_BYTES, COLOR_HEIGHT, COLOR_PIXELS, COLOR_WIDTH,
    ColorCameraParams, ColorSettingCommandType, DEPTH_HEIGHT, DEPTH_PIXELS, DEPTH_WIDTH,
    IrCameraParams, LedSettings, PID_KINECT2, PID_KINECT2_PREVIEW, RGB_COEFF_TABLE_COLS,
    RGB_COEFF_TABLE_ROWS, RGB_COEFF_TABLE1_LEN, RGB_COEFF_TABLE2_LEN, VID_MICROSOFT,
};
#[cfg(feature = "wgpu")]
pub use usb::WgpuDepthOutputMode;
pub use usb::{
    ColorFrame, ColorFrameSwap, CommandTransaction, DepthFrame, DepthFrameSwap,
    DepthProcessorBackend, DeviceCalibration, DeviceController, DeviceState, Kinect2DeviceInfo,
    PacketDropPolicy, StreamStats, TransferPoolConfig, UsbControl,
};
#[cfg(any(feature = "rusb", feature = "nusb"))]
pub use usb::{Freenect2Context, Freenect2Device, UsbBackend};
