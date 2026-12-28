#![deny(unsafe_code)]

//! USB 3.0 transport, firmware command transaction, control setup, and async transfer pool layer
//! for Kinect v2.

pub mod command_transaction;
pub mod control;
pub mod device;
pub mod discovery;
#[cfg(feature = "rusb")]
pub mod event_loop;
#[cfg(feature = "nusb")]
mod nusb_backend;
#[cfg(all(feature = "nusb", target_os = "linux"))]
mod nusb_iso;
mod transfer_pool;

pub use command_transaction::{
    BulkTransport, CommandTransaction, DEFAULT_COMMAND_TIMEOUT, execute_command_transaction,
};
#[cfg(feature = "rusb")]
pub use control::find_ir_max_iso_packet_size;
pub use control::{
    CONTROL_AND_RGB_INTERFACE_ID, ControlTransport, DEFAULT_SEL_LATENCY_PAYLOAD,
    DEFAULT_USB_CONTROL_TIMEOUT, DT_SS_ENDPOINT_COMPANION, EP_CMD_IN, EP_CMD_OUT, EP_INTERRUPT_IN,
    EP_IR_IN, EP_RGB_IN, FEATURE_FUNCTION_SUSPEND, FEATURE_U1_ENABLE, FEATURE_U2_ENABLE,
    FUNCTION_SUSPEND_WINDEX_DISABLED, FUNCTION_SUSPEND_WINDEX_ENABLED, IR_ALT_SETTING_DISABLED,
    IR_ALT_SETTING_ENABLED, IR_INTERFACE_ID, ISOCH_DELAY_NS, InterfaceState, KINECT2_CONFIG_ID,
    MIN_IR_MAX_ISO_PACKET_SIZE, USB_REQ_SET_FEATURE, USB_REQ_SET_ISOCH_DELAY, USB_REQ_SET_SEL,
    UsbControl, parse_ss_endpoint_companion_wbytes_per_interval,
};
#[cfg(feature = "wgpu")]
pub use device::WgpuDepthOutputMode;
pub use device::{
    ColorFrame, ColorFrameSwap, DepthFrame, DepthFrameSwap, DepthProcessorBackend,
    DeviceCalibration, DeviceController, DeviceState, PacketDropPolicy, StreamStats,
};
#[cfg(any(feature = "rusb", feature = "nusb"))]
pub use device::{Freenect2Context, Freenect2Device, UsbBackend};
pub use discovery::{
    Kinect2DeviceInfo, MIN_LINUX_LIBUSB_NANO, check_libusb_version_tuple, is_kinect2_ids,
};
#[cfg(feature = "rusb")]
pub use discovery::{check_libusb_version, enumerate_kinect2_devices};
#[cfg(feature = "rusb")]
pub use event_loop::EventLoop;
#[cfg(feature = "rusb")]
pub use transfer_pool::TransferPool;
pub use transfer_pool::{TransferKind, TransferPoolConfig};
