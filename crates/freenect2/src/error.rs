#![forbid(unsafe_code)]

use core::fmt;

use thiserror::Error;

/// Required calibration tables that have not yet been loaded into a depth processor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissingCalibration {
    /// `P0` phase-offset tables (and derived trigonometry tables).
    P0Tables,
    /// Undistorted `X`/`Z` projection tables derived from `IrCameraParams`.
    XzTables,
}

impl fmt::Display for MissingCalibration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::P0Tables => f.write_str("P0 phase-offset tables"),
            Self::XzTables => f.write_str("IR camera X/Z projection tables"),
        }
    }
}

/// Top-level errors returned by `freenect2` firmware protocol, calibration, and `ToF` operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum Freenect2Error {
    /// Caller-supplied slice length did not match the expected element count.
    #[error("invalid buffer length: expected {expected} elements, got {actual}")]
    InvalidBufferLength {
        /// Required element count.
        expected: usize,
        /// Actual element count provided.
        actual: usize,
    },

    /// `IrCameraParams` contained zero focal length or non-finite values.
    #[error("invalid IR camera parameters: {reason}")]
    InvalidIrCameraParams {
        /// Reason the IR intrinsic parameters cannot be used.
        reason: &'static str,
    },

    /// `ColorCameraParams` contained zero critical denominators (`fx`, `shift_d`) or non-finite values.
    #[error("invalid color camera parameters: {reason}")]
    InvalidColorCameraParams {
        /// Reason the color calibration parameters cannot be used.
        reason: &'static str,
    },

    /// Pixel coordinate was outside the expected frame dimensions.
    #[error("pixel coordinate ({x}, {y}) out of bounds for {width}x{height} frame")]
    InvalidPixelCoordinate {
        /// Column (`x`) coordinate.
        x: usize,
        /// Row (`y`) coordinate.
        y: usize,
        /// Frame width.
        width: usize,
        /// Frame height.
        height: usize,
    },

    /// Decoded JPEG image dimensions did not match the expected `1920x1080` color frame.
    #[error(
        "unexpected JPEG color dimensions: expected {expected_width}x{expected_height}, got {actual_width}x{actual_height}"
    )]
    UnexpectedColorDimensions {
        /// Expected frame width (`1920`).
        expected_width: usize,
        /// Expected frame height (`1080`).
        expected_height: usize,
        /// Decoded JPEG width.
        actual_width: usize,
        /// Decoded JPEG height.
        actual_height: usize,
    },

    /// JPEG header or entropy stream decoding failed.
    #[error("JPEG decode error: {reason}")]
    JpegDecode {
        /// Underlying JPEG decoder failure description.
        reason: String,
    },

    /// Depth processing was invoked before required calibration tables were loaded.
    #[error("depth processor missing required calibration: {0}")]
    MissingCalibration(MissingCalibration),

    /// Binary firmware command or response protocol failure.
    #[error("protocol error: {0}")]
    Protocol(#[from] ProtocolError),

    /// Underlying USB transport failure (`rusb`, `nusb`, or Linux `usbfs`).
    #[error("USB error: {0}")]
    Usb(#[from] UsbError),

    /// System `libusb` version is too old for large `SuperSpeed` isochronous buffers on Linux.
    #[error(
        "unsupported libusb version {major}.{minor}.{micro}.{nano}: large isochronous buffers require nano >= 10952"
    )]
    UnsupportedLibusbVersion {
        /// Major version.
        major: u16,
        /// Minor version.
        minor: u16,
        /// Micro version.
        micro: u16,
        /// Nano version.
        nano: u16,
    },

    /// Requested Kinect v2 USB device could not be found.
    #[error("Kinect v2 device not found: {0}")]
    DeviceNotFound(String),

    /// Requested Kinect v2 USB device is already open in this context.
    #[error("Kinect v2 device @{bus}:{address} is already open")]
    DeviceAlreadyOpen {
        /// USB bus number.
        bus: u8,
        /// USB device address.
        address: u8,
    },

    /// Device lifecycle method was called in an incompatible state.
    #[error("invalid device state: expected {expected}, got {actual}")]
    InvalidDeviceState {
        /// Required state name.
        expected: &'static str,
        /// Actual state name.
        actual: &'static str,
    },

    /// Endpoint `0x84` `SuperSpeed` companion descriptor reported an insufficient packet size.
    #[error(
        "IR endpoint 0x84 max isochronous packet size {actual} is smaller than required {expected}"
    )]
    IsoPacketSizeTooSmall {
        /// Minimum required packet size (`0x8400`).
        expected: usize,
        /// Observed packet size from USB descriptors.
        actual: usize,
    },

    /// Every transfer submission in a USB transfer pool failed.
    #[error("all {count} USB transfer submissions failed on endpoint 0x{endpoint:02x}")]
    TransferPoolSubmitFailed {
        /// USB endpoint address.
        endpoint: u8,
        /// Total transfer count in the pool.
        count: usize,
    },

    /// Async USB transfer pool observed device disconnection (`LIBUSB_TRANSFER_NO_DEVICE` / unexpected cancel).
    #[error("USB device disconnected")]
    DeviceDisconnected,

    /// No suitable GPU adapter was found for `wgpu` `ToF` processing.
    #[error("wgpu GPU adapter unavailable: {0}")]
    GpuAdapterUnavailable(String),

    /// Creating a `wgpu` logical GPU device or queue failed.
    #[error("wgpu GPU device request failed: {0}")]
    GpuDeviceRequest(String),

    /// Executing or reading back `wgpu` GPU compute buffers failed.
    #[error("wgpu GPU compute execution failed: {0}")]
    GpuExecution(String),
}

impl From<zune_jpeg::errors::DecodeErrors> for Freenect2Error {
    fn from(err: zune_jpeg::errors::DecodeErrors) -> Self {
        Self::JpegDecode {
            reason: err.to_string(),
        }
    }
}

/// Backend-independent USB transport errors mapped from `rusb`, `nusb`, or Linux `usbfs`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum UsbError {
    /// Input/output error.
    #[error("input/output error")]
    Io,
    /// Invalid parameter.
    #[error("invalid parameter")]
    InvalidParam,
    /// Access denied (insufficient permissions).
    #[error("access denied (insufficient permissions)")]
    Access,
    /// No such device (disconnected or unplugged).
    #[error("no such device (it may have been disconnected)")]
    NoDevice,
    /// Entity or interface/descriptor not found.
    #[error("entity not found")]
    NotFound,
    /// Resource busy.
    #[error("resource busy")]
    Busy,
    /// Operation timed out.
    #[error("operation timed out")]
    Timeout,
    /// Buffer or packet overflow.
    #[error("overflow")]
    Overflow,
    /// Pipe error (endpoint stalled or halted).
    #[error("pipe error")]
    Pipe,
    /// System call interrupted.
    #[error("system call interrupted")]
    Interrupted,
    /// Insufficient memory.
    #[error("insufficient memory")]
    NoMem,
    /// Operation not supported or unimplemented on this platform or USB backend.
    #[error("operation not supported or unimplemented")]
    NotSupported,
    /// Backend transfer failure details.
    #[error("transfer failed: {0}")]
    Transfer(String),
    /// Uncategorized USB backend error.
    #[error("{0}")]
    Other(String),
}

impl UsbError {
    /// Map a standard OS/errno [`std::io::Error`] into a backend-independent [`UsbError`].
    #[must_use]
    pub fn from_io_error(err: &std::io::Error) -> Self {
        use std::io::ErrorKind;

        match err.kind() {
            ErrorKind::PermissionDenied => Self::Access,
            ErrorKind::NotFound => Self::NotFound,
            ErrorKind::NotConnected => Self::NoDevice,
            ErrorKind::ResourceBusy => Self::Busy,
            ErrorKind::TimedOut => Self::Timeout,
            ErrorKind::Interrupted => Self::Interrupted,
            ErrorKind::InvalidInput => Self::InvalidParam,
            ErrorKind::OutOfMemory => Self::NoMem,
            ErrorKind::Unsupported => Self::NotSupported,
            ErrorKind::BrokenPipe => Self::Pipe,
            _ => Self::from_raw_os_error_fallback(err),
        }
    }

    fn from_raw_os_error_fallback(err: &std::io::Error) -> Self {
        #[cfg(target_os = "linux")]
        {
            match err.raw_os_error() {
                Some(code) if code == libc_errno::EACCES || code == libc_errno::EPERM => {
                    return Self::Access;
                }
                Some(code) if code == libc_errno::ENODEV || code == libc_errno::ENXIO => {
                    return Self::NoDevice;
                }
                Some(code) if code == libc_errno::ENOENT => return Self::NotFound,
                Some(code) if code == libc_errno::EBUSY => return Self::Busy,
                Some(code) if code == libc_errno::ETIMEDOUT => return Self::Timeout,
                Some(code) if code == libc_errno::EOVERFLOW => return Self::Overflow,
                Some(code) if code == libc_errno::EPIPE => return Self::Pipe,
                Some(code) if code == libc_errno::EINTR => return Self::Interrupted,
                Some(code) if code == libc_errno::ENOMEM => return Self::NoMem,
                Some(code) if code == libc_errno::EINVAL => return Self::InvalidParam,
                Some(code) if code == libc_errno::EOPNOTSUPP || code == libc_errno::ENOSYS => {
                    return Self::NotSupported;
                }
                Some(code) if code == libc_errno::EIO => return Self::Io,
                _ => {}
            }
        }
        Self::Other(err.to_string())
    }
}

#[cfg(target_os = "linux")]
mod libc_errno {
    pub const EPERM: i32 = 1;
    pub const ENOENT: i32 = 2;
    pub const EINTR: i32 = 4;
    pub const EIO: i32 = 5;
    pub const ENXIO: i32 = 6;
    pub const ENOMEM: i32 = 12;
    pub const EACCES: i32 = 13;
    pub const EBUSY: i32 = 16;
    pub const ENODEV: i32 = 19;
    pub const EINVAL: i32 = 22;
    pub const EPIPE: i32 = 32;
    pub const ENOSYS: i32 = 38;
    pub const EOVERFLOW: i32 = 75;
    pub const EOPNOTSUPP: i32 = 95;
    pub const ETIMEDOUT: i32 = 110;
}

#[cfg(feature = "rusb")]
impl From<rusb::Error> for UsbError {
    fn from(err: rusb::Error) -> Self {
        match err {
            rusb::Error::Io => Self::Io,
            rusb::Error::InvalidParam => Self::InvalidParam,
            rusb::Error::Access => Self::Access,
            rusb::Error::NoDevice => Self::NoDevice,
            rusb::Error::NotFound => Self::NotFound,
            rusb::Error::Busy => Self::Busy,
            rusb::Error::Timeout => Self::Timeout,
            rusb::Error::Overflow => Self::Overflow,
            rusb::Error::Pipe => Self::Pipe,
            rusb::Error::Interrupted => Self::Interrupted,
            rusb::Error::NoMem => Self::NoMem,
            rusb::Error::NotSupported => Self::NotSupported,
            rusb::Error::BadDescriptor => Self::Other("bad descriptor".to_owned()),
            rusb::Error::Other => Self::Other("other rusb error".to_owned()),
        }
    }
}

#[cfg(feature = "rusb")]
impl From<rusb::Error> for Freenect2Error {
    fn from(err: rusb::Error) -> Self {
        Self::Usb(UsbError::from(err))
    }
}

#[cfg(feature = "nusb")]
impl From<nusb::Error> for UsbError {
    fn from(err: nusb::Error) -> Self {
        match err.kind() {
            nusb::ErrorKind::Disconnected => Self::NoDevice,
            nusb::ErrorKind::Busy => Self::Busy,
            nusb::ErrorKind::PermissionDenied => Self::Access,
            nusb::ErrorKind::NotFound => Self::NotFound,
            nusb::ErrorKind::Unsupported => Self::NotSupported,
            nusb::ErrorKind::Other | _ => Self::Other(err.to_string()),
        }
    }
}

#[cfg(feature = "nusb")]
impl From<nusb::Error> for Freenect2Error {
    fn from(err: nusb::Error) -> Self {
        Self::Usb(UsbError::from(err))
    }
}

#[cfg(feature = "nusb")]
impl From<nusb::transfer::TransferError> for UsbError {
    fn from(err: nusb::transfer::TransferError) -> Self {
        match err {
            nusb::transfer::TransferError::Cancelled => Self::Timeout,
            nusb::transfer::TransferError::Stall => Self::Pipe,
            nusb::transfer::TransferError::Disconnected => Self::NoDevice,
            nusb::transfer::TransferError::Fault => Self::Io,
            nusb::transfer::TransferError::InvalidArgument => Self::InvalidParam,
            nusb::transfer::TransferError::Unknown(code) => Self::Transfer(format!("os={code}")),
        }
    }
}

#[cfg(feature = "nusb")]
impl From<nusb::transfer::TransferError> for Freenect2Error {
    fn from(err: nusb::transfer::TransferError) -> Self {
        Self::Usb(UsbError::from(err))
    }
}

#[cfg(feature = "nusb")]
impl From<nusb::ActiveConfigurationError> for UsbError {
    fn from(err: nusb::ActiveConfigurationError) -> Self {
        Self::Other(err.to_string())
    }
}

#[cfg(feature = "nusb")]
impl From<nusb::ActiveConfigurationError> for Freenect2Error {
    fn from(err: nusb::ActiveConfigurationError) -> Self {
        Self::Usb(UsbError::from(err))
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Error, ErrorKind};

    use super::*;

    #[test]
    fn maps_os_and_kind_io_errors_into_usb_error() {
        assert_eq!(
            UsbError::from_io_error(&Error::new(ErrorKind::Unsupported, "nope")),
            UsbError::NotSupported
        );
        assert_eq!(
            UsbError::from_io_error(&Error::new(ErrorKind::PermissionDenied, "denied")),
            UsbError::Access
        );
        assert_eq!(
            UsbError::from_io_error(&Error::new(ErrorKind::ResourceBusy, "busy")),
            UsbError::Busy
        );
        assert_eq!(
            UsbError::from_io_error(&Error::new(ErrorKind::TimedOut, "timeout")),
            UsbError::Timeout
        );
        assert_eq!(
            UsbError::from_io_error(&Error::new(ErrorKind::BrokenPipe, "pipe")),
            UsbError::Pipe
        );
        assert_eq!(
            UsbError::from_io_error(&Error::new(ErrorKind::NotConnected, "gone")),
            UsbError::NoDevice
        );

        #[cfg(target_os = "linux")]
        {
            assert_eq!(
                UsbError::from_io_error(&Error::from_raw_os_error(13)),
                UsbError::Access
            );
            assert_eq!(
                UsbError::from_io_error(&Error::from_raw_os_error(19)),
                UsbError::NoDevice
            );
            assert_eq!(
                UsbError::from_io_error(&Error::from_raw_os_error(16)),
                UsbError::Busy
            );
            assert_eq!(
                UsbError::from_io_error(&Error::from_raw_os_error(110)),
                UsbError::Timeout
            );
            assert_eq!(
                UsbError::from_io_error(&Error::from_raw_os_error(32)),
                UsbError::Pipe
            );
            assert_eq!(
                UsbError::from_io_error(&Error::from_raw_os_error(75)),
                UsbError::Overflow
            );
            assert_eq!(
                UsbError::from_io_error(&Error::from_raw_os_error(5)),
                UsbError::Io
            );
        }
    }

    #[cfg(feature = "nusb")]
    #[test]
    fn maps_nusb_transfer_errors_into_usb_error() {
        use nusb::transfer::TransferError;

        assert_eq!(UsbError::from(TransferError::Cancelled), UsbError::Timeout);
        assert_eq!(UsbError::from(TransferError::Stall), UsbError::Pipe);
        assert_eq!(
            UsbError::from(TransferError::Disconnected),
            UsbError::NoDevice
        );
        assert_eq!(UsbError::from(TransferError::Fault), UsbError::Io);
        assert_eq!(
            UsbError::from(TransferError::InvalidArgument),
            UsbError::InvalidParam
        );
    }
}

/// Binary framing, command, and calibration payload errors for Kinect v2 USB protocol messages.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ProtocolError {
    /// Response or command buffer is shorter than the minimum wire length.
    #[error("packet too short: expected at least {min} bytes, got {actual}")]
    PacketTooShort {
        /// Minimum required byte count.
        min: usize,
        /// Actual byte count received.
        actual: usize,
    },

    /// Response buffer length differed from the exact required wire size.
    #[error("unexpected response length: expected {expected} bytes, got {actual}")]
    UnexpectedResponseLength {
        /// Exact required byte count.
        expected: usize,
        /// Actual byte count received.
        actual: usize,
    },

    /// Output buffer supplied for command encoding was smaller than the serialized command.
    #[error("output buffer too small: need {required} bytes, got {actual}")]
    OutputBufferTooSmall {
        /// Required output buffer capacity in bytes.
        required: usize,
        /// Actual output buffer length in bytes.
        actual: usize,
    },

    /// Outgoing/decoded command header magic did not match `0x0602_2009`.
    #[error("invalid command magic 0x{actual:08x} (expected 0x{expected:08x})")]
    BadCommandMagic {
        /// Expected command magic (`0x0602_2009`).
        expected: u32,
        /// Observed magic word.
        actual: u32,
    },

    /// Response-complete packet magic did not match `0x0a6f_e000`.
    #[error("invalid response-complete magic 0x{actual:08x} (expected 0x{expected:08x})")]
    BadResponseCompleteMagic {
        /// Expected response-complete magic (`0x0a6f_e000`).
        expected: u32,
        /// Observed magic word.
        actual: u32,
    },

    /// Response-complete sequence number did not match the sent command sequence.
    #[error("response sequence mismatch: expected {expected}, got {actual}")]
    ResponseSequenceMismatch {
        /// Sent command sequence number.
        expected: u32,
        /// Received response sequence number.
        actual: u32,
    },

    /// Command buffer size did not correspond to a valid parameter count (`0`, `1`, or `4`).
    #[error("unsupported command length {0} bytes (expected 20, 24, or 36)")]
    UnsupportedCommandLength(usize),

    /// Serial-number response length was not even (malformed UTF-16LE pairs).
    #[error("invalid serial response byte length {0}: expected an even byte count")]
    InvalidSerialLength(usize),

    /// Serial-number low bytes were not valid UTF-8.
    #[error("invalid UTF-8 sequence in device serial number")]
    InvalidSerialEncoding,

    /// Numeric color-setting command code is not a recognized [`ColorSettingCommandType`](crate::types::ColorSettingCommandType).
    #[error("unknown color setting command code 0x{0:08x}")]
    UnknownColorSettingCommand(u32),

    /// Firmware returned a 16-byte `ResponseComplete` packet when command response payload was expected.
    #[error(
        "received premature response complete (expected sequence {expected_sequence}, got {actual_sequence})"
    )]
    PrematureResponseComplete {
        /// Sequence number of the active command.
        expected_sequence: u32,
        /// Echoed sequence number inside the premature completion packet.
        actual_sequence: u32,
    },

    /// Bulk OUT command write transferred fewer or more bytes than the encoded command.
    #[error("command bulk write byte count mismatch: expected {expected} bytes, wrote {actual}")]
    CommandWriteMismatch {
        /// Serialized command byte length.
        expected: usize,
        /// Actual bytes transferred over bulk OUT.
        actual: usize,
    },
}
