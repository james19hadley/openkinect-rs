#![forbid(unsafe_code)]

//! Error types for `freenect` frame decoding, protocol framing, and USB transport.

use thiserror::Error;

/// Errors returned by `freenect` frame processing, protocol parsing, and USB operations.
#[derive(Debug, Error)]
pub enum FreenectError {
    /// Provided input or output buffer does not match the required length.
    #[error("invalid buffer length: expected {expected} elements, got {actual}")]
    InvalidBufferLength {
        /// Minimum or exact required element count.
        expected: usize,
        /// Actual provided element count.
        actual: usize,
    },

    /// Pixel count violates an algorithm invariant (for example, not divisible by 8).
    #[error("invalid pixel count {count}: {reason}")]
    InvalidPixelCount {
        /// Provided pixel count.
        count: usize,
        /// Explanation of the alignment constraint.
        reason: &'static str,
    },

    /// Image dimensions are invalid for the requested conversion.
    #[error("invalid image dimensions {width}x{height}: {reason}")]
    InvalidDimensions {
        /// Frame width in pixels.
        width: usize,
        /// Frame height in pixels.
        height: usize,
        /// Explanation of the dimension constraint.
        reason: &'static str,
    },

    /// Packed pixel bit width is outside the supported range.
    #[error("invalid packed bit width {0}")]
    InvalidBitWidth(u8),

    /// Unpacked depth value exceeds the 11-bit raw disparity range (`0..2048`).
    #[error("raw depth value {0} exceeds maximum raw disparity 2047")]
    RawDepthOutOfRange(u16),

    /// Requested frame mode or format/resolution combination is unsupported.
    #[error("unsupported {kind} mode: {message}")]
    InvalidMode {
        /// Stream kind (`"video"` or `"depth"`).
        kind: &'static str,
        /// Details about the invalid mode.
        message: String,
    },

    /// Binary USB protocol framing or calibration response parse error.
    #[error("protocol error: {0}")]
    Protocol(#[from] ProtocolError),

    /// Underlying USB transport failure (`rusb`, `nusb`, or Linux `usbfs`).
    #[error("USB error: {0}")]
    Usb(#[from] UsbError),

    /// Filesystem I/O failure (for example, reading audio firmware).
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Requested Kinect v1 device was not found.
    #[error("Kinect v1 device not found: {0}")]
    DeviceNotFound(String),

    /// Required subdevice (`camera`, `motor`, or `audio`) was not opened or is unavailable.
    #[error("subdevice unavailable: {0}")]
    SubdeviceMissing(&'static str),

    /// USB control or bulk command transfer failed.
    #[error("control transfer failed: {0}")]
    ControlTransferFailed(String),

    /// Attempted to start a stream or change its mode while already running.
    #[error("{0} stream is already running")]
    StreamAlreadyRunning(&'static str),

    /// Attempted to stop a stream that is not running.
    #[error("{0} stream is not running")]
    StreamNotRunning(&'static str),

    /// Operation is unsupported on this hardware variant or state.
    #[error("unsupported operation: {0}")]
    UnsupportedOperation(String),

    /// Hardware device disappeared during streaming.
    #[error("USB device disconnected")]
    DeviceDisconnected,
}

/// Binary framing and payload validation errors for Kinect v1 USB messages.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ProtocolError {
    /// Buffer is shorter than the fixed header or payload size.
    #[error("packet too short: expected at least {min} bytes, got {actual}")]
    PacketTooShort {
        /// Minimum required byte count.
        min: usize,
        /// Actual byte count received.
        actual: usize,
    },

    /// Isochronous packet header did not begin with `"RB"`.
    #[error("invalid stream packet magic {actual:02x?} (expected {expected:02x?})")]
    BadStreamMagic {
        /// Expected two-byte magic.
        expected: [u8; 2],
        /// Actual two-byte magic.
        actual: [u8; 2],
    },

    /// Camera command or reply header magic mismatch.
    #[error("invalid command magic {actual:02x?} (expected {expected:02x?})")]
    BadCommandMagic {
        /// Expected magic bytes.
        expected: [u8; 2],
        /// Actual magic bytes.
        actual: [u8; 2],
    },

    /// Camera command payload must be even-length and fit in the USB command buffer.
    #[error("invalid camera command length {0} bytes")]
    CommandLengthInvalid(usize),

    /// Camera reply opcode did not match the sent command opcode.
    #[error("reply command mismatch: expected 0x{expected:04x}, got 0x{actual:04x}")]
    ReplyCommandMismatch {
        /// Sent command opcode.
        expected: u16,
        /// Received reply opcode.
        actual: u16,
    },

    /// Camera reply sequence tag did not match the sent command tag.
    #[error("reply tag mismatch: expected 0x{expected:04x}, got 0x{actual:04x}")]
    ReplyTagMismatch {
        /// Sent tag.
        expected: u16,
        /// Received tag.
        actual: u16,
    },

    /// Camera reply header word count disagrees with received USB byte length.
    #[error(
        "reply length mismatch: header declares {header_words} words, got {actual_bytes} payload bytes"
    )]
    ReplyLengthMismatch {
        /// 16-bit word count declared in the reply header.
        header_words: u16,
        /// Actual payload length in bytes (after 8-byte header).
        actual_bytes: usize,
    },

    /// Alt audio-motor bulk reply had invalid magic.
    #[error("invalid alt-motor reply magic 0x{actual:08x} (expected 0x{expected:08x})")]
    BadAltMotorMagic {
        /// Expected magic word (`0x0a6fe000`).
        expected: u32,
        /// Received magic word.
        actual: u32,
    },

    /// Alt audio-motor bulk reply returned a non-zero status code.
    #[error("alt-motor command returned non-zero status 0x{0:08x}")]
    AltMotorStatus(u32),

    /// Audio firmware image header had invalid fields or truncated size.
    #[error("invalid firmware image: {0}")]
    InvalidFirmware(String),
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
    ///
    /// Matches portable [`std::io::ErrorKind`] variants first across all platforms, falling back
    /// to Linux-specific errno codes on Linux for codes that map to `ErrorKind::Other`
    /// (`ENODEV`, `ENXIO`, `EIO`, `EOVERFLOW`, etc.).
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
            _ => Self::from_platform_os_error(err),
        }
    }

    #[cfg(target_os = "linux")]
    fn from_platform_os_error(err: &std::io::Error) -> Self {
        match err.raw_os_error() {
            Some(code) if code == linux_errno::EACCES || code == linux_errno::EPERM => Self::Access,
            Some(code) if code == linux_errno::ENODEV || code == linux_errno::ENXIO => {
                Self::NoDevice
            }
            Some(code) if code == linux_errno::ENOENT => Self::NotFound,
            Some(code) if code == linux_errno::EBUSY => Self::Busy,
            Some(code) if code == linux_errno::ETIMEDOUT => Self::Timeout,
            Some(code) if code == linux_errno::EOVERFLOW => Self::Overflow,
            Some(code) if code == linux_errno::EPIPE => Self::Pipe,
            Some(code) if code == linux_errno::EINTR => Self::Interrupted,
            Some(code) if code == linux_errno::ENOMEM => Self::NoMem,
            Some(code) if code == linux_errno::EINVAL => Self::InvalidParam,
            Some(code) if code == linux_errno::EOPNOTSUPP || code == linux_errno::ENOSYS => {
                Self::NotSupported
            }
            Some(code) if code == linux_errno::EIO => Self::Io,
            _ => Self::Other(err.to_string()),
        }
    }

    #[cfg(not(target_os = "linux"))]
    fn from_platform_os_error(err: &std::io::Error) -> Self {
        Self::Other(err.to_string())
    }
}

#[cfg(target_os = "linux")]
mod linux_errno {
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
impl From<rusb::Error> for FreenectError {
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
impl From<nusb::Error> for FreenectError {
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
impl From<nusb::transfer::TransferError> for FreenectError {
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
impl From<nusb::ActiveConfigurationError> for FreenectError {
    fn from(err: nusb::ActiveConfigurationError) -> Self {
        Self::Usb(UsbError::from(err))
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Error, ErrorKind};

    use super::UsbError;

    #[test]
    fn from_io_error_maps_portable_error_kinds_first() {
        let cases = [
            (ErrorKind::PermissionDenied, UsbError::Access),
            (ErrorKind::NotFound, UsbError::NotFound),
            (ErrorKind::NotConnected, UsbError::NoDevice),
            (ErrorKind::ResourceBusy, UsbError::Busy),
            (ErrorKind::TimedOut, UsbError::Timeout),
            (ErrorKind::Interrupted, UsbError::Interrupted),
            (ErrorKind::InvalidInput, UsbError::InvalidParam),
            (ErrorKind::OutOfMemory, UsbError::NoMem),
            (ErrorKind::Unsupported, UsbError::NotSupported),
            (ErrorKind::BrokenPipe, UsbError::Pipe),
        ];
        for (kind, expected) in cases {
            let err = Error::new(kind, "synthetic io error");
            assert_eq!(UsbError::from_io_error(&err), expected);
        }
        let other = Error::other("custom");
        assert!(matches!(
            UsbError::from_io_error(&other),
            UsbError::Other(_)
        ));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn from_io_error_maps_linux_raw_errno_fallbacks() {
        use super::linux_errno;

        assert_eq!(
            UsbError::from_io_error(&Error::from_raw_os_error(linux_errno::ENODEV)),
            UsbError::NoDevice
        );
        assert_eq!(
            UsbError::from_io_error(&Error::from_raw_os_error(linux_errno::ENXIO)),
            UsbError::NoDevice
        );
        assert_eq!(
            UsbError::from_io_error(&Error::from_raw_os_error(linux_errno::EIO)),
            UsbError::Io
        );
        assert_eq!(
            UsbError::from_io_error(&Error::from_raw_os_error(linux_errno::EOVERFLOW)),
            UsbError::Overflow
        );
        assert_eq!(
            UsbError::from_io_error(&Error::from_raw_os_error(linux_errno::EBUSY)),
            UsbError::Busy
        );
        assert_eq!(
            UsbError::from_io_error(&Error::from_raw_os_error(linux_errno::EACCES)),
            UsbError::Access
        );
        assert_eq!(
            UsbError::from_io_error(&Error::from_raw_os_error(linux_errno::ETIMEDOUT)),
            UsbError::Timeout
        );
        assert_eq!(
            UsbError::from_io_error(&Error::from_raw_os_error(linux_errno::EOPNOTSUPP)),
            UsbError::NotSupported
        );
    }
}
