#![forbid(unsafe_code)]

use thiserror::Error;

/// Unified error type returned by `openkinect` discovery, calibration, conversion, and streaming
/// operations across Kinect v1 and Kinect v2.
#[derive(Debug, Error)]
pub enum OpenKinectError {
    /// Underlying Kinect v1 (`freenect`) driver error.
    #[cfg(feature = "v1")]
    #[error("Kinect v1 driver error: {0}")]
    V1(#[from] freenect::FreenectError),

    /// Underlying Kinect v2 (`freenect2`) driver error.
    #[cfg(feature = "v2")]
    #[error("Kinect v2 driver error: {0}")]
    V2(#[from] freenect2::Freenect2Error),

    /// Caller-provided destination buffer length did not match frame dimensions.
    #[error("invalid buffer length: expected {expected} elements, got {actual}")]
    InvalidBufferLength {
        /// Exact required slice length.
        expected: usize,
        /// Actual provided slice length.
        actual: usize,
    },

    /// Camera intrinsic parameters contained invalid/zero focal length or non-finite values.
    #[error("invalid sensor intrinsics: {reason}")]
    InvalidIntrinsics {
        /// Explanation of the invalid intrinsic parameter.
        reason: &'static str,
    },

    /// Requested Kinect device could not be found.
    #[error("Kinect device not found: {0}")]
    DeviceNotFound(String),

    /// Requested USB or compute backend feature is disabled or unsupported in this build.
    #[error("unsupported backend configuration: {0}")]
    UnsupportedBackend(String),

    /// Stream lifecycle transition was invalid in the current source state.
    #[error("invalid stream state: {0}")]
    InvalidState(&'static str),

    /// Caller-provided source configuration option was invalid.
    #[error("invalid source option: {0}")]
    InvalidOption(&'static str),
}
