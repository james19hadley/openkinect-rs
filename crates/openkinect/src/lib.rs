//! Unified zero-copy pure-Rust facade over Kinect v1 (`freenect`) and Kinect v2 (`freenect2`).

#![forbid(unsafe_code)]

pub mod error;
pub mod source;
pub mod types;
#[cfg(all(feature = "v1", any(feature = "rusb", feature = "nusb")))]
pub mod v1;
#[cfg(all(feature = "v2", any(feature = "rusb", feature = "nusb")))]
pub mod v2;

#[cfg(feature = "v1")]
pub use freenect;
#[cfg(feature = "v2")]
pub use freenect2;

pub use error::OpenKinectError;
pub use source::{
    ColorCallback, DepthCallback, DepthSource, DiscoveredDevice, MockColorBuffer, MockDepthBuffer,
    MockDepthSource, MockFrame, MockIrBuffer,
};
pub use types::{
    ColorFormat, ColorFrame, ColorPixels, DepthComputeMode, DepthFrame, DepthIntrinsics,
    DepthPixels, DepthSourceOptions, FrameDimensions, FrameTimestamp, IrPixels, SensorGeneration,
    SensorMetadata, UsbDriverBackend, host_monotonic_ns,
};
#[cfg(all(feature = "v1", any(feature = "rusb", feature = "nusb")))]
pub use v1::V1KinectSource;
#[cfg(all(feature = "v2", any(feature = "rusb", feature = "nusb")))]
pub use v2::V2KinectSource;

/// Enumerate connected Kinect devices across all enabled sensor generations (`v1` / `v2`).
///
/// When both `v1` and `v2` are enabled and one generation's enumeration fails while the other
/// succeeds with connected devices, the successfully discovered devices are still returned.
///
/// # Errors
///
/// Returns [`OpenKinectError::UnsupportedBackend`] if neither `rusb` nor `nusb` is enabled or if
/// the requested `backend` feature is disabled, or a driver USB error if enumeration fails.
pub fn discover_devices(
    backend: UsbDriverBackend,
) -> Result<Vec<DiscoveredDevice>, OpenKinectError> {
    backend.validate_available()?;

    #[cfg(not(all(
        any(feature = "v1", feature = "v2"),
        any(feature = "rusb", feature = "nusb")
    )))]
    {
        Ok(Vec::new())
    }

    #[cfg(all(
        any(feature = "v1", feature = "v2"),
        any(feature = "rusb", feature = "nusb")
    ))]
    {
        let mut found = Vec::new();
        let mut first_err: Option<OpenKinectError> = None;

        #[cfg(feature = "v2")]
        match v2::discover_v2_devices(backend) {
            Ok(devs) => found.extend(devs),
            Err(err) => first_err = Some(err),
        }

        #[cfg(feature = "v1")]
        match v1::discover_v1_devices(backend) {
            Ok(devs) => found.extend(devs),
            Err(err) => {
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
        }

        if found.is_empty()
            && let Some(err) = first_err
        {
            return Err(err);
        }
        Ok(found)
    }
}

/// Open a Kinect sensor matching `generation` and USB `serial` as a boxed [`DepthSource`].
///
/// # Errors
///
/// Returns [`OpenKinectError::UnsupportedBackend`] if the corresponding generation (`v1`/`v2`) or
/// USB backend feature is not enabled, [`OpenKinectError::InvalidOption`] if `options` are
/// invalid, [`OpenKinectError::DeviceNotFound`] if no matching serial is found, or the underlying
/// driver error.
pub fn open_source_by_serial(
    generation: SensorGeneration,
    serial: &str,
    options: DepthSourceOptions,
) -> Result<Box<dyn DepthSource>, OpenKinectError> {
    options.usb_backend.validate_available()?;
    options.validate()?;

    match generation {
        SensorGeneration::V1 => {
            #[cfg(all(feature = "v1", any(feature = "rusb", feature = "nusb")))]
            {
                Ok(Box::new(V1KinectSource::open_by_serial(serial, options)?))
            }
            #[cfg(not(all(feature = "v1", any(feature = "rusb", feature = "nusb"))))]
            {
                let _ = serial;
                Err(OpenKinectError::UnsupportedBackend(
                    "Kinect v1 opening requires `v1` plus (`rusb` or `nusb`) feature".into(),
                ))
            }
        }
        SensorGeneration::V2 => {
            #[cfg(all(feature = "v2", any(feature = "rusb", feature = "nusb")))]
            {
                Ok(Box::new(V2KinectSource::open_by_serial(serial, options)?))
            }
            #[cfg(not(all(feature = "v2", any(feature = "rusb", feature = "nusb"))))]
            {
                let _ = serial;
                Err(OpenKinectError::UnsupportedBackend(
                    "Kinect v2 opening requires `v2` plus (`rusb` or `nusb`) feature".into(),
                ))
            }
        }
    }
}

/// Open a Kinect sensor matching `generation` and per-generation enumeration `index` as a boxed
/// [`DepthSource`].
///
/// # Errors
///
/// Returns [`OpenKinectError::UnsupportedBackend`] if the corresponding generation (`v1`/`v2`) or
/// USB backend feature is not enabled, [`OpenKinectError::InvalidOption`] if `options` are
/// invalid, [`OpenKinectError::DeviceNotFound`] if no device exists at `index`, or the underlying
/// driver error.
pub fn open_source_by_index(
    generation: SensorGeneration,
    index: usize,
    options: DepthSourceOptions,
) -> Result<Box<dyn DepthSource>, OpenKinectError> {
    options.usb_backend.validate_available()?;
    options.validate()?;

    match generation {
        SensorGeneration::V1 => {
            #[cfg(all(feature = "v1", any(feature = "rusb", feature = "nusb")))]
            {
                Ok(Box::new(V1KinectSource::open(index, options)?))
            }
            #[cfg(not(all(feature = "v1", any(feature = "rusb", feature = "nusb"))))]
            {
                let _ = index;
                Err(OpenKinectError::UnsupportedBackend(
                    "Kinect v1 opening requires `v1` plus (`rusb` or `nusb`) feature".into(),
                ))
            }
        }
        SensorGeneration::V2 => {
            #[cfg(all(feature = "v2", any(feature = "rusb", feature = "nusb")))]
            {
                Ok(Box::new(V2KinectSource::open(index, options)?))
            }
            #[cfg(not(all(feature = "v2", any(feature = "rusb", feature = "nusb"))))]
            {
                let _ = index;
                Err(OpenKinectError::UnsupportedBackend(
                    "Kinect v2 opening requires `v2` plus (`rusb` or `nusb`) feature".into(),
                ))
            }
        }
    }
}

/// Open a specific [`DiscoveredDevice`] as a boxed [`DepthSource`].
///
/// Opens by [`DiscoveredDevice::serial`] whenever non-empty to avoid index TOCTOU races on
/// multi-sensor hosts, falling back to [`DiscoveredDevice::index`] only when the serial string is
/// empty.
///
/// # Errors
///
/// Returns [`OpenKinectError::UnsupportedBackend`] if the corresponding generation (`v1`/`v2`) or
/// USB backend feature is not enabled, [`OpenKinectError::InvalidOption`] if `options` are
/// invalid, or the underlying driver open error.
pub fn open_source(
    device: &DiscoveredDevice,
    options: DepthSourceOptions,
) -> Result<Box<dyn DepthSource>, OpenKinectError> {
    if !device.serial.is_empty() {
        return open_source_by_serial(device.generation, &device.serial, options);
    }
    open_source_by_index(device.generation, device.index, options)
}

/// Open the first available Kinect device across enabled generations (preferring `V2`, then `V1`).
///
/// # Errors
///
/// Returns [`OpenKinectError::DeviceNotFound`] when no supported device is attached,
/// [`OpenKinectError::InvalidOption`] if `options` are invalid, or
/// [`OpenKinectError::UnsupportedBackend`] if the requested backend/feature combination is
/// unavailable.
pub fn open_default_source(
    options: DepthSourceOptions,
) -> Result<Box<dyn DepthSource>, OpenKinectError> {
    options.usb_backend.validate_available()?;
    options.validate()?;

    let devs = discover_devices(options.usb_backend)?;
    let first = devs
        .first()
        .ok_or_else(|| OpenKinectError::DeviceNotFound("no Kinect v1 or v2 device found".into()))?;
    open_source(first, options)
}
