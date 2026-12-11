#![forbid(unsafe_code)]

use std::time::Duration;

use freenect::{
    DepthFormat, DeviceFlags, FreenectContext, FreenectError, KinectDevice, Resolution, UsbBackend,
    UsbError, VideoFormat, find_depth_mode, find_video_mode,
};

use crate::error::OpenKinectError;
use crate::source::{ColorCallback, DepthCallback, DepthSource, DiscoveredDevice};
use crate::types::{
    ColorFrame, ColorPixels, DepthFrame, DepthIntrinsics, DepthPixels, DepthSourceOptions,
    FrameDimensions, FrameTimestamp, ResolvedUsbDriver, SensorGeneration, SensorMetadata,
    UsbDriverBackend, host_monotonic_ns,
};

pub(crate) fn map_v1_usb_backend(backend: UsbDriverBackend) -> Result<UsbBackend, OpenKinectError> {
    Ok(match backend.resolve()? {
        ResolvedUsbDriver::Default => UsbBackend::default(),
        #[cfg(feature = "rusb")]
        ResolvedUsbDriver::Rusb => UsbBackend::Rusb,
        #[cfg(feature = "nusb")]
        ResolvedUsbDriver::Nusb => UsbBackend::Nusb,
    })
}

pub(crate) fn discover_v1_devices(
    backend: UsbDriverBackend,
) -> Result<Vec<DiscoveredDevice>, OpenKinectError> {
    let ctx = FreenectContext::with_backend(map_v1_usb_backend(backend)?)?;
    let list = ctx.list_devices()?;
    Ok(list
        .into_iter()
        .enumerate()
        .map(|(index, attr)| DiscoveredDevice {
            generation: SensorGeneration::V1,
            index,
            serial: attr.camera_serial,
            vendor_id: Some(freenect::VID_MICROSOFT),
            product_id: None,
        })
        .collect())
}

enum V1OpenTarget<'a> {
    Index(usize),
    Serial(&'a str),
}

fn open_v1_device_with_motor_fallback(
    ctx: &mut FreenectContext,
    target: &V1OpenTarget<'_>,
) -> Result<KinectDevice, OpenKinectError> {
    ctx.select_subdevices(DeviceFlags::CAMERA | DeviceFlags::MOTOR);
    let primary = match target {
        V1OpenTarget::Index(index) => ctx.open_device(*index),
        V1OpenTarget::Serial(serial) => ctx.open_device_by_serial(serial),
    };
    match primary {
        Ok(dev) => Ok(dev),
        Err(FreenectError::DeviceNotFound(msg)) => Err(OpenKinectError::DeviceNotFound(msg)),
        Err(_) => {
            // Fall back to camera-only when motor/audio subdevice is unavailable or lacks
            // firmware (for example Model 1473 / K4W without `audios.bin`) while keeping
            // depth+RGB streaming operational.
            ctx.select_subdevices(DeviceFlags::CAMERA);
            let dev = match target {
                V1OpenTarget::Index(index) => ctx.open_device(*index),
                V1OpenTarget::Serial(serial) => ctx.open_device_by_serial(serial),
            }?;
            Ok(dev)
        }
    }
}

/// Unified [`DepthSource`] wrapper over a live Kinect v1 (`freenect::KinectDevice`).
pub struct V1KinectSource {
    dev: KinectDevice,
    metadata: SensorMetadata,
    enable_color: bool,
    streaming: bool,
}

impl V1KinectSource {
    /// Open Kinect v1 device `index` with unified [`DepthSourceOptions`].
    ///
    /// Attempts to open both camera and motor subdevices (`DeviceFlags::CAMERA |
    /// DeviceFlags::MOTOR`) so LED/tilt/accelerometer controls via [`Self::device_mut`] work
    /// automatically, falling back to `DeviceFlags::CAMERA` if the motor subdevice cannot be
    /// opened.
    ///
    /// # Errors
    ///
    /// Returns [`OpenKinectError`] if options are invalid, opening the USB device fails, setting
    /// `Mm`/`Registered` or `Rgb` modes fails, or validating zero-plane calibration fails.
    pub fn open(index: usize, options: DepthSourceOptions) -> Result<Self, OpenKinectError> {
        Self::open_with_target(&V1OpenTarget::Index(index), options)
    }

    /// Open a Kinect v1 device matching USB camera serial `serial` with unified
    /// [`DepthSourceOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`OpenKinectError::DeviceNotFound`] if `serial` is empty or no matching device is
    /// connected, or a driver/validation error if opening fails.
    pub fn open_by_serial(
        serial: &str,
        options: DepthSourceOptions,
    ) -> Result<Self, OpenKinectError> {
        if serial.is_empty() {
            return Err(OpenKinectError::DeviceNotFound(
                "Kinect v1 serial number must not be empty".into(),
            ));
        }
        Self::open_with_target(&V1OpenTarget::Serial(serial), options)
    }

    fn open_with_target(
        target: &V1OpenTarget<'_>,
        options: DepthSourceOptions,
    ) -> Result<Self, OpenKinectError> {
        options.validate()?;
        let usb_backend = map_v1_usb_backend(options.usb_backend)?;
        let mut ctx = FreenectContext::with_backend(usb_backend)?;

        let serial = match target {
            V1OpenTarget::Index(index) => ctx
                .list_devices()?
                .into_iter()
                .nth(*index)
                .map(|a| a.camera_serial)
                .ok_or_else(|| {
                    OpenKinectError::DeviceNotFound(format!("no Kinect v1 device at index {index}"))
                })?,
            V1OpenTarget::Serial(serial) => (*serial).to_owned(),
        };

        let mut dev = open_v1_device_with_motor_fallback(&mut ctx, target)?;
        let depth_format = if options.v1_registered_depth {
            DepthFormat::Registered
        } else {
            DepthFormat::Mm
        };
        let depth_mode = find_depth_mode(Resolution::Medium, depth_format).ok_or(
            OpenKinectError::InvalidState("Medium depth mode missing for requested v1 format"),
        )?;
        dev.set_depth_mode(depth_mode)?;

        let color_dims = if options.enable_color {
            let video_mode = find_video_mode(Resolution::Medium, VideoFormat::Rgb).ok_or(
                OpenKinectError::InvalidState("Medium/Rgb video mode missing"),
            )?;
            dev.set_video_mode(video_mode)?;
            Some(FrameDimensions::new(
                usize::from(video_mode.width),
                usize::from(video_mode.height),
            ))
        } else {
            None
        };

        let registration = dev.registration();
        let zero_plane = *registration.zero_plane_info();
        let reg_info = *registration.reg_info();
        let reg_pad_info = *registration.reg_pad_info();
        let depth_intrinsics = DepthIntrinsics::from_v1_zero_plane(&zero_plane)?;
        let depth_dims = FrameDimensions::new(
            usize::from(depth_mode.width),
            usize::from(depth_mode.height),
        );

        let metadata = SensorMetadata {
            generation: SensorGeneration::V1,
            serial,
            firmware_version: None,
            depth_dimensions: depth_dims,
            color_dimensions: color_dims,
            depth_intrinsics: Some(depth_intrinsics),
            v1_zero_plane: Some(zero_plane),
            v1_reg_info: Some(reg_info),
            v1_reg_pad_info: Some(reg_pad_info),
            #[cfg(feature = "v2")]
            v2_ir_params: None,
            #[cfg(feature = "v2")]
            v2_color_params: None,
        };

        Ok(Self {
            dev,
            metadata,
            enable_color: options.enable_color,
            streaming: false,
        })
    }

    /// Borrow the underlying [`freenect::KinectDevice`] for v1-specific motor/LED/tilt calls.
    #[must_use]
    pub const fn device(&self) -> &KinectDevice {
        &self.dev
    }

    /// Mutably borrow the underlying [`freenect::KinectDevice`].
    pub const fn device_mut(&mut self) -> &mut KinectDevice {
        &mut self.dev
    }
}

impl DepthSource for V1KinectSource {
    fn generation(&self) -> SensorGeneration {
        SensorGeneration::V1
    }

    fn metadata(&self) -> &SensorMetadata {
        &self.metadata
    }

    fn is_streaming(&self) -> bool {
        self.streaming
    }

    fn start(&mut self) -> Result<(), OpenKinectError> {
        if self.streaming {
            return Err(OpenKinectError::InvalidState("v1 source already started"));
        }
        self.dev.start_depth()?;
        if self.enable_color
            && let Err(err) = self.dev.start_video()
        {
            let _ = self.dev.stop_depth();
            return Err(err.into());
        }
        self.streaming = true;
        Ok(())
    }

    fn stop(&mut self) -> Result<(), OpenKinectError> {
        if !self.streaming {
            return Ok(());
        }
        let vid_res = if self.enable_color {
            self.dev.stop_video()
        } else {
            Ok(())
        };
        let depth_res = self.dev.stop_depth();
        self.streaming = false;
        vid_res?;
        depth_res?;
        Ok(())
    }

    fn poll_events(&mut self, timeout: Option<Duration>) -> Result<(), OpenKinectError> {
        if let Err(err) = self.dev.process_events(timeout) {
            if matches!(
                err,
                FreenectError::DeviceDisconnected
                    | FreenectError::StreamNotRunning(_)
                    | FreenectError::Usb(UsbError::NoDevice)
            ) {
                self.streaming = false;
            }
            return Err(err.into());
        }
        Ok(())
    }

    fn set_depth_callback(&mut self, mut cb: DepthCallback) {
        let dims = self.metadata.depth_dimensions;
        self.dev.set_depth_callback(move |frame, ts| {
            let pixels = match frame {
                freenect::DepthFrame::U16(slice) => DepthPixels::MillimetersU16(slice),
                freenect::DepthFrame::Packed(slice) => DepthPixels::PackedU8(slice),
            };
            cb(DepthFrame {
                dimensions: dims,
                pixels,
                ir: None,
                timestamp: FrameTimestamp {
                    device_ticks: u64::from(ts),
                    monotonic_ns: Some(host_monotonic_ns()),
                    sequence: None,
                },
            });
        });
    }

    fn set_color_callback(&mut self, mut cb: ColorCallback) {
        let Some(dims) = self.metadata.color_dimensions else {
            return;
        };
        self.dev.set_video_callback(move |bytes, ts| {
            cb(ColorFrame {
                dimensions: dims,
                pixels: ColorPixels::Rgb24(bytes),
                timestamp: FrameTimestamp {
                    device_ticks: u64::from(ts),
                    monotonic_ns: Some(host_monotonic_ns()),
                    sequence: None,
                },
            });
        });
    }

    fn clear_depth_callback(&mut self) {
        self.dev.set_depth_callback(|_, _| {});
    }

    fn clear_color_callback(&mut self) {
        if self.metadata.color_dimensions.is_some() {
            self.dev.set_video_callback(|_, _| {});
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn assert_send<T: Send>() {}

    #[test]
    fn v1_source_is_send_and_validates_serial_and_options() {
        assert_send::<V1KinectSource>();

        assert!(matches!(
            V1KinectSource::open_by_serial("", DepthSourceOptions::default()),
            Err(OpenKinectError::DeviceNotFound(_))
        ));

        let bad_opts = DepthSourceOptions {
            min_depth_mm: 5000.0,
            max_depth_mm: 4500.0,
            ..Default::default()
        };
        assert!(matches!(
            V1KinectSource::open(0, bad_opts),
            Err(OpenKinectError::InvalidOption(_))
        ));
    }
}
