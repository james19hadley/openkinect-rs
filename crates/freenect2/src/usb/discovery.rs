#![forbid(unsafe_code)]

#[cfg(feature = "rusb")]
use rusb::{Context, UsbContext};

use crate::error::Freenect2Error;
use crate::types::{PID_KINECT2, PID_KINECT2_PREVIEW, VID_MICROSOFT};

/// Minimum `libusb` nano version required on Linux for large `SuperSpeed` isochronous buffers
/// (`libfreenect2.cpp:376`).
pub const MIN_LINUX_LIBUSB_NANO: u16 = 10_952;

/// Identifying metadata for an enumerated Kinect v2 USB device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Kinect2DeviceInfo {
    /// USB bus number.
    pub bus_number: u8,
    /// USB device address on the bus.
    pub device_address: u8,
    /// USB Vendor ID (`0x045E`).
    pub vendor_id: u16,
    /// USB Product ID (`0x02D8` or `0x02C4`).
    pub product_id: u16,
    /// USB descriptor serial number string.
    pub serial: String,
}

/// Returns `true` if `(vendor_id, product_id)` matches a retail or preview Kinect v2 device.
#[must_use]
pub const fn is_kinect2_ids(vendor_id: u16, product_id: u16) -> bool {
    vendor_id == VID_MICROSOFT && (product_id == PID_KINECT2 || product_id == PID_KINECT2_PREVIEW)
}

/// Check the system `libusb` version for Linux large-isochronous buffer support.
///
/// Matches `libfreenect2.cpp:375-380` on `libusb 1.0.x` (`nano >= 10952` on Linux).
///
/// # Errors
///
/// Returns [`Freenect2Error::UnsupportedLibusbVersion`] when running on Linux against a `libusb 1.0.x`
/// older than nano `10952`.
pub const fn check_libusb_version_tuple(
    major: u16,
    minor: u16,
    micro: u16,
    nano: u16,
    is_linux: bool,
) -> Result<(), Freenect2Error> {
    if is_linux && major == 1 && minor == 0 && nano < MIN_LINUX_LIBUSB_NANO {
        return Err(Freenect2Error::UnsupportedLibusbVersion {
            major,
            minor,
            micro,
            nano,
        });
    }
    Ok(())
}

/// Validate the linked `rusb` / `libusb` runtime version on the current platform.
///
/// # Errors
///
/// Returns [`Freenect2Error::UnsupportedLibusbVersion`] if `libusb` on Linux is too old.
#[cfg(feature = "rusb")]
pub fn check_libusb_version(version: &rusb::LibraryVersion) -> Result<(), Freenect2Error> {
    check_libusb_version_tuple(
        version.major(),
        version.minor(),
        version.micro(),
        version.nano(),
        cfg!(target_os = "linux"),
    )
}

/// Enumerate connected Kinect v2 USB devices and read their serial numbers.
///
/// Devices already open in the active context (`open_devices` entries `(bus, address, serial)`)
/// reuse their cached serial number without re-opening the USB handle, matching
/// `Freenect2Impl::enumerateDevices`.
///
/// # Errors
///
/// Returns [`Freenect2Error::Usb`] if `libusb` device enumeration fails.
#[cfg(feature = "rusb")]
pub fn enumerate_kinect2_devices(
    ctx: &Context,
    open_devices: &[(u8, u8, String)],
) -> Result<Vec<Kinect2DeviceInfo>, Freenect2Error> {
    let devices = ctx.devices()?;
    let mut found = Vec::new();

    for dev in devices.iter() {
        let Ok(desc) = dev.device_descriptor() else {
            continue;
        };
        if !is_kinect2_ids(desc.vendor_id(), desc.product_id()) {
            continue;
        }

        let bus_number = dev.bus_number();
        let device_address = dev.address();

        if let Some((_, _, serial)) = open_devices
            .iter()
            .find(|(bus, addr, _)| *bus == bus_number && *addr == device_address)
        {
            found.push(Kinect2DeviceInfo {
                bus_number,
                device_address,
                vendor_id: desc.vendor_id(),
                product_id: desc.product_id(),
                serial: serial.clone(),
            });
            continue;
        }

        let Ok(handle) = dev.open() else {
            continue;
        };
        let Ok(serial) = handle.read_serial_number_string_ascii(&desc) else {
            continue;
        };

        found.push(Kinect2DeviceInfo {
            bus_number,
            device_address,
            vendor_id: desc.vendor_id(),
            product_id: desc.product_id(),
            serial,
        });
    }

    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinect2_vid_pid_predicate_filters_v2_only() {
        assert!(is_kinect2_ids(VID_MICROSOFT, PID_KINECT2));
        assert!(is_kinect2_ids(VID_MICROSOFT, PID_KINECT2_PREVIEW));
        // Kinect v1 camera PID must be rejected.
        assert!(!is_kinect2_ids(VID_MICROSOFT, 0x02AE));
        assert!(!is_kinect2_ids(VID_MICROSOFT, 0x02BF));
        assert!(!is_kinect2_ids(0x1234, PID_KINECT2));
    }

    #[test]
    fn libusb_version_check_matches_linux_requirement() {
        assert!(check_libusb_version_tuple(1, 0, 20, 10_952, true).is_ok());
        assert!(check_libusb_version_tuple(1, 0, 27, 11_884, true).is_ok());
        assert!(check_libusb_version_tuple(1, 1, 0, 0, true).is_ok());
        assert!(check_libusb_version_tuple(1, 0, 19, 10_903, false).is_ok());
        assert_eq!(
            check_libusb_version_tuple(1, 0, 19, 10_951, true),
            Err(Freenect2Error::UnsupportedLibusbVersion {
                major: 1,
                minor: 0,
                micro: 19,
                nano: 10_951,
            })
        );
    }
}
