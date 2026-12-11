#![forbid(unsafe_code)]

//! USB VID/PID matching and subdevice enumeration for Kinect v1 devices.

#[cfg(test)]
use crate::types::PID_KV2_CAMERA;
use crate::types::{
    PID_K4W_AUDIO, PID_K4W_AUDIO_ALT_1, PID_K4W_AUDIO_ALT_2, PID_K4W_CAMERA, PID_NUI_AUDIO,
    PID_NUI_CAMERA, PID_NUI_MOTOR, VID_MICROSOFT,
};

/// Returns `true` if the USB descriptor matches a Kinect v1 camera subdevice.
#[must_use]
pub const fn is_camera_ids(vid: u16, pid: u16) -> bool {
    vid == VID_MICROSOFT && (pid == PID_NUI_CAMERA || pid == PID_K4W_CAMERA)
}

/// Returns `true` if the USB descriptor matches a Kinect v1 motor subdevice.
#[must_use]
pub const fn is_motor_ids(vid: u16, pid: u16) -> bool {
    vid == VID_MICROSOFT && pid == PID_NUI_MOTOR
}

/// Returns `true` if the USB descriptor matches a Kinect v1 audio subdevice.
#[must_use]
pub const fn is_audio_ids(vid: u16, pid: u16) -> bool {
    vid == VID_MICROSOFT
        && (pid == PID_NUI_AUDIO
            || pid == PID_K4W_AUDIO
            || pid == PID_K4W_AUDIO_ALT_1
            || pid == PID_K4W_AUDIO_ALT_2)
}

#[cfg(feature = "rusb")]
mod rusb_discovery {
    use rusb::{Context, Device, DeviceDescriptor, DeviceList, UsbContext};

    use crate::error::FreenectError;
    use crate::types::{DeviceAttributes, PID_KV2_CAMERA, VID_MICROSOFT};

    use super::{is_audio_ids, is_camera_ids, is_motor_ids};

    pub(crate) fn is_camera(desc: &DeviceDescriptor) -> bool {
        is_camera_ids(desc.vendor_id(), desc.product_id())
    }

    pub(crate) fn is_motor(desc: &DeviceDescriptor) -> bool {
        is_motor_ids(desc.vendor_id(), desc.product_id())
    }

    pub(crate) fn is_audio(desc: &DeviceDescriptor) -> bool {
        is_audio_ids(desc.vendor_id(), desc.product_id())
    }

    /// Count connected Kinect v1 camera devices (`fnusb_num_devices`).
    ///
    /// # Errors
    ///
    /// Returns [`FreenectError::Usb`] if USB device enumeration fails.
    pub fn count_devices(ctx: &Context) -> Result<usize, FreenectError> {
        let devices = ctx.devices()?;
        let mut found = 0_usize;

        for dev in devices.iter() {
            let Ok(desc) = dev.device_descriptor() else {
                continue;
            };
            if is_camera(&desc) {
                found += 1;
            } else if desc.vendor_id() == VID_MICROSOFT && desc.product_id() == PID_KV2_CAMERA {
                // Matches `usb_libusb10.c:64-67` behavior: skip Kinect v2 devices.
            }
        }

        Ok(found)
    }

    /// Enumerate connected Kinect v1 camera devices and resolve serial strings
    /// (`fnusb_list_device_attributes`).
    ///
    /// For model 1473 and K4W devices whose camera reports `"0000000000000000"`, resolves the
    /// serial from the sibling audio subdevice.
    ///
    /// # Errors
    ///
    /// Returns [`FreenectError::Usb`] if USB device enumeration fails.
    pub fn list_device_attributes(ctx: &Context) -> Result<Vec<DeviceAttributes>, FreenectError> {
        const K4W_1473_SERIAL: &str = "0000000000000000";

        let devices = ctx.devices()?;
        let mut result = Vec::new();

        for cam in devices.iter() {
            let Ok(desc) = cam.device_descriptor() else {
                continue;
            };
            if !is_camera(&desc) {
                continue;
            }
            if desc.serial_number_string_index().is_none() {
                continue;
            }

            let Ok(handle) = cam.open() else {
                continue;
            };
            let Ok(mut serial) = handle.read_serial_number_string_ascii(&desc) else {
                continue;
            };

            if serial.starts_with(K4W_1473_SERIAL)
                && let Some(audio) = find_sibling_device(&cam, &devices, is_audio)
                && let Ok(audio_desc) = audio.device_descriptor()
                && let Ok(audio_handle) = audio.open()
                && let Ok(audio_serial) = audio_handle.read_serial_number_string_ascii(&audio_desc)
                && !audio_serial.is_empty()
            {
                serial = audio_serial;
            }

            result.push(DeviceAttributes {
                camera_serial: serial,
            });
        }

        Ok(result)
    }

    /// Find the sibling USB subdevice (`motor` or `audio`) associated with `camera`
    /// (`fnusb_find_sibling_device` in `usb_libusb10.c:94-152`).
    ///
    /// Matches by:
    /// 1. Same parent hub device on the same USB bus,
    /// 2. Unique matching device on the same USB bus,
    /// 3. Unique matching device across the entire system.
    pub(crate) fn find_sibling_device(
        camera: &Device<Context>,
        devices: &DeviceList<Context>,
        predicate: fn(&DeviceDescriptor) -> bool,
    ) -> Option<Device<Context>> {
        let camera_bus = camera.bus_number();
        let camera_parent_key = camera
            .get_parent()
            .map(|parent| (parent.bus_number(), parent.address()));

        let mut total_matches = 0_usize;
        let mut same_bus_matches = 0_usize;
        let mut single_match: Option<Device<Context>> = None;
        let mut same_bus_match: Option<Device<Context>> = None;

        for candidate in devices.iter() {
            let Ok(desc) = candidate.device_descriptor() else {
                continue;
            };
            if !predicate(&desc) {
                continue;
            }

            total_matches += 1;
            single_match = if total_matches == 1 {
                Some(candidate.clone())
            } else {
                None
            };

            if candidate.bus_number() != camera_bus {
                continue;
            }

            same_bus_matches += 1;
            same_bus_match = if same_bus_matches == 1 {
                Some(candidate.clone())
            } else {
                None
            };

            if let Some(expected_parent) = camera_parent_key
                && let Some(candidate_parent) = candidate.get_parent()
                && (candidate_parent.bus_number(), candidate_parent.address()) == expected_parent
            {
                return Some(candidate);
            }
        }

        same_bus_match.or(single_match)
    }
}

#[cfg(feature = "rusb")]
pub use rusb_discovery::{count_devices, list_device_attributes};
#[cfg(feature = "rusb")]
pub(crate) use rusb_discovery::{find_sibling_device, is_audio, is_camera, is_motor};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subdevice_pid_predicates_match_kinect_v1_and_skip_v2() {
        assert!(is_camera_ids(VID_MICROSOFT, PID_NUI_CAMERA));
        assert!(is_camera_ids(VID_MICROSOFT, PID_K4W_CAMERA));
        assert!(!is_camera_ids(VID_MICROSOFT, PID_KV2_CAMERA));
        assert!(!is_camera_ids(0x1234, PID_NUI_CAMERA));

        assert!(is_motor_ids(VID_MICROSOFT, PID_NUI_MOTOR));
        assert!(!is_motor_ids(VID_MICROSOFT, PID_NUI_CAMERA));

        assert!(is_audio_ids(VID_MICROSOFT, PID_NUI_AUDIO));
        assert!(is_audio_ids(VID_MICROSOFT, PID_K4W_AUDIO));
        assert!(is_audio_ids(VID_MICROSOFT, PID_K4W_AUDIO_ALT_1));
        assert!(is_audio_ids(VID_MICROSOFT, PID_K4W_AUDIO_ALT_2));
        assert!(!is_audio_ids(VID_MICROSOFT, PID_NUI_MOTOR));
    }
}
