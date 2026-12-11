#![forbid(unsafe_code)]

//! Pure-Rust `nusb` transport for Kinect v1 device discovery, topology sibling matching, descriptor
//! parsing, motor/LED control, and audio firmware upload.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use nusb::transfer::{Bulk, ControlIn, ControlOut, ControlType, In, Out, Recipient};
use nusb::{Device, DeviceInfo, Endpoint, Interface, MaybeFuture};

use crate::error::{FreenectError, UsbError};
use crate::types::{DeviceAttributes, PID_KV2_CAMERA, VID_MICROSOFT};
use crate::usb::control::UsbControlIo;
#[cfg(test)]
use crate::usb::discovery::is_motor_ids;
use crate::usb::discovery::{is_audio_ids, is_camera_ids};

/// Decode standard USB `bmRequestType` (`direction_in` expected) into `nusb` [`ControlType`] and
/// [`Recipient`].
///
/// # Errors
///
/// Returns [`UsbError::InvalidParam`] if the direction bit mismatches or reserved bits are set.
pub(crate) const fn decode_control_request(
    expected_in: bool,
    request_type: u8,
) -> Result<(ControlType, Recipient), UsbError> {
    let is_in = (request_type & 0x80) != 0;
    if is_in != expected_in {
        return Err(UsbError::InvalidParam);
    }
    let ctrl = match (request_type >> 5) & 0x03 {
        0 => ControlType::Standard,
        1 => ControlType::Class,
        2 => ControlType::Vendor,
        _ => return Err(UsbError::InvalidParam),
    };
    let recipient = match request_type & 0x1F {
        0 => Recipient::Device,
        1 => Recipient::Interface,
        2 => Recipient::Endpoint,
        3 => Recipient::Other,
        _ => return Err(UsbError::InvalidParam),
    };
    Ok((ctrl, recipient))
}

#[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
fn sibling_topology_key(info: &DeviceInfo) -> (&str, &[u8]) {
    (info.bus_id(), info.port_chain())
}

/// Find the sibling USB subdevice index (`motor` or `audio`) matching `camera` using the same
/// 3-tier topology heuristic as `fnusb_find_sibling_device` (`usb_libusb10.c:94-152`):
/// 1. Same bus & same parent hub port chain,
/// 2. Unique matching candidate on the same USB bus,
/// 3. Unique matching candidate system-wide.
#[must_use]
pub(crate) fn find_sibling_index_by_topology<T>(
    camera_bus_id: &str,
    camera_port_chain: &[u8],
    candidates: &[T],
    mut is_match: impl FnMut(&T) -> bool,
    mut bus_of: impl FnMut(&T) -> &str,
    mut port_chain_of: impl FnMut(&T) -> &[u8],
) -> Option<usize> {
    let cam_parent = if camera_port_chain.is_empty() {
        None
    } else {
        Some(&camera_port_chain[..camera_port_chain.len() - 1])
    };

    let mut total_matches = 0_usize;
    let mut same_bus_matches = 0_usize;
    let mut single_idx = None;
    let mut same_bus_idx = None;

    for (idx, cand) in candidates.iter().enumerate() {
        if !is_match(cand) {
            continue;
        }
        total_matches += 1;
        single_idx = if total_matches == 1 { Some(idx) } else { None };

        if bus_of(cand) != camera_bus_id {
            continue;
        }
        same_bus_matches += 1;
        same_bus_idx = if same_bus_matches == 1 {
            Some(idx)
        } else {
            None
        };

        let cand_ports = port_chain_of(cand);
        if let Some(expected_parent) = cam_parent
            && !cand_ports.is_empty()
            && &cand_ports[..cand_ports.len() - 1] == expected_parent
        {
            return Some(idx);
        }
    }

    same_bus_idx.or(single_idx)
}

#[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
pub(crate) fn find_nusb_sibling(
    camera: &DeviceInfo,
    devices: &[DeviceInfo],
    predicate: fn(u16, u16) -> bool,
) -> Option<usize> {
    let (bus, chain) = sibling_topology_key(camera);
    find_sibling_index_by_topology(
        bus,
        chain,
        devices,
        |d| predicate(d.vendor_id(), d.product_id()),
        DeviceInfo::bus_id,
        DeviceInfo::port_chain,
    )
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
pub(crate) fn find_nusb_sibling(
    _camera: &DeviceInfo,
    devices: &[DeviceInfo],
    predicate: fn(u16, u16) -> bool,
) -> Option<usize> {
    find_sibling_index_by_topology(
        "",
        &[],
        devices,
        |d| predicate(d.vendor_id(), d.product_id()),
        |_| "",
        |_| &[],
    )
}

pub(crate) fn list_nusb_devices_vec() -> Result<Vec<DeviceInfo>, FreenectError> {
    Ok(nusb::list_devices().wait()?.collect())
}

pub(crate) fn count_nusb_devices() -> Result<usize, FreenectError> {
    let devices = list_nusb_devices_vec()?;
    let mut found = 0_usize;
    for dev in &devices {
        if is_camera_ids(dev.vendor_id(), dev.product_id()) {
            found += 1;
        } else if dev.vendor_id() == VID_MICROSOFT && dev.product_id() == PID_KV2_CAMERA {
            // Skip Kinect v2.
        }
    }
    Ok(found)
}

pub(crate) fn list_nusb_device_attributes() -> Result<Vec<DeviceAttributes>, FreenectError> {
    const K4W_1473_SERIAL: &str = "0000000000000000";

    let devices = list_nusb_devices_vec()?;
    let mut result = Vec::new();

    for cam in &devices {
        if !is_camera_ids(cam.vendor_id(), cam.product_id()) {
            continue;
        }
        let Ok(Some(mut serial)) = cam.get_serial_number_string().wait() else {
            continue;
        };

        if serial.starts_with(K4W_1473_SERIAL)
            && let Some(audio_idx) = find_nusb_sibling(cam, &devices, is_audio_ids)
            && let Ok(Some(audio_serial)) = devices[audio_idx].get_serial_number_string().wait()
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

pub(crate) fn find_nusb_camera_by_index(
    devices: &[DeviceInfo],
    index: usize,
) -> Result<usize, FreenectError> {
    let mut cam_idx = 0_usize;
    for (i, dev) in devices.iter().enumerate() {
        if !is_camera_ids(dev.vendor_id(), dev.product_id()) {
            continue;
        }
        if cam_idx == index {
            return Ok(i);
        }
        cam_idx += 1;
    }
    Err(FreenectError::DeviceNotFound(format!(
        "no Kinect v1 camera at index {index}"
    )))
}

/// Scan raw concatenated USB descriptors (starting after the 18-byte device descriptor or at a
/// configuration descriptor) to extract the high-bandwidth isochronous packet byte limit for
/// `(interface, alt_setting, endpoint)`.
#[cfg(any(target_os = "linux", test))]
#[must_use]
pub(crate) fn parse_max_iso_packet_size_from_descriptors(
    descriptors: &[u8],
    interface_num: u8,
    alt_setting: u8,
    endpoint: u8,
) -> Option<usize> {
    let mut cur_iface = None;
    let mut cur_alt = None;
    let mut offset = 0_usize;

    while offset + 2 <= descriptors.len() {
        let len = usize::from(descriptors[offset]);
        if len < 2 || offset + len > descriptors.len() {
            break;
        }
        let dtype = descriptors[offset + 1];
        let rec = &descriptors[offset..offset + len];
        if dtype == 0x04 && len >= 9 {
            cur_iface = Some(rec[2]);
            cur_alt = Some(rec[3]);
        } else if dtype == 0x05
            && len >= 7
            && cur_iface == Some(interface_num)
            && cur_alt == Some(alt_setting)
            && rec[2] == endpoint
            && (rec[3] & 0x03) == 0x01
        {
            let raw = u16::from_le_bytes([rec[4], rec[5]]);
            let base = usize::from(raw & 0x07FF);
            let mult = 1_usize + usize::from((raw >> 11) & 0x03);
            return Some(base * mult);
        }
        offset += len;
    }

    None
}

#[cfg(target_os = "linux")]
pub(crate) fn nusb_max_iso_packet_size(
    sysfs_path: &std::path::Path,
    alt_setting: u8,
    endpoint: u8,
    default_size: usize,
) -> usize {
    let Ok(bytes) = std::fs::read(sysfs_path.join("descriptors")) else {
        return default_size;
    };
    parse_max_iso_packet_size_from_descriptors(&bytes, 0, alt_setting, endpoint)
        .filter(|&n| n > 0)
        .unwrap_or(default_size)
}

/// Opened `nusb` subdevice handle (`motor` or `audio`) supporting EP0 control and bulk `0x01`/`0x81`.
pub(crate) struct NusbSubdeviceHandle {
    device: Arc<Device>,
    iface0: Interface,
    bulk_out: Mutex<Option<(u8, Endpoint<Bulk, Out>)>>,
    bulk_in: Mutex<Option<(u8, Endpoint<Bulk, In>)>>,
}

impl NusbSubdeviceHandle {
    pub(crate) fn open_and_claim(info: &DeviceInfo) -> Result<Self, FreenectError> {
        let device = info.open().wait()?;
        let iface0 = device.detach_and_claim_interface(0).wait()?;
        Ok(Self {
            device: Arc::new(device),
            iface0,
            bulk_out: Mutex::new(None),
            bulk_in: Mutex::new(None),
        })
    }

    pub(crate) fn interface_count(&self) -> usize {
        self.device
            .active_configuration()
            .map_or(0, |cfg| usize::from(cfg.num_interfaces()))
    }

    pub(crate) fn release(self) {
        if let Ok(mut out) = self.bulk_out.lock() {
            let _ = out.take();
        }
        if let Ok(mut inp) = self.bulk_in.lock() {
            let _ = inp.take();
        }
        let _ = self.iface0.release().wait();
    }
}

impl UsbControlIo for NusbSubdeviceHandle {
    fn write_control(
        &self,
        request_type: u8,
        request: u8,
        value: u16,
        index: u16,
        data: &[u8],
        timeout: Duration,
    ) -> Result<usize, FreenectError> {
        let (control_type, recipient) = decode_control_request(false, request_type)?;
        self.iface0
            .control_out(
                ControlOut {
                    control_type,
                    recipient,
                    request,
                    value,
                    index,
                    data,
                },
                timeout,
            )
            .wait()?;
        Ok(data.len())
    }

    fn read_control(
        &self,
        request_type: u8,
        request: u8,
        value: u16,
        index: u16,
        buf: &mut [u8],
        timeout: Duration,
    ) -> Result<usize, FreenectError> {
        let (control_type, recipient) = decode_control_request(true, request_type)?;
        let length =
            u16::try_from(buf.len()).map_err(|_| FreenectError::Usb(UsbError::InvalidParam))?;
        let data = self
            .iface0
            .control_in(
                ControlIn {
                    control_type,
                    recipient,
                    request,
                    value,
                    index,
                    length,
                },
                timeout,
            )
            .wait()?;
        let n = data.len().min(buf.len());
        buf[..n].copy_from_slice(&data[..n]);
        Ok(n)
    }

    fn write_bulk(
        &self,
        endpoint: u8,
        data: &[u8],
        timeout: Duration,
    ) -> Result<usize, FreenectError> {
        let mut guard = self
            .bulk_out
            .lock()
            .map_err(|_| FreenectError::Usb(UsbError::Other("mutex poisoned".to_owned())))?;
        if guard
            .as_ref()
            .is_none_or(|(cached_ep, _)| *cached_ep != endpoint)
        {
            *guard = Some((endpoint, self.iface0.endpoint::<Bulk, Out>(endpoint)?));
        }
        let (_, ep) = guard
            .as_mut()
            .ok_or(FreenectError::Usb(UsbError::NotFound))?;
        let mut buf = ep.allocate(data.len());
        buf.extend_from_slice(data);
        let completion = ep.transfer_blocking(buf, timeout);
        completion.status?;
        Ok(completion.actual_len)
    }

    fn read_bulk(
        &self,
        endpoint: u8,
        out_buf: &mut [u8],
        timeout: Duration,
    ) -> Result<usize, FreenectError> {
        let mut guard = self
            .bulk_in
            .lock()
            .map_err(|_| FreenectError::Usb(UsbError::Other("mutex poisoned".to_owned())))?;
        if guard
            .as_ref()
            .is_none_or(|(cached_ep, _)| *cached_ep != endpoint)
        {
            *guard = Some((endpoint, self.iface0.endpoint::<Bulk, In>(endpoint)?));
        }
        let (_, ep) = guard
            .as_mut()
            .ok_or(FreenectError::Usb(UsbError::NotFound))?;
        let max_pkt = ep.max_packet_size().max(1);
        let req_len = out_buf.len().max(1).div_ceil(max_pkt) * max_pkt;
        let mut buf = ep.allocate(req_len);
        buf.set_requested_len(req_len);
        let completion = ep.transfer_blocking(buf, timeout);
        completion.status?;
        let n = completion
            .actual_len
            .min(completion.buffer.len())
            .min(out_buf.len());
        out_buf[..n].copy_from_slice(&completion.buffer[..n]);
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone)]
    struct MockDev {
        vid: u16,
        pid: u16,
        bus: &'static str,
        ports: &'static [u8],
    }

    #[test]
    fn decodes_control_directions_and_rejects_mismatch() {
        assert_eq!(
            decode_control_request(false, 0x40),
            Ok((ControlType::Vendor, Recipient::Device))
        );
        assert_eq!(
            decode_control_request(true, 0xC0),
            Ok((ControlType::Vendor, Recipient::Device))
        );
        assert_eq!(
            decode_control_request(false, 0xC0),
            Err(UsbError::InvalidParam)
        );
        assert_eq!(
            decode_control_request(true, 0x40),
            Err(UsbError::InvalidParam)
        );
    }

    #[test]
    fn sibling_matcher_prefers_same_parent_then_same_bus_then_unique() {
        let devs = [
            // Kinect 0 on bus "1", hub port 2 -> children [2, 1], [2, 2]
            MockDev {
                vid: VID_MICROSOFT,
                pid: 0x02AE,
                bus: "1",
                ports: &[2, 1],
            },
            MockDev {
                vid: VID_MICROSOFT,
                pid: 0x02B0,
                bus: "1",
                ports: &[2, 2],
            },
            // Second motor on bus "1", hub port 3 -> child [3, 2]
            MockDev {
                vid: VID_MICROSOFT,
                pid: 0x02B0,
                bus: "1",
                ports: &[3, 2],
            },
        ];

        let motor_idx = find_sibling_index_by_topology(
            devs[0].bus,
            devs[0].ports,
            &devs,
            |d| is_motor_ids(d.vid, d.pid),
            |d| d.bus,
            |d| d.ports,
        );
        assert_eq!(motor_idx, Some(1));
    }

    #[test]
    fn parses_high_bandwidth_iso_packet_size_from_descriptors() {
        // Device desc (18 bytes) + Config (9) + Iface 0 Alt 0 (9) + EP 0x82 iso (wMaxPacketSize=0x13C0 -> 960 * 3 = 2880)
        // + Iface 0 Alt 1 (9) + EP 0x82 iso (wMaxPacketSize=0x0BC0 -> 960 * 2 = 1920)
        let mut raw = vec![0_u8; 18];
        raw[0] = 18;
        raw[1] = 0x01;
        raw.extend_from_slice(&[9, 0x02, 41, 0, 1, 1, 0, 0x80, 50]);
        raw.extend_from_slice(&[9, 0x04, 0, 0, 1, 0xFF, 0, 0, 0]);
        raw.extend_from_slice(&[7, 0x05, 0x82, 0x01, 0xC0, 0x13, 1]);
        raw.extend_from_slice(&[9, 0x04, 0, 1, 1, 0xFF, 0, 0, 0]);
        raw.extend_from_slice(&[7, 0x05, 0x82, 0x01, 0xC0, 0x0B, 1]);

        assert_eq!(
            parse_max_iso_packet_size_from_descriptors(&raw, 0, 0, 0x82),
            Some(960 * 3)
        );
        assert_eq!(
            parse_max_iso_packet_size_from_descriptors(&raw, 0, 1, 0x82),
            Some(960 * 2)
        );
        assert_eq!(
            parse_max_iso_packet_size_from_descriptors(&raw, 0, 0, 0x81),
            None
        );
    }

    #[test]
    fn nusb_enumeration_runs_without_device() {
        let _ = count_nusb_devices();
    }
}
