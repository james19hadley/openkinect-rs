use std::sync::Arc;
#[cfg(test)]
use std::sync::Mutex;
use std::time::Duration;

#[cfg(feature = "rusb")]
use rusb::{Context, Device, DeviceHandle, UsbContext};

use crate::error::FreenectError;
#[cfg(all(feature = "nusb", not(target_os = "linux")))]
use crate::error::UsbError;
use crate::lut::ZeroPlaneInfo;
use crate::registration::{RegInfo, RegPadInfo};
use crate::types::{
    DepthFormat, DeviceFlags, LedOption, PID_K4W_AUDIO, PID_K4W_CAMERA, PID_NUI_AUDIO,
    RawTiltState, Resolution, VideoFormat, find_depth_mode, find_video_mode,
};
use crate::usb::control::{
    UsbControlIo, set_led_alt, upload_firmware_from_disk, upload_firmware_from_memory,
};
#[cfg(feature = "rusb")]
use crate::usb::discovery::{find_sibling_device, is_audio, is_camera, is_motor};
#[cfg(feature = "nusb")]
use crate::usb::discovery::{is_audio_ids, is_motor_ids};
#[cfg(feature = "nusb")]
use crate::usb::nusb_backend::{
    NusbSubdeviceHandle, find_nusb_camera_by_index, find_nusb_sibling, list_nusb_devices_vec,
};
#[cfg(all(feature = "nusb", target_os = "linux"))]
use crate::usb::nusb_iso::UsbfsCameraHandle;

use super::KinectDevice;
use super::context::{ContextBackend, LiveControl};

pub(super) fn resolve_k4w_serial(
    serial: String,
    audio_serial: impl FnOnce() -> Option<String>,
) -> String {
    if serial.starts_with("0000000000000000")
        && let Some(alt) = audio_serial()
        && !alt.is_empty()
    {
        return alt;
    }
    serial
}

fn select_audio_fw<'a>(
    pid: u16,
    fw_nui: Option<&'a [u8]>,
    fw_k4w: Option<&'a [u8]>,
) -> Option<&'a [u8]> {
    match pid {
        PID_NUI_AUDIO => fw_nui,
        PID_K4W_AUDIO => fw_k4w,
        _ => None,
    }
}

fn upload_and_wait_audio<H: UsbControlIo>(
    handle: H,
    serial: &str,
    audio_tag: &mut u32,
    mem_fw: Option<&[u8]>,
    release: impl FnOnce(H),
    mut find_reenumerated: impl FnMut(&str) -> Option<H>,
) -> Result<(H, bool), FreenectError> {
    if let Some(fw) = mem_fw {
        upload_firmware_from_memory(&handle, audio_tag, fw)?;
    } else {
        upload_firmware_from_disk(&handle, audio_tag, "audios.bin")?;
    }
    release(handle);

    for _ in 0..10 {
        if let Some(handle) = find_reenumerated(serial) {
            return Ok((handle, true));
        }
        std::thread::sleep(Duration::from_secs(1));
    }

    Err(FreenectError::SubdeviceMissing(
        "audio device did not reenumerate after firmware upload",
    ))
}

#[allow(clippy::too_many_arguments)]
fn finish_open_device(
    ctx: ContextBackend,
    cam: Option<LiveControl>,
    cam_pid: u16,
    #[cfg_attr(not(feature = "rusb"), allow(dead_code))] detached_cam_kernel_driver: bool,
    motor: Option<LiveControl>,
    audio: Option<LiveControl>,
    motor_control_with_audio_enabled: bool,
    alt_motor_tag: u32,
    active_subdevs: DeviceFlags,
    zero_plane_res: usize,
    #[cfg(all(feature = "nusb", target_os = "linux"))] nusb_cam_sysfs: Option<std::path::PathBuf>,
) -> Result<KinectDevice, FreenectError> {
    let default_video = find_video_mode(Resolution::Medium, VideoFormat::Rgb).ok_or_else(|| {
        FreenectError::InvalidMode {
            kind: "video",
            message: "default Medium/Rgb mode missing".into(),
        }
    })?;
    let default_depth =
        find_depth_mode(Resolution::Medium, DepthFormat::Depth11Bit).ok_or_else(|| {
            FreenectError::InvalidMode {
                kind: "depth",
                message: "default Medium/Depth11Bit mode missing".into(),
            }
        })?;

    let mut device = KinectDevice {
        ctx,
        cam,
        cam_pid,
        cam_tag: 0,
        detached_cam_kernel_driver,
        #[cfg(all(feature = "nusb", target_os = "linux"))]
        nusb_cam_sysfs,
        motor,
        audio,
        motor_control_with_audio_enabled,
        alt_motor_tag,
        enabled_subdevices: active_subdevs,
        depth_mode: default_depth,
        video_mode: default_video,
        reg_info: RegInfo::default(),
        reg_pad_info: RegPadInfo::default(),
        zero_plane_info: ZeroPlaneInfo {
            dcmos_emitter_dist: 7.5,
            dcmos_rcmos_dist: 2.4,
            reference_distance: 120.0,
            reference_pixel_size: 0.1042,
        },
        const_shift: 272.0,
        raw_state: RawTiltState {
            accelerometer_x: 0,
            accelerometer_y: 0,
            accelerometer_z: 0,
            tilt_angle: 0,
            tilt_status: crate::types::TiltStatusCode::Stopped,
        },
        depth_cb: None,
        video_cb: None,
        depth_iso: None,
        video_iso: None,
        depth_pipeline: None,
        video_pipeline: None,
        #[cfg(test)]
        mock_iso_next: Mutex::new(None),
    };

    if device.cam.is_some() {
        device.camera_init(zero_plane_res)?;
    }

    Ok(device)
}

#[cfg(feature = "rusb")]
struct RusbCamRollback {
    handle: Option<Arc<DeviceHandle<Context>>>,
    detached_kernel_driver: bool,
}

#[cfg(feature = "rusb")]
impl RusbCamRollback {
    fn into_handle(mut self) -> Option<Arc<DeviceHandle<Context>>> {
        self.handle.take()
    }
}

#[cfg(feature = "rusb")]
impl Drop for RusbCamRollback {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.release_interface(0);
            if self.detached_kernel_driver {
                let _ = handle.attach_kernel_driver(0);
            }
        }
    }
}

#[cfg(feature = "rusb")]
pub(super) fn open_rusb_kinect_device(
    ctx_backend: &ContextBackend,
    usb: &Context,
    index: usize,
    requested_subdevs: DeviceFlags,
    fw_nui: Option<&[u8]>,
    fw_k4w: Option<&[u8]>,
) -> Result<KinectDevice, FreenectError> {
    let devices = usb.devices()?;
    let camera = find_camera_by_index(&devices, index)?;
    let (
        cam_handle,
        cam_pid,
        detached_cam_kernel_driver,
        active_subdevs,
        zero_plane_res,
        device_does_motor_with_audio,
    ) = open_camera_subdevice(&camera, &devices, requested_subdevs)?;
    let cam_guard = RusbCamRollback {
        handle: cam_handle,
        detached_kernel_driver: detached_cam_kernel_driver,
    };

    let motor_handle = if active_subdevs.contains(DeviceFlags::MOTOR) {
        let motor_dev = find_sibling_device(&camera, &devices, is_motor)
            .ok_or(FreenectError::SubdeviceMissing("motor"))?;
        let handle = motor_dev.open()?;
        handle.claim_interface(0)?;
        Some(LiveControl::Rusb(Arc::new(handle)))
    } else {
        None
    };

    let mut audio_tag = 0_u32;
    let mut motor_control_with_audio_enabled = false;
    let audio_handle = if active_subdevs.contains(DeviceFlags::AUDIO) {
        let audio_dev = find_sibling_device(&camera, &devices, is_audio)
            .ok_or(FreenectError::SubdeviceMissing("audio"))?;
        let (handle, has_two_ifaces) =
            open_and_maybe_upload_audio(usb, &audio_dev, &mut audio_tag, fw_nui, fw_k4w)?;
        if has_two_ifaces && device_does_motor_with_audio {
            motor_control_with_audio_enabled = true;
        }
        Some(LiveControl::Rusb(Arc::new(handle)))
    } else {
        None
    };

    finish_open_device(
        ctx_backend.clone(),
        cam_guard.into_handle().map(LiveControl::Rusb),
        cam_pid,
        detached_cam_kernel_driver,
        motor_handle,
        audio_handle,
        motor_control_with_audio_enabled,
        audio_tag,
        active_subdevs,
        zero_plane_res,
        #[cfg(all(feature = "nusb", target_os = "linux"))]
        None,
    )
}

#[cfg(feature = "rusb")]
type OpenedCameraSubdevice = (
    Option<Arc<DeviceHandle<Context>>>,
    u16,
    bool,
    DeviceFlags,
    usize,
    bool,
);

#[cfg(feature = "rusb")]
fn find_camera_by_index(
    devices: &rusb::DeviceList<Context>,
    index: usize,
) -> Result<Device<Context>, FreenectError> {
    let mut cam_idx = 0_usize;
    for dev in devices.iter() {
        let Ok(desc) = dev.device_descriptor() else {
            continue;
        };
        if !is_camera(&desc) {
            continue;
        }
        if cam_idx == index {
            return Ok(dev);
        }
        cam_idx += 1;
    }
    Err(FreenectError::DeviceNotFound(format!(
        "no Kinect v1 camera at index {index}"
    )))
}

#[cfg(feature = "rusb")]
fn open_camera_subdevice(
    camera: &Device<Context>,
    devices: &rusb::DeviceList<Context>,
    requested_subdevs: DeviceFlags,
) -> Result<OpenedCameraSubdevice, FreenectError> {
    let mut active_subdevs = requested_subdevs;
    let mut zero_plane_res = 322_usize;
    let mut device_does_motor_with_audio = false;

    if !active_subdevs.contains(DeviceFlags::CAMERA) {
        return Ok((
            None,
            0,
            false,
            active_subdevs,
            zero_plane_res,
            device_does_motor_with_audio,
        ));
    }

    let desc = camera.device_descriptor()?;
    let cam_pid = desc.product_id();
    let handle = camera.open()?;

    // `bcdDevice` `0x010b` (267 decimal) identifies classic model 1414.
    let bcd_raw = desc.device_version();
    let is_classic_1414 = u16::from(bcd_raw.major()) == 1
        && u16::from(bcd_raw.minor()) == 0
        && u16::from(bcd_raw.sub_minor()) == 11;
    if cam_pid == PID_K4W_CAMERA || !is_classic_1414 {
        let requested = active_subdevs;
        active_subdevs.remove(DeviceFlags::MOTOR);
        zero_plane_res = 334;
        device_does_motor_with_audio = true;

        if let Some(audio_dev) = find_sibling_device(camera, devices, is_audio) {
            keep_alive_led(&audio_dev);
        }
        if requested.contains(DeviceFlags::MOTOR) && !requested.contains(DeviceFlags::AUDIO) {
            active_subdevs.insert(DeviceFlags::AUDIO);
        }
    }

    let mut detached_kernel_driver = false;
    if handle.kernel_driver_active(0).unwrap_or(false) {
        handle.detach_kernel_driver(0)?;
        detached_kernel_driver = true;
    }
    handle.claim_interface(0)?;
    if cam_pid == PID_K4W_CAMERA {
        handle.set_alternate_setting(0, 1)?;
    }

    Ok((
        Some(Arc::new(handle)),
        cam_pid,
        detached_kernel_driver,
        active_subdevs,
        zero_plane_res,
        device_does_motor_with_audio,
    ))
}

#[cfg(feature = "rusb")]
fn keep_alive_led(audio: &Device<Context>) {
    let Ok(handle) = audio.open() else {
        return;
    };
    let _ = handle.reset();
    drop(handle);

    let Ok(handle) = audio.open() else {
        return;
    };
    if handle.claim_interface(0).is_ok() {
        let mut tag = 0_u32;
        let _ = set_led_alt(&handle, &mut tag, LedOption::Green);
        let _ = handle.release_interface(0);
    }
}

#[cfg(feature = "rusb")]
fn open_and_maybe_upload_audio(
    usb: &Context,
    audio_dev: &Device<Context>,
    audio_tag: &mut u32,
    fw_nui: Option<&[u8]>,
    fw_k4w: Option<&[u8]>,
) -> Result<(DeviceHandle<Context>, bool), FreenectError> {
    let desc = audio_dev.device_descriptor()?;
    let handle = audio_dev.open()?;
    handle.claim_interface(0)?;

    let num_ifaces = audio_dev
        .active_config_descriptor()
        .map_or(0, |cfg| cfg.num_interfaces());
    if num_ifaces >= 2 {
        return Ok((handle, true));
    }

    let serial = handle.read_serial_number_string_ascii(&desc)?;
    let mem_fw = select_audio_fw(desc.product_id(), fw_nui, fw_k4w);
    upload_and_wait_audio(
        handle,
        &serial,
        audio_tag,
        mem_fw,
        |h| {
            let _ = h.release_interface(0);
        },
        |ser| {
            let new_devs = usb.devices().ok()?;
            for cand in new_devs.iter() {
                let cand_desc = cand.device_descriptor().ok()?;
                if !is_audio(&cand_desc) {
                    continue;
                }
                let cand_handle = cand.open().ok()?;
                let cand_serial = cand_handle
                    .read_serial_number_string_ascii(&cand_desc)
                    .ok()?;
                if cand_serial == ser && cand_handle.claim_interface(0).is_ok() {
                    let iface_count = cand
                        .active_config_descriptor()
                        .map_or(0, |cfg| cfg.num_interfaces());
                    if iface_count >= 2 {
                        return Some(cand_handle);
                    }
                    let _ = cand_handle.release_interface(0);
                }
            }
            None
        },
    )
}

#[cfg(feature = "nusb")]
pub(super) fn open_nusb_kinect_device(
    ctx_backend: &ContextBackend,
    index: usize,
    requested_subdevs: DeviceFlags,
    fw_nui: Option<&[u8]>,
    fw_k4w: Option<&[u8]>,
) -> Result<KinectDevice, FreenectError> {
    let devices = list_nusb_devices_vec()?;
    let cam_idx = find_nusb_camera_by_index(&devices, index)?;
    let camera_info = &devices[cam_idx];
    let cam_pid = camera_info.product_id();
    let is_classic_1414 = camera_info.device_version() == 0x010B;

    let mut active_subdevs = requested_subdevs;
    let mut zero_plane_res = 322_usize;
    let mut device_does_motor_with_audio = false;
    let mut refreshed_audio: Option<nusb::DeviceInfo> = None;

    if active_subdevs.contains(DeviceFlags::CAMERA)
        && (cam_pid == PID_K4W_CAMERA || !is_classic_1414)
    {
        let requested = active_subdevs;
        active_subdevs.remove(DeviceFlags::MOTOR);
        zero_plane_res = 334;
        device_does_motor_with_audio = true;

        if let Some(audio_idx) = find_nusb_sibling(camera_info, &devices, is_audio_ids) {
            refreshed_audio = keep_alive_led_nusb(camera_info, &devices[audio_idx]);
        }
        if requested.contains(DeviceFlags::MOTOR) && !requested.contains(DeviceFlags::AUDIO) {
            active_subdevs.insert(DeviceFlags::AUDIO);
        }
    }

    #[cfg(target_os = "linux")]
    let (cam_handle, detached_cam_kernel_driver, nusb_cam_sysfs) = if active_subdevs
        .contains(DeviceFlags::CAMERA)
    {
        let handle =
            UsbfsCameraHandle::open_and_claim(camera_info.busnum(), camera_info.device_address())?;
        if cam_pid == PID_K4W_CAMERA {
            handle.set_alternate_setting(1)?;
        }
        let detached = handle.detached_kernel_driver();
        ctx_backend.register_nusb_camera(&handle);
        (
            Some(LiveControl::NusbCamera(handle)),
            detached,
            Some(camera_info.sysfs_path().to_path_buf()),
        )
    } else {
        (None, false, None)
    };

    #[cfg(not(target_os = "linux"))]
    let (cam_handle, detached_cam_kernel_driver) = if active_subdevs.contains(DeviceFlags::CAMERA) {
        return Err(FreenectError::Usb(UsbError::NotSupported));
    } else {
        (None, false)
    };

    let motor_handle = if active_subdevs.contains(DeviceFlags::MOTOR) {
        let motor_idx = find_nusb_sibling(camera_info, &devices, is_motor_ids)
            .ok_or(FreenectError::SubdeviceMissing("motor"))?;
        let handle = NusbSubdeviceHandle::open_and_claim(&devices[motor_idx])?;
        Some(LiveControl::NusbSubdevice(Arc::new(handle)))
    } else {
        None
    };

    let mut audio_tag = 0_u32;
    let mut motor_control_with_audio_enabled = false;
    let audio_handle = if active_subdevs.contains(DeviceFlags::AUDIO) {
        let audio_info = if let Some(fresh) = refreshed_audio.as_ref() {
            fresh
        } else {
            let audio_idx = find_nusb_sibling(camera_info, &devices, is_audio_ids)
                .ok_or(FreenectError::SubdeviceMissing("audio"))?;
            &devices[audio_idx]
        };
        let (handle, has_two_ifaces) =
            open_and_maybe_upload_audio_nusb(audio_info, &mut audio_tag, fw_nui, fw_k4w)?;
        if has_two_ifaces && device_does_motor_with_audio {
            motor_control_with_audio_enabled = true;
        }
        Some(LiveControl::NusbSubdevice(Arc::new(handle)))
    } else {
        None
    };

    finish_open_device(
        ctx_backend.clone(),
        cam_handle,
        cam_pid,
        detached_cam_kernel_driver,
        motor_handle,
        audio_handle,
        motor_control_with_audio_enabled,
        audio_tag,
        active_subdevs,
        zero_plane_res,
        #[cfg(all(feature = "nusb", target_os = "linux"))]
        nusb_cam_sysfs,
    )
}

#[cfg(feature = "nusb")]
fn find_refreshed_nusb_audio(
    camera_info: &nusb::DeviceInfo,
    old_audio_serial: Option<&str>,
) -> Option<nusb::DeviceInfo> {
    use nusb::MaybeFuture;

    for attempt in 0..10 {
        if attempt > 0 {
            std::thread::sleep(Duration::from_millis(50));
        }
        let Ok(fresh_devs) = list_nusb_devices_vec() else {
            continue;
        };
        if let Some(idx) = find_nusb_sibling(camera_info, &fresh_devs, is_audio_ids) {
            return fresh_devs.into_iter().nth(idx);
        }
        if let Some(serial) = old_audio_serial {
            for cand in fresh_devs {
                if is_audio_ids(cand.vendor_id(), cand.product_id())
                    && let Ok(Some(cand_serial)) = cand.get_serial_number_string().wait()
                    && cand_serial == serial
                {
                    return Some(cand);
                }
            }
        }
    }
    None
}

#[cfg(feature = "nusb")]
fn keep_alive_led_nusb(
    camera_info: &nusb::DeviceInfo,
    audio_info: &nusb::DeviceInfo,
) -> Option<nusb::DeviceInfo> {
    use nusb::MaybeFuture;

    let old_serial = audio_info.get_serial_number_string().wait().ok().flatten();
    let Ok(dev) = audio_info.open().wait() else {
        return None;
    };
    let _ = dev.reset().wait();
    drop(dev);

    // Re-enumerate fresh `DeviceInfo` after `dev.reset()` because a USB bus reset may assign
    // a new device address / `devnum`, making the pre-reset snapshot stale.
    let fresh_audio = find_refreshed_nusb_audio(camera_info, old_serial.as_deref())?;
    if let Ok(handle) = NusbSubdeviceHandle::open_and_claim(&fresh_audio) {
        let mut tag = 0_u32;
        let _ = set_led_alt(&handle, &mut tag, LedOption::Green);
        handle.release();
    }
    Some(fresh_audio)
}

#[cfg(feature = "nusb")]
fn open_and_maybe_upload_audio_nusb(
    audio_info: &nusb::DeviceInfo,
    audio_tag: &mut u32,
    fw_nui: Option<&[u8]>,
    fw_k4w: Option<&[u8]>,
) -> Result<(NusbSubdeviceHandle, bool), FreenectError> {
    use nusb::MaybeFuture;

    let handle = NusbSubdeviceHandle::open_and_claim(audio_info)?;
    if handle.interface_count() >= 2 {
        return Ok((handle, true));
    }

    let serial = audio_info
        .get_serial_number_string()
        .wait()?
        .unwrap_or_default();
    let mem_fw = select_audio_fw(audio_info.product_id(), fw_nui, fw_k4w);
    upload_and_wait_audio(
        handle,
        &serial,
        audio_tag,
        mem_fw,
        NusbSubdeviceHandle::release,
        |ser| {
            for cand in list_nusb_devices_vec().ok()? {
                if !is_audio_ids(cand.vendor_id(), cand.product_id()) {
                    continue;
                }
                if cand
                    .get_serial_number_string()
                    .wait()
                    .ok()
                    .flatten()
                    .as_deref()
                    == Some(ser)
                    && let Ok(cand_handle) = NusbSubdeviceHandle::open_and_claim(&cand)
                {
                    if cand_handle.interface_count() >= 2 {
                        return Some(cand_handle);
                    }
                    cand_handle.release();
                }
            }
            None
        },
    )
}
