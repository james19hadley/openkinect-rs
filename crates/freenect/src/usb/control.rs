#![forbid(unsafe_code)]

//! Synchronous EP0 control and bulk USB protocol helpers for camera, motor, and audio subdevices.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[cfg(feature = "rusb")]
use rusb::{Context, DeviceHandle};

use crate::error::{FreenectError, ProtocolError, UsbError};
#[cfg(any(feature = "rusb", feature = "nusb"))]
use crate::lut::ZeroPlaneInfo;
#[cfg(any(feature = "rusb", feature = "nusb"))]
use crate::protocol::{
    CAM_CMD_MAX_BUF, CAM_HDR_SIZE, CAM_REPLY_MAX_BUF, FirmwareHeader, decode_alt_motor_reply,
    decode_alt_tilt_reply, decode_cam_reply, decode_tilt_state, encode_alt_motor_cmd,
    encode_bootloader_cmd, encode_cam_cmd, encode_tilt_wvalue, map_led_for_alt,
    parse_fixed_params_zero_plane, parse_reg_const_shift_reply, parse_reg_info_reply,
    parse_reg_pad_info_reply,
};
#[cfg(any(feature = "rusb", feature = "nusb"))]
use crate::registration::{RegInfo, RegPadInfo};
#[cfg(any(feature = "rusb", feature = "nusb"))]
use crate::types::{
    Flag, FrameMode, LedOption, PID_K4W_CAMERA, RawTiltState, SHUTTER_WIDTH_TO_EXP_RGB,
    SHUTTER_WIDTH_TO_EXP_YUV, VideoFormat,
};

const CTRL_TIMEOUT: Duration = Duration::from_secs(2);
const REPLY_POLL_TIMEOUT: Duration = Duration::from_secs(3);
const REPLY_POLL_SLEEP: Duration = Duration::from_micros(50);
const BULK_TIMEOUT: Duration = Duration::from_millis(250);
const LED_BULK_TIMEOUT: Duration = Duration::from_millis(100);
const MAX_REPLY_POLLS: usize = 65_536;

/// Backend-independent synchronous control and bulk I/O used by Kinect v1 camera/motor/audio
/// protocol helpers.
pub trait UsbControlIo {
    /// Execute an outbound USB control transfer on EP0.
    ///
    /// # Errors
    ///
    /// Returns [`FreenectError::Usb`] on USB transport failure.
    fn write_control(
        &self,
        request_type: u8,
        request: u8,
        value: u16,
        index: u16,
        data: &[u8],
        timeout: Duration,
    ) -> Result<usize, FreenectError>;

    /// Execute an inbound USB control transfer on EP0.
    ///
    /// # Errors
    ///
    /// Returns [`FreenectError::Usb`] on USB transport failure.
    fn read_control(
        &self,
        request_type: u8,
        request: u8,
        value: u16,
        index: u16,
        buf: &mut [u8],
        timeout: Duration,
    ) -> Result<usize, FreenectError>;

    /// Execute an outbound USB bulk transfer on `endpoint`.
    ///
    /// # Errors
    ///
    /// Returns [`FreenectError::Usb`] on USB transport failure.
    fn write_bulk(
        &self,
        endpoint: u8,
        data: &[u8],
        timeout: Duration,
    ) -> Result<usize, FreenectError>;

    /// Execute an inbound USB bulk transfer on `endpoint`.
    ///
    /// # Errors
    ///
    /// Returns [`FreenectError::Usb`] on USB transport failure.
    fn read_bulk(
        &self,
        endpoint: u8,
        buf: &mut [u8],
        timeout: Duration,
    ) -> Result<usize, FreenectError>;
}

#[cfg(feature = "rusb")]
impl UsbControlIo for DeviceHandle<Context> {
    fn write_control(
        &self,
        request_type: u8,
        request: u8,
        value: u16,
        index: u16,
        data: &[u8],
        timeout: Duration,
    ) -> Result<usize, FreenectError> {
        DeviceHandle::write_control(self, request_type, request, value, index, data, timeout)
            .map_err(|e| FreenectError::Usb(UsbError::from(e)))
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
        DeviceHandle::read_control(self, request_type, request, value, index, buf, timeout)
            .map_err(|e| FreenectError::Usb(UsbError::from(e)))
    }

    fn write_bulk(
        &self,
        endpoint: u8,
        data: &[u8],
        timeout: Duration,
    ) -> Result<usize, FreenectError> {
        DeviceHandle::write_bulk(self, endpoint, data, timeout)
            .map_err(|e| FreenectError::Usb(UsbError::from(e)))
    }

    fn read_bulk(
        &self,
        endpoint: u8,
        buf: &mut [u8],
        timeout: Duration,
    ) -> Result<usize, FreenectError> {
        DeviceHandle::read_bulk(self, endpoint, buf, timeout)
            .map_err(|e| FreenectError::Usb(UsbError::from(e)))
    }
}

/// Execute a Kinect camera control command (`"GM"` out -> `"RB"` in) (`send_cmd` in `flags.c`).
pub(crate) fn send_cam_cmd<T: UsbControlIo + ?Sized>(
    handle: &T,
    cam_tag: &mut u16,
    cmd: u16,
    payload: &[u8],
    reply_out: &mut [u8],
) -> Result<usize, FreenectError> {
    send_cam_cmd_with_limits(
        handle,
        cam_tag,
        cmd,
        payload,
        reply_out,
        MAX_REPLY_POLLS,
        REPLY_POLL_TIMEOUT,
    )
}

fn send_cam_cmd_with_limits<T: UsbControlIo + ?Sized>(
    handle: &T,
    cam_tag: &mut u16,
    cmd: u16,
    payload: &[u8],
    reply_out: &mut [u8],
    max_polls: usize,
    poll_timeout: Duration,
) -> Result<usize, FreenectError> {
    let mut obuf = [0_u8; CAM_CMD_MAX_BUF];
    let out_len = encode_cam_cmd(cmd, *cam_tag, payload, &mut obuf)?;
    let written = handle.write_control(0x40, 0, 0, 0, &obuf[..out_len], CTRL_TIMEOUT)?;
    if written != out_len {
        return Err(FreenectError::ControlTransferFailed(format!(
            "short control write for cmd 0x{cmd:04x}: wrote {written}/{out_len}"
        )));
    }

    let mut ibuf = [0_u8; CAM_REPLY_MAX_BUF];
    let mut actual_len = 0_usize;
    let mut got_reply = false;
    let deadline = Instant::now() + poll_timeout;
    for poll_idx in 0..max_polls {
        actual_len = handle.read_control(0xC0, 0, 0, 0, &mut ibuf, CTRL_TIMEOUT)?;
        if actual_len != 0 && actual_len != CAM_REPLY_MAX_BUF {
            got_reply = true;
            break;
        }
        if poll_idx + 1 >= max_polls || Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(REPLY_POLL_SLEEP);
    }

    if !got_reply {
        return Err(FreenectError::Usb(UsbError::Timeout));
    }

    if actual_len < CAM_HDR_SIZE {
        return Err(ProtocolError::PacketTooShort {
            min: CAM_HDR_SIZE,
            actual: actual_len,
        }
        .into());
    }

    let parsed = decode_cam_reply(&ibuf[..actual_len], cmd, *cam_tag)?;
    let copy_len = parsed.len().min(reply_out.len());
    reply_out[..copy_len].copy_from_slice(&parsed[..copy_len]);
    *cam_tag = cam_tag.wrapping_add(1);
    Ok(parsed.len())
}

pub(crate) fn read_register<T: UsbControlIo + ?Sized>(
    handle: &T,
    cam_tag: &mut u16,
    reg: u16,
) -> Result<u16, FreenectError> {
    let mut reply = [0_u8; 4];
    let cmd_bytes = reg.to_le_bytes();
    let len = send_cam_cmd(handle, cam_tag, 0x02, &cmd_bytes, &mut reply)?;
    if len < 4 {
        return Err(ProtocolError::PacketTooShort {
            min: 4,
            actual: len,
        }
        .into());
    }
    Ok(u16::from_le_bytes([reply[2], reply[3]]))
}

pub(crate) fn write_register<T: UsbControlIo + ?Sized>(
    handle: &T,
    cam_tag: &mut u16,
    reg: u16,
    data: u16,
) -> Result<(), FreenectError> {
    let mut cmd = [0_u8; 4];
    cmd[0..2].copy_from_slice(&reg.to_le_bytes());
    cmd[2..4].copy_from_slice(&data.to_le_bytes());
    let mut reply = [0_u8; 4];
    let _ = send_cam_cmd(handle, cam_tag, 0x03, &cmd, &mut reply)?;
    Ok(())
}

pub(crate) fn read_cmos_register<T: UsbControlIo + ?Sized>(
    handle: &T,
    cam_tag: &mut u16,
    reg: u16,
) -> Result<u16, FreenectError> {
    let mut cmd = [0_u8; 6];
    cmd[0..2].copy_from_slice(&1_u16.to_le_bytes());
    cmd[2..4].copy_from_slice(&(reg & 0x7FFF).to_le_bytes());
    let mut reply = [0_u8; 6];
    let len = send_cam_cmd(handle, cam_tag, 0x95, &cmd, &mut reply)?;
    if len < 6 {
        return Err(ProtocolError::PacketTooShort {
            min: 6,
            actual: len,
        }
        .into());
    }
    Ok(u16::from_le_bytes([reply[4], reply[5]]))
}

pub(crate) fn write_cmos_register<T: UsbControlIo + ?Sized>(
    handle: &T,
    cam_tag: &mut u16,
    reg: u16,
    value: u16,
) -> Result<(), FreenectError> {
    let mut cmd = [0_u8; 6];
    cmd[0..2].copy_from_slice(&1_u16.to_le_bytes());
    cmd[2..4].copy_from_slice(&(reg | 0x8000).to_le_bytes());
    cmd[4..6].copy_from_slice(&value.to_le_bytes());
    let mut reply = [0_u8; 6];
    let _ = send_cam_cmd(handle, cam_tag, 0x95, &cmd, &mut reply)?;
    Ok(())
}

fn encode_alg_params_cmd(param_id: u16, mode: FrameMode<VideoFormat>) -> [u8; 10] {
    let mut cmd = [0_u8; 10];
    cmd[0..2].copy_from_slice(&param_id.to_le_bytes());
    cmd[2..4].copy_from_slice(&0_u16.to_le_bytes());
    cmd[4..6].copy_from_slice(&mode.resolution.as_u16().to_le_bytes());
    cmd[6..8].copy_from_slice(&u16::from(mode.framerate).to_le_bytes());
    cmd[8..10].copy_from_slice(&0_u16.to_le_bytes());
    cmd
}

pub(crate) fn fetch_reg_info<T: UsbControlIo + ?Sized>(
    handle: &T,
    cam_tag: &mut u16,
    mode: FrameMode<VideoFormat>,
) -> Result<RegInfo, FreenectError> {
    let cmd = encode_alg_params_cmd(0x40, mode);
    let mut reply = [0_u8; CAM_REPLY_MAX_BUF];
    let len = send_cam_cmd(handle, cam_tag, 0x16, &cmd, &mut reply)?;
    if len != 118 {
        return Err(FreenectError::ControlTransferFailed(format!(
            "fetch_reg_info expected 118 bytes, got {len}"
        )));
    }
    Ok(parse_reg_info_reply(&reply[..len])?)
}

pub(crate) fn fetch_reg_pad_info<T: UsbControlIo + ?Sized>(
    handle: &T,
    cam_tag: &mut u16,
    mode: FrameMode<VideoFormat>,
) -> Result<RegPadInfo, FreenectError> {
    let cmd = encode_alg_params_cmd(0x41, mode);
    let mut reply = [0_u8; CAM_REPLY_MAX_BUF];
    let len = send_cam_cmd(handle, cam_tag, 0x16, &cmd, &mut reply)?;
    if len != 8 {
        return Err(FreenectError::ControlTransferFailed(format!(
            "fetch_reg_pad_info expected 8 bytes, got {len}"
        )));
    }
    Ok(parse_reg_pad_info_reply(&reply[..len])?)
}

pub(crate) fn fetch_reg_const_shift<T: UsbControlIo + ?Sized>(
    handle: &T,
    cam_tag: &mut u16,
    mode: FrameMode<VideoFormat>,
) -> Result<f64, FreenectError> {
    let cmd = encode_alg_params_cmd(0x00, mode);
    let mut reply = [0_u8; CAM_REPLY_MAX_BUF];
    let len = send_cam_cmd(handle, cam_tag, 0x16, &cmd, &mut reply)?;
    if len != 4 {
        return Err(FreenectError::ControlTransferFailed(format!(
            "fetch_reg_const_shift expected 4 bytes, got {len}"
        )));
    }
    Ok(parse_reg_const_shift_reply(&reply[..len])?)
}

pub(crate) fn fetch_zero_plane_info<T: UsbControlIo + ?Sized>(
    handle: &T,
    cam_tag: &mut u16,
    expected_len: usize,
) -> Result<ZeroPlaneInfo, FreenectError> {
    let cmd = [0_u8; 10];
    let mut reply = [0_u8; CAM_REPLY_MAX_BUF];
    let len = send_cam_cmd(handle, cam_tag, 0x04, &cmd, &mut reply)?;
    if len != expected_len {
        return Err(FreenectError::ControlTransferFailed(format!(
            "fetch_zero_plane_info expected {expected_len} bytes, got {len}"
        )));
    }
    Ok(parse_fixed_params_zero_plane(&reply[..len])?.with_kinect_rcmos_override())
}

pub(crate) fn set_flag<T: UsbControlIo + ?Sized>(
    handle: &T,
    cam_tag: &mut u16,
    cam_pid: u16,
    flag: Flag,
    enabled: bool,
) -> Result<(), FreenectError> {
    match flag {
        Flag::NearMode => {
            if cam_pid != PID_K4W_CAMERA {
                return Err(FreenectError::UnsupportedOperation(
                    "Near mode is only supported by K4W".into(),
                ));
            }
            if enabled {
                write_register(handle, cam_tag, 0x0015, 0x0007)?;
                std::thread::sleep(Duration::from_millis(100));
                write_register(handle, cam_tag, 0x02EF, 0x0000)
            } else {
                write_register(handle, cam_tag, 0x0015, 0x001E)?;
                std::thread::sleep(Duration::from_millis(100));
                write_register(handle, cam_tag, 0x02EF, 0x0190)
            }
        }
        Flag::MirrorDepth => write_register(handle, cam_tag, 0x17, u16::from(enabled)),
        Flag::MirrorVideo => write_register(handle, cam_tag, 0x47, u16::from(enabled)),
        Flag::AutoExposure | Flag::AutoFlicker | Flag::AutoWhiteBalance | Flag::RawColor => {
            let mut cmos_val = read_cmos_register(handle, cam_tag, 0x0106)?;
            #[allow(clippy::cast_possible_truncation)] // CMOS flags are <= 1 << 14.
            let bit = (flag as u32) as u16;
            if enabled {
                cmos_val |= bit;
            } else {
                cmos_val &= !bit;
            }
            write_cmos_register(handle, cam_tag, 0x0106, cmos_val)
        }
    }
}

pub(crate) fn get_exposure<T: UsbControlIo + ?Sized>(
    handle: &T,
    cam_tag: &mut u16,
    video_format: VideoFormat,
) -> Result<u32, FreenectError> {
    let scale = match video_format {
        VideoFormat::Rgb | VideoFormat::Bayer => SHUTTER_WIDTH_TO_EXP_RGB,
        VideoFormat::YuvRgb | VideoFormat::YuvRaw => SHUTTER_WIDTH_TO_EXP_YUV,
        VideoFormat::Ir8Bit | VideoFormat::Ir10Bit | VideoFormat::Ir10BitPacked => {
            return Err(FreenectError::UnsupportedOperation(
                "exposure query is unsupported in IR video formats".into(),
            ));
        }
    };
    let shutter_width = read_cmos_register(handle, cam_tag, 0x0009)?;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Ok((f64::from(shutter_width) * scale) as u32)
}

pub(crate) fn set_exposure<T: UsbControlIo + ?Sized>(
    handle: &T,
    cam_tag: &mut u16,
    video_format: VideoFormat,
    time_us: u32,
) -> Result<(), FreenectError> {
    let scale = match video_format {
        VideoFormat::Rgb | VideoFormat::Bayer => SHUTTER_WIDTH_TO_EXP_RGB,
        VideoFormat::YuvRgb | VideoFormat::YuvRaw => SHUTTER_WIDTH_TO_EXP_YUV,
        VideoFormat::Ir8Bit | VideoFormat::Ir10Bit | VideoFormat::Ir10BitPacked => {
            return Err(FreenectError::UnsupportedOperation(
                "exposure setting is unsupported in IR video formats".into(),
            ));
        }
    };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let cmos_value = (f64::from(time_us) / scale) as u16;
    write_cmos_register(handle, cam_tag, 0x0009, cmos_value)
}

pub(crate) fn get_ir_brightness<T: UsbControlIo + ?Sized>(
    handle: &T,
    cam_tag: &mut u16,
) -> Result<u16, FreenectError> {
    read_register(handle, cam_tag, 0x15)
}

pub(crate) fn set_ir_brightness<T: UsbControlIo + ?Sized>(
    handle: &T,
    cam_tag: &mut u16,
    brightness: u16,
) -> Result<(), FreenectError> {
    let clamped = brightness.clamp(1, 50);
    write_register(handle, cam_tag, 0x15, clamped)
}

pub(crate) fn set_led_motor<T: UsbControlIo + ?Sized>(
    motor: &T,
    option: LedOption,
) -> Result<(), FreenectError> {
    let _ = motor.write_control(0x40, 0x06, option as u16, 0x0, &[], CTRL_TIMEOUT)?;
    Ok(())
}

pub(crate) fn set_tilt_motor<T: UsbControlIo + ?Sized>(
    motor: &T,
    angle_deg: f64,
) -> Result<(), FreenectError> {
    let w_value = encode_tilt_wvalue(angle_deg);
    let _ = motor.write_control(0x40, 0x31, w_value, 0x0, &[], CTRL_TIMEOUT)?;
    Ok(())
}

pub(crate) fn update_tilt_motor<T: UsbControlIo + ?Sized>(
    motor: &T,
) -> Result<RawTiltState, FreenectError> {
    let mut buf = [0_u8; 10];
    let n = motor.read_control(0xC0, 0x32, 0x0, 0x0, &mut buf, CTRL_TIMEOUT)?;
    if n != 10 {
        return Err(ProtocolError::PacketTooShort { min: 10, actual: n }.into());
    }
    Ok(decode_tilt_state(&buf)?)
}

fn read_alt_reply<T: UsbControlIo + ?Sized>(
    audio: &T,
    timeout: Duration,
) -> Result<(), FreenectError> {
    let mut buf = [0_u8; 512];
    let n = audio.read_bulk(0x81, &mut buf, timeout)?;
    let _tag = decode_alt_motor_reply(&buf[..n])?;
    Ok(())
}

pub(crate) fn set_led_alt<T: UsbControlIo + ?Sized>(
    audio: &T,
    tag_seq: &mut u32,
    option: LedOption,
) -> Result<(), FreenectError> {
    let arg2 = map_led_for_alt(option);
    let tag = *tag_seq;
    *tag_seq = tag_seq.wrapping_add(1);
    let cmd = encode_alt_motor_cmd(tag, 0, 0x10, arg2);
    let written = audio.write_bulk(0x01, &cmd, LED_BULK_TIMEOUT)?;
    if written != cmd.len() {
        return Err(FreenectError::ControlTransferFailed(format!(
            "alt LED bulk write short: {written}/{}",
            cmd.len()
        )));
    }
    read_alt_reply(audio, LED_BULK_TIMEOUT)
}

pub(crate) fn set_tilt_alt<T: UsbControlIo + ?Sized>(
    audio: &T,
    tag_seq: &mut u32,
    angle_deg: f64,
) -> Result<(), FreenectError> {
    #[allow(clippy::cast_possible_truncation)]
    let tilt_degrees = angle_deg as i32;
    if !(-31..=31).contains(&tilt_degrees) {
        return Err(FreenectError::UnsupportedOperation(format!(
            "alt tilt angle {tilt_degrees} outside [-31, 31]"
        )));
    }
    let tag = *tag_seq;
    *tag_seq = tag_seq.wrapping_add(1);
    let cmd = encode_alt_motor_cmd(tag, 0, 0x803b, tilt_degrees.cast_unsigned());
    let written = audio.write_bulk(0x01, &cmd, BULK_TIMEOUT)?;
    if written != cmd.len() {
        return Err(FreenectError::ControlTransferFailed(format!(
            "alt tilt bulk write short: {written}/{}",
            cmd.len()
        )));
    }
    read_alt_reply(audio, BULK_TIMEOUT)
}

pub(crate) fn update_tilt_alt<T: UsbControlIo + ?Sized>(
    audio: &T,
    tag_seq: &mut u32,
) -> Result<RawTiltState, FreenectError> {
    let tag = *tag_seq;
    *tag_seq = tag_seq.wrapping_add(1);
    let cmd = encode_alt_motor_cmd(tag, 0x68, 0x8032, 0);
    let _ = audio.write_bulk(0x01, &cmd[..16], BULK_TIMEOUT)?;
    let mut buf = [0_u8; 256];
    let n = audio.read_bulk(0x81, &mut buf, BULK_TIMEOUT)?;
    let state = decode_alt_tilt_reply(&buf[..n])?;
    read_alt_reply(audio, LED_BULK_TIMEOUT)?;
    Ok(state)
}

fn read_bootloader_reply<T: UsbControlIo + ?Sized>(
    audio: &T,
    expected_tag: u32,
) -> Result<(), FreenectError> {
    let mut buf = [0_u8; 512];
    let n = audio.read_bulk(0x81, &mut buf, CTRL_TIMEOUT)?;
    let tag = decode_alt_motor_reply(&buf[..n])?;
    if tag != expected_tag {
        return Err(FreenectError::ControlTransferFailed(format!(
            "bootloader tag mismatch: expected {expected_tag}, got {tag}"
        )));
    }
    Ok(())
}

/// Upload audio firmware from memory onto a bootloader-state audio device (`upload_firmware_from_memory`).
pub(crate) fn upload_firmware_from_memory<T: UsbControlIo + ?Sized>(
    audio: &T,
    audio_tag: &mut u32,
    fw_bytes: &[u8],
) -> Result<(), FreenectError> {
    let hdr = FirmwareHeader::parse(fw_bytes)?;
    let total_size = hdr.size as usize;
    if fw_bytes.len() < total_size {
        return Err(ProtocolError::InvalidFirmware(format!(
            "declared {total_size} bytes, got {}",
            fw_bytes.len()
        ))
        .into());
    }

    let mut addr = hdr.base_addr;
    let mut sent_total = 0_usize;

    while sent_total < total_size {
        let chunk_len = (total_size - sent_total).min(0x4000);
        #[allow(clippy::cast_possible_truncation)]
        let boot_cmd = encode_bootloader_cmd(*audio_tag, chunk_len as u32, 0x03, addr);
        let written = audio.write_bulk(0x01, &boot_cmd, CTRL_TIMEOUT)?;
        if written != boot_cmd.len() {
            return Err(FreenectError::ControlTransferFailed(
                "short bootloader header write".into(),
            ));
        }

        let chunk = &fw_bytes[sent_total..sent_total + chunk_len];
        for block in chunk.chunks(512) {
            let block_written = audio.write_bulk(0x01, block, CTRL_TIMEOUT)?;
            if block_written != block.len() {
                return Err(FreenectError::ControlTransferFailed(
                    "short firmware block write".into(),
                ));
            }
        }

        read_bootloader_reply(audio, *audio_tag)?;
        #[allow(clippy::cast_possible_truncation)]
        {
            addr = addr.wrapping_add(chunk_len as u32);
        }
        sent_total += chunk_len;
        *audio_tag = audio_tag.wrapping_add(1);
    }

    let launch_cmd = encode_bootloader_cmd(*audio_tag, 0, 0x04, hdr.entry_addr);
    let written = audio.write_bulk(0x01, &launch_cmd, CTRL_TIMEOUT)?;
    if written != launch_cmd.len() {
        return Err(FreenectError::ControlTransferFailed(
            "short bootloader launch write".into(),
        ));
    }
    read_bootloader_reply(audio, *audio_tag)?;
    *audio_tag = audio_tag.wrapping_add(1);
    Ok(())
}

/// Locate and upload `audios.bin` using the standard `libfreenect` search path (`upload_firmware`).
pub(crate) fn upload_firmware_from_disk<T: UsbControlIo + ?Sized>(
    audio: &T,
    audio_tag: &mut u32,
    filename: &str,
) -> Result<(), FreenectError> {
    let mut candidates = Vec::<PathBuf>::new();
    if let Ok(env_dir) = std::env::var("LIBFREENECT_FIRMWARE_PATH") {
        candidates.push(Path::new(&env_dir).join(filename));
    }
    candidates.push(PathBuf::from(".").join(filename));
    if let Ok(home) = std::env::var("HOME") {
        candidates.push(Path::new(&home).join(".libfreenect").join(filename));
    }
    candidates.push(Path::new("/usr/local/share/libfreenect").join(filename));
    candidates.push(Path::new("/usr/share/libfreenect").join(filename));
    candidates.push(Path::new("./../Resources").join(filename));

    for path in candidates {
        if let Ok(mut file) = File::open(&path) {
            let mut bytes = Vec::new();
            file.read_to_end(&mut bytes)?;
            return upload_firmware_from_memory(audio, audio_tag, &bytes);
        }
    }

    Err(FreenectError::Io(std::io::Error::new(
        std::io::ErrorKind::NotFound,
        format!("could not find firmware file {filename} in standard search paths"),
    )))
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::VecDeque;

    use super::*;

    type ControlWrite = (u8, u8, u16, u16, Vec<u8>);

    #[derive(Default)]
    struct MockControlIo {
        control_writes: RefCell<Vec<ControlWrite>>,
        control_reads: RefCell<VecDeque<Vec<u8>>>,
        bulk_writes: RefCell<Vec<(u8, Vec<u8>)>>,
        bulk_reads: RefCell<VecDeque<Vec<u8>>>,
    }

    impl UsbControlIo for MockControlIo {
        fn write_control(
            &self,
            request_type: u8,
            request: u8,
            value: u16,
            index: u16,
            data: &[u8],
            _timeout: Duration,
        ) -> Result<usize, FreenectError> {
            self.control_writes.borrow_mut().push((
                request_type,
                request,
                value,
                index,
                data.to_vec(),
            ));
            Ok(data.len())
        }

        fn read_control(
            &self,
            _request_type: u8,
            _request: u8,
            _value: u16,
            _index: u16,
            buf: &mut [u8],
            _timeout: Duration,
        ) -> Result<usize, FreenectError> {
            let next = self
                .control_reads
                .borrow_mut()
                .pop_front()
                .ok_or(FreenectError::Usb(crate::error::UsbError::Timeout))?;
            let n = next.len().min(buf.len());
            buf[..n].copy_from_slice(&next[..n]);
            Ok(n)
        }

        fn write_bulk(
            &self,
            endpoint: u8,
            data: &[u8],
            _timeout: Duration,
        ) -> Result<usize, FreenectError> {
            self.bulk_writes
                .borrow_mut()
                .push((endpoint, data.to_vec()));
            Ok(data.len())
        }

        fn read_bulk(
            &self,
            _endpoint: u8,
            buf: &mut [u8],
            _timeout: Duration,
        ) -> Result<usize, FreenectError> {
            let next = self
                .bulk_reads
                .borrow_mut()
                .pop_front()
                .ok_or(FreenectError::Usb(crate::error::UsbError::Timeout))?;
            let n = next.len().min(buf.len());
            buf[..n].copy_from_slice(&next[..n]);
            Ok(n)
        }
    }

    #[test]
    fn motor_led_tilt_and_cam_register_roundtrip_over_mock_io()
    -> Result<(), Box<dyn std::error::Error>> {
        let io = MockControlIo::default();
        set_led_motor(&io, LedOption::Green)?;
        set_tilt_motor(&io, 10.0)?;
        io.control_reads
            .borrow_mut()
            .push_back(vec![0, 0, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 20, 0]);
        let tilt = update_tilt_motor(&io)?;
        assert_eq!(tilt.tilt_angle, 20);
        assert_eq!(io.control_writes.borrow().len(), 2);

        // Register read command exchange ("GM" out -> "RB" hdr [magic, len_words, cmd, tag] + payload [status, value])
        let mut cam_tag = 7_u16;
        let mut rb_reply = Vec::new();
        rb_reply.extend_from_slice(b"RB");
        rb_reply.extend_from_slice(&2_u16.to_le_bytes()); // 2 words = 4 bytes payload
        rb_reply.extend_from_slice(&0x02_u16.to_le_bytes()); // opcode
        rb_reply.extend_from_slice(&7_u16.to_le_bytes()); // tag
        rb_reply.extend_from_slice(&0_u16.to_le_bytes()); // status
        rb_reply.extend_from_slice(&0x1234_u16.to_le_bytes());
        io.control_reads.borrow_mut().push_back(rb_reply);
        assert_eq!(read_register(&io, &mut cam_tag, 0x0015)?, 0x1234);
        assert_eq!(cam_tag, 8);
        Ok(())
    }

    #[test]
    fn send_cam_cmd_times_out_when_all_polls_return_max_reply_buf() {
        const TEST_POLLS: usize = 64;
        let io = MockControlIo::default();
        {
            let mut reads = io.control_reads.borrow_mut();
            for _ in 0..TEST_POLLS {
                reads.push_back(vec![0_u8; CAM_REPLY_MAX_BUF]);
            }
        }
        let mut cam_tag = 1_u16;
        let mut reply = [0_u8; 4];
        let err = send_cam_cmd_with_limits(
            &io,
            &mut cam_tag,
            0x02,
            &[0x15, 0x00],
            &mut reply,
            TEST_POLLS,
            Duration::from_secs(1),
        );
        assert!(matches!(err, Err(FreenectError::Usb(UsbError::Timeout))));
        assert_eq!(cam_tag, 1);
    }

    #[test]
    fn send_cam_cmd_succeeds_beyond_512_busy_polls() -> Result<(), Box<dyn std::error::Error>> {
        const BUSY_POLLS: usize = 1000;
        let io = MockControlIo::default();
        {
            let mut reads = io.control_reads.borrow_mut();
            for _ in 0..BUSY_POLLS {
                reads.push_back(vec![0_u8; CAM_REPLY_MAX_BUF]);
            }
            let mut rb_reply = Vec::new();
            rb_reply.extend_from_slice(b"RB");
            rb_reply.extend_from_slice(&2_u16.to_le_bytes());
            rb_reply.extend_from_slice(&0x03_u16.to_le_bytes());
            rb_reply.extend_from_slice(&4_u16.to_le_bytes());
            rb_reply.extend_from_slice(&0_u16.to_le_bytes());
            rb_reply.extend_from_slice(&0_u16.to_le_bytes());
            reads.push_back(rb_reply);
        }
        let mut cam_tag = 4_u16;
        let mut reply = [0_u8; 4];
        let len = send_cam_cmd(
            &io,
            &mut cam_tag,
            0x03,
            &[0x06, 0x00, 0x02, 0x00],
            &mut reply,
        )?;
        assert_eq!(len, 4);
        assert_eq!(cam_tag, 5);
        Ok(())
    }

    fn make_rb_reply(cmd: u16, tag: u16, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + payload.len());
        out.extend_from_slice(b"RB");
        #[allow(clippy::cast_possible_truncation)]
        let words = (payload.len() / 2) as u16;
        out.extend_from_slice(&words.to_le_bytes());
        out.extend_from_slice(&cmd.to_le_bytes());
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn send_cam_cmd_retries_zero_length_and_mixed_busy_polls()
    -> Result<(), Box<dyn std::error::Error>> {
        let io = MockControlIo::default();
        {
            let mut reads = io.control_reads.borrow_mut();
            reads.push_back(Vec::new());
            reads.push_back(vec![0_u8; CAM_REPLY_MAX_BUF]);
            reads.push_back(Vec::new());
            reads.push_back(make_rb_reply(0x02, 11, &[0, 0, 0x78, 0x56]));
        }
        let mut cam_tag = 11_u16;
        assert_eq!(read_register(&io, &mut cam_tag, 0x0015)?, 0x5678);
        assert_eq!(cam_tag, 12);
        Ok(())
    }

    #[test]
    fn send_cam_cmd_times_out_on_wall_clock_deadline() {
        let io = MockControlIo::default();
        {
            let mut reads = io.control_reads.borrow_mut();
            for _ in 0..2_000 {
                reads.push_back(Vec::new());
            }
        }
        let mut cam_tag = 3_u16;
        let mut reply = [0_u8; 4];
        let err = send_cam_cmd_with_limits(
            &io,
            &mut cam_tag,
            0x02,
            &[0x15, 0x00],
            &mut reply,
            100_000,
            Duration::from_millis(2),
        );
        assert!(matches!(err, Err(FreenectError::Usb(UsbError::Timeout))));
        assert_eq!(cam_tag, 3);
    }

    #[test]
    fn send_cam_cmd_rejects_short_reply_and_exercises_cmos_exposure_ir_and_alt()
    -> Result<(), Box<dyn std::error::Error>> {
        let io = MockControlIo::default();
        io.control_reads.borrow_mut().push_back(vec![b'R', b'B', 0]);
        let mut cam_tag = 0_u16;
        let mut reply = [0_u8; 8];
        assert!(matches!(
            send_cam_cmd(&io, &mut cam_tag, 0x02, &[0, 0], &mut reply),
            Err(FreenectError::Protocol(ProtocolError::PacketTooShort {
                min: 8,
                actual: 3
            }))
        ));

        // NearMode rejected on non-K4W, allowed on K4W.
        assert!(matches!(
            set_flag(&io, &mut cam_tag, 0x02AE, Flag::NearMode, true),
            Err(FreenectError::UnsupportedOperation(_))
        ));

        // AutoExposure read-modify-write on CMOS register 0x0106 (read 0 -> write 1 << 14).
        io.control_reads
            .borrow_mut()
            .push_back(make_rb_reply(0x95, 0, &[0, 0, 0, 0, 0, 0]));
        io.control_reads
            .borrow_mut()
            .push_back(make_rb_reply(0x95, 1, &[0, 0, 0, 0, 0, 0]));
        set_flag(&io, &mut cam_tag, 0x02AE, Flag::AutoExposure, true)?;
        assert_eq!(cam_tag, 2);

        // Exposure query/set rejected for IR, works for RGB.
        assert!(matches!(
            get_exposure(&io, &mut cam_tag, VideoFormat::Ir8Bit),
            Err(FreenectError::UnsupportedOperation(_))
        ));
        assert!(matches!(
            set_exposure(&io, &mut cam_tag, VideoFormat::Ir10Bit, 1000),
            Err(FreenectError::UnsupportedOperation(_))
        ));
        io.control_reads
            .borrow_mut()
            .push_back(make_rb_reply(0x95, 2, &[0, 0, 0, 0, 100, 0]));
        assert_eq!(get_exposure(&io, &mut cam_tag, VideoFormat::Rgb)?, 5421);

        // IR brightness clamping (`0 -> 1`, `99 -> 50`).
        io.control_reads
            .borrow_mut()
            .push_back(make_rb_reply(0x03, 3, &[0; 4]));
        io.control_reads
            .borrow_mut()
            .push_back(make_rb_reply(0x03, 4, &[0; 4]));
        set_ir_brightness(&io, &mut cam_tag, 0)?;
        set_ir_brightness(&io, &mut cam_tag, 99)?;
        let writes = io.control_writes.borrow();
        let last_two = &writes[writes.len() - 2..];
        assert_eq!(&last_two[0].4[10..12], &1_u16.to_le_bytes());
        assert_eq!(&last_two[1].4[10..12], &50_u16.to_le_bytes());

        // Alt motor LED, tilt out-of-range check, and firmware upload validation.
        let mut alt_tag = 5_u32;
        let mut ok_alt = [0_u8; 12];
        ok_alt[0..4].copy_from_slice(&crate::protocol::ALT_MOTOR_REPLY_MAGIC.to_le_bytes());
        ok_alt[4..8].copy_from_slice(&5_u32.to_le_bytes());
        io.bulk_reads.borrow_mut().push_back(ok_alt.to_vec());
        set_led_alt(&io, &mut alt_tag, LedOption::Red)?;
        assert!(matches!(
            set_tilt_alt(&io, &mut alt_tag, 45.0),
            Err(FreenectError::UnsupportedOperation(_))
        ));

        let mut fw = vec![0_u8; 32];
        fw[16..20].copy_from_slice(&64_u32.to_le_bytes());
        assert!(matches!(
            upload_firmware_from_memory(&io, &mut alt_tag, &fw),
            Err(FreenectError::Protocol(ProtocolError::InvalidFirmware(_)))
        ));
        Ok(())
    }
}
