#[cfg(test)]
use std::sync::atomic::AtomicBool;
#[cfg(test)]
use std::sync::{Arc, Mutex, PoisonError};

use crate::error::FreenectError;
#[cfg(test)]
use crate::lut::ZeroPlaneInfo;
#[cfg(test)]
use crate::registration::{RegInfo, RegPadInfo};
#[cfg(test)]
use crate::types::{DepthFormat, Resolution, VideoFormat, find_depth_mode, find_video_mode};
use crate::types::{DeviceFlags, Flag, LedOption, RawTiltState};
#[cfg(test)]
use crate::usb::control::UsbControlIo;
use crate::usb::control::{
    fetch_reg_const_shift, fetch_reg_pad_info, fetch_zero_plane_info, get_exposure,
    get_ir_brightness, set_exposure, set_flag, set_ir_brightness, set_led_alt, set_led_motor,
    set_tilt_alt, set_tilt_motor, update_tilt_alt, update_tilt_motor,
};

use super::KinectDevice;
use super::context::LiveControl;
#[cfg(test)]
use super::context::{ContextBackend, LiveIso};

impl KinectDevice {
    pub(super) fn camera_init(&mut self, zero_plane_res: usize) -> Result<(), FreenectError> {
        let cam = self
            .cam
            .as_ref()
            .ok_or(FreenectError::SubdeviceMissing("camera"))?
            .clone();
        self.reg_pad_info = fetch_reg_pad_info(&cam, &mut self.cam_tag, self.video_mode)?;
        self.zero_plane_info = fetch_zero_plane_info(&cam, &mut self.cam_tag, zero_plane_res)?;
        let default_video = self.video_mode;
        self.set_video_mode(default_video)?;
        self.const_shift = fetch_reg_const_shift(&cam, &mut self.cam_tag, self.video_mode)?;
        Ok(())
    }

    fn with_motor_or_audio<T>(
        &mut self,
        default_val: T,
        alt_op: impl FnOnce(&LiveControl, &mut u32) -> Result<T, FreenectError>,
        motor_op: impl FnOnce(&LiveControl) -> Result<T, FreenectError>,
    ) -> Result<T, FreenectError> {
        if self.motor_control_with_audio_enabled {
            let audio = self
                .audio
                .as_ref()
                .ok_or(FreenectError::SubdeviceMissing("audio"))?;
            alt_op(audio, &mut self.alt_motor_tag)
        } else if !self.enabled_subdevices.contains(DeviceFlags::MOTOR) {
            Ok(default_val)
        } else {
            let motor = self
                .motor
                .as_ref()
                .ok_or(FreenectError::SubdeviceMissing("motor"))?;
            motor_op(motor)
        }
    }

    /// Set the status LED (`freenect_set_led`).
    ///
    /// # Errors
    ///
    /// Returns an error if the motor/audio subdevice is unavailable or transfer fails.
    pub fn set_led(&mut self, option: LedOption) -> Result<(), FreenectError> {
        self.with_motor_or_audio(
            (),
            |audio, tag| set_led_alt(audio, tag, option),
            |motor| set_led_motor(motor, option),
        )
    }

    /// Command the tilt motor to `angle_deg` degrees (`freenect_set_tilt_degs`).
    ///
    /// # Errors
    ///
    /// Returns an error if the motor/audio subdevice is unavailable or transfer fails.
    pub fn set_tilt_degs(&mut self, angle_deg: f64) -> Result<(), FreenectError> {
        self.with_motor_or_audio(
            (),
            |audio, tag| set_tilt_alt(audio, tag, angle_deg),
            |motor| set_tilt_motor(motor, angle_deg),
        )
    }

    /// Poll fresh accelerometer and tilt motor status via USB control/bulk transfer (`freenect_update_tilt_state`).
    ///
    /// # Errors
    ///
    /// Returns an error if the motor/audio subdevice is unavailable or transfer fails.
    pub fn update_tilt_state(&mut self) -> Result<RawTiltState, FreenectError> {
        let cached = self.raw_state;
        let state = self.with_motor_or_audio(cached, update_tilt_alt, update_tilt_motor)?;
        self.raw_state = state;
        Ok(state)
    }

    /// Last cached tilt and accelerometer reading (`freenect_get_tilt_state`).
    #[must_use]
    pub const fn tilt_state(&self) -> RawTiltState {
        self.raw_state
    }

    /// Toggle a camera hardware feature flag (`freenect_set_flag`).
    ///
    /// # Errors
    ///
    /// Returns [`FreenectError::SubdeviceMissing`] or [`FreenectError::UnsupportedOperation`].
    pub fn set_flag(&mut self, flag: Flag, enabled: bool) -> Result<(), FreenectError> {
        let cam = self
            .cam
            .as_ref()
            .ok_or(FreenectError::SubdeviceMissing("camera"))?;
        set_flag(cam, &mut self.cam_tag, self.cam_pid, flag, enabled)
    }

    /// Query current color camera exposure time in microseconds (`freenect_get_exposure`).
    ///
    /// # Errors
    ///
    /// Returns an error if camera is unavailable or format is IR.
    pub fn get_exposure(&mut self) -> Result<u32, FreenectError> {
        let cam = self
            .cam
            .as_ref()
            .ok_or(FreenectError::SubdeviceMissing("camera"))?;
        get_exposure(cam, &mut self.cam_tag, self.video_mode.format)
    }

    /// Set manual color camera exposure time in microseconds (`freenect_set_exposure`).
    ///
    /// # Errors
    ///
    /// Returns an error if camera is unavailable or format is IR.
    pub fn set_exposure(&mut self, time_us: u32) -> Result<(), FreenectError> {
        let cam = self
            .cam
            .as_ref()
            .ok_or(FreenectError::SubdeviceMissing("camera"))?;
        set_exposure(cam, &mut self.cam_tag, self.video_mode.format, time_us)
    }

    /// Query IR sensor brightness (`1..=50`, `freenect_get_ir_brightness`).
    ///
    /// # Errors
    ///
    /// Returns an error if camera is unavailable or control transfer fails.
    pub fn get_ir_brightness(&mut self) -> Result<u16, FreenectError> {
        let cam = self
            .cam
            .as_ref()
            .ok_or(FreenectError::SubdeviceMissing("camera"))?;
        get_ir_brightness(cam, &mut self.cam_tag)
    }

    /// Set IR sensor brightness clamped to `1..=50` (`freenect_set_ir_brightness`).
    ///
    /// # Errors
    ///
    /// Returns an error if camera is unavailable or control transfer fails.
    pub fn set_ir_brightness(&mut self, brightness: u16) -> Result<(), FreenectError> {
        let cam = self
            .cam
            .as_ref()
            .ok_or(FreenectError::SubdeviceMissing("camera"))?;
        set_ir_brightness(cam, &mut self.cam_tag, brightness)
    }

    /// Stop streams and release all USB interfaces cleanly (`freenect_close_device`).
    pub fn close(mut self) {
        self.shutdown_internal();
    }

    fn shutdown_internal(&mut self) {
        let _ = self.stop_depth();
        let _ = self.stop_video();

        if let Some(cam) = self.cam.take() {
            match cam {
                #[cfg(feature = "rusb")]
                LiveControl::Rusb(handle) => {
                    let _ = handle.release_interface(0);
                    if self.detached_cam_kernel_driver {
                        let _ = handle.attach_kernel_driver(0);
                    }
                }
                #[cfg(all(feature = "nusb", target_os = "linux"))]
                LiveControl::NusbCamera(handle) => {
                    handle.release_and_reattach();
                }
                #[cfg(feature = "nusb")]
                LiveControl::NusbSubdevice(_) => {}
                #[cfg(test)]
                LiveControl::Mock(_) => {}
            }
        }
        if let Some(motor) = self.motor.take() {
            motor.release_subdevice();
        }
        if let Some(audio) = self.audio.take() {
            audio.release_subdevice();
        }
    }
}

impl Drop for KinectDevice {
    fn drop(&mut self) {
        self.shutdown_internal();
    }
}

#[cfg(test)]
impl KinectDevice {
    pub(super) fn from_mock_cam(
        ctx: ContextBackend,
        mock: Arc<dyn UsbControlIo + Send + Sync>,
    ) -> Result<Self, FreenectError> {
        let default_video = find_video_mode(Resolution::Medium, VideoFormat::Rgb)
            .ok_or(FreenectError::SubdeviceMissing("video_mode"))?;
        let default_depth = find_depth_mode(Resolution::Medium, DepthFormat::Depth11Bit)
            .ok_or(FreenectError::SubdeviceMissing("depth_mode"))?;
        Ok(Self {
            ctx,
            cam: Some(LiveControl::Mock(mock)),
            cam_pid: crate::types::PID_NUI_CAMERA,
            cam_tag: 0,
            detached_cam_kernel_driver: false,
            #[cfg(all(feature = "nusb", target_os = "linux"))]
            nusb_cam_sysfs: None,
            motor: None,
            audio: None,
            motor_control_with_audio_enabled: false,
            alt_motor_tag: 0,
            enabled_subdevices: DeviceFlags::CAMERA,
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
            mock_iso_next: Mutex::new(None),
        })
    }

    pub(super) fn queue_mock_iso(&self, dead: Arc<AtomicBool>, stopped: Arc<AtomicBool>) {
        *self
            .mock_iso_next
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(LiveIso::Mock { dead, stopped });
    }

    pub(super) fn has_depth_cb(&self) -> bool {
        self.depth_cb.is_some()
    }

    pub(super) fn has_video_cb(&self) -> bool {
        self.video_cb.is_some()
    }

    pub(super) fn is_depth_running(&self) -> bool {
        self.depth_iso.is_some()
    }

    pub(super) fn is_video_running(&self) -> bool {
        self.video_iso.is_some()
    }

    pub(super) fn feed_depth_packet_for_test(&self, pkt: &[u8]) -> Option<(u32, u16)> {
        let pipeline = self.depth_pipeline.as_ref()?;
        let mut guard = pipeline.lock().unwrap_or_else(PoisonError::into_inner);
        guard.on_packet(pkt);
        Some((
            guard.assembler.valid_frames(),
            guard.proc_buf.first().copied().unwrap_or(0),
        ))
    }

    pub(super) fn fill_depth_proc_sentinel_for_test(&self, sentinel: u16) {
        if let Some(pipeline) = self.depth_pipeline.as_ref() {
            let mut guard = pipeline.lock().unwrap_or_else(PoisonError::into_inner);
            guard.proc_buf.fill(sentinel);
        }
    }

    pub(super) fn feed_video_packet_for_test(&self, pkt: &[u8]) -> Option<(u32, u8)> {
        let pipeline = self.video_pipeline.as_ref()?;
        let mut guard = pipeline.lock().unwrap_or_else(PoisonError::into_inner);
        guard.on_packet(pkt);
        Some((
            guard.assembler.valid_frames(),
            guard.proc_buf.first().copied().unwrap_or(0),
        ))
    }

    pub(super) fn fill_video_proc_sentinel_for_test(&self, sentinel: u8) {
        if let Some(pipeline) = self.video_pipeline.as_ref() {
            let mut guard = pipeline.lock().unwrap_or_else(PoisonError::into_inner);
            guard.proc_buf.fill(sentinel);
        }
    }
}
