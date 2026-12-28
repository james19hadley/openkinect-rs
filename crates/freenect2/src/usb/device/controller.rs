use std::time::Duration;

use crate::calibration::{P0Tables, parse_color_camera_params, parse_ir_camera_params};
use crate::error::Freenect2Error;
use crate::protocol::{
    ColorSettingResponse, FirmwareCommand, FirmwareVersionResponse, parse_serial_number,
    parse_status_0x090000,
};
use crate::types::{ColorCameraParams, ColorSettingCommandType, IrCameraParams, LedSettings};
use crate::usb::command_transaction::{
    BulkTransport, DEFAULT_COMMAND_TIMEOUT, execute_command_transaction,
};
use crate::usb::control::{
    ControlTransport, EP_CMD_IN, EP_CMD_OUT, InterfaceState, MIN_IR_MAX_ISO_PACKET_SIZE, UsbControl,
};

use super::{DeviceCalibration, DeviceState};

pub(super) const STATUS_POLL_ATTEMPTS: usize = 50;
const STATUS_POLL_DELAY: Duration = Duration::from_millis(100);

/// Hardware-independent Kinect v2 USB protocol and lifecycle state machine (`Freenect2DeviceImpl`).
///
/// Encapsulates all USB 3.0 control sequences, command transactions, status polling, color/LED
/// settings, and Open/Streaming/Closed state transitions over [`ControlTransport`] +
/// [`BulkTransport`] so the entire state machine can be verified offline with mock transports.
pub struct DeviceController<T> {
    state: DeviceState,
    has_usb_interfaces: bool,
    usb_control: UsbControl<T>,
    command_seq: u32,
    cmd_scratch: Vec<u8>,
    cmd_timeout: Duration,
    status_poll_delay: Duration,
    serial: String,
    firmware_version: String,
    ir_params: Option<IrCameraParams>,
    color_params: Option<ColorCameraParams>,
}

impl<T: ControlTransport + BulkTransport> DeviceController<T> {
    /// Construct a new controller in [`DeviceState::Created`].
    #[must_use]
    pub fn new(transport: T, serial: String) -> Self {
        Self {
            state: DeviceState::Created,
            has_usb_interfaces: false,
            usb_control: UsbControl::new(transport),
            command_seq: 0,
            cmd_scratch: Vec::new(),
            cmd_timeout: DEFAULT_COMMAND_TIMEOUT,
            status_poll_delay: STATUS_POLL_DELAY,
            serial,
            firmware_version: "<unknown>".to_owned(),
            ir_params: None,
            color_params: None,
        }
    }

    /// Override status polling delay (for deterministic fast offline tests).
    pub const fn set_status_poll_delay(&mut self, delay: Duration) {
        self.status_poll_delay = delay;
    }

    /// Current lifecycle state.
    #[must_use]
    pub const fn state(&self) -> DeviceState {
        self.state
    }

    /// Device serial string.
    #[must_use]
    pub fn serial_number(&self) -> &str {
        &self.serial
    }

    /// Firmware version string (`"<unknown>"` before `start_streams`).
    #[must_use]
    pub fn firmware_version(&self) -> &str {
        &self.firmware_version
    }

    /// Cached IR camera calibration parameters, if loaded or overridden.
    #[must_use]
    pub const fn ir_camera_params(&self) -> Option<IrCameraParams> {
        self.ir_params
    }

    /// Cached color camera calibration parameters, if loaded or overridden.
    #[must_use]
    pub const fn color_camera_params(&self) -> Option<ColorCameraParams> {
        self.color_params
    }

    /// Override IR camera calibration parameters (`setIrCameraParams`).
    pub const fn set_ir_camera_params(&mut self, params: IrCameraParams) {
        self.ir_params = Some(params);
    }

    /// Override color camera calibration parameters (`setColorCameraParams`).
    pub const fn set_color_camera_params(&mut self, params: ColorCameraParams) {
        self.color_params = Some(params);
    }

    /// Borrow underlying USB transport.
    #[must_use]
    pub const fn transport(&self) -> &T {
        self.usb_control.transport()
    }

    /// Mutably borrow underlying USB transport.
    pub const fn transport_mut(&mut self) -> &mut T {
        self.usb_control.transport_mut()
    }

    const fn next_command_seq(&mut self) -> u32 {
        let seq = self.command_seq;
        self.command_seq = self.command_seq.wrapping_add(1);
        seq
    }

    fn execute(&mut self, cmd: FirmwareCommand) -> Result<&[u8], Freenect2Error> {
        execute_command_transaction(
            self.usb_control.transport_mut(),
            EP_CMD_IN,
            EP_CMD_OUT,
            self.cmd_timeout,
            cmd,
            &mut self.cmd_scratch,
        )?;
        Ok(&self.cmd_scratch)
    }

    /// Execute the `Freenect2DeviceImpl::open()` USB configuration and capability check sequence.
    ///
    /// Returns the `SuperSpeed` endpoint `0x84` `wBytesPerInterval` packet size (`>= 0x8400`).
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidDeviceState`] if not in [`DeviceState::Created`],
    /// [`Freenect2Error::IsoPacketSizeTooSmall`] if `wBytesPerInterval < 0x8400`, or
    /// [`Freenect2Error::Usb`] on USB failure.
    pub fn open(&mut self) -> Result<usize, Freenect2Error> {
        if self.state != DeviceState::Created {
            return Err(Freenect2Error::InvalidDeviceState {
                expected: DeviceState::Created.as_str(),
                actual: self.state.as_str(),
            });
        }

        self.usb_control.set_configuration()?;
        let claimed_now = if self.has_usb_interfaces {
            false
        } else {
            self.usb_control.claim_interfaces()?;
            self.has_usb_interfaces = true;
            true
        };

        let init_res = (|| -> Result<usize, Freenect2Error> {
            self.usb_control.set_isochronous_delay()?;
            self.usb_control
                .set_ir_interface_state(InterfaceState::Disabled)?;
            self.usb_control.enable_power_states()?;
            self.usb_control
                .set_video_transfer_function_state(InterfaceState::Disabled)?;

            let max_iso = self.usb_control.get_ir_max_iso_packet_size()?;
            if max_iso < MIN_IR_MAX_ISO_PACKET_SIZE {
                return Err(Freenect2Error::IsoPacketSizeTooSmall {
                    expected: MIN_IR_MAX_ISO_PACKET_SIZE,
                    actual: max_iso,
                });
            }
            Ok(max_iso)
        })();

        match init_res {
            Ok(max_iso) => {
                self.state = DeviceState::Open;
                Ok(max_iso)
            }
            Err(err) => {
                if claimed_now {
                    self.has_usb_interfaces = false;
                    let _ = self.usb_control.release_interfaces();
                }
                Err(err)
            }
        }
    }

    /// Execute the `Freenect2DeviceImpl::startStreams` firmware initialization & calibration
    /// sequence up to enabling streaming (`SetStreamEnabled`), returning parsed calibration data.
    ///
    /// Caller must submit USB transfer pools immediately afterwards and then call
    /// [`Self::mark_streaming`] (or [`Self::rollback_start_on_pool_error`] on submission failure).
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidDeviceState`] if not [`DeviceState::Open`], or any
    /// USB/protocol/calibration error encountered during initialization.
    pub fn start_streams_preamble(&mut self) -> Result<DeviceCalibration, Freenect2Error> {
        if self.state != DeviceState::Open {
            return Err(Freenect2Error::InvalidDeviceState {
                expected: DeviceState::Open.as_str(),
                actual: self.state.as_str(),
            });
        }

        self.usb_control
            .set_video_transfer_function_state(InterfaceState::Enabled)?;

        let seq = self.next_command_seq();
        let fw_resp = FirmwareVersionResponse::parse(
            self.execute(FirmwareCommand::ReadFirmwareVersions { sequence: seq })?,
        )?;
        self.firmware_version = fw_resp.to_version_string();

        let seq = self.next_command_seq();
        let _ = self.execute(FirmwareCommand::ReadHardwareInfo { sequence: seq })?;

        let seq = self.next_command_seq();
        let protocol_serial = parse_serial_number(
            self.execute(FirmwareCommand::ReadSerialNumber { sequence: seq })?,
        )?;

        let seq = self.next_command_seq();
        let ir_params = parse_ir_camera_params(
            self.execute(FirmwareCommand::ReadDepthCameraParameters { sequence: seq })?,
        )?;
        self.ir_params = Some(ir_params);

        let seq = self.next_command_seq();
        let p0_tables = P0Tables::from_command_response(
            self.execute(FirmwareCommand::ReadP0Tables { sequence: seq })?,
        )?;

        let seq = self.next_command_seq();
        let color_params = parse_color_camera_params(
            self.execute(FirmwareCommand::ReadRgbCameraParameters { sequence: seq })?,
        )?;
        self.color_params = Some(color_params);

        let seq = self.next_command_seq();
        let _ = self.execute(FirmwareCommand::SetModeEnabledWith0x00640064 { sequence: seq })?;
        let seq = self.next_command_seq();
        let _ = self.execute(FirmwareCommand::SetModeDisabled { sequence: seq })?;

        for _ in 0..STATUS_POLL_ATTEMPTS {
            let seq = self.next_command_seq();
            let status = parse_status_0x090000(
                self.execute(FirmwareCommand::ReadStatus0x090000 { sequence: seq })?,
            )?;
            if (status & 1) != 0 {
                break;
            }
            if !self.status_poll_delay.is_zero() {
                std::thread::sleep(self.status_poll_delay);
            }
        }

        let seq = self.next_command_seq();
        let _ = self.execute(FirmwareCommand::InitStreams { sequence: seq })?;

        self.usb_control
            .set_ir_interface_state(InterfaceState::Enabled)?;

        let seq = self.next_command_seq();
        let _ = parse_status_0x090000(
            self.execute(FirmwareCommand::ReadStatus0x090000 { sequence: seq })?,
        )?;

        let seq = self.next_command_seq();
        let _ = self.execute(FirmwareCommand::SetStreamEnabled { sequence: seq })?;

        Ok(DeviceCalibration {
            firmware_version: self.firmware_version.clone(),
            protocol_serial,
            ir_params,
            color_params,
            p0_tables,
        })
    }

    /// Transition state from [`DeviceState::Open`] to [`DeviceState::Streaming`].
    pub const fn mark_streaming(&mut self) {
        self.state = DeviceState::Streaming;
    }

    /// Best-effort rollback if transfer pool submission failed right after [`Self::start_streams_preamble`].
    pub fn rollback_start_on_pool_error(&mut self) {
        let _ = self
            .usb_control
            .set_ir_interface_state(InterfaceState::Disabled);
        let stop_seq = self.next_command_seq();
        let _ = self.execute(FirmwareCommand::Stop { sequence: stop_seq });
        let disable_seq = self.next_command_seq();
        let _ = self.execute(FirmwareCommand::SetStreamDisabled {
            sequence: disable_seq,
        });
        let _ = self
            .usb_control
            .set_video_transfer_function_state(InterfaceState::Disabled);
        self.state = DeviceState::Open;
    }

    /// Execute the `Freenect2DeviceImpl::stop()` USB and firmware teardown sequence (after pools
    /// have been cancelled).
    ///
    /// Transitions [`Self::state`] back to [`DeviceState::Open`] even if firmware teardown fails
    /// on a disconnected device so `Drop` does not re-attempt `stop()`.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidDeviceState`] if not in [`DeviceState::Streaming`], or
    /// any USB/protocol failure while stopping firmware streams.
    pub fn stop_streams_epilogue(&mut self) -> Result<(), Freenect2Error> {
        if self.state != DeviceState::Streaming {
            return Err(Freenect2Error::InvalidDeviceState {
                expected: DeviceState::Streaming.as_str(),
                actual: self.state.as_str(),
            });
        }

        // Transfer pools and worker threads are already stopped; transition state to `Open`
        // immediately so teardown errors on a disconnected device do not leave `Streaming`.
        self.state = DeviceState::Open;

        self.usb_control
            .set_ir_interface_state(InterfaceState::Disabled)?;

        let seqs = [
            FirmwareCommand::SetModeEnabledWith0x00640064 {
                sequence: self.next_command_seq(),
            },
            FirmwareCommand::SetModeDisabled {
                sequence: self.next_command_seq(),
            },
            FirmwareCommand::Stop {
                sequence: self.next_command_seq(),
            },
            FirmwareCommand::SetStreamDisabled {
                sequence: self.next_command_seq(),
            },
            FirmwareCommand::SetModeEnabled {
                sequence: self.next_command_seq(),
            },
            FirmwareCommand::SetModeDisabled {
                sequence: self.next_command_seq(),
            },
            FirmwareCommand::SetModeEnabled {
                sequence: self.next_command_seq(),
            },
            FirmwareCommand::SetModeDisabled {
                sequence: self.next_command_seq(),
            },
        ];
        for cmd in seqs {
            let _ = self.execute(cmd)?;
        }

        self.usb_control
            .set_video_transfer_function_state(InterfaceState::Disabled)?;
        Ok(())
    }

    /// Execute the `Freenect2DeviceImpl::close()` final commands and release claimed USB interfaces.
    ///
    /// Idempotent when already [`DeviceState::Closed`]. Note: caller must cancel any active
    /// transfer pools and call [`Self::stop_streams_epilogue`] before calling `close()` if
    /// streaming.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Usb`] if releasing claimed interfaces fails.
    pub fn close(&mut self) -> Result<(), Freenect2Error> {
        if self.state == DeviceState::Closed {
            return Ok(());
        }

        let seq = self.next_command_seq();
        let _ = self.execute(FirmwareCommand::SetModeEnabledWith0x00640064 { sequence: seq });
        let seq = self.next_command_seq();
        let _ = self.execute(FirmwareCommand::SetModeDisabled { sequence: seq });

        // Upstream `libfreenect2.cpp:1054-1063`: macOS requires sending `ShutdownCommand`
        // and waiting for device shutdown before releasing interfaces.
        #[cfg(target_os = "macos")]
        {
            let seq = self.next_command_seq();
            let _ = self.execute(FirmwareCommand::Shutdown { sequence: seq });
            if !self.status_poll_delay.is_zero() {
                std::thread::sleep(Duration::from_secs(4));
            }
        }

        let release_res = if self.has_usb_interfaces {
            self.has_usb_interfaces = false;
            self.usb_control.release_interfaces()
        } else {
            Ok(())
        };

        self.state = DeviceState::Closed;
        release_res
    }

    /// Configure fully-automatic color exposure (`setColorAutoExposure`).
    ///
    /// # Errors
    ///
    /// Propagates USB or protocol errors from [`crate::usb::CommandTransaction`].
    pub fn set_color_auto_exposure(
        &mut self,
        exposure_compensation: f32,
    ) -> Result<(), Freenect2Error> {
        self.set_color_setting_u32(ColorSettingCommandType::SetAcs, 0)?;
        self.set_color_setting_u32(ColorSettingCommandType::SetExposureMode, 0)?;
        self.set_color_setting_f32(
            ColorSettingCommandType::SetExposureCompensation,
            exposure_compensation,
        )
    }

    /// Configure flicker-free semi-auto color exposure (`setColorSemiAutoExposure`).
    ///
    /// # Errors
    ///
    /// Propagates USB or protocol errors from [`crate::usb::CommandTransaction`].
    pub fn set_color_semi_auto_exposure(
        &mut self,
        pseudo_exposure_time_ms: f32,
    ) -> Result<(), Freenect2Error> {
        self.set_color_setting_u32(ColorSettingCommandType::SetAcs, 0)?;
        self.set_color_setting_u32(ColorSettingCommandType::SetExposureMode, 3)?;
        self.set_color_setting_f32(
            ColorSettingCommandType::SetExposureTimeMs,
            pseudo_exposure_time_ms,
        )
    }

    /// Configure manual color exposure time and analog gain (`setColorManualExposure`).
    ///
    /// # Errors
    ///
    /// Propagates USB or protocol errors from [`crate::usb::CommandTransaction`].
    pub fn set_color_manual_exposure(
        &mut self,
        integration_time_ms: f32,
        analog_gain: f32,
    ) -> Result<(), Freenect2Error> {
        self.set_color_setting_u32(ColorSettingCommandType::SetAcs, 0)?;
        self.set_color_setting_u32(ColorSettingCommandType::SetExposureMode, 4)?;
        self.set_color_setting_f32(
            ColorSettingCommandType::SetIntegrationTime,
            integration_time_ms,
        )?;
        self.set_color_setting_f32(ColorSettingCommandType::SetAnalogGain, analog_gain)
    }

    /// Send an integer-valued color camera setting (`setColorSetting(cmd, uint32_t)`).
    ///
    /// # Errors
    ///
    /// Propagates USB or protocol errors from [`crate::usb::CommandTransaction`].
    pub fn set_color_setting_u32(
        &mut self,
        cmd: ColorSettingCommandType,
        value: u32,
    ) -> Result<(), Freenect2Error> {
        let _ = self.execute(FirmwareCommand::color_setting_u32(cmd, value))?;
        Ok(())
    }

    /// Send a floating-point color camera setting (`setColorSetting(cmd, float)`).
    ///
    /// # Errors
    ///
    /// Propagates USB or protocol errors from [`crate::usb::CommandTransaction`].
    pub fn set_color_setting_f32(
        &mut self,
        cmd: ColorSettingCommandType,
        value: f32,
    ) -> Result<(), Freenect2Error> {
        let _ = self.execute(FirmwareCommand::color_setting_f32(cmd, value))?;
        Ok(())
    }

    /// Query an integer-valued color camera setting (`getColorSetting`).
    ///
    /// # Errors
    ///
    /// Propagates USB or [`crate::error::ProtocolError`] if the response fails or is shorter than 16 bytes.
    pub fn get_color_setting(
        &mut self,
        cmd: ColorSettingCommandType,
    ) -> Result<u32, Freenect2Error> {
        let resp =
            ColorSettingResponse::parse(self.execute(FirmwareCommand::color_setting_u32(cmd, 0))?)?;
        Ok(resp.data)
    }

    /// Query a floating-point color camera setting (`getColorSettingFloat`).
    ///
    /// # Errors
    ///
    /// Propagates USB or [`crate::error::ProtocolError`] if the response fails or is shorter than 16 bytes.
    pub fn get_color_setting_float(
        &mut self,
        cmd: ColorSettingCommandType,
    ) -> Result<f32, Freenect2Error> {
        let resp =
            ColorSettingResponse::parse(self.execute(FirmwareCommand::color_setting_u32(cmd, 0))?)?;
        Ok(resp.data_f32())
    }

    /// Update a Kinect v2 indicator LED (`setLedStatus`).
    ///
    /// # Errors
    ///
    /// Propagates USB or protocol errors from [`crate::usb::CommandTransaction`].
    pub fn set_led_status(&mut self, led: LedSettings) -> Result<(), Freenect2Error> {
        let _ = self.execute(FirmwareCommand::LedSetting(led))?;
        Ok(())
    }
}
