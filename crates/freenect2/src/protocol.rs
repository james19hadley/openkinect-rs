#![forbid(unsafe_code)]

use std::fmt;

use crate::error::ProtocolError;
use crate::types::{ColorSettingCommandType, LedSettings};

/// Magic word on outgoing Kinect v2 USB commands (`Command::MagicNumber = 0x06022009`).
pub const COMMAND_MAGIC: u32 = 0x0602_2009;

/// Byte length of the fixed command header (`CommandData<0>::Size`).
pub const COMMAND_HEADER_SIZE: usize = 20;

/// Maximum number of 32-bit parameters in a Kinect v2 command (`CommandData<4>`).
pub const COMMAND_MAX_PARAMS: usize = 4;

/// Maximum serialized wire size of any Kinect v2 command (`20 + 4 * 4 = 36` bytes).
pub const COMMAND_MAX_SIZE: usize = COMMAND_HEADER_SIZE + COMMAND_MAX_PARAMS * 4;

/// Magic word on 16-byte command completion replies (`CommandTransaction::ResponseCompleteMagic`).
pub const RESPONSE_COMPLETE_MAGIC: u32 = 0x0A6F_E000;

/// Exact byte length of a command completion reply (`CommandTransaction::ResponseCompleteLength`).
pub const RESPONSE_COMPLETE_LENGTH: usize = 16;

/// Size of one `FWSubsystemVersion` record in bytes (`4 * u32`).
pub const FIRMWARE_SUBSYSTEM_RECORD_SIZE: usize = 16;

/// Maximum number of subsystem version entries retained by `FirmwareVersionResponse` (`7`).
pub const FIRMWARE_SUBSYSTEM_MAX_COUNT: usize = 7;

/// Index of the main firmware subsystem inside `FirmwareVersionResponse` (`3`).
pub const FIRMWARE_MAIN_SUBSYSTEM_INDEX: usize = 3;

/// Minimum byte length required to decode the main firmware version (`4 * 16 = 64`).
pub const FIRMWARE_VERSION_MIN_RESPONSE_SIZE: usize =
    (FIRMWARE_MAIN_SUBSYSTEM_INDEX + 1) * FIRMWARE_SUBSYSTEM_RECORD_SIZE;

/// Minimum byte length of `Status0x090000Response` (`4`).
pub const STATUS_RESPONSE_SIZE: usize = 4;

/// Minimum byte length of `ColorSettingResponse` (`16`).
pub const COLOR_SETTING_RESPONSE_SIZE: usize = 16;

/// Expected minimum response length for `ReadFirmwareVersionsCommand` (`0x200`).
pub const READ_FIRMWARE_VERSIONS_MAX_RESP: u32 = 0x0200;

/// Expected response length for `ReadHardwareInfoCommand` (`0x5C`).
pub const READ_HARDWARE_INFO_MAX_RESP: u32 = 0x005C;

/// Expected response length for `ReadSerialNumberCommand` (`0x80`).
pub const READ_SERIAL_NUMBER_MAX_RESP: u32 = 0x0080;

/// Maximum response buffer size requested for `KCMD_READ_DATA_PAGE` calibration reads (`0x1C0000`).
pub const READ_DATA_PAGE_MAX_RESP: u32 = 0x001C_0000;

/// Minimum wire size of `DepthCameraParamsResponse` (`92` bytes).
pub(crate) const DEPTH_CAMERA_PARAMS_MIN_RESP: u32 = 92;

/// Minimum wire size of `RgbCameraParamsResponse` (`12_981` bytes).
pub(crate) const RGB_CAMERA_PARAMS_MIN_RESP: u32 = 12_981;

/// Minimum wire size of `P0TablesResponse` (`1_302_572` bytes).
pub(crate) const P0_TABLES_MIN_RESP: u32 = 1_302_572;

/// Firmware command opcode constants from `command.h`.
pub mod opcode {
    /// Device shutdown/reboot (`KCMD_SHUTDOWN`).
    pub const SHUTDOWN: u32 = 0x00;
    /// Read firmware subsystem versions (`KCMD_READ_FIRMWARE_VERSIONS`).
    pub const READ_FIRMWARE_VERSIONS: u32 = 0x02;
    /// Initialize streams (`KCMD_INIT_STREAMS`).
    pub const INIT_STREAMS: u32 = 0x09;
    /// Stop streaming (`KCMD_STOP`).
    pub const STOP: u32 = 0x0A;
    /// Read hardware info (`KCMD_READ_HARDWARE_INFO`).
    pub const READ_HARDWARE_INFO: u32 = 0x14;
    /// Read status word (`KCMD_READ_STATUS`).
    pub const READ_STATUS: u32 = 0x16;
    /// Read calibration / identity data page (`KCMD_READ_DATA_PAGE`).
    pub const READ_DATA_PAGE: u32 = 0x22;
    /// Read 0x26 data block (`KCMD_READ_DATA_0x26`).
    pub const READ_DATA_0X26: u32 = 0x26;
    /// Enable/disable streaming (`KCMD_SET_STREAMING`).
    pub const SET_STREAMING: u32 = 0x2B;
    /// Color camera setting command (`KCMD_RGB_SETTING`).
    pub const RGB_SETTING: u32 = 0x3E;
    /// Undocumented command `0x46` (`KCMD_0x46`).
    pub const UNKNOWN_0X46: u32 = 0x46;
    /// Undocumented command `0x47` (`KCMD_0x47`).
    pub const UNKNOWN_0X47: u32 = 0x47;
    /// Set sensor mode (`KCMD_SET_MODE`).
    pub const SET_MODE: u32 = 0x4B;
    /// LED state command (`KCMD_LED_SETTING`, shares opcode `0x4B` with `KCMD_SET_MODE`).
    pub const LED_SETTING: u32 = 0x4B;
}

/// Data page IDs passed as parameter 0 to `opcode::READ_DATA_PAGE` (`0x22`).
pub mod data_page {
    /// Serial number UTF-16LE page (`0x01`).
    pub const SERIAL_NUMBER: u32 = 0x01;
    /// `P0` phase-offset tables page (`0x02`).
    pub const P0_TABLES: u32 = 0x02;
    /// IR/depth camera intrinsic & distortion parameters page (`0x03`).
    pub const DEPTH_CAMERA_PARAMS: u32 = 0x03;
    /// Color camera intrinsic & depth-mapping parameters page (`0x04`).
    pub const RGB_CAMERA_PARAMS: u32 = 0x04;
}

/// Status register IDs passed as parameter 0 to `opcode::READ_STATUS` (`0x16`).
pub mod status_id {
    /// Stream readiness / init status (`0x090000`).
    pub const STATUS_0X090000: u32 = 0x0009_0000;
    /// Status register `0x100007`.
    pub const STATUS_0X100007: u32 = 0x0010_0007;
    /// Status register `0x02006F`.
    pub const STATUS_0X02006F: u32 = 0x0002_006F;
    /// Status register `0x020070`.
    pub const STATUS_0X020070: u32 = 0x0002_0070;
}

/// Zero-allocation little-endian cursor for bounds-checked binary parsing.
pub(crate) struct LeReader<'a> {
    buf: &'a [u8],
}

impl<'a> LeReader<'a> {
    #[inline]
    pub(crate) const fn new(buf: &'a [u8]) -> Self {
        Self { buf }
    }

    #[inline]
    pub(crate) const fn remaining_len(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub(crate) fn take(&mut self, len: usize) -> Result<&'a [u8], ProtocolError> {
        let Some((head, tail)) = self.buf.split_at_checked(len) else {
            return Err(ProtocolError::PacketTooShort {
                min: len,
                actual: self.buf.len(),
            });
        };
        self.buf = tail;
        Ok(head)
    }

    #[inline]
    pub(crate) fn read_u8(&mut self) -> Result<u8, ProtocolError> {
        let head = self.take(1)?;
        Ok(head[0])
    }

    #[inline]
    pub(crate) fn read_u16(&mut self) -> Result<u16, ProtocolError> {
        let head = self.take(2)?;
        Ok(u16::from_le_bytes([head[0], head[1]]))
    }

    #[inline]
    pub(crate) fn read_u32(&mut self) -> Result<u32, ProtocolError> {
        let head = self.take(4)?;
        Ok(u32::from_le_bytes([head[0], head[1], head[2], head[3]]))
    }

    #[inline]
    pub(crate) fn read_f32(&mut self) -> Result<f32, ProtocolError> {
        let head = self.take(4)?;
        Ok(f32::from_le_bytes([head[0], head[1], head[2], head[3]]))
    }

    pub(crate) fn read_f32_array<const N: usize>(&mut self) -> Result<[f32; N], ProtocolError> {
        let mut out = [0.0_f32; N];
        self.read_f32_into(&mut out)?;
        Ok(out)
    }

    pub(crate) fn read_u16_into(&mut self, out: &mut [u16]) -> Result<(), ProtocolError> {
        let byte_len = out
            .len()
            .checked_mul(2)
            .ok_or(ProtocolError::PacketTooShort {
                min: usize::MAX,
                actual: self.buf.len(),
            })?;
        let bytes = self.take(byte_len)?;
        let (chunks, _) = bytes.as_chunks::<2>();
        for (dst, chunk) in out.iter_mut().zip(chunks) {
            *dst = u16::from_le_bytes(*chunk);
        }
        Ok(())
    }

    pub(crate) fn read_f32_into(&mut self, out: &mut [f32]) -> Result<(), ProtocolError> {
        let byte_len = out
            .len()
            .checked_mul(4)
            .ok_or(ProtocolError::PacketTooShort {
                min: usize::MAX,
                actual: self.buf.len(),
            })?;
        let bytes = self.take(byte_len)?;
        let (chunks, _) = bytes.as_chunks::<4>();
        for (dst, chunk) in out.iter_mut().zip(chunks) {
            *dst = f32::from_le_bytes(*chunk);
        }
        Ok(())
    }
}

/// Wire layout and expected response bounds for a serialized Kinect v2 USB command (`command.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommandWireSpec {
    /// Monotonic command sequence number (`sequence`).
    pub sequence: u32,
    /// Maximum response payload length in bytes (`max_response_length`).
    pub max_response_length: u32,
    /// Minimum accepted response payload length in bytes (`min_response_length`).
    pub min_response_length: u32,
    /// Command opcode (`command`).
    pub command: u32,
    /// Number of active 32-bit parameters (`0`, `1`, or `4`).
    pub param_count: u8,
    /// Parameter words (`parameters[0..param_count]`).
    pub params: [u32; COMMAND_MAX_PARAMS],
}

impl CommandWireSpec {
    /// Serialized command wire size in bytes (`20`, `24`, or `36`).
    #[must_use]
    pub const fn wire_size(&self) -> usize {
        COMMAND_HEADER_SIZE + (self.param_count as usize) * 4
    }

    /// Encode this command into caller-provided slice `out`, returning the written byte count.
    ///
    /// Performs zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`ProtocolError::UnsupportedCommandLength`] if `param_count` is not `0`, `1`, or
    /// `4`, or [`ProtocolError::OutputBufferTooSmall`] if `out.len() < self.wire_size()`.
    pub fn encode(&self, out: &mut [u8]) -> Result<usize, ProtocolError> {
        let n = usize::from(self.param_count);
        if n != 0 && n != 1 && n != 4 {
            return Err(ProtocolError::UnsupportedCommandLength(
                COMMAND_HEADER_SIZE + n * 4,
            ));
        }
        let size = COMMAND_HEADER_SIZE + n * 4;
        if out.len() < size {
            return Err(ProtocolError::OutputBufferTooSmall {
                required: size,
                actual: out.len(),
            });
        }
        write_wire_bytes(self, out);
        Ok(size)
    }

    /// Encode into a fixed stack buffer `[u8; COMMAND_MAX_SIZE]`, returning `(buffer, valid_len)`.
    ///
    /// # Errors
    ///
    /// Returns [`ProtocolError::UnsupportedCommandLength`] if `param_count` is not `0`, `1`, or `4`.
    pub fn encode_fixed(&self) -> Result<([u8; COMMAND_MAX_SIZE], usize), ProtocolError> {
        let mut buf = [0_u8; COMMAND_MAX_SIZE];
        let len = self.encode(&mut buf)?;
        Ok((buf, len))
    }
}

fn write_wire_bytes(spec: &CommandWireSpec, out: &mut [u8]) {
    let n = usize::from(spec.param_count);
    out[0..4].copy_from_slice(&COMMAND_MAGIC.to_le_bytes());
    out[4..8].copy_from_slice(&spec.sequence.to_le_bytes());
    out[8..12].copy_from_slice(&spec.max_response_length.to_le_bytes());
    out[12..16].copy_from_slice(&spec.command.to_le_bytes());
    out[16..20].copy_from_slice(&0_u32.to_le_bytes());

    for (i, &param) in spec.params[..n].iter().enumerate() {
        let start = COMMAND_HEADER_SIZE + i * 4;
        out[start..start + 4].copy_from_slice(&param.to_le_bytes());
    }
}

/// All firmware commands defined in `reference/libfreenect2/include/internal/libfreenect2/protocol/command.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FirmwareCommand {
    /// `ReadFirmwareVersionsCommand(seq)` (`0x02`, max/min `0x200`, 0 params).
    ReadFirmwareVersions {
        /// Command sequence number.
        sequence: u32,
    },
    /// `ReadHardwareInfoCommand(seq)` (`0x14`, max/min `0x5C`, 0 params).
    ReadHardwareInfo {
        /// Command sequence number.
        sequence: u32,
    },
    /// `InitStreamsCommand(seq)` (`0x09`, max/min `0x00`, 0 params).
    InitStreams {
        /// Command sequence number.
        sequence: u32,
    },
    /// `ReadSerialNumberCommand(seq)` (`0x22`, max/min `0x80`, param `[0x01]`).
    ReadSerialNumber {
        /// Command sequence number.
        sequence: u32,
    },
    /// `ReadP0TablesCommand(seq)` (`0x22`, max `0x1C0000`, min `1_302_572`, param `[0x02]`).
    ReadP0Tables {
        /// Command sequence number.
        sequence: u32,
    },
    /// `ReadDepthCameraParametersCommand(seq)` (`0x22`, max `0x1C0000`, min `92`, param `[0x03]`).
    ReadDepthCameraParameters {
        /// Command sequence number.
        sequence: u32,
    },
    /// `ReadRgbCameraParametersCommand(seq)` (`0x22`, max `0x1C0000`, min `12_981`, param `[0x04]`).
    ReadRgbCameraParameters {
        /// Command sequence number.
        sequence: u32,
    },
    /// `ReadStatus0x090000Command(seq)` (`0x16`, max/min `0x04`, param `[0x090000]`).
    ReadStatus0x090000 {
        /// Command sequence number.
        sequence: u32,
    },
    /// `ReadStatus0x100007Command(seq)` (`0x16`, max/min `0x04`, param `[0x100007]`).
    ReadStatus0x100007 {
        /// Command sequence number.
        sequence: u32,
    },
    /// `ReadStatus0x02006FCommand(seq)` (`0x16`, max/min `0x04`, param `[0x02006F]`).
    ReadStatus0x02006F {
        /// Command sequence number.
        sequence: u32,
    },
    /// `ReadStatus0x020070Command(seq)` (`0x16`, max/min `0x04`, param `[0x020070]`).
    ReadStatus0x020070 {
        /// Command sequence number.
        sequence: u32,
    },
    /// `ReadData0x26Command(seq)` (`0x26`, max/min `0x10`, 0 params).
    ReadData0x26 {
        /// Command sequence number.
        sequence: u32,
    },
    /// `SetStreamDisabledCommand(seq)` (`0x2B`, max/min `0x00`, param `[0x00]`).
    SetStreamDisabled {
        /// Command sequence number.
        sequence: u32,
    },
    /// `SetStreamEnabledCommand(seq)` (`0x2B`, max/min `0x00`, param `[0x01]`).
    SetStreamEnabled {
        /// Command sequence number.
        sequence: u32,
    },
    /// `Unknown0x46Command(seq)` (`0x46`, max/min `0x00`, params `[0, 0x3840, 0x37, 0]`).
    Unknown0x46 {
        /// Command sequence number.
        sequence: u32,
    },
    /// `Unknown0x47Command(seq)` (`0x47`, max/min `0x10`, 0 params).
    Unknown0x47 {
        /// Command sequence number.
        sequence: u32,
    },
    /// `StopCommand(seq)` (`0x0A`, max/min `0x00`, 0 params).
    Stop {
        /// Command sequence number.
        sequence: u32,
    },
    /// `ShutdownCommand(seq)` (`0x00`, max/min `0x00`, 0 params).
    Shutdown {
        /// Command sequence number.
        sequence: u32,
    },
    /// `SetModeDisabledCommand(seq)` (`0x4B`, max/min `0x00`, params `[0, 0, 0, 0]`).
    SetModeDisabled {
        /// Command sequence number.
        sequence: u32,
    },
    /// `SetModeEnabledCommand(seq)` (`0x4B`, max/min `0x00`, params `[1, 0, 0, 0]`).
    SetModeEnabled {
        /// Command sequence number.
        sequence: u32,
    },
    /// `SetModeEnabledWith0x00640064Command(seq)` (`0x4B`, max/min `0x00`, params `[1, 0x00640064, 0, 0]`).
    SetModeEnabledWith0x00640064 {
        /// Command sequence number.
        sequence: u32,
    },
    /// `SetModeEnabledWith0x00500050Command(seq)` (`0x4B`, max/min `0x00`, params `[1, 0x00500050, 0, 0]`).
    SetModeEnabledWith0x00500050 {
        /// Command sequence number.
        sequence: u32,
    },
    /// `ColorSettingCommand(cmd, value)` (`0x3E`, sequence always `0`, max/min `16`, 4 params).
    ColorSetting {
        /// Color setting sub-command.
        cmd: ColorSettingCommandType,
        /// Integer value or `f32::to_bits` payload (`0` for GET commands).
        value: u32,
    },
    /// `LedSettingCommand(led)` (`0x4B`, sequence always `0`, max/min `0`, 4 params).
    LedSetting(LedSettings),
}

const fn cmd_spec(
    sequence: u32,
    command: u32,
    max_response_length: u32,
    min_response_length: u32,
    param_count: u8,
    params: [u32; 4],
) -> CommandWireSpec {
    CommandWireSpec {
        sequence,
        max_response_length,
        min_response_length,
        command,
        param_count,
        params,
    }
}

const fn led_wire_spec(led: LedSettings) -> CommandWireSpec {
    let [l0, l1] = led.led_id.to_le_bytes();
    let [m0, m1] = led.mode.to_le_bytes();
    let [s0, s1] = led.start_level.to_le_bytes();
    let [e0, e1] = led.stop_level.to_le_bytes();
    cmd_spec(
        0,
        opcode::LED_SETTING,
        0,
        0,
        4,
        [
            u32::from_le_bytes([l0, l1, m0, m1]),
            u32::from_le_bytes([s0, s1, e0, e1]),
            led.interval_in_ms,
            led.reserved,
        ],
    )
}

const fn page_s(seq: u32, min: u32, id: u32) -> CommandWireSpec {
    cmd_spec(
        seq,
        opcode::READ_DATA_PAGE,
        READ_DATA_PAGE_MAX_RESP,
        min,
        1,
        [id, 0, 0, 0],
    )
}
const fn stat_s(seq: u32, id: u32) -> CommandWireSpec {
    cmd_spec(seq, opcode::READ_STATUS, 4, 4, 1, [id, 0, 0, 0])
}
const fn mode_s(seq: u32, a: u32, b: u32) -> CommandWireSpec {
    cmd_spec(seq, opcode::SET_MODE, 0, 0, 4, [a, b, 0, 0])
}

impl FirmwareCommand {
    /// Construct a `ColorSettingCommand` with an integer argument.
    #[must_use]
    pub const fn color_setting_u32(cmd: ColorSettingCommandType, value: u32) -> Self {
        Self::ColorSetting { cmd, value }
    }

    /// Construct a `ColorSettingCommand` with a floating-point argument (`memcpy` bitcast to `u32`).
    #[must_use]
    pub const fn color_setting_f32(cmd: ColorSettingCommandType, value: f32) -> Self {
        Self::ColorSetting {
            cmd,
            value: value.to_bits(),
        }
    }

    /// Return the wire specification (`CommandData` header, parameters, and response bounds).
    #[must_use]
    pub const fn wire_spec(&self) -> CommandWireSpec {
        use opcode as o;
        let s = cmd_spec;
        #[allow(clippy::cast_possible_truncation)]
        let c_rlen = COLOR_SETTING_RESPONSE_SIZE as u32;
        match *self {
            Self::ReadFirmwareVersions { sequence } => s(
                sequence,
                o::READ_FIRMWARE_VERSIONS,
                READ_FIRMWARE_VERSIONS_MAX_RESP,
                READ_FIRMWARE_VERSIONS_MAX_RESP,
                0,
                [0; 4],
            ),
            Self::ReadHardwareInfo { sequence } => s(
                sequence,
                o::READ_HARDWARE_INFO,
                READ_HARDWARE_INFO_MAX_RESP,
                READ_HARDWARE_INFO_MAX_RESP,
                0,
                [0; 4],
            ),
            Self::InitStreams { sequence } => s(sequence, o::INIT_STREAMS, 0, 0, 0, [0; 4]),
            Self::ReadSerialNumber { sequence } => s(
                sequence,
                o::READ_DATA_PAGE,
                READ_SERIAL_NUMBER_MAX_RESP,
                READ_SERIAL_NUMBER_MAX_RESP,
                1,
                [data_page::SERIAL_NUMBER, 0, 0, 0],
            ),
            Self::ReadP0Tables { sequence } => {
                page_s(sequence, P0_TABLES_MIN_RESP, data_page::P0_TABLES)
            }
            Self::ReadDepthCameraParameters { sequence } => page_s(
                sequence,
                DEPTH_CAMERA_PARAMS_MIN_RESP,
                data_page::DEPTH_CAMERA_PARAMS,
            ),
            Self::ReadRgbCameraParameters { sequence } => page_s(
                sequence,
                RGB_CAMERA_PARAMS_MIN_RESP,
                data_page::RGB_CAMERA_PARAMS,
            ),
            Self::ReadStatus0x090000 { sequence } => stat_s(sequence, status_id::STATUS_0X090000),
            Self::ReadStatus0x100007 { sequence } => stat_s(sequence, status_id::STATUS_0X100007),
            Self::ReadStatus0x02006F { sequence } => stat_s(sequence, status_id::STATUS_0X02006F),
            Self::ReadStatus0x020070 { sequence } => stat_s(sequence, status_id::STATUS_0X020070),
            Self::ReadData0x26 { sequence } => {
                s(sequence, o::READ_DATA_0X26, 0x10, 0x10, 0, [0; 4])
            }
            Self::SetStreamDisabled { sequence } => {
                s(sequence, o::SET_STREAMING, 0, 0, 1, [0, 0, 0, 0])
            }
            Self::SetStreamEnabled { sequence } => {
                s(sequence, o::SET_STREAMING, 0, 0, 1, [1, 0, 0, 0])
            }
            Self::Unknown0x46 { sequence } => {
                s(sequence, o::UNKNOWN_0X46, 0, 0, 4, [0, 0x3840, 0x37, 0])
            }
            Self::Unknown0x47 { sequence } => s(sequence, o::UNKNOWN_0X47, 0x10, 0x10, 0, [0; 4]),
            Self::Stop { sequence } => s(sequence, o::STOP, 0, 0, 0, [0; 4]),
            Self::Shutdown { sequence } => s(sequence, o::SHUTDOWN, 0, 0, 0, [0; 4]),
            Self::SetModeDisabled { sequence } => mode_s(sequence, 0, 0),
            Self::SetModeEnabled { sequence } => mode_s(sequence, 1, 0),
            Self::SetModeEnabledWith0x00640064 { sequence } => mode_s(sequence, 1, 0x0064_0064),
            Self::SetModeEnabledWith0x00500050 { sequence } => mode_s(sequence, 1, 0x0050_0050),
            Self::ColorSetting { cmd, value } => s(
                0,
                o::RGB_SETTING,
                c_rlen,
                c_rlen,
                4,
                [1, 0, cmd.as_u32(), value],
            ),
            Self::LedSetting(led) => led_wire_spec(led),
        }
    }

    /// Encode this command into caller-provided slice `out`, returning written byte length.
    ///
    /// # Errors
    ///
    /// Returns [`ProtocolError::OutputBufferTooSmall`] if `out.len() < self.wire_spec().wire_size()`.
    pub fn encode(&self, out: &mut [u8]) -> Result<usize, ProtocolError> {
        self.wire_spec().encode(out)
    }

    /// Encode into a fixed stack buffer `[u8; COMMAND_MAX_SIZE]`, returning `(buffer, valid_len)`.
    #[must_use]
    pub fn encode_fixed(&self) -> ([u8; COMMAND_MAX_SIZE], usize) {
        let spec = self.wire_spec();
        let mut buf = [0_u8; COMMAND_MAX_SIZE];
        write_wire_bytes(&spec, &mut buf);
        (buf, spec.wire_size())
    }
}

/// Decoded raw command frame (`CommandData<0|1|4>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawCommand {
    /// Wire magic word (`0x0602_2009`).
    pub magic: u32,
    /// Sequence number.
    pub sequence: u32,
    /// Maximum expected response length in bytes.
    pub max_response_length: u32,
    /// Command opcode.
    pub command: u32,
    /// Reserved header word (`0`).
    pub reserved0: u32,
    /// Number of parameter words present (`0`, `1`, or `4`).
    pub param_count: u8,
    /// Parameter words (`parameters[0..param_count]`).
    pub params: [u32; COMMAND_MAX_PARAMS],
}

impl RawCommand {
    /// Parse a serialized command packet (`20`, `24`, or `36` bytes) from `buf`.
    ///
    /// # Errors
    ///
    /// Returns [`ProtocolError::PacketTooShort`] if `buf.len() < 20`,
    /// [`ProtocolError::UnsupportedCommandLength`] if `buf.len()` is not `20`, `24`, or `36`, or
    /// [`ProtocolError::BadCommandMagic`] if the magic word is not `0x0602_2009`.
    pub fn parse(buf: &[u8]) -> Result<Self, ProtocolError> {
        if buf.len() < COMMAND_HEADER_SIZE {
            return Err(ProtocolError::PacketTooShort {
                min: COMMAND_HEADER_SIZE,
                actual: buf.len(),
            });
        }
        let param_count: u8 = match buf.len() {
            20 => 0,
            24 => 1,
            36 => 4,
            other => return Err(ProtocolError::UnsupportedCommandLength(other)),
        };

        let mut reader = LeReader::new(buf);
        let magic = reader.read_u32()?;
        if magic != COMMAND_MAGIC {
            return Err(ProtocolError::BadCommandMagic {
                expected: COMMAND_MAGIC,
                actual: magic,
            });
        }

        let sequence = reader.read_u32()?;
        let max_response_length = reader.read_u32()?;
        let command = reader.read_u32()?;
        let reserved0 = reader.read_u32()?;
        let mut params = [0_u32; COMMAND_MAX_PARAMS];
        for slot in &mut params[..usize::from(param_count)] {
            *slot = reader.read_u32()?;
        }

        Ok(Self {
            magic,
            sequence,
            max_response_length,
            command,
            reserved0,
            param_count,
            params,
        })
    }
}

/// 16-byte command completion footer (`CommandTransaction::ResponseCompleteLength`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResponseComplete {
    /// Magic word (`0x0A6F_E000`).
    pub magic: u32,
    /// Echoed command sequence number.
    pub sequence: u32,
    /// Third 32-bit word of the completion packet.
    pub word2: u32,
    /// Fourth 32-bit word of the completion packet.
    pub word3: u32,
}

impl ResponseComplete {
    /// Parse a 16-byte command-completion packet.
    ///
    /// # Errors
    ///
    /// Returns [`ProtocolError::PacketTooShort`] if `buf.len() < 16`,
    /// [`ProtocolError::UnexpectedResponseLength`] if `buf.len() > 16`, or
    /// [`ProtocolError::BadResponseCompleteMagic`] if `magic != 0x0A6F_E000`.
    pub fn parse(buf: &[u8]) -> Result<Self, ProtocolError> {
        if buf.len() < RESPONSE_COMPLETE_LENGTH {
            return Err(ProtocolError::PacketTooShort {
                min: RESPONSE_COMPLETE_LENGTH,
                actual: buf.len(),
            });
        }
        if buf.len() != RESPONSE_COMPLETE_LENGTH {
            return Err(ProtocolError::UnexpectedResponseLength {
                expected: RESPONSE_COMPLETE_LENGTH,
                actual: buf.len(),
            });
        }

        let mut reader = LeReader::new(buf);
        let magic = reader.read_u32()?;
        if magic != RESPONSE_COMPLETE_MAGIC {
            return Err(ProtocolError::BadResponseCompleteMagic {
                expected: RESPONSE_COMPLETE_MAGIC,
                actual: magic,
            });
        }

        Ok(Self {
            magic,
            sequence: reader.read_u32()?,
            word2: reader.read_u32()?,
            word3: reader.read_u32()?,
        })
    }

    /// Validate that `self.sequence == expected`.
    ///
    /// # Errors
    ///
    /// Returns [`ProtocolError::ResponseSequenceMismatch`] when sequences differ.
    pub const fn validate_sequence(&self, expected: u32) -> Result<(), ProtocolError> {
        if self.sequence != expected {
            return Err(ProtocolError::ResponseSequenceMismatch {
                expected,
                actual: self.sequence,
            });
        }
        Ok(())
    }
}

/// Predicate matching C++ `CommandTransaction::isResponseCompleteResult` header detection
/// (`len == 16 && magic == 0x0A6F_E000`).
#[must_use]
pub fn is_response_complete(buf: &[u8]) -> bool {
    ResponseComplete::parse(buf).is_ok()
}

/// Decoded serial number string (`SerialNumberResponse` in `response.h`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SerialNumberResponse(String);

impl SerialNumberResponse {
    /// Parse a UTF-16LE-strided serial number payload (`SerialNumberResponse`), reading every even
    /// byte up to the first NUL byte or end of buffer.
    ///
    /// # Errors
    ///
    /// Returns [`ProtocolError::InvalidSerialLength`] if `buf.len()` is odd, or
    /// [`ProtocolError::InvalidSerialEncoding`] if the extracted bytes are not valid UTF-8.
    pub fn parse(buf: &[u8]) -> Result<Self, ProtocolError> {
        parse_serial_number(buf).map(Self)
    }

    /// Borrow the decoded serial number string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Consume `self` and return the inner `String`.
    #[must_use]
    pub fn into_string(self) -> String {
        self.0
    }
}

impl fmt::Display for SerialNumberResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Parse a serial number payload (`SerialNumberResponse` in `response.h`).
///
/// Mirrors `SerialNumberResponse(const std::vector<unsigned char> &)` by taking every even byte
/// (`data[0], data[2], ...`) until a `0` byte or end of slice, while rejecting odd-length or
/// non-UTF-8 buffers cleanly.
///
/// # Errors
///
/// Returns [`ProtocolError::InvalidSerialLength`] if `buf.len()` is odd, or
/// [`ProtocolError::InvalidSerialEncoding`] if the extracted bytes are not valid UTF-8.
pub fn parse_serial_number(buf: &[u8]) -> Result<String, ProtocolError> {
    if !buf.len().is_multiple_of(2) {
        return Err(ProtocolError::InvalidSerialLength(buf.len()));
    }
    let (pairs, _) = buf.as_chunks::<2>();
    let mut bytes = Vec::with_capacity(pairs.len());
    for pair in pairs {
        if pair[0] == 0 {
            break;
        }
        bytes.push(pair[0]);
    }
    String::from_utf8(bytes).map_err(|_| ProtocolError::InvalidSerialEncoding)
}

/// One subsystem entry inside `FirmwareVersionResponse` (`FWSubsystemVersion` in `response.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FirmwareSubsystemVersion {
    /// Packed major (upper 16 bits) and minor (lower 16 bits) version word.
    pub maj_min: u32,
    /// Revision number.
    pub revision: u32,
    /// Build number.
    pub build: u32,
    /// Reserved word (`reserved0`).
    pub reserved0: u32,
}

impl FirmwareSubsystemVersion {
    /// Major version component (`maj_min >> 16`).
    #[must_use]
    pub const fn major(&self) -> u16 {
        let bytes = self.maj_min.to_le_bytes();
        u16::from_le_bytes([bytes[2], bytes[3]])
    }

    /// Minor version component (`maj_min & 0xffff`).
    #[must_use]
    pub const fn minor(&self) -> u16 {
        let bytes = self.maj_min.to_le_bytes();
        u16::from_le_bytes([bytes[0], bytes[1]])
    }
}

impl fmt::Display for FirmwareSubsystemVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}.{}.{}.{}",
            self.major(),
            self.minor(),
            self.revision,
            self.build
        )
    }
}

/// Parsed firmware version table (`FirmwareVersionResponse` in `response.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FirmwareVersionResponse {
    versions: [FirmwareSubsystemVersion; FIRMWARE_SUBSYSTEM_MAX_COUNT],
    len: usize,
}

impl FirmwareVersionResponse {
    /// Parse up to 7 [`FirmwareSubsystemVersion`] entries from `buf`, requiring at least 4 entries
    /// (`64` bytes) so the main blob version at index `3` is present.
    ///
    /// # Errors
    ///
    /// Returns [`ProtocolError::PacketTooShort`] if `buf.len() < 64`.
    pub fn parse(buf: &[u8]) -> Result<Self, ProtocolError> {
        if buf.len() < FIRMWARE_VERSION_MIN_RESPONSE_SIZE {
            return Err(ProtocolError::PacketTooShort {
                min: FIRMWARE_VERSION_MIN_RESPONSE_SIZE,
                actual: buf.len(),
            });
        }
        let count = (buf.len() / FIRMWARE_SUBSYSTEM_RECORD_SIZE).min(FIRMWARE_SUBSYSTEM_MAX_COUNT);
        let mut versions = [FirmwareSubsystemVersion::default(); FIRMWARE_SUBSYSTEM_MAX_COUNT];
        let mut reader = LeReader::new(buf);

        for slot in &mut versions[..count] {
            *slot = FirmwareSubsystemVersion {
                maj_min: reader.read_u32()?,
                revision: reader.read_u32()?,
                build: reader.read_u32()?,
                reserved0: reader.read_u32()?,
            };
        }

        Ok(Self {
            versions,
            len: count,
        })
    }

    /// Parsed subsystem records (4 to 7 entries).
    #[must_use]
    pub fn subsystems(&self) -> &[FirmwareSubsystemVersion] {
        &self.versions[..self.len]
    }

    /// Main firmware subsystem record (index `3`, matching `FirmwareVersionResponse::toString()`).
    #[must_use]
    pub const fn main_version(&self) -> &FirmwareSubsystemVersion {
        &self.versions[FIRMWARE_MAIN_SUBSYSTEM_INDEX]
    }

    /// Format the main firmware version string (`"{major}.{minor}.{revision}.{build}"`).
    #[must_use]
    pub fn to_version_string(&self) -> String {
        self.main_version().to_string()
    }
}

impl fmt::Display for FirmwareVersionResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.main_version().fmt(f)
    }
}

/// Parsed 32-bit status response (`Status0x090000Response` in `response.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Status0x090000Response {
    /// Raw little-endian status word.
    pub status: u32,
}

impl Status0x090000Response {
    /// Parse a 4-byte little-endian status word from `buf`.
    ///
    /// # Errors
    ///
    /// Returns [`ProtocolError::PacketTooShort`] if `buf.len() < 4`.
    pub fn parse(buf: &[u8]) -> Result<Self, ProtocolError> {
        parse_status_0x090000(buf).map(|status| Self { status })
    }

    /// Numeric status value matching `Status0x090000Response::toNumber()`.
    #[must_use]
    pub const fn to_number(&self) -> u32 {
        self.status
    }
}

/// Parse a 4-byte little-endian status response (`Status0x090000Response` in `response.h`).
///
/// # Errors
///
/// Returns [`ProtocolError::PacketTooShort`] if `buf.len() < 4`.
pub fn parse_status_0x090000(buf: &[u8]) -> Result<u32, ProtocolError> {
    if buf.len() < STATUS_RESPONSE_SIZE {
        return Err(ProtocolError::PacketTooShort {
            min: STATUS_RESPONSE_SIZE,
            actual: buf.len(),
        });
    }
    LeReader::new(buf).read_u32()
}

/// Parsed RGB camera setting reply (`ColorSettingResponse` in `response.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColorSettingResponse {
    /// Number of status records (`NumStatus`).
    pub num_status: u32,
    /// Overall command list status (`CommandListStatus`).
    pub command_list_status: u32,
    /// Status of the first command (`Status`).
    pub status: u32,
    /// Returned 32-bit value or float bits (`Data`).
    pub data: u32,
}

impl ColorSettingResponse {
    /// Parse a 16-byte `ColorSettingResponse` from `buf`.
    ///
    /// # Errors
    ///
    /// Returns [`ProtocolError::PacketTooShort`] if `buf.len() < 16`.
    pub fn parse(buf: &[u8]) -> Result<Self, ProtocolError> {
        if buf.len() < COLOR_SETTING_RESPONSE_SIZE {
            return Err(ProtocolError::PacketTooShort {
                min: COLOR_SETTING_RESPONSE_SIZE,
                actual: buf.len(),
            });
        }
        let mut reader = LeReader::new(buf);
        Ok(Self {
            num_status: reader.read_u32()?,
            command_list_status: reader.read_u32()?,
            status: reader.read_u32()?,
            data: reader.read_u32()?,
        })
    }

    /// Reinterpret `self.data` bits as `f32`, matching `Freenect2DeviceImpl::getColorSettingFloat`.
    #[must_use]
    pub const fn data_f32(&self) -> f32 {
        f32::from_bits(self.data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn command_encoding_roundtrip_and_negative_cases() -> TestResult {
        let cmd = FirmwareCommand::ColorSetting {
            cmd: ColorSettingCommandType::SetAnalogGain,
            value: 2.5_f32.to_bits(),
        };
        let mut buf = [0_u8; COMMAND_MAX_SIZE];
        let len = cmd.encode(&mut buf)?;
        assert_eq!(len, 36);
        let raw = RawCommand::parse(&buf[..len])?;
        assert_eq!(raw.magic, COMMAND_MAGIC);
        assert_eq!(raw.sequence, 0);
        assert_eq!(raw.max_response_length, 16);
        assert_eq!(raw.command, opcode::RGB_SETTING);
        assert_eq!(raw.param_count, 4);
        assert_eq!(
            raw.params,
            [
                1,
                0,
                ColorSettingCommandType::SetAnalogGain.as_u32(),
                2.5_f32.to_bits()
            ]
        );

        assert!(matches!(
            cmd.encode(&mut [0_u8; 35]),
            Err(ProtocolError::OutputBufferTooSmall {
                required: 36,
                actual: 35
            })
        ));

        let mut bad_magic = buf;
        bad_magic[0] ^= 0xff;
        assert!(matches!(
            RawCommand::parse(&bad_magic),
            Err(ProtocolError::BadCommandMagic { .. })
        ));
        assert!(matches!(
            RawCommand::parse(&buf[..19]),
            Err(ProtocolError::PacketTooShort {
                min: 20,
                actual: 19
            })
        ));
        assert!(matches!(
            RawCommand::parse(&buf[..28]),
            Err(ProtocolError::UnsupportedCommandLength(28))
        ));
        Ok(())
    }

    #[test]
    fn response_complete_validation_and_negative_cases() -> TestResult {
        let mut pkt = [0_u8; RESPONSE_COMPLETE_LENGTH];
        pkt[0..4].copy_from_slice(&RESPONSE_COMPLETE_MAGIC.to_le_bytes());
        pkt[4..8].copy_from_slice(&42_u32.to_le_bytes());
        pkt[8..12].copy_from_slice(&1_u32.to_le_bytes());
        pkt[12..16].copy_from_slice(&2_u32.to_le_bytes());

        assert!(is_response_complete(&pkt));
        let parsed = ResponseComplete::parse(&pkt)?;
        parsed.validate_sequence(42)?;
        assert_eq!(
            parsed.validate_sequence(43),
            Err(ProtocolError::ResponseSequenceMismatch {
                expected: 43,
                actual: 42
            })
        );

        assert!(!is_response_complete(&pkt[..15]));
        assert_eq!(
            ResponseComplete::parse(&pkt[..15]),
            Err(ProtocolError::PacketTooShort {
                min: 16,
                actual: 15
            })
        );
        let long = [0_u8; 20];
        assert_eq!(
            ResponseComplete::parse(&long),
            Err(ProtocolError::UnexpectedResponseLength {
                expected: 16,
                actual: 20
            })
        );

        let mut bad = pkt;
        bad[3] = 0x99;
        assert!(!is_response_complete(&bad));
        assert!(matches!(
            ResponseComplete::parse(&bad),
            Err(ProtocolError::BadResponseCompleteMagic { .. })
        ));
        Ok(())
    }

    #[test]
    fn scalar_and_string_responses_handle_valid_and_malformed_inputs() -> TestResult {
        let utf16 = [b'0', 0, b'5', 0, b'1', 0, b'8', 0, 0, 0, b'X', 0];
        assert_eq!(parse_serial_number(&utf16)?, "0518");
        assert_eq!(parse_serial_number(&[])?, "");
        assert_eq!(
            parse_serial_number(&[b'0', 0, b'5']),
            Err(ProtocolError::InvalidSerialLength(3))
        );
        assert_eq!(
            parse_serial_number(&[0xff, 0, 0, 0]),
            Err(ProtocolError::InvalidSerialEncoding)
        );

        let mut fw_buf = vec![0_u8; 64];
        let rec3 = &mut fw_buf[48..64];
        rec3[0..4].copy_from_slice(&((4_u32 << 16) | 3_u32).to_le_bytes());
        rec3[4..8].copy_from_slice(&3912_u32.to_le_bytes());
        rec3[8..12].copy_from_slice(&0_u32.to_le_bytes());
        let fw = FirmwareVersionResponse::parse(&fw_buf)?;
        assert_eq!(fw.to_version_string(), "4.3.3912.0");
        assert_eq!(
            FirmwareVersionResponse::parse(&fw_buf[..63]),
            Err(ProtocolError::PacketTooShort {
                min: 64,
                actual: 63
            })
        );

        assert_eq!(parse_status_0x090000(&[1, 0, 0, 0])?, 1);
        assert_eq!(
            parse_status_0x090000(&[1, 0, 0]),
            Err(ProtocolError::PacketTooShort { min: 4, actual: 3 })
        );

        let mut cs_buf = [0_u8; 16];
        cs_buf[12..16].copy_from_slice(&(-1.25_f32).to_bits().to_le_bytes());
        let cs = ColorSettingResponse::parse(&cs_buf)?;
        assert_eq!(cs.data_f32().to_bits(), (-1.25_f32).to_bits());
        assert_eq!(
            ColorSettingResponse::parse(&cs_buf[..15]),
            Err(ProtocolError::PacketTooShort {
                min: 16,
                actual: 15
            })
        );
        Ok(())
    }
}
