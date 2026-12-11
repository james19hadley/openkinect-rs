#![forbid(unsafe_code)]

use crate::error::ProtocolError;

/// USB Vendor ID for Microsoft Kinect v2 devices (`Freenect2Device::VendorId`).
pub const VID_MICROSOFT: u16 = 0x045E;

/// USB Product ID for retail Kinect v2 (`Freenect2Device::ProductId`).
pub const PID_KINECT2: u16 = 0x02D8;

/// USB Product ID for Kinect v2 developer preview hardware (`Freenect2Device::ProductIdPreview`).
pub const PID_KINECT2_PREVIEW: u16 = 0x02C4;

/// Native Kinect v2 IR/depth frame width in pixels.
pub const DEPTH_WIDTH: usize = 512;

/// Native Kinect v2 IR/depth frame height in pixels.
pub const DEPTH_HEIGHT: usize = 424;

/// Total pixel count of a native `512x424` IR/depth frame (`DepthPacketProcessor::TABLE_SIZE`).
pub const DEPTH_PIXELS: usize = DEPTH_WIDTH * DEPTH_HEIGHT;

/// Native Kinect v2 color camera width in pixels.
pub const COLOR_WIDTH: usize = 1920;

/// Native Kinect v2 color camera height in pixels.
pub const COLOR_HEIGHT: usize = 1080;

/// Total pixel count of a native `1920x1080` color frame.
pub const COLOR_PIXELS: usize = COLOR_WIDTH * COLOR_HEIGHT;

/// Number of bytes per pixel in decoded Kinect v2 `BGRX` color frames.
pub const COLOR_BGRX_BYTES_PER_PIXEL: usize = 4;

/// Total byte count of a decoded `1920x1080` `BGRX` color frame (`8_294_400`).
pub const COLOR_FRAME_BYTES: usize = COLOR_PIXELS * COLOR_BGRX_BYTES_PER_PIXEL;

/// Column count of the auxiliary tables inside `RgbCameraParamsResponse`.
pub const RGB_COEFF_TABLE_COLS: usize = 28;

/// Row count of the auxiliary tables inside `RgbCameraParamsResponse`.
pub const RGB_COEFF_TABLE_ROWS: usize = 23;

/// Element count of `RgbCameraParamsResponse::table1` (`28 * 23 * 4`).
pub const RGB_COEFF_TABLE1_LEN: usize = RGB_COEFF_TABLE_COLS * RGB_COEFF_TABLE_ROWS * 4;

/// Element count of `RgbCameraParamsResponse::table2` (`28 * 23`).
pub const RGB_COEFF_TABLE2_LEN: usize = RGB_COEFF_TABLE_COLS * RGB_COEFF_TABLE_ROWS;

/// IR camera intrinsic calibration parameters (`Freenect2Device::IrCameraParams`).
///
/// Factory preset values are stored in the device and parsed from `DepthCameraParamsResponse`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct IrCameraParams {
    /// Focal length X (pixels).
    pub fx: f32,
    /// Focal length Y (pixels).
    pub fy: f32,
    /// Principal point X (pixels).
    pub cx: f32,
    /// Principal point Y (pixels).
    pub cy: f32,
    /// Radial distortion coefficient, 1st-order.
    pub k1: f32,
    /// Radial distortion coefficient, 2nd-order.
    pub k2: f32,
    /// Radial distortion coefficient, 3rd-order.
    pub k3: f32,
    /// Tangential distortion coefficient `p1`.
    pub p1: f32,
    /// Tangential distortion coefficient `p2`.
    pub p2: f32,
}

/// Color camera intrinsic and depth-to-color mapping parameters (`Freenect2Device::ColorCameraParams`).
///
/// Factory preset values are stored in the device and parsed from `RgbCameraParamsResponse`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ColorCameraParams {
    /// Focal length X (pixels).
    pub fx: f32,
    /// Focal length Y (pixels).
    pub fy: f32,
    /// Principal point X (pixels).
    pub cx: f32,
    /// Principal point Y (pixels).
    pub cy: f32,
    /// Depth shift offset `shift_d`.
    pub shift_d: f32,
    /// Depth shift scale `shift_m`.
    pub shift_m: f32,
    /// Polynomial X term `x^3`.
    pub mx_x3y0: f32,
    /// Polynomial X term `y^3`.
    pub mx_x0y3: f32,
    /// Polynomial X term `x^2 * y`.
    pub mx_x2y1: f32,
    /// Polynomial X term `y^2 * x`.
    pub mx_x1y2: f32,
    /// Polynomial X term `x^2`.
    pub mx_x2y0: f32,
    /// Polynomial X term `y^2`.
    pub mx_x0y2: f32,
    /// Polynomial X term `x * y`.
    pub mx_x1y1: f32,
    /// Polynomial X term `x`.
    pub mx_x1y0: f32,
    /// Polynomial X term `y`.
    pub mx_x0y1: f32,
    /// Polynomial X constant term `1`.
    pub mx_x0y0: f32,
    /// Polynomial Y term `x^3`.
    pub my_x3y0: f32,
    /// Polynomial Y term `y^3`.
    pub my_x0y3: f32,
    /// Polynomial Y term `x^2 * y`.
    pub my_x2y1: f32,
    /// Polynomial Y term `y^2 * x`.
    pub my_x1y2: f32,
    /// Polynomial Y term `x^2`.
    pub my_x2y0: f32,
    /// Polynomial Y term `y^2`.
    pub my_x0y2: f32,
    /// Polynomial Y term `x * y`.
    pub my_x1y1: f32,
    /// Polynomial Y term `x`.
    pub my_x1y0: f32,
    /// Polynomial Y term `y`.
    pub my_x0y1: f32,
    /// Polynomial Y constant term `1`.
    pub my_x0y0: f32,
}

/// Settings for a Kinect v2 indicator LED (`LedSettings` / `_PETRA_LED_STATE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LedSettings {
    /// LED index (`[0, 1]`).
    pub led_id: u16,
    /// Mode: `0` = constant, `1` = blink between `start_level` and `stop_level` every `interval_in_ms`.
    pub mode: u16,
    /// Start intensity (`[0, 1000]`).
    pub start_level: u16,
    /// Stop intensity (`[0, 1000]`).
    pub stop_level: u16,
    /// Blink interval in milliseconds when `mode == 1`.
    pub interval_in_ms: u32,
    /// Reserved field (`0`).
    pub reserved: u32,
}

/// Color camera stream setting commands (`ColorSettingCommandType` in `color_settings.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ColorSettingCommandType {
    /// Set exposure mode (`0` = fully auto, `3` = semi-auto, `4` = manual).
    SetExposureMode = 0,
    /// Set integration time in ms (float payload).
    SetIntegrationTime = 1,
    /// Query integration time in ms (float reply).
    GetIntegrationTime = 2,
    /// Set white-balance mode.
    SetWhiteBalanceMode = 10,
    /// Set red channel gain.
    SetRedChannelGain = 11,
    /// Set green channel gain.
    SetGreenChannelGain = 12,
    /// Set blue channel gain.
    SetBlueChannelGain = 13,
    /// Get red channel gain.
    GetRedChannelGain = 14,
    /// Get green channel gain.
    GetGreenChannelGain = 15,
    /// Get blue channel gain.
    GetBlueChannelGain = 16,
    /// Set pseudo exposure time in ms (float payload).
    SetExposureTimeMs = 17,
    /// Get pseudo exposure time in ms (float reply).
    GetExposureTimeMs = 18,
    /// Set digital gain.
    SetDigitalGain = 19,
    /// Get digital gain.
    GetDigitalGain = 20,
    /// Set analog gain (float payload).
    SetAnalogGain = 21,
    /// Get analog gain (float reply).
    GetAnalogGain = 22,
    /// Set exposure compensation in `[-2.0, 2.0]` (float payload).
    SetExposureCompensation = 23,
    /// Get exposure compensation (float reply).
    GetExposureCompensation = 24,
    /// Set auto color sensitivity / ACS mode.
    SetAcs = 25,
    /// Get ACS mode.
    GetAcs = 26,
    /// Set exposure metering mode.
    SetExposureMeteringMode = 27,
    /// Set exposure metering zones.
    SetExposureMeteringZones = 28,
    /// Set exposure metering zone 0 weight.
    SetExposureMeteringZone0Weight = 29,
    /// Set exposure metering zone 1 weight.
    SetExposureMeteringZone1Weight = 30,
    /// Set exposure metering zone 2 weight.
    SetExposureMeteringZone2Weight = 31,
    /// Set exposure metering zone 3 weight.
    SetExposureMeteringZone3Weight = 32,
    /// Set exposure metering zone 4 weight.
    SetExposureMeteringZone4Weight = 33,
    /// Set exposure metering zone 5 weight.
    SetExposureMeteringZone5Weight = 34,
    /// Set exposure metering zone 6 weight.
    SetExposureMeteringZone6Weight = 35,
    /// Set exposure metering zone 7 weight.
    SetExposureMeteringZone7Weight = 36,
    /// Set exposure metering zone 8 weight.
    SetExposureMeteringZone8Weight = 37,
    /// Set exposure metering zone 9 weight.
    SetExposureMeteringZone9Weight = 38,
    /// Set exposure metering zone 10 weight.
    SetExposureMeteringZone10Weight = 39,
    /// Set exposure metering zone 11 weight.
    SetExposureMeteringZone11Weight = 40,
    /// Set exposure metering zone 12 weight.
    SetExposureMeteringZone12Weight = 41,
    /// Set exposure metering zone 13 weight.
    SetExposureMeteringZone13Weight = 42,
    /// Set exposure metering zone 14 weight.
    SetExposureMeteringZone14Weight = 43,
    /// Set exposure metering zone 15 weight.
    SetExposureMeteringZone15Weight = 44,
    /// Set exposure metering zone 16 weight.
    SetExposureMeteringZone16Weight = 45,
    /// Set exposure metering zone 17 weight.
    SetExposureMeteringZone17Weight = 46,
    /// Set exposure metering zone 18 weight.
    SetExposureMeteringZone18Weight = 47,
    /// Set exposure metering zone 19 weight.
    SetExposureMeteringZone19Weight = 48,
    /// Set exposure metering zone 20 weight.
    SetExposureMeteringZone20Weight = 49,
    /// Set exposure metering zone 21 weight.
    SetExposureMeteringZone21Weight = 50,
    /// Set exposure metering zone 22 weight.
    SetExposureMeteringZone22Weight = 51,
    /// Set exposure metering zone 23 weight.
    SetExposureMeteringZone23Weight = 52,
    /// Set exposure metering zone 24 weight.
    SetExposureMeteringZone24Weight = 53,
    /// Set exposure metering zone 25 weight.
    SetExposureMeteringZone25Weight = 54,
    /// Set exposure metering zone 26 weight.
    SetExposureMeteringZone26Weight = 55,
    /// Set exposure metering zone 27 weight.
    SetExposureMeteringZone27Weight = 56,
    /// Set exposure metering zone 28 weight.
    SetExposureMeteringZone28Weight = 57,
    /// Set exposure metering zone 29 weight.
    SetExposureMeteringZone29Weight = 58,
    /// Set exposure metering zone 30 weight.
    SetExposureMeteringZone30Weight = 59,
    /// Set exposure metering zone 31 weight.
    SetExposureMeteringZone31Weight = 60,
    /// Set exposure metering zone 32 weight.
    SetExposureMeteringZone32Weight = 61,
    /// Set exposure metering zone 33 weight.
    SetExposureMeteringZone33Weight = 62,
    /// Set exposure metering zone 34 weight.
    SetExposureMeteringZone34Weight = 63,
    /// Set exposure metering zone 35 weight.
    SetExposureMeteringZone35Weight = 64,
    /// Set exposure metering zone 36 weight.
    SetExposureMeteringZone36Weight = 65,
    /// Set exposure metering zone 37 weight.
    SetExposureMeteringZone37Weight = 66,
    /// Set exposure metering zone 38 weight.
    SetExposureMeteringZone38Weight = 67,
    /// Set exposure metering zone 39 weight.
    SetExposureMeteringZone39Weight = 68,
    /// Set exposure metering zone 40 weight.
    SetExposureMeteringZone40Weight = 69,
    /// Set exposure metering zone 41 weight.
    SetExposureMeteringZone41Weight = 70,
    /// Set exposure metering zone 42 weight.
    SetExposureMeteringZone42Weight = 71,
    /// Set exposure metering zone 43 weight.
    SetExposureMeteringZone43Weight = 72,
    /// Set exposure metering zone 44 weight.
    SetExposureMeteringZone44Weight = 73,
    /// Set exposure metering zone 45 weight.
    SetExposureMeteringZone45Weight = 74,
    /// Set exposure metering zone 46 weight.
    SetExposureMeteringZone46Weight = 75,
    /// Set exposure metering zone 47 weight.
    SetExposureMeteringZone47Weight = 76,
    /// Set maximum analog gain cap.
    SetMaxAnalogGainCap = 77,
    /// Set maximum digital gain cap.
    SetMaxDigitalGainCap = 78,
    /// Set flicker-free mains frequency.
    SetFlickerFreeFrequency = 79,
    /// Get current exposure mode.
    GetExposureMode = 80,
    /// Get current white-balance mode.
    GetWhiteBalanceMode = 81,
    /// Set color frame rate.
    SetFrameRate = 82,
    /// Get color frame rate.
    GetFrameRate = 83,
}

impl ColorSettingCommandType {
    /// Numeric wire representation matching `ColorSettingCommandType`.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

const EXPOSURE_METERING_ZONES: [ColorSettingCommandType; 48] = [
    ColorSettingCommandType::SetExposureMeteringZone0Weight,
    ColorSettingCommandType::SetExposureMeteringZone1Weight,
    ColorSettingCommandType::SetExposureMeteringZone2Weight,
    ColorSettingCommandType::SetExposureMeteringZone3Weight,
    ColorSettingCommandType::SetExposureMeteringZone4Weight,
    ColorSettingCommandType::SetExposureMeteringZone5Weight,
    ColorSettingCommandType::SetExposureMeteringZone6Weight,
    ColorSettingCommandType::SetExposureMeteringZone7Weight,
    ColorSettingCommandType::SetExposureMeteringZone8Weight,
    ColorSettingCommandType::SetExposureMeteringZone9Weight,
    ColorSettingCommandType::SetExposureMeteringZone10Weight,
    ColorSettingCommandType::SetExposureMeteringZone11Weight,
    ColorSettingCommandType::SetExposureMeteringZone12Weight,
    ColorSettingCommandType::SetExposureMeteringZone13Weight,
    ColorSettingCommandType::SetExposureMeteringZone14Weight,
    ColorSettingCommandType::SetExposureMeteringZone15Weight,
    ColorSettingCommandType::SetExposureMeteringZone16Weight,
    ColorSettingCommandType::SetExposureMeteringZone17Weight,
    ColorSettingCommandType::SetExposureMeteringZone18Weight,
    ColorSettingCommandType::SetExposureMeteringZone19Weight,
    ColorSettingCommandType::SetExposureMeteringZone20Weight,
    ColorSettingCommandType::SetExposureMeteringZone21Weight,
    ColorSettingCommandType::SetExposureMeteringZone22Weight,
    ColorSettingCommandType::SetExposureMeteringZone23Weight,
    ColorSettingCommandType::SetExposureMeteringZone24Weight,
    ColorSettingCommandType::SetExposureMeteringZone25Weight,
    ColorSettingCommandType::SetExposureMeteringZone26Weight,
    ColorSettingCommandType::SetExposureMeteringZone27Weight,
    ColorSettingCommandType::SetExposureMeteringZone28Weight,
    ColorSettingCommandType::SetExposureMeteringZone29Weight,
    ColorSettingCommandType::SetExposureMeteringZone30Weight,
    ColorSettingCommandType::SetExposureMeteringZone31Weight,
    ColorSettingCommandType::SetExposureMeteringZone32Weight,
    ColorSettingCommandType::SetExposureMeteringZone33Weight,
    ColorSettingCommandType::SetExposureMeteringZone34Weight,
    ColorSettingCommandType::SetExposureMeteringZone35Weight,
    ColorSettingCommandType::SetExposureMeteringZone36Weight,
    ColorSettingCommandType::SetExposureMeteringZone37Weight,
    ColorSettingCommandType::SetExposureMeteringZone38Weight,
    ColorSettingCommandType::SetExposureMeteringZone39Weight,
    ColorSettingCommandType::SetExposureMeteringZone40Weight,
    ColorSettingCommandType::SetExposureMeteringZone41Weight,
    ColorSettingCommandType::SetExposureMeteringZone42Weight,
    ColorSettingCommandType::SetExposureMeteringZone43Weight,
    ColorSettingCommandType::SetExposureMeteringZone44Weight,
    ColorSettingCommandType::SetExposureMeteringZone45Weight,
    ColorSettingCommandType::SetExposureMeteringZone46Weight,
    ColorSettingCommandType::SetExposureMeteringZone47Weight,
];

impl TryFrom<u32> for ColorSettingCommandType {
    type Error = ProtocolError;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        if let Some(zone) = value
            .checked_sub(29)
            .and_then(|idx| EXPOSURE_METERING_ZONES.get(idx as usize))
        {
            return Ok(*zone);
        }

        match value {
            0 => Ok(Self::SetExposureMode),
            1 => Ok(Self::SetIntegrationTime),
            2 => Ok(Self::GetIntegrationTime),
            10 => Ok(Self::SetWhiteBalanceMode),
            11 => Ok(Self::SetRedChannelGain),
            12 => Ok(Self::SetGreenChannelGain),
            13 => Ok(Self::SetBlueChannelGain),
            14 => Ok(Self::GetRedChannelGain),
            15 => Ok(Self::GetGreenChannelGain),
            16 => Ok(Self::GetBlueChannelGain),
            17 => Ok(Self::SetExposureTimeMs),
            18 => Ok(Self::GetExposureTimeMs),
            19 => Ok(Self::SetDigitalGain),
            20 => Ok(Self::GetDigitalGain),
            21 => Ok(Self::SetAnalogGain),
            22 => Ok(Self::GetAnalogGain),
            23 => Ok(Self::SetExposureCompensation),
            24 => Ok(Self::GetExposureCompensation),
            25 => Ok(Self::SetAcs),
            26 => Ok(Self::GetAcs),
            27 => Ok(Self::SetExposureMeteringMode),
            28 => Ok(Self::SetExposureMeteringZones),
            77 => Ok(Self::SetMaxAnalogGainCap),
            78 => Ok(Self::SetMaxDigitalGainCap),
            79 => Ok(Self::SetFlickerFreeFrequency),
            80 => Ok(Self::GetExposureMode),
            81 => Ok(Self::GetWhiteBalanceMode),
            82 => Ok(Self::SetFrameRate),
            83 => Ok(Self::GetFrameRate),
            other => Err(ProtocolError::UnknownColorSettingCommand(other)),
        }
    }
}
