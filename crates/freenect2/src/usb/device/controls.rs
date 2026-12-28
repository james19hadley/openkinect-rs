use std::sync::PoisonError;

use crate::calibration::P0Tables;
use crate::error::Freenect2Error;
use crate::rgb::RgbOutputFormat;
use crate::tof_cpu::{CpuDepthPacketProcessor, DepthProcessorConfig, DepthProcessorParams};
use crate::tof_kde::{KdeDepthPacketProcessor, KdeParams};
#[cfg(feature = "wgpu")]
use crate::tof_wgpu::WgpuDepthPacketProcessor;
#[cfg(feature = "wgpu")]
use crate::types::DEPTH_PIXELS;
use crate::types::{ColorCameraParams, ColorSettingCommandType, IrCameraParams, LedSettings};

#[cfg(feature = "wgpu")]
use super::WgpuDepthOutputMode;
use super::processors::{ActiveDepthProcessor, ColorCallbackKind, DepthCallbackKind};
use super::streams::Freenect2Device;
use super::{
    ColorFrame, ColorFrameSwap, DepthFrame, DepthFrameSwap, DepthProcessorBackend, DeviceState,
    PacketDropPolicy,
};

impl Freenect2Device {
    /// IR camera intrinsic & distortion parameters (populated after [`Self::start`]).
    #[must_use]
    pub const fn ir_camera_params(&self) -> Option<IrCameraParams> {
        self.controller.ir_camera_params()
    }

    /// Color camera intrinsic & depth-to-color mapping parameters (populated after [`Self::start`]).
    #[must_use]
    pub const fn color_camera_params(&self) -> Option<ColorCameraParams> {
        self.controller.color_camera_params()
    }

    /// Vertically-flipped `P0` phase-offset tables read from the device (populated after [`Self::start`]).
    #[must_use]
    pub const fn p0_tables(&self) -> Option<&P0Tables> {
        self.p0_tables.as_ref()
    }

    /// Override IR camera calibration parameters and update the depth processor `X`/`Z` tables.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidIrCameraParams`] if parameters are non-finite or zero.
    pub fn set_ir_camera_params(&mut self, params: IrCameraParams) -> Result<(), Freenect2Error> {
        let color_params = self.controller.color_camera_params();
        let mut guard = self
            .depth_proc
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let _ = guard.processor.load_ir_camera_params(params)?;
        #[cfg(feature = "wgpu")]
        {
            guard.wgpu_reg = None;
            if let Some(color) = color_params {
                guard.ensure_wgpu_registration(params, color)?;
            }
        }
        #[cfg(not(feature = "wgpu"))]
        let _ = color_params;
        drop(guard);
        self.controller.set_ir_camera_params(params);
        Ok(())
    }

    /// Override color camera calibration parameters.
    pub fn set_color_camera_params(&mut self, params: ColorCameraParams) {
        self.controller.set_color_camera_params(params);
        #[cfg(feature = "wgpu")]
        {
            let ir_params = self.controller.ir_camera_params();
            let mut guard = self
                .depth_proc
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            guard.wgpu_reg = None;
            if let Some(ir) = ir_params {
                let _ = guard.ensure_wgpu_registration(ir, params);
            }
        }
    }

    /// Returns `true` when IR output readback is enabled for the depth processor (default `true`).
    #[must_use]
    pub fn depth_ir_enabled(&self) -> bool {
        let guard = self
            .depth_proc
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.ir_enabled
    }

    /// Enable or disable IR output readback on the depth processor (default `true`).
    ///
    /// When `false` on the `wgpu` backend, skips the `868 KiB` per-frame IR staging copy and
    /// `PCIe` readback.
    pub fn set_depth_ir_enabled(&mut self, enabled: bool) {
        let mut guard = self
            .depth_proc
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.ir_enabled = enabled;
    }

    /// Active `wgpu` fused depth/registration output mode (default [`WgpuDepthOutputMode::Raw`]).
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn wgpu_depth_output_mode(&self) -> WgpuDepthOutputMode {
        let guard = self
            .depth_proc
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.wgpu_output_mode
    }

    /// Select the fused `wgpu` depth/registration output mode (`Raw`, `Undistort`, or
    /// `UndistortAndColorDepthMap`).
    ///
    /// When calibration is already loaded (after [`Self::start`] / [`Self::start_streams`]),
    /// initializes or reuses the shared-device [`crate::WgpuRegistration`] immediately with zero
    /// `8.29 MiB` RGB `PCIe` uploads; switching between `Undistort` and
    /// `UndistortAndColorDepthMap` while streaming is lock-fast and zero-allocation.
    ///
    /// # Errors
    ///
    /// Returns calibration or GPU shader/pipeline errors if initializing [`crate::WgpuRegistration`]
    /// fails.
    #[cfg(feature = "wgpu")]
    pub fn set_wgpu_depth_output_mode(
        &mut self,
        mode: WgpuDepthOutputMode,
    ) -> Result<(), Freenect2Error> {
        let ir_params = self.controller.ir_camera_params();
        let color_params = self.controller.color_camera_params();
        let mut guard = self
            .depth_proc
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.wgpu_output_mode = mode;
        if mode == WgpuDepthOutputMode::UndistortAndColorDepthMap
            && guard.cdm_buf.len() != DEPTH_PIXELS
        {
            guard.cdm_buf.resize(DEPTH_PIXELS, -1);
        }
        if let Some((ir, color)) = ir_params.zip(color_params) {
            guard.ensure_wgpu_registration(ir, color)?;
        }
        Ok(())
    }

    /// Current depth `ToF` clipping range and filter configuration.
    #[must_use]
    pub fn depth_configuration(&self) -> DepthProcessorConfig {
        let guard = self
            .depth_proc
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.processor.configuration()
    }

    /// Update depth `ToF` clipping range and filter configuration (`setConfiguration`).
    pub fn set_depth_configuration(&mut self, config: DepthProcessorConfig) {
        let mut guard = self
            .depth_proc
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.processor.set_configuration(config);
    }

    /// Update low-level depth `ToF` algorithm parameters (`DepthPacketProcessor::Parameters`).
    pub fn set_depth_parameters(&mut self, params: DepthProcessorParams) {
        let mut guard = self
            .depth_proc
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.processor.set_parameters(params);
    }

    /// Enable or disable strict conformance checks for RGB JPEG decoding.
    pub fn set_rgb_strict_mode(&mut self, strict_mode: bool) {
        let mut guard = self.rgb_proc.lock().unwrap_or_else(PoisonError::into_inner);
        guard.processor.set_strict_mode(strict_mode);
    }

    /// Active RGB output pixel format ([`RgbOutputFormat::Bgrx`] or [`RgbOutputFormat::Rgba`]).
    #[must_use]
    pub fn rgb_output_format(&self) -> RgbOutputFormat {
        let guard = self.rgb_proc.lock().unwrap_or_else(PoisonError::into_inner);
        guard.processor.output_format()
    }

    /// Select the RGB decoded pixel format ([`RgbOutputFormat::Bgrx`] default, or
    /// [`RgbOutputFormat::Rgba`] to skip the `8.29 MiB` `RGBA -> BGRA` swizzle pass on the
    /// pure-Rust `zune-jpeg` path).
    pub fn set_rgb_output_format(&mut self, format: RgbOutputFormat) {
        let mut guard = self.rgb_proc.lock().unwrap_or_else(PoisonError::into_inner);
        guard.processor.set_output_format(format);
    }

    /// Current USB-to-worker frame handoff backpressure policy.
    #[must_use]
    pub fn packet_drop_policy(&self) -> PacketDropPolicy {
        self.depth_handoff.drop_policy()
    }

    /// Configure USB-to-worker frame handoff backpressure policy for both depth and RGB streams.
    ///
    /// Defaults to [`PacketDropPolicy::OverwriteLatest`].
    pub fn set_packet_drop_policy(&mut self, policy: PacketDropPolicy) {
        self.depth_handoff.set_drop_policy(policy);
        self.rgb_handoff.set_drop_policy(policy);
    }

    /// Select the `ToF` depth backend (`Cpu` or `--features wgpu` GPU compute) before calling
    /// [`Self::start`] / [`Self::start_streams`].
    ///
    /// Preserves current [`DepthProcessorConfig`], [`DepthProcessorParams`], and any loaded
    /// calibration tables.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidDeviceState`] if already streaming, or GPU adapter/device
    /// errors when initializing `Wgpu`.
    pub fn set_depth_backend(
        &mut self,
        backend: DepthProcessorBackend,
    ) -> Result<(), Freenect2Error> {
        if self.controller.state() == DeviceState::Streaming {
            return Err(Freenect2Error::InvalidDeviceState {
                expected: DeviceState::Open.as_str(),
                actual: DeviceState::Streaming.as_str(),
            });
        }
        let ir_override = self.controller.ir_camera_params();
        let color_override = self.controller.color_camera_params();
        let mut guard = self
            .depth_proc
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let cfg = guard.processor.configuration();
        let params = guard.processor.parameters();
        let mut next = match backend {
            DepthProcessorBackend::Cpu => {
                let mut proc = CpuDepthPacketProcessor::uninitialized();
                proc.set_configuration(cfg);
                proc.set_parameters(params);
                ActiveDepthProcessor::Cpu(Box::new(proc))
            }
            DepthProcessorBackend::Kde => {
                let mut proc = KdeDepthPacketProcessor::uninitialized();
                proc.set_configuration(cfg);
                proc.set_parameters(params);
                ActiveDepthProcessor::Kde(Box::new(proc))
            }
            #[cfg(feature = "wgpu")]
            DepthProcessorBackend::Wgpu(options) => {
                let mut proc = WgpuDepthPacketProcessor::uninitialized_with_options(options)?;
                proc.set_configuration(cfg);
                proc.set_parameters(params);
                ActiveDepthProcessor::Wgpu(Box::new(proc))
            }
        };
        if let Some(ir_params) = ir_override {
            let _ = next.load_ir_camera_params(ir_params)?;
        }
        if let Some(p0) = self.p0_tables.as_ref() {
            next.load_p0_tables(p0);
        }
        guard.processor = next;
        #[cfg(feature = "wgpu")]
        {
            guard.wgpu_reg = None;
            if let Some((ir, color)) = ir_override.zip(color_override) {
                guard.ensure_wgpu_registration(ir, color)?;
            }
        }
        #[cfg(not(feature = "wgpu"))]
        let _ = color_override;
        Ok(())
    }

    /// Update [`KdeParams`] when [`DepthProcessorBackend::Kde`] is active.
    pub fn set_depth_kde_parameters(&mut self, kde_params: KdeParams) {
        let mut guard = self
            .depth_proc
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let ActiveDepthProcessor::Kde(ref mut proc) = guard.processor {
            proc.set_kde_parameters(kde_params);
        }
    }

    /// Register callback invoked on the async depth worker thread for each decoded `512x424`
    /// IR/depth frame.
    ///
    /// Zero per-frame heap allocations occur inside the streaming pipeline before invoking `cb`.
    pub fn set_depth_callback(&mut self, cb: impl FnMut(DepthFrame<'_>) + Send + 'static) {
        {
            let mut guard = self
                .depth_proc
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            guard.callback = Some(DepthCallbackKind::Borrow(Box::new(cb)));
        }
        self.depth_handoff.set_has_callback(true);
    }

    /// Register zero-copy buffer-swap callback invoked on the async depth worker thread for
    /// each decoded `512x424` IR/depth frame.
    ///
    /// Callbacks can `std::mem::swap` owned `Vec<f32>` buffers of length `DEPTH_PIXELS` in
    /// `O(1)` without copying `1.74 MiB` per frame.
    pub fn set_depth_swap_callback(&mut self, cb: impl FnMut(DepthFrameSwap<'_>) + Send + 'static) {
        {
            let mut guard = self
                .depth_proc
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            guard.callback = Some(DepthCallbackKind::Swap(Box::new(cb)));
        }
        self.depth_handoff.set_has_callback(true);
    }

    /// Remove any registered depth frame callback.
    pub fn clear_depth_callback(&mut self) {
        self.depth_handoff.set_has_callback(false);
        let mut guard = self
            .depth_proc
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.callback = None;
    }

    /// Register callback invoked on the async RGB worker thread for each decoded `1920x1080`
    /// `BGRX` frame.
    ///
    /// Zero `8.29 MiB` frame-buffer allocations occur inside the streaming pipeline.
    pub fn set_color_callback(&mut self, cb: impl FnMut(ColorFrame<'_>) + Send + 'static) {
        {
            let mut guard = self.rgb_proc.lock().unwrap_or_else(PoisonError::into_inner);
            guard.callback = Some(ColorCallbackKind::Borrow(Box::new(cb)));
        }
        self.rgb_handoff.set_has_callback(true);
    }

    /// Register zero-copy buffer-swap callback invoked on the async RGB worker thread for each
    /// decoded `1920x1080` color frame.
    ///
    /// Callbacks can `std::mem::swap` an owned `Vec<u8>` buffer of length `COLOR_FRAME_BYTES`
    /// in `O(1)` without copying `8.29 MiB` per frame.
    pub fn set_color_swap_callback(&mut self, cb: impl FnMut(ColorFrameSwap<'_>) + Send + 'static) {
        {
            let mut guard = self.rgb_proc.lock().unwrap_or_else(PoisonError::into_inner);
            guard.callback = Some(ColorCallbackKind::Swap(Box::new(cb)));
        }
        self.rgb_handoff.set_has_callback(true);
    }

    /// Remove any registered color frame callback.
    pub fn clear_color_callback(&mut self) {
        self.rgb_handoff.set_has_callback(false);
        let mut guard = self.rgb_proc.lock().unwrap_or_else(PoisonError::into_inner);
        guard.callback = None;
    }

    /// Configure fully-automatic color exposure (`setColorAutoExposure`).
    ///
    /// # Errors
    ///
    /// Propagates USB or protocol errors.
    pub fn set_color_auto_exposure(
        &mut self,
        exposure_compensation: f32,
    ) -> Result<(), Freenect2Error> {
        self.controller
            .set_color_auto_exposure(exposure_compensation)
    }

    /// Configure flicker-free semi-auto color exposure (`setColorSemiAutoExposure`).
    ///
    /// # Errors
    ///
    /// Propagates USB or protocol errors.
    pub fn set_color_semi_auto_exposure(
        &mut self,
        pseudo_exposure_time_ms: f32,
    ) -> Result<(), Freenect2Error> {
        self.controller
            .set_color_semi_auto_exposure(pseudo_exposure_time_ms)
    }

    /// Configure manual color exposure time and analog gain (`setColorManualExposure`).
    ///
    /// # Errors
    ///
    /// Propagates USB or protocol errors.
    pub fn set_color_manual_exposure(
        &mut self,
        integration_time_ms: f32,
        analog_gain: f32,
    ) -> Result<(), Freenect2Error> {
        self.controller
            .set_color_manual_exposure(integration_time_ms, analog_gain)
    }

    /// Send an integer-valued color camera setting (`setColorSetting`).
    ///
    /// # Errors
    ///
    /// Propagates USB or protocol errors.
    pub fn set_color_setting_u32(
        &mut self,
        cmd: ColorSettingCommandType,
        value: u32,
    ) -> Result<(), Freenect2Error> {
        self.controller.set_color_setting_u32(cmd, value)
    }

    /// Send a floating-point color camera setting (`setColorSetting`).
    ///
    /// # Errors
    ///
    /// Propagates USB or protocol errors.
    pub fn set_color_setting_f32(
        &mut self,
        cmd: ColorSettingCommandType,
        value: f32,
    ) -> Result<(), Freenect2Error> {
        self.controller.set_color_setting_f32(cmd, value)
    }

    /// Query an integer-valued color camera setting (`getColorSetting`).
    ///
    /// # Errors
    ///
    /// Propagates USB or protocol errors.
    pub fn get_color_setting(
        &mut self,
        cmd: ColorSettingCommandType,
    ) -> Result<u32, Freenect2Error> {
        self.controller.get_color_setting(cmd)
    }

    /// Query a floating-point color camera setting (`getColorSettingFloat`).
    ///
    /// # Errors
    ///
    /// Propagates USB or protocol errors.
    pub fn get_color_setting_float(
        &mut self,
        cmd: ColorSettingCommandType,
    ) -> Result<f32, Freenect2Error> {
        self.controller.get_color_setting_float(cmd)
    }

    /// Set Kinect v2 indicator LED mode and levels (`setLedStatus`).
    ///
    /// # Errors
    ///
    /// Propagates USB or protocol errors.
    pub fn set_led_status(&mut self, led: LedSettings) -> Result<(), Freenect2Error> {
        self.controller.set_led_status(led)
    }
}
