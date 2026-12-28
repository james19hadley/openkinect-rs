use crate::calibration::P0Tables;
use crate::error::Freenect2Error;
#[cfg(feature = "wgpu")]
use crate::registration_wgpu::WgpuRegistration;
use crate::rgb::RgbPacketProcessor;
use crate::tof_cpu::{CpuDepthPacketProcessor, DepthProcessorConfig, DepthProcessorParams};
use crate::tof_kde::KdeDepthPacketProcessor;
#[cfg(feature = "wgpu")]
use crate::tof_wgpu::WgpuDepthPacketProcessor;
#[cfg(feature = "wgpu")]
use crate::types::ColorCameraParams;
use crate::types::{DEPTH_PIXELS, IrCameraParams};

#[cfg(feature = "wgpu")]
use super::WgpuDepthOutputMode;
use super::handoff::RgbPacketMeta;
use super::{ColorFrame, ColorFrameSwap, DepthFrame, DepthFrameSwap};

pub(super) type DepthCallback = Box<dyn FnMut(DepthFrame<'_>) + Send>;
pub(super) type DepthSwapCallback = Box<dyn FnMut(DepthFrameSwap<'_>) + Send>;
pub(super) type ColorCallback = Box<dyn FnMut(ColorFrame<'_>) + Send>;
pub(super) type ColorSwapCallback = Box<dyn FnMut(ColorFrameSwap<'_>) + Send>;

pub(super) enum DepthCallbackKind {
    Borrow(DepthCallback),
    Swap(DepthSwapCallback),
}

pub(super) enum ColorCallbackKind {
    Borrow(ColorCallback),
    Swap(ColorSwapCallback),
}

pub(super) enum ActiveDepthProcessor {
    Cpu(Box<CpuDepthPacketProcessor>),
    Kde(Box<KdeDepthPacketProcessor>),
    #[cfg(feature = "wgpu")]
    Wgpu(Box<WgpuDepthPacketProcessor>),
}

impl ActiveDepthProcessor {
    pub(super) fn configuration(&self) -> DepthProcessorConfig {
        match self {
            Self::Cpu(p) => p.configuration(),
            Self::Kde(p) => p.configuration(),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(p) => p.configuration(),
        }
    }

    pub(super) fn set_configuration(&mut self, config: DepthProcessorConfig) {
        match self {
            Self::Cpu(p) => p.set_configuration(config),
            Self::Kde(p) => p.set_configuration(config),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(p) => p.set_configuration(config),
        }
    }

    pub(super) fn parameters(&self) -> DepthProcessorParams {
        match self {
            Self::Cpu(p) => *p.parameters(),
            Self::Kde(p) => *p.parameters(),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(p) => *p.parameters(),
        }
    }

    pub(super) fn set_parameters(&mut self, params: DepthProcessorParams) {
        match self {
            Self::Cpu(p) => p.set_parameters(params),
            Self::Kde(p) => p.set_parameters(params),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(p) => p.set_parameters(params),
        }
    }

    pub(super) fn load_ir_camera_params(
        &mut self,
        params: IrCameraParams,
    ) -> Result<usize, Freenect2Error> {
        match self {
            Self::Cpu(p) => p.load_ir_camera_params(params),
            Self::Kde(p) => p.load_ir_camera_params(params),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(p) => p.load_ir_camera_params(params),
        }
    }

    pub(super) fn load_p0_tables(&mut self, tables: &P0Tables) {
        match self {
            Self::Cpu(p) => p.load_p0_tables(tables),
            Self::Kde(p) => p.load_p0_tables(tables),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(p) => p.load_p0_tables(tables),
        }
    }
}

pub(super) struct DepthProcessorState {
    pub(super) processor: ActiveDepthProcessor,
    ir_buf: Vec<f32>,
    depth_buf: Vec<f32>,
    pub(super) ir_enabled: bool,
    #[cfg(feature = "wgpu")]
    pub(super) wgpu_output_mode: WgpuDepthOutputMode,
    #[cfg(feature = "wgpu")]
    pub(super) wgpu_reg: Option<Box<WgpuRegistration>>,
    #[cfg(feature = "wgpu")]
    pub(super) cdm_buf: Vec<i32>,
    pub(super) callback: Option<DepthCallbackKind>,
}

impl DepthProcessorState {
    pub(super) fn new(config: DepthProcessorConfig) -> Self {
        let mut processor = CpuDepthPacketProcessor::uninitialized();
        processor.set_configuration(config);
        Self {
            processor: ActiveDepthProcessor::Cpu(Box::new(processor)),
            ir_buf: vec![0.0_f32; DEPTH_PIXELS],
            depth_buf: vec![0.0_f32; DEPTH_PIXELS],
            ir_enabled: true,
            #[cfg(feature = "wgpu")]
            wgpu_output_mode: WgpuDepthOutputMode::Raw,
            #[cfg(feature = "wgpu")]
            wgpu_reg: None,
            #[cfg(feature = "wgpu")]
            cdm_buf: Vec::new(),
            callback: None,
        }
    }

    fn ensure_output_buffers(&mut self) {
        if self.ir_buf.len() != DEPTH_PIXELS {
            self.ir_buf.resize(DEPTH_PIXELS, 0.0);
        }
        if self.depth_buf.len() != DEPTH_PIXELS {
            self.depth_buf.resize(DEPTH_PIXELS, 0.0);
        }
        #[cfg(feature = "wgpu")]
        if self.wgpu_output_mode == WgpuDepthOutputMode::UndistortAndColorDepthMap
            && self.cdm_buf.len() != DEPTH_PIXELS
        {
            self.cdm_buf.resize(DEPTH_PIXELS, -1);
        }
    }

    #[cfg(feature = "wgpu")]
    pub(super) fn ensure_wgpu_registration(
        &mut self,
        ir_params: IrCameraParams,
        color_params: ColorCameraParams,
    ) -> Result<(), Freenect2Error> {
        if self.wgpu_output_mode == WgpuDepthOutputMode::Raw {
            return Ok(());
        }
        let ActiveDepthProcessor::Wgpu(ref tof) = self.processor else {
            return Ok(());
        };
        let needs_rebuild = self
            .wgpu_reg
            .as_ref()
            .is_none_or(|reg| *reg.ir_params() != ir_params || *reg.color_params() != color_params);
        if needs_rebuild {
            let reg = WgpuRegistration::from_depth_processor(tof, ir_params, color_params)?;
            self.wgpu_reg = Some(Box::new(reg));
        }
        if self.wgpu_output_mode == WgpuDepthOutputMode::UndistortAndColorDepthMap
            && self.cdm_buf.len() != DEPTH_PIXELS
        {
            self.cdm_buf.resize(DEPTH_PIXELS, -1);
        }
        Ok(())
    }

    pub(super) fn process_packet(&mut self, sequence: u32, timestamp: u32, data: &[u8]) -> bool {
        self.ensure_output_buffers();
        #[cfg(feature = "wgpu")]
        let (proc_ok, has_cdm) = match &mut self.processor {
            ActiveDepthProcessor::Cpu(p) => (
                p.process(data, &mut self.ir_buf, &mut self.depth_buf)
                    .is_ok(),
                false,
            ),
            ActiveDepthProcessor::Kde(p) => (
                p.process(data, &mut self.ir_buf, &mut self.depth_buf)
                    .is_ok(),
                false,
            ),
            ActiveDepthProcessor::Wgpu(tof) => {
                let ir_opt = self.ir_enabled.then_some(self.ir_buf.as_mut_slice());
                match (self.wgpu_output_mode, self.wgpu_reg.as_mut()) {
                    (WgpuDepthOutputMode::Undistort, Some(reg)) => (
                        reg.process_tof_and_undistort(tof, data, ir_opt, &mut self.depth_buf)
                            .is_ok(),
                        false,
                    ),
                    (WgpuDepthOutputMode::UndistortAndColorDepthMap, Some(reg)) => (
                        reg.process_tof_and_color_depth_map(
                            tof,
                            data,
                            ir_opt,
                            &mut self.depth_buf,
                            &mut self.cdm_buf,
                        )
                        .is_ok(),
                        true,
                    ),
                    _ => (
                        tof.process_into_opt(data, ir_opt, &mut self.depth_buf)
                            .is_ok(),
                        false,
                    ),
                }
            }
        };
        #[cfg(not(feature = "wgpu"))]
        let proc_ok = match &mut self.processor {
            ActiveDepthProcessor::Cpu(p) => p
                .process(data, &mut self.ir_buf, &mut self.depth_buf)
                .is_ok(),
            ActiveDepthProcessor::Kde(p) => p
                .process(data, &mut self.ir_buf, &mut self.depth_buf)
                .is_ok(),
        };

        if proc_ok {
            let ok = match self.callback.as_mut() {
                Some(DepthCallbackKind::Borrow(cb)) => {
                    let frame = DepthFrame {
                        sequence,
                        timestamp,
                        ir: &self.ir_buf,
                        depth: &self.depth_buf,
                    };
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cb(frame))).is_ok()
                }
                Some(DepthCallbackKind::Swap(cb)) => {
                    #[cfg(feature = "wgpu")]
                    let color_depth_map = has_cdm.then_some(&mut self.cdm_buf);
                    #[cfg(not(feature = "wgpu"))]
                    let color_depth_map = None;
                    let frame = DepthFrameSwap {
                        sequence,
                        timestamp,
                        ir: &mut self.ir_buf,
                        depth: &mut self.depth_buf,
                        color_depth_map,
                    };
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cb(frame))).is_ok()
                }
                None => true,
            };
            self.ensure_output_buffers();
            ok
        } else {
            false
        }
    }
}

pub(super) struct RgbProcessorState {
    pub(super) processor: RgbPacketProcessor,
    pub(super) callback: Option<ColorCallbackKind>,
}

impl RgbProcessorState {
    pub(super) const fn new_lazy() -> Self {
        Self {
            processor: RgbPacketProcessor::new_lazy(),
            callback: None,
        }
    }

    #[cfg(test)]
    pub(super) fn new() -> Self {
        Self {
            processor: RgbPacketProcessor::new(),
            callback: None,
        }
    }

    pub(super) fn process_packet(&mut self, meta: RgbPacketMeta, jpeg: &[u8]) -> bool {
        let format = self.processor.output_format();
        if let Ok(pixels) = self.processor.process_mut_vec(jpeg) {
            let ok = match self.callback.as_mut() {
                Some(ColorCallbackKind::Borrow(cb)) => {
                    let frame = ColorFrame {
                        sequence: meta.sequence,
                        timestamp: meta.timestamp,
                        exposure: meta.exposure,
                        gain: meta.gain,
                        gamma: meta.gamma,
                        bgrx: pixels.as_slice(),
                    };
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cb(frame))).is_ok()
                }
                Some(ColorCallbackKind::Swap(cb)) => {
                    let frame = ColorFrameSwap {
                        sequence: meta.sequence,
                        timestamp: meta.timestamp,
                        exposure: meta.exposure,
                        gain: meta.gain,
                        gamma: meta.gamma,
                        format,
                        pixels,
                    };
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cb(frame))).is_ok()
                }
                None => true,
            };
            self.processor.ensure_allocated();
            ok
        } else {
            false
        }
    }
}
