#![forbid(unsafe_code)]

mod buffers;
mod fused;
mod readback;
#[cfg(test)]
mod tests;

use std::sync::Arc;
use std::sync::atomic::AtomicU8;

use crate::error::Freenect2Error;
use crate::registration::{BIGDEPTH_PIXELS, REGISTERED_FRAME_BYTES, Registration};
use crate::tof_wgpu::{
    FRAME_F32_BYTES, MAP_PENDING, WgpuBackendOptions, WgpuDepthPacketProcessor,
    request_adapter_and_device, write_le_f32_buffer, write_le_i32_buffer, write_le_u32_buffer,
};
use crate::types::{COLOR_FRAME_BYTES, ColorCameraParams, DEPTH_PIXELS, IrCameraParams};

use buffers::{
    DISPATCH_BIGDEPTH_X, DISPATCH_BIGDEPTH_Y, DISPATCH_DEPTH, DISPATCH_DEPTH_X_32,
    DISPATCH_DEPTH_Y_8, RegGpuBuffers, RegGpuPipelines, check_buf_len, pack_reg_params,
};

/// `wgpu` WGSL compute depth-to-color registration engine (`--features wgpu`).
///
/// Mirrors [`Registration`] on the GPU with zero per-frame heap or GPU allocations. Can run either
/// standalone ([`Self::new`], [`Self::apply`], [`Self::undistort_depth`]) or fused directly onto
/// the same `wgpu::Device` as [`WgpuDepthPacketProcessor`] ([`Self::from_depth_processor`],
/// [`Self::encode_apply_from_depth_buffer`], [`Self::process_and_register`],
/// [`Self::process_tof_and_undistort`], [`Self::process_tof_and_color_depth_map`]) to eliminate
/// intermediate CPU depth readbacks and (when using `process_tof_and_color_depth_map`) the
/// `8.29 MiB` per-frame RGB upload.
pub struct WgpuRegistration {
    device: wgpu::Device,
    queue: wgpu::Queue,
    device_token: Option<u64>,
    adapter_info: Option<wgpu::AdapterInfo>,
    ir_params: IrCameraParams,
    color_params: ColorCameraParams,
    pipes: RegGpuPipelines,
    bufs: RegGpuBuffers,
    out_map_status: Arc<AtomicU8>,
    cdm_map_status: Arc<AtomicU8>,
    ir_map_status: Arc<AtomicU8>,
    bigdepth_map_status: Arc<AtomicU8>,
}

impl WgpuRegistration {
    /// Create a standalone `wgpu` registration engine on the default high-performance GPU adapter.
    ///
    /// # Errors
    ///
    /// Returns calibration validation errors or GPU adapter/device/shader creation errors.
    pub fn new(
        ir_params: IrCameraParams,
        color_params: ColorCameraParams,
    ) -> Result<Self, Freenect2Error> {
        Self::new_with_options(ir_params, color_params, WgpuBackendOptions::default())
    }

    /// Create a standalone `wgpu` registration engine with explicit adapter selection options.
    ///
    /// # Errors
    ///
    /// Returns calibration validation errors or GPU adapter/device/shader creation errors.
    pub fn new_with_options(
        ir_params: IrCameraParams,
        color_params: ColorCameraParams,
        options: WgpuBackendOptions,
    ) -> Result<Self, Freenect2Error> {
        // Validate calibration parameters before initializing a GPU device.
        let cpu_reg = Registration::new(ir_params, color_params)?;
        let (device, queue, adapter_info) = request_adapter_and_device(options)?;
        Self::from_cpu_registration(device, queue, None, Some(adapter_info), None, &cpu_reg)
    }

    /// Create a `wgpu` registration engine sharing the exact `wgpu::Device` and `wgpu::Queue` of
    /// `proc`, binding `proc.depth_buffer()` directly for zero-copy single-submission chaining via
    /// [`Self::encode_apply_from_depth_buffer`], [`Self::process_and_register`],
    /// [`Self::process_tof_and_undistort`], and [`Self::process_tof_and_color_depth_map`].
    ///
    /// # Errors
    ///
    /// Returns calibration validation errors or shader/pipeline compilation errors.
    pub fn from_depth_processor(
        proc: &WgpuDepthPacketProcessor,
        ir_params: IrCameraParams,
        color_params: ColorCameraParams,
    ) -> Result<Self, Freenect2Error> {
        let cpu_reg = Registration::new(ir_params, color_params)?;
        let device = wgpu::Device::clone(proc.device());
        let queue = wgpu::Queue::clone(proc.queue());
        let adapter_info = proc.adapter_info().clone();
        Self::from_cpu_registration(
            device,
            queue,
            Some(proc.device_token()),
            Some(adapter_info),
            Some(proc.depth_buffer()),
            &cpu_reg,
        )
    }

    /// Create a `wgpu` registration engine on a caller-supplied `wgpu::Device` and `wgpu::Queue`.
    ///
    /// # Errors
    ///
    /// Returns calibration validation errors or shader/pipeline compilation errors.
    pub fn with_device(
        device: wgpu::Device,
        queue: wgpu::Queue,
        ir_params: IrCameraParams,
        color_params: ColorCameraParams,
    ) -> Result<Self, Freenect2Error> {
        let cpu_reg = Registration::new(ir_params, color_params)?;
        Self::from_cpu_registration(device, queue, None, None, None, &cpu_reg)
    }

    fn from_cpu_registration(
        device: wgpu::Device,
        queue: wgpu::Queue,
        device_token: Option<u64>,
        adapter_info: Option<wgpu::AdapterInfo>,
        tof_depth_buf: Option<&wgpu::Buffer>,
        cpu_reg: &Registration,
    ) -> Result<Self, Freenect2Error> {
        let use_mpb = device
            .features()
            .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS);
        let bufs = RegGpuBuffers::allocate(&device, use_mpb);
        let pipes = RegGpuPipelines::build(&device, &bufs, tof_depth_buf)?;

        write_le_u32_buffer(&queue, &bufs.distort_map_u32, cpu_reg.distort_map_u32());
        write_le_f32_buffer(
            &queue,
            &bufs.depth_to_color_map_x,
            cpu_reg.depth_to_color_map_x(),
        );
        write_le_i32_buffer(
            &queue,
            &bufs.depth_to_color_row_off,
            cpu_reg.depth_to_color_row_off(),
        );

        let unfiltered_bytes = pack_reg_params(cpu_reg.color_params(), false);
        let filtered_bytes = pack_reg_params(cpu_reg.color_params(), true);
        queue.write_buffer(&bufs.params_unfiltered, 0, &unfiltered_bytes);
        queue.write_buffer(&bufs.params_filtered, 0, &filtered_bytes);

        Ok(Self {
            device,
            queue,
            device_token,
            adapter_info,
            ir_params: *cpu_reg.ir_params(),
            color_params: *cpu_reg.color_params(),
            pipes,
            bufs,
            out_map_status: Arc::new(AtomicU8::new(MAP_PENDING)),
            cdm_map_status: Arc::new(AtomicU8::new(MAP_PENDING)),
            ir_map_status: Arc::new(AtomicU8::new(MAP_PENDING)),
            bigdepth_map_status: Arc::new(AtomicU8::new(MAP_PENDING)),
        })
    }

    /// Adapter metadata, when initialized via [`Self::new`], [`Self::new_with_options`], or
    /// [`Self::from_depth_processor`].
    #[must_use]
    pub const fn adapter_info(&self) -> Option<&wgpu::AdapterInfo> {
        self.adapter_info.as_ref()
    }

    /// IR camera parameters bound to this GPU registration instance.
    #[must_use]
    pub const fn ir_params(&self) -> &IrCameraParams {
        &self.ir_params
    }

    /// Color camera parameters bound to this GPU registration instance.
    #[must_use]
    pub const fn color_params(&self) -> &ColorCameraParams {
        &self.color_params
    }

    /// GPU-resident `512x424` `f32` undistorted depth buffer (`STORAGE | COPY_SRC`).
    #[must_use]
    pub const fn undistorted_buffer(&self) -> &wgpu::Buffer {
        &self.bufs.undistorted_out
    }

    /// GPU-resident `512x424` packed `BGRX` (`u32`) registered color buffer (`STORAGE | COPY_SRC`).
    #[must_use]
    pub const fn registered_buffer(&self) -> &wgpu::Buffer {
        &self.bufs.registered_out
    }

    /// GPU-resident `1920x1082` `f32` bigdepth buffer (`STORAGE | COPY_SRC`, updated when
    /// `enable_filter == true` and `emit_bigdepth == true`).
    #[must_use]
    pub const fn bigdepth_buffer(&self) -> &wgpu::Buffer {
        &self.bufs.bigdepth_out
    }

    /// GPU-resident `512x424` `i32` color-depth index map (`STORAGE | COPY_SRC`).
    #[must_use]
    pub const fn color_depth_map_buffer(&self) -> &wgpu::Buffer {
        &self.bufs.color_depth_map_out
    }

    fn encode_registration_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        use_tof_direct: bool,
        enable_filter: bool,
        emit_bigdepth: bool,
    ) {
        let mode = usize::from(enable_filter);
        let project_bg = if use_tof_direct && let Some(ref direct) = self.pipes.tof_direct {
            &direct.project_bgs[mode]
        } else {
            &self.pipes.project_bgs[mode]
        };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("reg-compute-pass"),
            timestamp_writes: None,
        });
        if enable_filter {
            pass.set_pipeline(&self.pipes.clear_sparse_pipeline);
            pass.set_bind_group(0, &self.pipes.clear_sparse_bg, &[]);
            pass.dispatch_workgroups(DISPATCH_DEPTH, 1, 1);
        }
        pass.set_pipeline(&self.pipes.project_pipeline);
        pass.set_bind_group(0, project_bg, &[]);
        pass.dispatch_workgroups(DISPATCH_DEPTH_X_32, DISPATCH_DEPTH_Y_8, 1);

        pass.set_pipeline(&self.pipes.write_pipeline);
        pass.set_bind_group(0, &self.pipes.write_bgs[mode], &[]);
        pass.dispatch_workgroups(DISPATCH_DEPTH_X_32, DISPATCH_DEPTH_Y_8, 1);

        if enable_filter && emit_bigdepth {
            pass.set_pipeline(&self.pipes.bigdepth_pipeline);
            pass.set_bind_group(0, &self.pipes.bigdepth_bg, &[]);
            pass.dispatch_workgroups(DISPATCH_BIGDEPTH_X, DISPATCH_BIGDEPTH_Y, 1);
        }
    }

    fn is_bound_tof_depth(&self, depth_buf: &wgpu::Buffer) -> bool {
        self.pipes
            .tof_direct
            .as_ref()
            .is_some_and(|direct| direct.depth_buf == *depth_buf)
    }

    /// Encode GPU depth undistortion directly from a GPU-resident `512x424` `f32` depth buffer
    /// (`COPY_SRC`) on the same `wgpu::Device`, leaving results in [`Self::undistorted_buffer`].
    pub fn encode_undistort_from_depth_buffer(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        depth_buf: &wgpu::Buffer,
    ) {
        let undistort_bg = if let Some(ref direct) = self.pipes.tof_direct
            && direct.depth_buf == *depth_buf
        {
            &direct.undistort_bg
        } else {
            encoder.copy_buffer_to_buffer(depth_buf, 0, &self.bufs.depth_in, 0, FRAME_F32_BYTES);
            &self.pipes.undistort_bg
        };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("reg-undistort-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipes.undistort_pipeline);
        pass.set_bind_group(0, undistort_bg, &[]);
        pass.dispatch_workgroups(DISPATCH_DEPTH, 1, 1);
    }

    /// Upload a `1920x1080` `BGRX` color frame into the GPU-resident color buffer without
    /// dispatching compute passes.
    ///
    /// Useful when pairing with [`Self::encode_apply_gpu_resident`] in zero-readback GPU pipelines.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidBufferLength`] if `rgb_bgrx.len() != 1920 * 1080 * 4`.
    pub fn upload_rgb_bgrx(&self, rgb_bgrx: &[u8]) -> Result<(), Freenect2Error> {
        check_buf_len(COLOR_FRAME_BYTES, rgb_bgrx.len())?;
        self.queue.write_buffer(&self.bufs.rgb_in, 0, rgb_bgrx);
        Ok(())
    }

    /// Borrow the GPU-resident `1920x1080` packed `BGRX` (`u32`) color input buffer
    /// (`STORAGE | COPY_DST`), allowing external GPU decoders or uploaders to populate it directly.
    #[must_use]
    pub const fn rgb_input_buffer(&self) -> &wgpu::Buffer {
        &self.bufs.rgb_in
    }

    /// Encode full GPU registration purely between GPU-resident buffers (`depth_buf` and
    /// [`Self::rgb_input_buffer`]), with zero CPU uploads and zero CPU readbacks.
    ///
    /// When `self` was created via [`Self::from_depth_processor`] and `depth_buf` is that
    /// processor's [`WgpuDepthPacketProcessor::depth_buffer`], binds it directly with zero
    /// intermediate GPU-to-GPU copy.
    ///
    /// After submitting `encoder`, results live in [`Self::undistorted_buffer`],
    /// [`Self::registered_buffer`], [`Self::color_depth_map_buffer`], and (when
    /// `enable_filter && emit_bigdepth`) [`Self::bigdepth_buffer`].
    pub fn encode_apply_gpu_resident(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        depth_buf: &wgpu::Buffer,
        enable_filter: bool,
        emit_bigdepth: bool,
    ) {
        let use_tof_direct = self.is_bound_tof_depth(depth_buf);
        if !use_tof_direct {
            encoder.copy_buffer_to_buffer(depth_buf, 0, &self.bufs.depth_in, 0, FRAME_F32_BYTES);
        }
        self.encode_registration_passes(encoder, use_tof_direct, enable_filter, emit_bigdepth);
    }

    /// Encode full GPU registration directly from a GPU-resident `512x424` `f32` depth buffer
    /// (`COPY_SRC`) and a CPU `1920x1080` `BGRX` color frame, without reading results back to CPU.
    ///
    /// After submitting `encoder`, results live in [`Self::undistorted_buffer`],
    /// [`Self::registered_buffer`], [`Self::color_depth_map_buffer`], and (when
    /// `enable_filter && emit_bigdepth`) [`Self::bigdepth_buffer`].
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidBufferLength`] if `rgb_bgrx.len() != 1920 * 1080 * 4`.
    pub fn encode_apply_from_depth_buffer(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        depth_buf: &wgpu::Buffer,
        rgb_bgrx: &[u8],
        enable_filter: bool,
        emit_bigdepth: bool,
    ) -> Result<(), Freenect2Error> {
        self.upload_rgb_bgrx(rgb_bgrx)?;
        self.encode_apply_gpu_resident(encoder, depth_buf, enable_filter, emit_bigdepth);
        Ok(())
    }

    /// Undistort a `512x424` depth frame on the GPU with zero per-frame allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidBufferLength`] or [`Freenect2Error::GpuExecution`].
    pub fn undistort_depth(
        &mut self,
        depth: &[f32],
        undistorted: &mut [f32],
    ) -> Result<(), Freenect2Error> {
        check_buf_len(DEPTH_PIXELS, depth.len())?;
        check_buf_len(DEPTH_PIXELS, undistorted.len())?;

        write_le_f32_buffer(&self.queue, &self.bufs.depth_in, depth);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("reg-undistort-encoder"),
            });
        if let (Some(direct_bufs), Some(direct_bgs)) =
            (&self.bufs.direct_out, &self.pipes.direct_bgs)
        {
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("reg-undistort-direct-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipes.undistort_pipeline);
                pass.set_bind_group(0, &direct_bgs.undistort_bg, &[]);
                pass.dispatch_workgroups(DISPATCH_DEPTH, 1, 1);
            }
            let submission = self.queue.submit([encoder.finish()]);
            return self.readback_single_f32_from(
                &direct_bufs.undistorted,
                submission,
                undistorted,
            );
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("reg-undistort-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipes.undistort_pipeline);
            pass.set_bind_group(0, &self.pipes.undistort_bg, &[]);
            pass.dispatch_workgroups(DISPATCH_DEPTH, 1, 1);
        }
        encoder.copy_buffer_to_buffer(
            &self.bufs.undistorted_out,
            0,
            &self.bufs.out_staging,
            0,
            FRAME_F32_BYTES,
        );

        let submission = self.queue.submit([encoder.finish()]);
        self.readback_single_f32_from(&self.bufs.out_staging, submission, undistorted)
    }

    /// Register a `1920x1080` `BGRX` color frame and `512x424` depth frame on the GPU, mirroring
    /// [`Registration::apply`] with zero per-frame allocations.
    ///
    /// When `enable_filter == false` and `bigdepth` is `Some`, `bigdepth` is length-validated and
    /// left untouched (matching [`Registration::apply`]).
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidBufferLength`] or [`Freenect2Error::GpuExecution`].
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &mut self,
        rgb_bgrx: &[u8],
        depth: &[f32],
        undistorted: &mut [f32],
        registered_bgrx: &mut [u8],
        enable_filter: bool,
        bigdepth: Option<&mut [f32]>,
        color_depth_map: Option<&mut [i32]>,
    ) -> Result<(), Freenect2Error> {
        check_buf_len(COLOR_FRAME_BYTES, rgb_bgrx.len())?;
        check_buf_len(DEPTH_PIXELS, depth.len())?;
        check_buf_len(DEPTH_PIXELS, undistorted.len())?;
        check_buf_len(REGISTERED_FRAME_BYTES, registered_bgrx.len())?;
        if let Some(ref bd) = bigdepth {
            check_buf_len(BIGDEPTH_PIXELS, bd.len())?;
        }
        if let Some(ref cdm) = color_depth_map {
            check_buf_len(DEPTH_PIXELS, cdm.len())?;
        }

        write_le_f32_buffer(&self.queue, &self.bufs.depth_in, depth);
        self.queue.write_buffer(&self.bufs.rgb_in, 0, rgb_bgrx);

        let read_bigdepth = enable_filter && bigdepth.is_some();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("reg-apply-encoder"),
            });
        self.encode_registration_passes(&mut encoder, false, enable_filter, read_bigdepth);

        self.encode_readback_copies(&mut encoder, None, color_depth_map.is_some(), read_bigdepth);

        let submission = self.queue.submit([encoder.finish()]);
        self.readback_apply_outputs(
            submission,
            None,
            None,
            undistorted,
            registered_bgrx,
            if read_bigdepth { bigdepth } else { None },
            color_depth_map,
        )
    }
}
