#![forbid(unsafe_code)]

mod buffers;
mod execution;
mod shaders;
#[cfg(test)]
mod tests;

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::calibration::{P0Tables, parse_p0_tables_into};
use crate::error::Freenect2Error;
#[cfg(doc)]
use crate::error::ProtocolError;
use crate::tof_cpu::{
    DEPTH_LUT_SIZE, DepthProcessorConfig, DepthProcessorParams, IrCameraTables,
    validate_ir_camera_params,
};
use crate::types::{DEPTH_PIXELS, IrCameraParams};

pub use buffers::WgpuBackendOptions;
#[cfg(test)]
pub(crate) use buffers::lock_gpu_test;
#[allow(unused_imports)]
pub(crate) use buffers::{
    FRAME_F32_BYTES, MAP_ERR, MAP_OK, MAP_PENDING, block_on, copy_le_f32_slice, create_storage_buf,
    request_adapter_and_device, write_le_f32_buffer, write_le_i32_buffer, write_le_u32_buffer,
};
pub(crate) use shaders::{create_pipeline_from_source, make_bind_group};

use buffers::{GpuBuffers, NEXT_DEVICE_TOKEN};
use shaders::GpuPipelines;

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutputBufferMode {
    Staging,
    MappablePrimary,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ParamsState {
    Dirty,
    CleanEmitIr,
    CleanDepthOnly,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PacketMapState {
    Unmapped,
    Pending,
    Mapped,
}

pub(super) struct PendingFrame {
    pub(super) slot: usize,
    pub(super) submission: Option<wgpu::SubmissionIndex>,
    pub(super) include_ir: bool,
}

/// `wgpu` WGSL compute Time-of-Flight depth packet processor (`--features wgpu`).
///
/// Mirrors [`CpuDepthPacketProcessor`](crate::tof_cpu::CpuDepthPacketProcessor) with pre-allocated
/// GPU storage/uniform/staging buffers so [`Self::process`], [`Self::process_into_opt`],
/// [`Self::process_depth_only`], and the double-buffered pipelined API
/// ([`Self::submit_frame`], [`Self::submit_and_collect`], [`Self::collect_frame`]) execute without
/// per-frame heap or GPU allocations and write directly into caller-provided `&mut [f32]` slices.
pub struct WgpuDepthPacketProcessor {
    device: wgpu::Device,
    queue: wgpu::Queue,
    device_token: u64,
    adapter_info: wgpu::AdapterInfo,
    output_mode: OutputBufferMode,
    pipes: GpuPipelines,
    bufs: GpuBuffers,

    // Pre-allocated CPU calibration mirrors (0 allocs on reload / process).
    p0_table0: Box<[u16]>,
    p0_table1: Box<[u16]>,
    p0_table2: Box<[u16]>,
    x_table_host: Box<[f32]>,
    z_table_host: Box<[f32]>,
    lut11to16_host: [i16; DEPTH_LUT_SIZE],

    // Double-buffered staging / direct-map status flags + in-flight pipelined slot state.
    map_status: [Arc<AtomicU8>; 2],
    ir_map_status: [Arc<AtomicU8>; 2],
    pkt_map_status: [Arc<AtomicU8>; 2],
    pkt_map_state: [PacketMapState; 2],
    pending: Option<PendingFrame>,
    next_slot: usize,

    config: DepthProcessorConfig,
    params: DepthProcessorParams,
    params_state: ParamsState,
    has_p0_tables: bool,
    has_xz_tables: bool,
}

impl WgpuDepthPacketProcessor {
    /// Initialize a `wgpu` depth processor on the default high-performance adapter, without loaded
    /// `P0` or `X/Z` calibration tables.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::GpuAdapterUnavailable`] if no compatible `wgpu` compute adapter is
    /// found, or [`Freenect2Error::GpuDeviceRequest`] if device creation fails.
    pub fn uninitialized() -> Result<Self, Freenect2Error> {
        Self::uninitialized_with_options(WgpuBackendOptions::default())
    }

    /// Initialize a `wgpu` depth processor using explicit adapter selection options.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::GpuAdapterUnavailable`] or [`Freenect2Error::GpuDeviceRequest`].
    pub fn uninitialized_with_options(options: WgpuBackendOptions) -> Result<Self, Freenect2Error> {
        let (device, queue, adapter_info) = request_adapter_and_device(options)?;
        let use_mpb = device
            .features()
            .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS);
        let bufs = GpuBuffers::allocate(&device, use_mpb);
        let pipes = GpuPipelines::build(&device, &bufs)?;

        let output_mode = if use_mpb {
            OutputBufferMode::MappablePrimary
        } else {
            OutputBufferMode::Staging
        };
        let init_pkt_state = if use_mpb {
            PacketMapState::Mapped
        } else {
            PacketMapState::Unmapped
        };
        let mut proc = Self {
            device,
            queue,
            device_token: NEXT_DEVICE_TOKEN.fetch_add(1, Ordering::Relaxed),
            adapter_info,
            output_mode,
            pipes,
            bufs,
            p0_table0: vec![0_u16; DEPTH_PIXELS].into_boxed_slice(),
            p0_table1: vec![0_u16; DEPTH_PIXELS].into_boxed_slice(),
            p0_table2: vec![0_u16; DEPTH_PIXELS].into_boxed_slice(),
            x_table_host: vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
            z_table_host: vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
            lut11to16_host: IrCameraTables::build_lookup_table(),
            map_status: [
                Arc::new(AtomicU8::new(MAP_PENDING)),
                Arc::new(AtomicU8::new(MAP_PENDING)),
            ],
            ir_map_status: [
                Arc::new(AtomicU8::new(MAP_PENDING)),
                Arc::new(AtomicU8::new(MAP_PENDING)),
            ],
            pkt_map_status: [
                Arc::new(AtomicU8::new(MAP_OK)),
                Arc::new(AtomicU8::new(MAP_OK)),
            ],
            pkt_map_state: [init_pkt_state; 2],
            pending: None,
            next_slot: 0,
            config: DepthProcessorConfig::default(),
            params: DepthProcessorParams::default(),
            params_state: ParamsState::Dirty,
            has_p0_tables: false,
            has_xz_tables: false,
        };

        proc.upload_default_lut();
        proc.upload_trig_lut();
        proc.flush_params(true);
        Ok(proc)
    }

    /// Construct a ready-to-run `wgpu` processor from IR intrinsics, vertically-flipped
    /// [`P0Tables`], and [`DepthProcessorConfig`].
    ///
    /// # Errors
    ///
    /// Returns GPU initialization errors or [`Freenect2Error::InvalidIrCameraParams`].
    pub fn new(
        ir_params: IrCameraParams,
        p0_tables: &P0Tables,
        config: DepthProcessorConfig,
    ) -> Result<Self, Freenect2Error> {
        Self::new_with_options(ir_params, p0_tables, config, WgpuBackendOptions::default())
    }

    /// Construct a ready-to-run `wgpu` processor with explicit adapter options.
    ///
    /// # Errors
    ///
    /// Returns GPU initialization errors or [`Freenect2Error::InvalidIrCameraParams`].
    pub fn new_with_options(
        ir_params: IrCameraParams,
        p0_tables: &P0Tables,
        config: DepthProcessorConfig,
        options: WgpuBackendOptions,
    ) -> Result<Self, Freenect2Error> {
        let mut proc = Self::uninitialized_with_options(options)?;
        proc.set_configuration(config);
        let _ = proc.load_ir_camera_params(ir_params)?;
        proc.load_p0_tables(p0_tables);
        Ok(proc)
    }

    /// Construct a ready-to-run `wgpu` processor from precomputed [`IrCameraTables`] and
    /// vertically-flipped [`P0Tables`].
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::GpuAdapterUnavailable`] or [`Freenect2Error::GpuDeviceRequest`].
    pub fn from_tables(
        ir_tables: &IrCameraTables,
        p0_tables: &P0Tables,
        config: DepthProcessorConfig,
    ) -> Result<Self, Freenect2Error> {
        Self::from_tables_with_options(ir_tables, p0_tables, config, WgpuBackendOptions::default())
    }

    /// Construct a ready-to-run `wgpu` processor from precomputed tables and explicit GPU options.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::GpuAdapterUnavailable`] or [`Freenect2Error::GpuDeviceRequest`].
    pub fn from_tables_with_options(
        ir_tables: &IrCameraTables,
        p0_tables: &P0Tables,
        config: DepthProcessorConfig,
        options: WgpuBackendOptions,
    ) -> Result<Self, Freenect2Error> {
        let mut proc = Self::uninitialized_with_options(options)?;
        proc.set_configuration(config);
        proc.x_table_host.copy_from_slice(ir_tables.x_table());
        proc.z_table_host.copy_from_slice(ir_tables.z_table());
        proc.lut11to16_host
            .copy_from_slice(ir_tables.lookup_table());
        proc.upload_xz_tables(ir_tables.x_table(), ir_tables.z_table());
        proc.upload_lut(ir_tables.lookup_table());
        proc.has_xz_tables = true;
        proc.load_p0_tables(p0_tables);
        Ok(proc)
    }

    /// Metadata about the active `wgpu` GPU adapter.
    #[must_use]
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.adapter_info
    }

    /// Borrow the underlying `wgpu::Device` for sharing with GPU consumers (e.g.,
    /// [`WgpuRegistration`](crate::registration_wgpu::WgpuRegistration) or custom render passes).
    #[must_use]
    pub const fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Borrow the underlying `wgpu::Queue`.
    #[must_use]
    pub const fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Borrow the GPU-resident `512x424` `f32` IR output storage buffer (`STORAGE | COPY_SRC`,
    /// populated by [`Self::encode_frame`]).
    #[must_use]
    pub const fn ir_buffer(&self) -> &wgpu::Buffer {
        &self.bufs.ir_out
    }

    /// Borrow the GPU-resident `512x424` `f32` depth output storage buffer (`STORAGE | COPY_SRC`,
    /// populated by [`Self::encode_frame`]).
    #[must_use]
    pub const fn depth_buffer(&self) -> &wgpu::Buffer {
        &self.bufs.depth_out
    }

    /// Returns `true` if a pipelined frame submitted via [`Self::submit_frame`] or
    /// [`Self::submit_and_collect`] has not yet been collected via [`Self::collect_frame`].
    #[must_use]
    pub const fn has_pending_frame(&self) -> bool {
        self.pending.is_some()
    }

    #[must_use]
    pub(crate) const fn device_token(&self) -> u64 {
        self.device_token
    }

    #[must_use]
    pub(crate) const fn use_mpb(&self) -> bool {
        matches!(self.output_mode, OutputBufferMode::MappablePrimary)
    }

    #[must_use]
    pub(crate) fn direct_ir_buffer_slot0(&self) -> Option<&wgpu::Buffer> {
        self.bufs.direct_out.as_ref().map(|d| &d.ir[0])
    }

    /// Update depth clipping and filter flags without allocating.
    pub fn set_configuration(&mut self, config: DepthProcessorConfig) {
        self.config = config;
        self.params.min_depth = config.min_depth * 1000.0;
        self.params.max_depth = config.max_depth * 1000.0;
        self.params_state = ParamsState::Dirty;
    }

    /// Current depth processor configuration.
    #[must_use]
    pub const fn configuration(&self) -> DepthProcessorConfig {
        self.config
    }

    /// Override low-level `ToF` algorithm parameters without allocating, recomputing the compact
    /// interleaved `u16` trigonometry LUT in place when `phase_in_rad` changes.
    pub fn set_parameters(&mut self, params: DepthProcessorParams) {
        let phase_changed =
            self.params.phase_in_rad.map(f32::to_bits) != params.phase_in_rad.map(f32::to_bits);
        self.params = params;
        self.config.min_depth = params.min_depth / 1000.0;
        self.config.max_depth = params.max_depth / 1000.0;
        self.params_state = ParamsState::Dirty;
        if phase_changed {
            self.upload_trig_lut();
        }
    }

    /// Current low-level `ToF` algorithm parameters.
    #[must_use]
    pub const fn parameters(&self) -> &DepthProcessorParams {
        &self.params
    }

    /// Parse `P0TablesResponse` with vertical row flip (`y <-> 423 - y`) and upload to GPU without
    /// allocating.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Protocol`] with [`ProtocolError::PacketTooShort`] if `buf` is
    /// shorter than `1_302_572` bytes.
    pub fn load_p0_tables_from_command_response(
        &mut self,
        buf: &[u8],
    ) -> Result<(), Freenect2Error> {
        parse_p0_tables_into(
            buf,
            &mut self.p0_table0,
            &mut self.p0_table1,
            &mut self.p0_table2,
            true,
        )?;
        self.upload_p0_tables();
        self.has_p0_tables = true;
        Ok(())
    }

    /// Upload already-parsed, vertically-flipped [`P0Tables`] to GPU without allocating.
    pub fn load_p0_tables(&mut self, tables: &P0Tables) {
        self.p0_table0.copy_from_slice(tables.p0table0());
        self.p0_table1.copy_from_slice(tables.p0table1());
        self.p0_table2.copy_from_slice(tables.p0table2());
        self.upload_p0_tables();
        self.has_p0_tables = true;
    }

    /// Compute and upload `X`/`Z` tables from `IrCameraParams` without heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidIrCameraParams`] if `params` has zero focal length or
    /// non-finite values.
    pub fn load_ir_camera_params(
        &mut self,
        params: IrCameraParams,
    ) -> Result<usize, Freenect2Error> {
        validate_ir_camera_params(&params)?;
        let divergence = IrCameraTables::compute_xz_into(
            &params,
            &mut self.x_table_host,
            &mut self.z_table_host,
        )?;
        self.upload_xz_tables(&self.x_table_host, &self.z_table_host);
        self.has_xz_tables = true;
        Ok(divergence)
    }

    /// Upload precomputed `X`/`Z` tables (`512 * 424` elements each) to GPU.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidBufferLength`] if either slice length is not `512 * 424`.
    pub fn load_xz_tables(
        &mut self,
        x_table: &[f32],
        z_table: &[f32],
    ) -> Result<(), Freenect2Error> {
        for len in [x_table.len(), z_table.len()] {
            if len != DEPTH_PIXELS {
                return Err(Freenect2Error::InvalidBufferLength {
                    expected: DEPTH_PIXELS,
                    actual: len,
                });
            }
        }
        self.x_table_host.copy_from_slice(x_table);
        self.z_table_host.copy_from_slice(z_table);
        self.upload_xz_tables(x_table, z_table);
        self.has_xz_tables = true;
        Ok(())
    }

    /// Upload a custom 2048-entry 11-bit-to-16-bit lookup table (`lut11to16`) to GPU.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidBufferLength`] if `lut.len() != 2048`.
    pub fn load_lookup_table(&mut self, lut: &[i16]) -> Result<(), Freenect2Error> {
        if lut.len() != DEPTH_LUT_SIZE {
            return Err(Freenect2Error::InvalidBufferLength {
                expected: DEPTH_LUT_SIZE,
                actual: lut.len(),
            });
        }
        self.lut11to16_host.copy_from_slice(lut);
        self.upload_lut(lut);
        Ok(())
    }

    /// Loaded `X` table (`512 * 424`), if initialized.
    #[must_use]
    pub fn x_table(&self) -> Option<&[f32]> {
        self.has_xz_tables.then_some(&self.x_table_host)
    }

    /// Loaded `Z` table (`512 * 424`), if initialized.
    #[must_use]
    pub fn z_table(&self) -> Option<&[f32]> {
        self.has_xz_tables.then_some(&self.z_table_host)
    }

    /// Current 2048-entry 11-bit-to-16-bit lookup table.
    #[must_use]
    pub const fn lookup_table(&self) -> &[i16; DEPTH_LUT_SIZE] {
        &self.lut11to16_host
    }

    fn upload_p0_tables(&self) {
        buffers::upload_p0_tables(
            &self.queue,
            &self.bufs.p0_packed,
            &self.p0_table0,
            &self.p0_table1,
            &self.p0_table2,
        );
    }

    fn upload_trig_lut(&self) {
        buffers::upload_trig_lut(&self.queue, &self.bufs.trig_lut, self.params.phase_in_rad);
    }

    fn upload_xz_tables(&self, x_table: &[f32], z_table: &[f32]) {
        buffers::upload_xz_tables(&self.queue, &self.bufs.table_xz, x_table, z_table);
    }

    fn upload_default_lut(&self) {
        self.upload_lut(&self.lut11to16_host);
    }

    fn upload_lut(&self, lut: &[i16]) {
        buffers::upload_lut(&self.queue, &self.bufs.lut11to16, lut);
    }

    pub(super) fn flush_params(&mut self, emit_ir: bool) {
        buffers::write_params_uniform(
            &self.queue,
            &self.bufs.params,
            &self.params,
            &self.config,
            emit_ir,
        );
        self.params_state = if emit_ir {
            ParamsState::CleanEmitIr
        } else {
            ParamsState::CleanDepthOnly
        };
    }
}
