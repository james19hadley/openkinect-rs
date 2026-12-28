//! Pure-Rust SIMD CPU Time-of-Flight depth packet processor (`CpuDepthPacketProcessor`).
//!
//! Organized into focused pipeline stages:
//! - `tables`: calibration tables (`IrCameraTables`), configuration/params, 11-bit pixel decoder,
//!   and `AoSoA` trigonometry table builder.
//! - `simd_math`: shared branchless SIMD/scalar math primitives reused by `tof_kde`.
//! - `stage1`: packed 11-bit row unpacking and three-phase demodulation.
//! - `filter1`: 3x3 joint bilateral phase filter.
//! - `stage2`: multi-frequency phase dealiasing and perspective depth projection.
//! - `filter2`: 3x3 edge-aware flying-pixel depth filter and range clipping.
//! - `band`: fused single-scope band-streaming pipeline and per-worker ring scratch.

#![forbid(unsafe_code)]

mod band;
mod filter1;
mod filter2;
pub(crate) mod simd_math;
mod stage1;
mod stage2;
mod tables;
#[cfg(test)]
mod tests;

pub use tables::{
    DEPTH_LUT_SIZE, DEPTH_MIN_PACKET_BYTES, DEPTH_PACKET_BYTES, DEPTH_PACKET_SUBFRAMES,
    DEPTH_STAGE1_SUBFRAMES, DEPTH_SUBFRAME_BYTES, DEPTH_SUBFRAME_ROW_BYTES,
    DEPTH_SUBFRAME_ROW_WORDS, DepthProcessorConfig, DepthProcessorParams, IrCameraTables,
    decode_pixel_measurement,
};

#[allow(unused_imports)]
pub(crate) use band::{FusedBandScratch, Stage1RowSink, build_row_bands, worker_count};
#[allow(unused_imports)]
pub(crate) use simd_math::cpp_max;
#[allow(unused_imports)]
pub(crate) use tables::{
    MAX_TOF_WORKERS, PAD_WIDTH, TWO_PI_F64, fill_trig_table, validate_ir_camera_params,
};

use band::{dispatch_fused_bands, dispatch_stream_stage1_filter1};
use tables::TRIG_AOSOA_LEN;

use crate::calibration::{P0Tables, parse_p0_tables_into};
use crate::error::{Freenect2Error, MissingCalibration, ProtocolError};
use crate::types::{DEPTH_PIXELS, IrCameraParams};

/// Reference CPU Time-of-Flight depth packet processor (`CpuDepthPacketProcessor`).
///
/// Uses pre-allocated planar `SoA` calibration tables and a single-scope fused band-streaming
/// pipeline with L1/L2-resident ring buffers so [`Self::process`] executes with zero heap
/// allocations and minimal DRAM traffic.
pub struct CpuDepthPacketProcessor {
    p0_table0: Box<[u16]>,
    p0_table1: Box<[u16]>,
    p0_table2: Box<[u16]>,
    trig_table0: Box<[[f32; 6]]>,
    trig_table1: Box<[[f32; 6]]>,
    trig_table2: Box<[[f32; 6]]>,
    trig_aosoa: Box<[f32]>,
    x_table: Box<[f32]>,
    z_table: Box<[f32]>,
    lut11to16: [i16; DEPTH_LUT_SIZE],
    lut_f32: [f32; DEPTH_LUT_SIZE],
    worker_scratch: Vec<FusedBandScratch>,
    config: DepthProcessorConfig,
    params: DepthProcessorParams,
    has_p0_tables: bool,
    has_xz_tables: bool,
}

impl CpuDepthPacketProcessor {
    /// Allocate a new processor with pre-allocated scratch buffers, initialized `lut11to16`,
    /// default [`DepthProcessorConfig`], and empty `P0` / `X/Z` calibration tables.
    ///
    /// Call [`Self::load_ir_camera_params`] (or [`Self::load_xz_tables`]) and
    /// [`Self::load_p0_tables_from_command_response`] (or [`Self::load_p0_tables`]) before
    /// [`Self::process`].
    #[must_use]
    pub fn uninitialized() -> Self {
        let n_workers = worker_count();
        let worker_scratch = (0..n_workers).map(|_| FusedBandScratch::new()).collect();
        let lut11to16 = IrCameraTables::build_lookup_table();
        let lut_f32 = lut11to16.map(f32::from);
        Self {
            p0_table0: vec![0_u16; DEPTH_PIXELS].into_boxed_slice(),
            p0_table1: vec![0_u16; DEPTH_PIXELS].into_boxed_slice(),
            p0_table2: vec![0_u16; DEPTH_PIXELS].into_boxed_slice(),
            trig_table0: vec![[0.0_f32; 6]; DEPTH_PIXELS].into_boxed_slice(),
            trig_table1: vec![[0.0_f32; 6]; DEPTH_PIXELS].into_boxed_slice(),
            trig_table2: vec![[0.0_f32; 6]; DEPTH_PIXELS].into_boxed_slice(),
            trig_aosoa: vec![0.0_f32; TRIG_AOSOA_LEN].into_boxed_slice(),
            x_table: vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
            z_table: vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
            lut11to16,
            lut_f32,
            worker_scratch,
            config: DepthProcessorConfig::default(),
            params: DepthProcessorParams::default(),
            has_p0_tables: false,
            has_xz_tables: false,
        }
    }

    /// Construct a ready-to-run processor from IR intrinsics, vertically-flipped `P0Tables`, and
    /// configuration.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidIrCameraParams`] if `ir_params` has zero focal length or
    /// non-finite values.
    pub fn new(
        ir_params: IrCameraParams,
        p0_tables: &P0Tables,
        config: DepthProcessorConfig,
    ) -> Result<Self, Freenect2Error> {
        let mut proc = Self::uninitialized();
        proc.set_configuration(config);
        proc.load_ir_camera_params(ir_params)?;
        proc.load_p0_tables(p0_tables);
        Ok(proc)
    }

    /// Construct a ready-to-run processor from precomputed [`IrCameraTables`] and vertically-flipped
    /// [`P0Tables`].
    #[must_use]
    pub fn from_tables(
        ir_tables: &IrCameraTables,
        p0_tables: &P0Tables,
        config: DepthProcessorConfig,
    ) -> Self {
        let mut proc = Self::uninitialized();
        proc.set_configuration(config);
        proc.x_table.copy_from_slice(ir_tables.x_table());
        proc.z_table.copy_from_slice(ir_tables.z_table());
        proc.lut11to16.copy_from_slice(ir_tables.lookup_table());
        proc.lut_f32 = proc.lut11to16.map(f32::from);
        proc.has_xz_tables = true;
        proc.load_p0_tables(p0_tables);
        proc
    }

    /// Update depth clipping and filter flags (`CpuDepthPacketProcessor::setConfiguration`).
    ///
    /// Performs zero heap allocations.
    pub fn set_configuration(&mut self, config: DepthProcessorConfig) {
        self.config = config;
        self.params.min_depth = config.min_depth * 1000.0;
        self.params.max_depth = config.max_depth * 1000.0;
    }

    /// Current high-level depth processor configuration.
    #[must_use]
    pub const fn configuration(&self) -> DepthProcessorConfig {
        self.config
    }

    /// Override low-level [`DepthProcessorParams`], recomputing trigonometry tables in place if
    /// `P0` tables are already loaded.
    ///
    /// Performs zero heap allocations.
    pub fn set_parameters(&mut self, params: DepthProcessorParams) {
        let phase_changed =
            self.params.phase_in_rad.map(f32::to_bits) != params.phase_in_rad.map(f32::to_bits);
        self.params = params;
        self.config.min_depth = params.min_depth / 1000.0;
        self.config.max_depth = params.max_depth / 1000.0;
        if phase_changed && self.has_p0_tables {
            self.recompute_trig_tables();
        }
    }

    /// Current low-level `ToF` algorithm parameters.
    #[must_use]
    pub const fn parameters(&self) -> &DepthProcessorParams {
        &self.params
    }

    /// Parse `P0TablesResponse` with vertical row flip (`y <-> 423 - y`) and populate
    /// `trig_table0..2` in place without heap allocation.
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
        self.recompute_trig_tables();
        self.has_p0_tables = true;
        Ok(())
    }

    /// Load already-parsed, vertically-flipped [`P0Tables`] (as returned by
    /// [`P0Tables::from_command_response`]) and populate `trig_table0..2` in place without heap
    /// allocation.
    pub fn load_p0_tables(&mut self, tables: &P0Tables) {
        self.p0_table0.copy_from_slice(tables.p0table0());
        self.p0_table1.copy_from_slice(tables.p0table1());
        self.p0_table2.copy_from_slice(tables.p0table2());
        self.recompute_trig_tables();
        self.has_p0_tables = true;
    }

    fn recompute_trig_tables(&mut self) {
        let phase = self.params.phase_in_rad;
        fill_trig_table(
            0,
            &self.p0_table0,
            phase,
            &mut self.trig_table0,
            &mut self.trig_aosoa,
        );
        fill_trig_table(
            1,
            &self.p0_table1,
            phase,
            &mut self.trig_table1,
            &mut self.trig_aosoa,
        );
        fill_trig_table(
            2,
            &self.p0_table2,
            phase,
            &mut self.trig_table2,
            &mut self.trig_aosoa,
        );
    }

    /// Compute and load `X`/`Z` tables directly from `IrCameraParams` into pre-allocated buffers
    /// without heap allocation.
    ///
    /// Returns the number of pixels whose Newton undistortion did not converge within 100
    /// iterations.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidIrCameraParams`] if `params` has zero focal length or
    /// non-finite values.
    pub fn load_ir_camera_params(
        &mut self,
        params: IrCameraParams,
    ) -> Result<usize, Freenect2Error> {
        let divergence =
            IrCameraTables::compute_xz_into(&params, &mut self.x_table, &mut self.z_table)?;
        self.has_xz_tables = true;
        Ok(divergence)
    }

    /// Load precomputed `X`/`Z` tables (`512 * 424` elements each) into pre-allocated buffers.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidBufferLength`] if either slice does not have length
    /// `512 * 424`.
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
        self.x_table.copy_from_slice(x_table);
        self.z_table.copy_from_slice(z_table);
        self.has_xz_tables = true;
        Ok(())
    }

    /// Load a custom 2048-entry 11-bit-to-16-bit lookup table (`CpuDepthPacketProcessor::loadLookupTable`).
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
        self.lut11to16.copy_from_slice(lut);
        self.lut_f32 = self.lut11to16.map(f32::from);
        Ok(())
    }

    /// Loaded `X` table (`512 * 424`), if initialized.
    #[must_use]
    pub fn x_table(&self) -> Option<&[f32]> {
        self.has_xz_tables.then_some(&self.x_table)
    }

    /// Loaded `Z` table (`512 * 424`), if initialized.
    #[must_use]
    pub fn z_table(&self) -> Option<&[f32]> {
        self.has_xz_tables.then_some(&self.z_table)
    }

    /// Loaded trigonometry tables `[trig_table0, trig_table1, trig_table2]`, if `P0` tables are
    /// loaded.
    #[must_use]
    pub fn trig_tables(&self) -> Option<[&[[f32; 6]]; 3]> {
        self.has_p0_tables
            .then_some([&self.trig_table0, &self.trig_table1, &self.trig_table2])
    }

    /// Current 2048-entry 11-bit-to-16-bit lookup table.
    #[must_use]
    pub const fn lookup_table(&self) -> &[i16; DEPTH_LUT_SIZE] {
        &self.lut11to16
    }

    pub(crate) fn validate_process_args(
        &self,
        packet: &[u8],
        ir_len: usize,
        depth_len: usize,
    ) -> Result<(), Freenect2Error> {
        if !self.has_p0_tables {
            return Err(Freenect2Error::MissingCalibration(
                MissingCalibration::P0Tables,
            ));
        }
        if !self.has_xz_tables {
            return Err(Freenect2Error::MissingCalibration(
                MissingCalibration::XzTables,
            ));
        }
        if packet.len() < DEPTH_MIN_PACKET_BYTES {
            return Err(ProtocolError::PacketTooShort {
                min: DEPTH_MIN_PACKET_BYTES,
                actual: packet.len(),
            }
            .into());
        }
        for len in [ir_len, depth_len] {
            if len != DEPTH_PIXELS {
                return Err(Freenect2Error::InvalidBufferLength {
                    expected: DEPTH_PIXELS,
                    actual: len,
                });
            }
        }
        Ok(())
    }

    pub(crate) fn kde_xz_tables(&self) -> (&[f32], &[f32]) {
        (&self.x_table, &self.z_table)
    }

    /// Stream Stage 1 (and optional joint bilateral Filter 1) row-by-row inside one fused
    /// parallel scope, invoking `sink.on_row::<USE_FMA>(state, local_y, y, planes)` directly from
    /// L1/L2 cache with zero full-frame `stage1_planes` or `filtered_ab` DRAM roundtrips and full
    /// `pulp` ISA target-feature propagation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_stage1_filter1_streaming<B, S>(
        &mut self,
        packet: &[u8],
        ir_out: &mut [f32],
        depth_len: usize,
        n_workers: usize,
        bands: &[(usize, usize); MAX_TOF_WORKERS],
        band_states: &mut [Option<B>; MAX_TOF_WORKERS],
        sink: &S,
    ) -> Result<(), Freenect2Error>
    where
        B: Send,
        S: Stage1RowSink<B> + Sync,
    {
        self.validate_process_args(packet, ir_out.len(), depth_len)?;
        dispatch_stream_stage1_filter1(
            packet,
            &self.lut_f32,
            &self.z_table,
            &self.trig_aosoa,
            &self.params,
            self.config.enable_bilateral_filter,
            ir_out,
            &mut self.worker_scratch,
            n_workers,
            bands,
            band_states,
            sink,
        );
        Ok(())
    }

    /// Process one raw Kinect v2 `ToF` `DepthPacket` (`>= 9 * 298_496` bytes) into caller-provided
    /// `512x424` `ir_out` and `depth_out` buffers with zero heap allocations.
    ///
    /// Output pixels are ordered row-major `(y * 512 + x)` in standard top-to-bottom image order
    /// (vertically flipped via `423 - y` at output, matching `CpuDepthPacketProcessor::process`).
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Freenect2Error::MissingCalibration`] if `P0` or `X/Z` tables have not been loaded.
    /// - [`Freenect2Error::Protocol`] with [`ProtocolError::PacketTooShort`] if
    ///   `packet.len() < DEPTH_MIN_PACKET_BYTES`.
    /// - [`Freenect2Error::InvalidBufferLength`] if `ir_out.len() != 512 * 424` or
    ///   `depth_out.len() != 512 * 424`.
    pub fn process(
        &mut self,
        packet: &[u8],
        ir_out: &mut [f32],
        depth_out: &mut [f32],
    ) -> Result<(), Freenect2Error> {
        self.validate_process_args(packet, ir_out.len(), depth_out.len())?;
        dispatch_fused_bands(
            packet,
            &self.lut_f32,
            &self.x_table,
            &self.z_table,
            &self.trig_aosoa,
            &self.params,
            self.config.enable_bilateral_filter,
            self.config.enable_edge_aware_filter,
            ir_out,
            depth_out,
            &mut self.worker_scratch,
        );
        Ok(())
    }
}
