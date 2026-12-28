//! Calibration tables, configuration/parameter types, 11-bit pixel decoding, and `AoSoA`
//! trigonometry table generation for the CPU `ToF` depth processor.

#![forbid(unsafe_code)]

#[cfg(doc)]
use super::CpuDepthPacketProcessor;
use crate::error::{Freenect2Error, ProtocolError};
use crate::pool::MAX_COMPUTE_WORKERS;
use crate::types::{DEPTH_HEIGHT, DEPTH_PIXELS, DEPTH_WIDTH, IrCameraParams};

/// Number of entries in the 11-bit-to-16-bit depth measurement lookup table (`DepthPacketProcessor::LUT_SIZE`).
pub const DEPTH_LUT_SIZE: usize = 2048;

/// Number of 16-bit words per row in a packed 11-bit IR sub-frame (`512 * 11 / 16`).
pub const DEPTH_SUBFRAME_ROW_WORDS: usize = 352;

/// Number of bytes per row in a packed 11-bit IR sub-frame (`352 * 2`).
pub const DEPTH_SUBFRAME_ROW_BYTES: usize = DEPTH_SUBFRAME_ROW_WORDS * 2;

/// Byte length of one packed 11-bit `512x424` IR sub-frame (`512 * 424 * 11 / 8 = 298_496`).
pub const DEPTH_SUBFRAME_BYTES: usize = DEPTH_HEIGHT * DEPTH_SUBFRAME_ROW_BYTES;

/// Number of sub-frames read by Stage 1 of [`CpuDepthPacketProcessor`].
pub const DEPTH_STAGE1_SUBFRAMES: usize = 9;

/// Minimum depth packet byte length required by [`CpuDepthPacketProcessor::process`] (`9 * 298_496`).
pub const DEPTH_MIN_PACKET_BYTES: usize = DEPTH_STAGE1_SUBFRAMES * DEPTH_SUBFRAME_BYTES;

/// Total number of sub-frames in a full Kinect v2 depth packet (`DepthPacketStreamParser`).
pub const DEPTH_PACKET_SUBFRAMES: usize = 10;

/// Full Kinect v2 depth packet size in bytes (`10 * 298_496 = 2_984_960`).
pub const DEPTH_PACKET_BYTES: usize = DEPTH_PACKET_SUBFRAMES * DEPTH_SUBFRAME_BYTES;

pub(super) const SATURATED_RAW_MEASUREMENT: i16 = 32_767;
pub(super) const SATURATED_RAW_F32: f32 = 32_767.0_f32;
pub(super) const COLUMN_MASK_11BIT: u32 = 0x7FF;
const IR_TABLES_SCALING_FACTOR: f64 = 8192.0;
const IR_TABLES_UNAMBIGUOUS_DIST: f64 = 6250.0 / 3.0;
const UNDISTORT_MAX_ITERATIONS: usize = 100;
const UNDISTORT_EPS: f64 = f64::EPSILON * 16.0;
const P0_SCALE_RAD: f64 = 0.000_031 * std::f64::consts::PI;
pub(crate) const TWO_PI_F64: f64 = 2.0 * std::f64::consts::PI;

pub(super) const TRIG_CHUNK_LANES: usize = 16;
pub(super) const TRIG_CHUNKS_PER_ROW: usize = DEPTH_WIDTH / TRIG_CHUNK_LANES; // 32
/// Row-interleaved `AoSoA` trig layout: `[y][freq][chunk_16][plane 0..6][lane 0..16]`.
/// Eliminates the `868_352 B = 212 * 4096 B` 4K-aliasing & 18-stream TLB thrash of planar tables
/// while remaining 0-ULP bit-identical.
pub(super) const TRIG_AOSOA_ROW_STRIDE: usize = 3 * TRIG_CHUNKS_PER_ROW * 6 * TRIG_CHUNK_LANES; // 9216 f32s
pub(super) const TRIG_AOSOA_LEN: usize = DEPTH_HEIGHT * TRIG_AOSOA_ROW_STRIDE;
pub(crate) const MAX_TOF_WORKERS: usize = MAX_COMPUTE_WORKERS;
/// Padded scanline width (`528`): active pixel `x in 0..512` lives at index `x + 1`, with
/// zeroed guard lanes at `0` and `513..528` so 8-wide and 16-wide SIMD windows never need tail
/// loops or per-pixel bounds checks.
pub(crate) const PAD_WIDTH: usize = DEPTH_WIDTH + 16;

#[derive(Clone, Copy)]
pub(super) struct ColumnBitAddress {
    pub(super) byte_offset: usize,
    pub(super) shift: u8,
}

const fn build_column_bit_addresses() -> [ColumnBitAddress; DEPTH_WIDTH] {
    let mut table = [ColumnBitAddress {
        byte_offset: 0,
        shift: 0,
    }; DEPTH_WIDTH];
    let mut x = 1;
    while x <= 510 {
        let col_perm = (x >> 2) + ((x & 0x3) << 7);
        let bit_pos = col_perm * 11;
        let word_idx = bit_pos >> 4;
        #[allow(clippy::cast_possible_truncation)]
        let shift = (bit_pos & 15) as u8;
        table[x] = ColumnBitAddress {
            byte_offset: word_idx * 2,
            shift,
        };
        x += 1;
    }
    table
}

pub(super) const COLUMN_BIT_ADDRS: [ColumnBitAddress; DEPTH_WIDTH] = build_column_bit_addresses();

pub(crate) fn validate_ir_camera_params(params: &IrCameraParams) -> Result<(), Freenect2Error> {
    let all_finite = [
        params.fx, params.fy, params.cx, params.cy, params.k1, params.k2, params.k3, params.p1,
        params.p2,
    ]
    .iter()
    .all(|v| v.is_finite());

    if !all_finite {
        return Err(Freenect2Error::InvalidIrCameraParams {
            reason: "all parameters must be finite",
        });
    }
    if params.fx == 0.0 || params.fy == 0.0 {
        return Err(Freenect2Error::InvalidIrCameraParams {
            reason: "focal lengths fx and fy must be non-zero",
        });
    }
    Ok(())
}

/// Precomputed IR camera projection and LUT tables (`IrCameraTables` in `libfreenect2.cpp`).
#[derive(Debug, Clone, PartialEq)]
pub struct IrCameraTables {
    params: IrCameraParams,
    x_table: Box<[f32]>,
    z_table: Box<[f32]>,
    lut: [i16; DEPTH_LUT_SIZE],
    divergence_count: usize,
}

impl IrCameraTables {
    /// Build `xtable`, `ztable`, and `lut11to16` from `IrCameraParams`.
    ///
    /// Matches `IrCameraTables::IrCameraTables` in `reference/libfreenect2/src/libfreenect2.cpp`.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidIrCameraParams`] if any parameter is non-finite or if
    /// `fx` or `fy` is zero.
    pub fn new(params: IrCameraParams) -> Result<Self, Freenect2Error> {
        let mut x_table = vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice();
        let mut z_table = vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice();
        let divergence_count = Self::compute_xz_into(&params, &mut x_table, &mut z_table)?;
        Ok(Self {
            params,
            x_table,
            z_table,
            lut: Self::build_lookup_table(),
            divergence_count,
        })
    }

    /// Compute `x_table` (`512 * 424`) and `z_table` (`512 * 424`) into caller-provided slices
    /// without allocating.
    ///
    /// Returns the number of pixels where Newton undistortion did not converge within
    /// `100` iterations (`divergence` in `IrCameraTables`).
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidBufferLength`] if either slice does not have length
    /// `512 * 424`, or [`Freenect2Error::InvalidIrCameraParams`] if `params` has zero focal length
    /// or non-finite values.
    #[allow(clippy::cast_possible_truncation)]
    pub fn compute_xz_into(
        params: &IrCameraParams,
        x_table: &mut [f32],
        z_table: &mut [f32],
    ) -> Result<usize, Freenect2Error> {
        for len in [x_table.len(), z_table.len()] {
            if len != DEPTH_PIXELS {
                return Err(Freenect2Error::InvalidBufferLength {
                    expected: DEPTH_PIXELS,
                    actual: len,
                });
            }
        }
        validate_ir_camera_params(params)?;

        let fx = f64::from(params.fx);
        let fy = f64::from(params.fy);
        let cx = f64::from(params.cx);
        let cy = f64::from(params.cy);

        let mut divergence_count = 0_usize;
        for yi in 0..DEPTH_HEIGHT {
            let yd = (f64::from(u16::try_from(yi).unwrap_or(0)) + 0.5 - cy) / fy;
            let row_off = yi * DEPTH_WIDTH;
            for xi in 0..DEPTH_WIDTH {
                let xd = (f64::from(u16::try_from(xi).unwrap_or(0)) + 0.5 - cx) / fx;
                let (xu, yu, converged) = Self::undistort(params, xd, yd);
                if !converged {
                    divergence_count += 1;
                }
                let idx = row_off + xi;
                // Intentional f64 -> f32 narrowing matching `IrCameraTables` in `libfreenect2.cpp`.
                x_table[idx] = (IR_TABLES_SCALING_FACTOR * xu) as f32;
                z_table[idx] =
                    (IR_TABLES_UNAMBIGUOUS_DIST / (xu * xu + yu * yu + 1.0).sqrt()) as f32;
            }
        }
        Ok(divergence_count)
    }

    /// Build the 2048-entry piecewise-exponential 11-bit-to-16-bit lookup table (`lut11to16`).
    #[must_use]
    pub const fn build_lookup_table() -> [i16; DEPTH_LUT_SIZE] {
        let mut lut = [0_i16; DEPTH_LUT_SIZE];
        let mut y: i16 = 0;
        let mut x: usize = 0;
        while x < 1024 {
            let shift = if x >= 128 { (x / 128) - 1 } else { 0 };
            #[allow(clippy::cast_possible_truncation)]
            let inc = (1_i32 << shift) as i16;
            lut[x] = y;
            lut[1024 + x] = -y;
            y += inc;
            x += 1;
        }
        lut[1024] = SATURATED_RAW_MEASUREMENT;
        lut
    }

    /// Forward Brown-Conrady distortion model (`IrCameraTables::distort`).
    #[must_use]
    pub fn distort(params: &IrCameraParams, x: f64, y: f64) -> (f64, f64) {
        let k1 = f64::from(params.k1);
        let k2 = f64::from(params.k2);
        let k3 = f64::from(params.k3);
        let p1 = f64::from(params.p1);
        let p2 = f64::from(params.p2);

        let x2 = x * x;
        let y2 = y * y;
        let r2 = x2 + y2;
        let xy = x * y;
        let kr = ((k3 * r2 + k2) * r2 + k1) * r2 + 1.0;
        let xd = x * kr + p2 * (r2 + 2.0 * x2) + 2.0 * p1 * xy;
        let yd = y * kr + p1 * (r2 + 2.0 * y2) + 2.0 * p2 * xy;
        (xd, yd)
    }

    /// Inverse distortion via Newton's method (`IrCameraTables::undistort`).
    ///
    /// Returns `(xu, yu, converged)` where `converged` is `true` if `iter < 100`.
    #[must_use]
    pub fn undistort(params: &IrCameraParams, x_in: f64, y_in: f64) -> (f64, f64, bool) {
        let k1 = f64::from(params.k1);
        let k2 = f64::from(params.k2);
        let k3 = f64::from(params.k3);
        let p1 = f64::from(params.p1);
        let p2 = f64::from(params.p2);

        let mut xu = x_in;
        let mut yu = y_in;
        let mut last_x = xu;
        let mut last_y = yu;

        for _ in 0..UNDISTORT_MAX_ITERATIONS {
            let x2 = xu * xu;
            let y2 = yu * yu;
            let x2y2 = x2 + y2;
            let x2y22 = x2y2 * x2y2;
            let x2y23 = x2y2 * x2y22;
            let xy = xu * yu;

            let ja = k3 * x2y23
                + (k2 + 6.0 * k3 * x2) * x2y22
                + (k1 + 4.0 * k2 * x2) * x2y2
                + 2.0 * k1 * x2
                + 6.0 * p2 * xu
                + 2.0 * p1 * yu
                + 1.0;
            let jb = 6.0 * k3 * xy * x2y22
                + 4.0 * k2 * xy * x2y2
                + 2.0 * k1 * xy
                + 2.0 * p1 * xu
                + 2.0 * p2 * yu;
            let jc = jb;
            let jd = k3 * x2y23
                + (k2 + 6.0 * k3 * y2) * x2y22
                + (k1 + 4.0 * k2 * y2) * x2y2
                + 2.0 * k1 * y2
                + 2.0 * p2 * xu
                + 6.0 * p1 * yu
                + 1.0;

            let jdet = 1.0 / (ja * jd - jb * jc);
            let inv00 = jd * jdet;
            let inv01 = -jb * jdet;
            let inv10 = -jc * jdet;
            let inv11 = ja * jdet;

            let kr = ((k3 * x2y2 + k2) * x2y2 + k1) * x2y2 + 1.0;
            let dist_x = xu * kr + p2 * (x2y2 + 2.0 * x2) + 2.0 * p1 * xy;
            let dist_y = yu * kr + p1 * (x2y2 + 2.0 * y2) + 2.0 * p2 * xy;
            let err_x = dist_x - x_in;
            let err_y = dist_y - y_in;

            xu -= inv00 * err_x + inv01 * err_y;
            yu -= inv10 * err_x + inv11 * err_y;

            if (xu - last_x).abs() <= UNDISTORT_EPS && (yu - last_y).abs() <= UNDISTORT_EPS {
                return (xu, yu, true);
            }
            last_x = xu;
            last_y = yu;
        }

        (xu, yu, false)
    }

    /// Source `IrCameraParams` used to generate these tables.
    #[must_use]
    pub const fn params(&self) -> &IrCameraParams {
        &self.params
    }

    /// `X` projection table (`512 * 424` `f32`).
    #[must_use]
    pub fn x_table(&self) -> &[f32] {
        &self.x_table
    }

    /// `Z` projection table (`512 * 424` `f32`).
    #[must_use]
    pub fn z_table(&self) -> &[f32] {
        &self.z_table
    }

    /// 2048-entry 11-bit-to-16-bit lookup table (`lut11to16`).
    #[must_use]
    pub const fn lookup_table(&self) -> &[i16; DEPTH_LUT_SIZE] {
        &self.lut
    }

    /// Number of pixels whose Newton undistortion did not converge within 100 iterations.
    #[must_use]
    pub const fn divergence_count(&self) -> usize {
        self.divergence_count
    }
}

/// High-level depth processing configuration (`Freenect2Device::Config`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DepthProcessorConfig {
    /// Minimum depth clipping threshold in meters (`MinDepth`, default `0.5`).
    pub min_depth: f32,
    /// Maximum depth clipping threshold in meters (`MaxDepth`, default `4.5`).
    pub max_depth: f32,
    /// Enable Stage 1 joint bilateral filter (`EnableBilateralFilter`, default `true`).
    pub enable_bilateral_filter: bool,
    /// Enable Stage 2 edge-aware depth filter (`EnableEdgeAwareFilter`, default `true`).
    pub enable_edge_aware_filter: bool,
}

impl Default for DepthProcessorConfig {
    fn default() -> Self {
        Self {
            min_depth: 0.5,
            max_depth: 4.5,
            enable_bilateral_filter: true,
            enable_edge_aware_filter: true,
        }
    }
}

/// Low-level CPU `ToF` algorithm parameters (`DepthPacketProcessor::Parameters` in `depth_packet_processor.cpp`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DepthProcessorParams {
    /// Global IR amplitude multiplier (`ab_multiplier`).
    pub ab_multiplier: f32,
    /// Per-frequency IR multipliers (`ab_multiplier_per_frq[3]`).
    pub ab_multiplier_per_frq: [f32; 3],
    /// IR output frame scaling factor (`ab_output_multiplier`).
    pub ab_output_multiplier: f32,
    /// Modulation phases in radians (`phase_in_rad[3]`).
    pub phase_in_rad: [f32; 3],
    /// Joint bilateral filter AB amplitude threshold (`joint_bilateral_ab_threshold`).
    pub joint_bilateral_ab_threshold: f32,
    /// Joint bilateral max accumulated edge distance (`joint_bilateral_max_edge`).
    pub joint_bilateral_max_edge: f32,
    /// Joint bilateral exponent (`joint_bilateral_exp`).
    pub joint_bilateral_exp: f32,
    /// 3x3 Gaussian spatial kernel (`gaussian_kernel[9]`).
    pub gaussian_kernel: [f32; 9],
    /// Constant phase offset (`phase_offset`).
    pub phase_offset: f32,
    /// Unambiguous distance in millimeters (`unambigious_dist` in C++, `2083.333`).
    pub unambiguous_dist: f32,
    /// Minimum per-frequency IR amplitude threshold (`individual_ab_threshold`).
    pub individual_ab_threshold: f32,
    /// Minimum summed IR amplitude threshold (`ab_threshold`).
    pub ab_threshold: f32,
    /// Dealiasing confidence slope (`ab_confidence_slope`).
    pub ab_confidence_slope: f32,
    /// Dealiasing confidence offset (`ab_confidence_offset`).
    pub ab_confidence_offset: f32,
    /// Minimum dealiasing confidence clamp (`min_dealias_confidence`).
    pub min_dealias_confidence: f32,
    /// Maximum dealiasing confidence clamp (`max_dealias_confidence`).
    pub max_dealias_confidence: f32,
    /// Minimum neighborhood average IR value for edge std-dev normalization (`edge_ab_avg_min_value`).
    pub edge_ab_avg_min_value: f32,
    /// Edge-aware filter normalized IR std-dev threshold (`edge_ab_std_dev_threshold`).
    pub edge_ab_std_dev_threshold: f32,
    /// Edge-aware close delta threshold in mm (`edge_close_delta_threshold`).
    pub edge_close_delta_threshold: f32,
    /// Edge-aware far delta threshold in mm (`edge_far_delta_threshold`).
    pub edge_far_delta_threshold: f32,
    /// Edge-aware max delta threshold in mm (`edge_max_delta_threshold`).
    pub edge_max_delta_threshold: f32,
    /// Edge-aware average delta threshold in mm (`edge_avg_delta_threshold`).
    pub edge_avg_delta_threshold: f32,
    /// Maximum edge count threshold (`max_edge_count`).
    pub max_edge_count: f32,
    /// Minimum depth in millimeters (`min_depth`).
    pub min_depth: f32,
    /// Maximum depth in millimeters (`max_depth`).
    pub max_depth: f32,
}

impl Default for DepthProcessorParams {
    fn default() -> Self {
        Self {
            ab_multiplier: 0.666_666_7,
            ab_multiplier_per_frq: [1.322_581, 1.0, 1.612_903],
            ab_output_multiplier: 16.0,
            phase_in_rad: [0.0, 2.094_395, 4.188_79],
            joint_bilateral_ab_threshold: 3.0,
            joint_bilateral_max_edge: 2.5,
            joint_bilateral_exp: 5.0,
            gaussian_kernel: [
                0.106_997_3,
                0.113_109_8,
                0.106_997_3,
                0.113_109_8,
                0.119_571_6,
                0.113_109_8,
                0.106_997_3,
                0.113_109_8,
                0.106_997_3,
            ],
            phase_offset: 0.0,
            unambiguous_dist: 2083.333,
            individual_ab_threshold: 3.0,
            ab_threshold: 10.0,
            ab_confidence_slope: -0.533_057_8,
            ab_confidence_offset: 0.769_489_4,
            min_dealias_confidence: 0.349_065_9,
            max_dealias_confidence: 0.610_865_3,
            edge_ab_avg_min_value: 50.0,
            edge_ab_std_dev_threshold: 0.05,
            edge_close_delta_threshold: 50.0,
            edge_far_delta_threshold: 30.0,
            edge_max_delta_threshold: 100.0,
            edge_avg_delta_threshold: 0.0,
            max_edge_count: 5.0,
            min_depth: 500.0,
            max_depth: 4500.0,
        }
    }
}

/// Decode a single packed 11-bit IR pixel sample through `lut11to16` (`CpuDepthPacketProcessorImpl::decodePixelMeasurement`).
///
/// Border pixels (`x < 1 || x > 510 || y >= 424`) return `lut[0]`.
///
/// # Errors
///
/// Returns [`Freenect2Error::Protocol`] with [`ProtocolError::PacketTooShort`] if `packet` does
/// not contain sub-frame `sub` (`packet.len() < (sub + 1) * DEPTH_SUBFRAME_BYTES`).
pub fn decode_pixel_measurement(
    packet: &[u8],
    lut: &[i16; DEPTH_LUT_SIZE],
    sub: usize,
    x: usize,
    y: usize,
) -> Result<i16, Freenect2Error> {
    let required = sub
        .checked_add(1)
        .and_then(|n| n.checked_mul(DEPTH_SUBFRAME_BYTES))
        .unwrap_or(usize::MAX);
    if packet.len() < required {
        return Err(ProtocolError::PacketTooShort {
            min: required,
            actual: packet.len(),
        }
        .into());
    }
    if !(1..=510).contains(&x) || y >= DEPTH_HEIGHT {
        return Ok(lut[0]);
    }
    let addr = COLUMN_BIT_ADDRS[x];
    let src_row = if y < 212 { y + 212 } else { 423 - y };
    let base = sub * DEPTH_SUBFRAME_BYTES + src_row * DEPTH_SUBFRAME_ROW_BYTES + addr.byte_offset;
    let raw = u32::from_le_bytes([
        packet[base],
        packet[base + 1],
        packet[base + 2],
        packet[base + 3],
    ]);
    let idx = ((raw >> addr.shift) & COLUMN_MASK_11BIT) as usize;
    Ok(lut[idx])
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn fill_trig_table(
    freq: usize,
    p0_table: &[u16],
    phase_in_rad: [f32; 3],
    trig_table: &mut [[f32; 6]],
    trig_aosoa: &mut [f32],
) {
    for y in 0..DEPTH_HEIGHT {
        let row_px = y * DEPTH_WIDTH;
        let row_base =
            y * TRIG_AOSOA_ROW_STRIDE + freq * (TRIG_CHUNKS_PER_ROW * 6 * TRIG_CHUNK_LANES);
        for chunk in 0..TRIG_CHUNKS_PER_ROW {
            let x_base = chunk * TRIG_CHUNK_LANES;
            let c_base = row_base + chunk * (6 * TRIG_CHUNK_LANES);
            for lane in 0..TRIG_CHUNK_LANES {
                let idx = row_px + x_base + lane;
                let p0_val = p0_table[idx];
                // Intentional f64 -> f32 narrowing matching `fillTrigTable` in `cpu_depth_packet_processor.cpp`.
                let p0 = (-f64::from(p0_val) * P0_SCALE_RAD) as f32;
                let tmp0 = p0 + phase_in_rad[0];
                let tmp1 = p0 + phase_in_rad[1];
                let tmp2 = p0 + phase_in_rad[2];
                let row = [
                    tmp0.cos(),
                    tmp1.cos(),
                    tmp2.cos(),
                    (-tmp0).sin(),
                    (-tmp1).sin(),
                    (-tmp2).sin(),
                ];
                trig_table[idx] = row;
                trig_aosoa[c_base + lane] = row[0];
                trig_aosoa[c_base + TRIG_CHUNK_LANES + lane] = row[1];
                trig_aosoa[c_base + 2 * TRIG_CHUNK_LANES + lane] = row[2];
                trig_aosoa[c_base + 3 * TRIG_CHUNK_LANES + lane] = row[3];
                trig_aosoa[c_base + 4 * TRIG_CHUNK_LANES + lane] = row[4];
                trig_aosoa[c_base + 5 * TRIG_CHUNK_LANES + lane] = row[5];
            }
        }
    }
}
