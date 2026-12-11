#![forbid(unsafe_code)]

use crate::calibration::{P0Tables, parse_p0_tables_into};
use crate::error::{Freenect2Error, MissingCalibration, ProtocolError};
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

const SATURATED_RAW_MEASUREMENT: i16 = 32_767;
const COLUMN_MASK_11BIT: u32 = 0x7FF;
const IR_TABLES_SCALING_FACTOR: f64 = 8192.0;
const IR_TABLES_UNAMBIGUOUS_DIST: f64 = 6250.0 / 3.0;
const UNDISTORT_MAX_ITERATIONS: usize = 100;
const UNDISTORT_EPS: f64 = f64::EPSILON * 16.0;
const P0_SCALE_RAD: f64 = 0.000_031 * std::f64::consts::PI;
pub(crate) const TWO_PI_F64: f64 = 2.0 * std::f64::consts::PI;

#[derive(Clone, Copy)]
struct ColumnBitAddress {
    byte_offset: usize,
    shift: u8,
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

const COLUMN_BIT_ADDRS: [ColumnBitAddress; DEPTH_WIDTH] = build_column_bit_addresses();

/// C++ `std::min` (`b < a ? b : a`), preserving `a` if either operand is `NaN`.
#[inline]
pub(crate) fn cpp_min(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

/// C++ `std::max` (`a < b ? b : a`), preserving `a` if either operand is `NaN`.
#[inline]
pub(crate) fn cpp_max(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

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

const SATURATED_RAW_F32: f32 = 32_767.0_f32;
const TRIG_PLANAR_STRIDE: usize = DEPTH_PIXELS * 18;
pub(crate) const MAX_TOF_WORKERS: usize = 8;
/// Padded scanline width (`520`): active pixel `x in 0..512` lives at index `x + 1`, with
/// zeroed guard lanes at `0` and `513..520` so 8-wide SIMD windows never need tail loops or
/// per-pixel bounds checks.
pub(crate) const PAD_WIDTH: usize = DEPTH_WIDTH + 8;

/// Unpack all `512` packed 11-bit samples from one `704`-byte subframe row into `out`,
/// mapping directly through the preconverted `f32` `lut11to16` and applying border sentinel
/// `lut_f32[0]` at `x = 0` and `x = 511`. Zero bounds checks in the inner loop.
#[inline]
fn unpack_subframe_row_lut_f32(
    row: &[u8; DEPTH_SUBFRAME_ROW_BYTES],
    lut_f32: &[f32; DEPTH_LUT_SIZE],
    out: &mut [f32; DEPTH_WIDTH],
) {
    const MASK: u64 = 0x7FF;
    let (banks, _) = row.as_chunks::<176>();
    for (g, bank) in banks.iter().enumerate() {
        let (chunks11, _) = bank.as_chunks::<11>();
        for (c, dst32) in chunks11.iter().zip(out.as_chunks_mut::<32>().0) {
            let lo = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            let hi = u64::from_le_bytes([c[6], c[7], c[8], c[9], c[10], 0, 0, 0]) >> 7;
            dst32[g] = lut_f32[(lo & MASK) as usize];
            dst32[g + 4] = lut_f32[((lo >> 11) & MASK) as usize];
            dst32[g + 8] = lut_f32[((lo >> 22) & MASK) as usize];
            dst32[g + 12] = lut_f32[((lo >> 33) & MASK) as usize];
            dst32[g + 16] = lut_f32[((lo >> 44) & MASK) as usize];
            dst32[g + 20] = lut_f32[(hi & MASK) as usize];
            dst32[g + 24] = lut_f32[((hi >> 11) & MASK) as usize];
            dst32[g + 28] = lut_f32[((hi >> 22) & MASK) as usize];
        }
    }
    out[0] = lut_f32[0];
    out[DEPTH_WIDTH - 1] = lut_f32[0];
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn fill_trig_table(
    p0_table: &[u16],
    phase_in_rad: [f32; 3],
    trig_table: &mut [[f32; 6]],
    trig_planar: &mut [f32],
) {
    let (p_cos0, rest) = trig_planar.split_at_mut(DEPTH_PIXELS);
    let (p_cos1, rest) = rest.split_at_mut(DEPTH_PIXELS);
    let (p_cos2, rest) = rest.split_at_mut(DEPTH_PIXELS);
    let (p_sin0, rest) = rest.split_at_mut(DEPTH_PIXELS);
    let (p_sin1, p_sin2) = rest.split_at_mut(DEPTH_PIXELS);

    for (idx, (&p0_val, dst)) in p0_table.iter().zip(trig_table.iter_mut()).enumerate() {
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
        *dst = row;
        p_cos0[idx] = row[0];
        p_cos1[idx] = row[1];
        p_cos2[idx] = row[2];
        p_sin0[idx] = row[3];
        p_sin1[idx] = row[4];
        p_sin2[idx] = row[5];
    }
}

/// Exact SSE2/AVX2 branchless `floor(x)` for `|x| < 4_194_304.0`.
#[inline(always)]
fn fast_floor_small(x: f32) -> f32 {
    const MAGIC: f32 = 12_582_912.0;
    let r = (x + MAGIC) - MAGIC;
    if r > x { r - 1.0_f32 } else { r }
}

/// Pure branchless 8-lane `exp(x)` (Cody-Waite range reduction + degree-6 Chebyshev polynomial,
/// max relative error `< 2e-9`, `exp(0.0) == 1.0` bit-exact) clamped to `[-87.0, 88.0]`.
///
/// Uses pure `fcmp + select` with no `f32::clamp` and no short-circuit branches so LLVM emits
/// 100% packed SSE2/AVX2 `maxps/minps/mulps/addps/pslld/paddd`.
#[inline(always)]
#[allow(
    clippy::excessive_precision,
    clippy::approx_constant,
    clippy::many_single_char_names
)]
fn fast_exp_clamped_x8(x: [f32; 8]) -> [f32; 8] {
    const INV_LN2: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    const MAGIC: f32 = 12_582_912.0;
    const MAGIC_SUB: u32 = 0x4B40_0000 - 127;
    const C0: f32 = 1.0_f32;
    const C1: f32 = 1.0_f32;
    const C2: f32 = 0.500_000_06_f32;
    const C3: f32 = 0.166_664_15_f32;
    const C4: f32 = 0.041_666_35_f32;
    const C5: f32 = 0.008_375_126_f32;
    const C6: f32 = 0.001_394_111_f32;

    let mut out = [0.0_f32; 8];
    for i in 0..8 {
        let xi = x[i];
        let xc = if xi > -87.0_f32 { xi } else { -87.0_f32 };
        let xc = if xc < 88.0_f32 { xc } else { 88.0_f32 };
        let shifted = xc * INV_LN2 + MAGIC;
        let k_bits = shifted.to_bits().wrapping_sub(MAGIC_SUB) << 23;
        let kf = shifted - MAGIC;
        let rem = (xc - kf * LN2_HI) - kf * LN2_LO;
        let poly = C0 + rem * (C1 + rem * (C2 + rem * (C3 + rem * (C4 + rem * (C5 + rem * C6)))));
        out[i] = poly * f32::from_bits(k_bits);
    }
    out
}

/// Pure branchless 8-lane `ln(x)` for positive finite `x` (mantissa fold into `[sqrt(0.5), sqrt(2)]`
/// + degree-7 odd Chebyshev on `(m-1)/(m+1)`, max error `< 1e-7`).
#[inline(always)]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::excessive_precision
)]
fn fast_ln_pos_x8(x: [f32; 8]) -> [f32; 8] {
    const LN2: f32 = std::f32::consts::LN_2;
    const C1: f32 = 0.333_334_08_f32;
    const C2: f32 = 0.199_874_25_f32;
    const C3: f32 = 0.149_621_95_f32;

    let mut out = [0.0_f32; 8];
    for i in 0..8 {
        let xi = x[i];
        let xc = if xi > f32::MIN_POSITIVE {
            xi
        } else {
            f32::MIN_POSITIVE
        };
        let bits = xc.to_bits();
        let adj = u32::from((bits & 0x007F_FFFF) >= 0x0035_04F3);
        let k = ((bits >> 23).cast_signed() - 127) + adj.cast_signed();
        let m_bits = ((bits & 0x007F_FFFF) | 0x3F80_0000) - (adj << 23);
        let mant = f32::from_bits(m_bits);
        let ratio = (mant - 1.0_f32) / (mant + 1.0_f32);
        let ratio2 = ratio * ratio;
        let poly = 1.0_f32 + ratio2 * (C1 + ratio2 * (C2 + ratio2 * C3));
        out[i] = (k as f32) * LN2 + 2.0_f32 * ratio * poly;
    }
    out
}

/// Branchless 8-lane `atan2(y, x)` wrapped to `[0, 2*pi)` using `tan(pi/8)` range folding and
/// `f64` internal degree-11 Chebyshev approximation (`max error < 2.3e-10` rad).
#[inline(always)]
#[allow(clippy::cast_possible_truncation, clippy::many_single_char_names)]
pub(crate) fn fast_atan2_wrap_x8(y: [f32; 8], x: [f32; 8]) -> [f32; 8] {
    const PI: f64 = std::f64::consts::PI;
    const FRAC_PI_2: f64 = std::f64::consts::FRAC_PI_2;
    const FRAC_PI_4: f64 = std::f64::consts::FRAC_PI_4;
    const TAN_PI_8: f64 = 0.414_213_562_373_095_03;
    const A0: f64 = 9.999_999_993_712_283e-1;
    const A1: f64 = -3.333_330_689_304_866e-1;
    const A2: f64 = 1.999_818_304_109_421e-1;
    const A3: f64 = -1.423_953_266_986_786_3e-1;
    const A4: f64 = 1.056_982_880_778_200_7e-1;
    const A5: f64 = -6.026_305_230_232_755_6e-2;

    let mut out = [0.0_f32; 8];
    for i in 0..8 {
        let fx = f64::from(x[i]);
        let fy = f64::from(y[i]);
        let abs_x = fx.abs();
        let abs_y = fy.abs();
        let mn = if abs_x < abs_y { abs_x } else { abs_y };
        let mx = if abs_x > abs_y { abs_x } else { abs_y };
        let safe_mx = if mx > 0.0 { mx } else { 1.0 };
        let ratio = mn / safe_mx;
        let fold = ratio > TAN_PI_8;
        let arg = if fold {
            (ratio - 1.0) / (ratio + 1.0)
        } else {
            ratio
        };
        let sq = arg * arg;
        let poly = arg * (A0 + sq * (A1 + sq * (A2 + sq * (A3 + sq * (A4 + sq * A5)))))
            + if fold { FRAC_PI_4 } else { 0.0 };
        let mut ang = if abs_y > abs_x {
            FRAC_PI_2 - poly
        } else {
            poly
        };
        if fx < 0.0 {
            ang = PI - ang;
        }
        let phase = if fy < 0.0 {
            (f64::from(-(ang as f32)) + TWO_PI_F64) as f32
        } else {
            ang as f32
        };
        out[i] = if mx == 0.0 || phase >= (TWO_PI_F64 as f32) {
            0.0_f32
        } else {
            phase
        };
    }
    out
}

/// Fused Stage 1 demodulation for one frequency row, optionally writing normalized `(n2, na, nb)`
/// directly from the same `sqrt` so `normalize_row_512` is completely eliminated.
#[inline]
#[allow(clippy::too_many_arguments, clippy::similar_names)]
fn stage1_freq_row_norm<const WITH_NORM: bool>(
    tc0: &[f32; DEPTH_WIDTH],
    tc1: &[f32; DEPTH_WIDTH],
    tc2: &[f32; DEPTH_WIDTH],
    ts0: &[f32; DEPTH_WIDTH],
    ts1: &[f32; DEPTH_WIDTH],
    ts2: &[f32; DEPTH_WIDTH],
    zr: &[f32; DEPTH_WIDTH],
    m0: &[f32; DEPTH_WIDTH],
    m1: &[f32; DEPTH_WIDTH],
    m2: &[f32; DEPTH_WIDTH],
    frq_mult: f32,
    ab_mult: f32,
    out_a: &mut [f32; PAD_WIDTH],
    out_b: &mut [f32; PAD_WIDTH],
    out_n2: &mut [f32; PAD_WIDTH],
    out_na: &mut [f32; PAD_WIDTH],
    out_nb: &mut [f32; PAD_WIDTH],
    ir_acc: &mut [f32; DEPTH_WIDTH],
) {
    let oa = &mut out_a[1..=DEPTH_WIDTH];
    let ob = &mut out_b[1..=DEPTH_WIDTH];
    let on2 = &mut out_n2[1..=DEPTH_WIDTH];
    let ona = &mut out_na[1..=DEPTH_WIDTH];
    let onb = &mut out_nb[1..=DEPTH_WIDTH];

    for chunk in 0..(DEPTH_WIDTH / 8) {
        let base = chunk * 8;
        for lane in 0..8 {
            let x = base + lane;
            let valid_z = zr[x] > 0.0_f32;
            let v0 = m0[x];
            let v1 = m1[x];
            let v2 = m2[x];
            let sat = v0 == SATURATED_RAW_F32 || v1 == SATURATED_RAW_F32 || v2 == SATURATED_RAW_F32;

            let a = (tc0[x] * v0 + tc1[x] * v1 + tc2[x] * v2) * frq_mult;
            let b = (ts0[x] * v0 + ts1[x] * v1 + ts2[x] * v2) * frq_mult;
            let n2 = a * a + b * b;
            let n = n2.sqrt();
            let amp = n * ab_mult;

            let ok = valid_z && !sat;
            let a_out = if ok { a } else { 0.0_f32 };
            let b_out = if ok { b } else { 0.0_f32 };
            oa[x] = a_out;
            ob[x] = b_out;
            if WITH_NORM {
                let n2_out = if ok { n2 } else { 0.0_f32 };
                let has_norm = ok && n2 > 0.0_f32;
                let inv = 1.0_f32 / (if has_norm { n } else { 1.0_f32 });
                on2[x] = n2_out;
                ona[x] = if has_norm { a * inv } else { 0.0_f32 };
                onb[x] = if has_norm { b * inv } else { 0.0_f32 };
            }
            ir_acc[x] += if !valid_z {
                0.0_f32
            } else if sat {
                65_535.0_f32
            } else {
                amp
            };
        }
    }
}

/// C++ `libfreenect2` literal `1.442695f` used in stage-1 bilateral exponential scaling.
#[allow(clippy::approx_constant)]
const CPP_BILATERAL_LOG2_E: f32 = 1.442_695_f32;

/// Pure branchless 8-lane undirected edge weight + phase-distance computation.
///
/// Uses non-short-circuiting `&` on `bool` so LLVM lowers the entire loop to packed SSE2/AVX2
/// with zero scalar branches. Leverages `fast_exp_clamped_x8(0.0) == 1.0` bit-exact.
#[allow(
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::inline_always,
    clippy::needless_bitwise_bool,
    clippy::manual_midpoint
)]
#[inline(always)]
fn edge_pair_wd_x8(
    cur_n2: &[f32],
    cur_na: &[f32],
    cur_nb: &[f32],
    nbr_n2: &[f32],
    nbr_na: &[f32],
    nbr_nb: &[f32],
    base_threshold: f32,
    exp_scale: f32,
    out_w: &mut [f32],
    out_d: &mut [f32],
) {
    let cn2: &[f32; 8] = cur_n2[..8].try_into().unwrap_or(&[0.0; 8]);
    let cna: &[f32; 8] = cur_na[..8].try_into().unwrap_or(&[0.0; 8]);
    let cnb: &[f32; 8] = cur_nb[..8].try_into().unwrap_or(&[0.0; 8]);
    let nn2: &[f32; 8] = nbr_n2[..8].try_into().unwrap_or(&[0.0; 8]);
    let nna: &[f32; 8] = nbr_na[..8].try_into().unwrap_or(&[0.0; 8]);
    let nnb: &[f32; 8] = nbr_nb[..8].try_into().unwrap_or(&[0.0; 8]);

    let mut d_arr = [0.0_f32; 8];
    let mut args = [0.0_f32; 8];
    for i in 0..8 {
        let act = (cn2[i] >= base_threshold) & (nn2[i] >= base_threshold);
        let d = (-(nna[i] * cna[i] + nnb[i] * cnb[i]) + 1.0_f32) * 0.5_f32;
        d_arr[i] = d;
        args[i] = if act { exp_scale * d } else { 0.0_f32 };
    }
    let exps = fast_exp_clamped_x8(args);
    out_d[..8].copy_from_slice(&d_arr);
    out_w[..8].copy_from_slice(&exps);
}

#[allow(clippy::too_many_arguments, clippy::similar_names)]
#[inline]
fn compute_edge_dir_padded(
    cur_n2: &[f32; PAD_WIDTH],
    cur_na: &[f32; PAD_WIDTH],
    cur_nb: &[f32; PAD_WIDTH],
    nbr_n2: &[f32; PAD_WIDTH],
    nbr_na: &[f32; PAD_WIDTH],
    nbr_nb: &[f32; PAD_WIDTH],
    nbr_shift: usize,
    base_threshold: f32,
    exp_scale: f32,
    out_w: &mut [f32; PAD_WIDTH],
    out_d: &mut [f32; PAD_WIDTH],
) {
    for chunk in 0..(DEPTH_WIDTH / 8) {
        let p = 1 + chunk * 8;
        let q = nbr_shift + chunk * 8;
        edge_pair_wd_x8(
            &cur_n2[p..p + 8],
            &cur_na[p..p + 8],
            &cur_nb[p..p + 8],
            &nbr_n2[q..q + 8],
            &nbr_na[q..q + 8],
            &nbr_nb[q..q + 8],
            base_threshold,
            exp_scale,
            &mut out_w[p..p + 8],
            &mut out_d[p..p + 8],
        );
    }
}

/// Compute downward `(SW, S, SE)` exponential weights and phase distances between padded rows
/// `y` and `y + 1` in separate tight SIMD loops (zero register spills, zero bounds checks).
#[allow(clippy::too_many_arguments, clippy::similar_names)]
#[inline]
fn compute_down_edges_padded(
    cur_n2: &[f32; PAD_WIDTH],
    cur_na: &[f32; PAD_WIDTH],
    cur_nb: &[f32; PAD_WIDTH],
    nxt_n2: &[f32; PAD_WIDTH],
    nxt_na: &[f32; PAD_WIDTH],
    nxt_nb: &[f32; PAD_WIDTH],
    base_threshold: f32,
    exp_scale: f32,
    sw_w: &mut [f32; PAD_WIDTH],
    sw_d: &mut [f32; PAD_WIDTH],
    s_w: &mut [f32; PAD_WIDTH],
    s_d: &mut [f32; PAD_WIDTH],
    se_w: &mut [f32; PAD_WIDTH],
    se_d: &mut [f32; PAD_WIDTH],
) {
    compute_edge_dir_padded(
        cur_n2,
        cur_na,
        cur_nb,
        nxt_n2,
        nxt_na,
        nxt_nb,
        0,
        base_threshold,
        exp_scale,
        sw_w,
        sw_d,
    );
    compute_edge_dir_padded(
        cur_n2,
        cur_na,
        cur_nb,
        nxt_n2,
        nxt_na,
        nxt_nb,
        1,
        base_threshold,
        exp_scale,
        s_w,
        s_d,
    );
    compute_edge_dir_padded(
        cur_n2,
        cur_na,
        cur_nb,
        nxt_n2,
        nxt_na,
        nxt_nb,
        2,
        base_threshold,
        exp_scale,
        se_w,
        se_d,
    );
}

/// Compute all 4 forward undirected edge weights + distances `(E, SW, S, SE)` for padded row `y`.
#[allow(clippy::too_many_arguments, clippy::similar_names)]
#[inline]
fn compute_forward_edges_padded(
    cur_n2: &[f32; PAD_WIDTH],
    cur_na: &[f32; PAD_WIDTH],
    cur_nb: &[f32; PAD_WIDTH],
    nxt_n2: &[f32; PAD_WIDTH],
    nxt_na: &[f32; PAD_WIDTH],
    nxt_nb: &[f32; PAD_WIDTH],
    base_threshold: f32,
    exp_scale: f32,
    e_w: &mut [f32; PAD_WIDTH],
    e_d: &mut [f32; PAD_WIDTH],
    sw_w: &mut [f32; PAD_WIDTH],
    sw_d: &mut [f32; PAD_WIDTH],
    s_w: &mut [f32; PAD_WIDTH],
    s_d: &mut [f32; PAD_WIDTH],
    se_w: &mut [f32; PAD_WIDTH],
    se_d: &mut [f32; PAD_WIDTH],
) {
    compute_edge_dir_padded(
        cur_n2,
        cur_na,
        cur_nb,
        cur_n2,
        cur_na,
        cur_nb,
        2,
        base_threshold,
        exp_scale,
        e_w,
        e_d,
    );
    compute_down_edges_padded(
        cur_n2,
        cur_na,
        cur_nb,
        nxt_n2,
        nxt_na,
        nxt_nb,
        base_threshold,
        exp_scale,
        sw_w,
        sw_d,
        s_w,
        s_d,
        se_w,
        se_d,
    );
}

/// Branchless 512-pixel accumulation of one bilateral neighbor direction over L1-resident row
/// buffers (`12 KiB` working set). Separating each direction keeps pointer count to 11 (zero
/// register spills on x86-64) so LLVM's loop vectorizer emits a tight contiguous 4-wide SSE2 loop
/// (`movups`/`cmpps`/`andps`/`mulps`/`addps`, zero scalar `ss` ops, zero branches).
#[allow(
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::needless_bitwise_bool
)]
#[inline(never)]
fn accum_bilateral_dir_512(
    oa: &[f32; DEPTH_WIDTH],
    ob: &[f32; DEPTH_WIDTH],
    on2: &[f32; DEPTH_WIDTH],
    ew: &[f32; DEPTH_WIDTH],
    ed: &[f32; DEPTH_WIDTH],
    gw: f32,
    thresh: &[f32; DEPTH_WIDTH],
    w_acc: &mut [f32; DEPTH_WIDTH],
    wa_acc: &mut [f32; DEPTH_WIDTH],
    wb_acc: &mut [f32; DEPTH_WIDTH],
    dist_acc: &mut [f32; DEPTH_WIDTH],
    poison: &mut [f32; DEPTH_WIDTH],
) {
    let one_bits = 1.0_f32.to_bits();
    for i in 0..DEPTH_WIDTH {
        let n2 = on2[i];
        let act = n2 >= thresh[i];
        let mask = u32::from(act).wrapping_neg();
        let zp = act & (n2 == 0.0_f32);
        poison[i] += f32::from_bits(u32::from(zp).wrapping_neg() & one_bits);
        let w = f32::from_bits(mask & (gw * ew[i]).to_bits());
        let d = f32::from_bits(mask & ed[i].to_bits());
        wa_acc[i] += w * oa[i];
        wb_acc[i] += w * ob[i];
        w_acc[i] += w;
        dist_acc[i] += d;
    }
}

#[inline]
fn pad_slice_at(row: &[f32; PAD_WIDTH], off: usize) -> &[f32; DEPTH_WIDTH] {
    row[off..off + DEPTH_WIDTH]
        .try_into()
        .unwrap_or(&ZERO_DEPTH_ROW)
}

#[allow(
    clippy::too_many_arguments,
    clippy::approx_constant,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::needless_bitwise_bool
)]
#[inline(never)]
fn bilateral_freq_row_padded(
    rows_a: [&[f32; PAD_WIDTH]; 3],
    rows_b: [&[f32; PAD_WIDTH]; 3],
    rows_n2: [&[f32; PAD_WIDTH]; 3],
    prev_sw_w: &[f32; PAD_WIDTH],
    prev_sw_d: &[f32; PAD_WIDTH],
    prev_s_w: &[f32; PAD_WIDTH],
    prev_s_d: &[f32; PAD_WIDTH],
    prev_se_w: &[f32; PAD_WIDTH],
    prev_se_d: &[f32; PAD_WIDTH],
    east_w: &[f32; PAD_WIDTH],
    east_d: &[f32; PAD_WIDTH],
    cur_sw_w: &[f32; PAD_WIDTH],
    cur_sw_d: &[f32; PAD_WIDTH],
    cur_s_w: &[f32; PAD_WIDTH],
    cur_s_d: &[f32; PAD_WIDTH],
    cur_se_w: &[f32; PAD_WIDTH],
    cur_se_d: &[f32; PAD_WIDTH],
    base_threshold: f32,
    jb_max_edge: f32,
    g: &[f32; 9],
    out_a: &mut [f32; DEPTH_WIDTH],
    out_b: &mut [f32; DEPTH_WIDTH],
    edge_ok: &mut [u8; DEPTH_WIDTH],
) {
    let r0a = rows_a[0];
    let r0b = rows_b[0];
    let r0n = rows_n2[0];
    let r1a = rows_a[1];
    let r1b = rows_b[1];
    let r1n = rows_n2[1];
    let r2a = rows_a[2];
    let r2b = rows_b[2];
    let r2n = rows_n2[2];

    let ca = pad_slice_at(r1a, 1);
    let cb = pad_slice_at(r1b, 1);
    let cn2 = pad_slice_at(r1n, 1);

    let mut thresh = [0.0_f32; DEPTH_WIDTH];
    let mut poison = [0.0_f32; DEPTH_WIDTH];
    let mut w_acc = [0.0_f32; DEPTH_WIDTH];
    let mut wa_acc = [0.0_f32; DEPTH_WIDTH];
    let mut wb_acc = [0.0_f32; DEPTH_WIDTH];
    let mut dist_acc = [0.0_f32; DEPTH_WIDTH];

    for x in 0..DEPTH_WIDTH {
        let c = cn2[x];
        poison[x] = if c == 0.0_f32 { 1.0_f32 } else { 0.0_f32 };
        thresh[x] = if c >= base_threshold {
            base_threshold
        } else {
            0.0_f32
        };
    }

    // NW (y-1, x-1), N (y-1, x), NE (y-1, x+1), W (y, x-1)
    accum_bilateral_dir_512(
        pad_slice_at(r0a, 0),
        pad_slice_at(r0b, 0),
        pad_slice_at(r0n, 0),
        pad_slice_at(prev_se_w, 0),
        pad_slice_at(prev_se_d, 0),
        g[0],
        &thresh,
        &mut w_acc,
        &mut wa_acc,
        &mut wb_acc,
        &mut dist_acc,
        &mut poison,
    );
    accum_bilateral_dir_512(
        pad_slice_at(r0a, 1),
        pad_slice_at(r0b, 1),
        pad_slice_at(r0n, 1),
        pad_slice_at(prev_s_w, 1),
        pad_slice_at(prev_s_d, 1),
        g[1],
        &thresh,
        &mut w_acc,
        &mut wa_acc,
        &mut wb_acc,
        &mut dist_acc,
        &mut poison,
    );
    accum_bilateral_dir_512(
        pad_slice_at(r0a, 2),
        pad_slice_at(r0b, 2),
        pad_slice_at(r0n, 2),
        pad_slice_at(prev_sw_w, 2),
        pad_slice_at(prev_sw_d, 2),
        g[2],
        &thresh,
        &mut w_acc,
        &mut wa_acc,
        &mut wb_acc,
        &mut dist_acc,
        &mut poison,
    );
    accum_bilateral_dir_512(
        pad_slice_at(r1a, 0),
        pad_slice_at(r1b, 0),
        pad_slice_at(r1n, 0),
        pad_slice_at(east_w, 0),
        pad_slice_at(east_d, 0),
        g[3],
        &thresh,
        &mut w_acc,
        &mut wa_acc,
        &mut wb_acc,
        &mut dist_acc,
        &mut poison,
    );

    // Center (y, x) in exact C++ summation order between W and E.
    let g4 = g[4];
    for x in 0..DEPTH_WIDTH {
        w_acc[x] += g4;
        wa_acc[x] += g4 * ca[x];
        wb_acc[x] += g4 * cb[x];
    }

    // E (y, x+1), SW (y+1, x-1), S (y+1, x), SE (y+1, x+1)
    accum_bilateral_dir_512(
        pad_slice_at(r1a, 2),
        pad_slice_at(r1b, 2),
        pad_slice_at(r1n, 2),
        pad_slice_at(east_w, 1),
        pad_slice_at(east_d, 1),
        g[5],
        &thresh,
        &mut w_acc,
        &mut wa_acc,
        &mut wb_acc,
        &mut dist_acc,
        &mut poison,
    );
    accum_bilateral_dir_512(
        pad_slice_at(r2a, 0),
        pad_slice_at(r2b, 0),
        pad_slice_at(r2n, 0),
        pad_slice_at(cur_sw_w, 1),
        pad_slice_at(cur_sw_d, 1),
        g[6],
        &thresh,
        &mut w_acc,
        &mut wa_acc,
        &mut wb_acc,
        &mut dist_acc,
        &mut poison,
    );
    accum_bilateral_dir_512(
        pad_slice_at(r2a, 1),
        pad_slice_at(r2b, 1),
        pad_slice_at(r2n, 1),
        pad_slice_at(cur_s_w, 1),
        pad_slice_at(cur_s_d, 1),
        g[7],
        &thresh,
        &mut w_acc,
        &mut wa_acc,
        &mut wb_acc,
        &mut dist_acc,
        &mut poison,
    );
    accum_bilateral_dir_512(
        pad_slice_at(r2a, 2),
        pad_slice_at(r2b, 2),
        pad_slice_at(r2n, 2),
        pad_slice_at(cur_se_w, 1),
        pad_slice_at(cur_se_d, 1),
        g[8],
        &thresh,
        &mut w_acc,
        &mut wa_acc,
        &mut wb_acc,
        &mut dist_acc,
        &mut poison,
    );

    for x in 0..DEPTH_WIDTH {
        let clean = poison[x] == 0.0_f32;
        let valid_w = clean & (w_acc[x] > 0.0_f32);
        let denom = if valid_w { w_acc[x] } else { 1.0_f32 };
        out_a[x] = if valid_w { wa_acc[x] / denom } else { 0.0_f32 };
        out_b[x] = if valid_w { wb_acc[x] / denom } else { 0.0_f32 };
        let pass = clean & (dist_acc[x] < jb_max_edge);
        edge_ok[x] &= u8::from(pass);
    }

    // Restore untouched border columns x = 0 and x = 511.
    out_a[0] = r1a[1];
    out_b[0] = r1b[1];
    out_a[DEPTH_WIDTH - 1] = r1a[DEPTH_WIDTH];
    out_b[DEPTH_WIDTH - 1] = r1b[DEPTH_WIDTH];
}

#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::approx_constant,
    clippy::inline_always,
    clippy::too_many_lines,
    clippy::needless_bitwise_bool,
    clippy::manual_midpoint
)]
#[inline(always)]
fn stage2_chunk_x8<const WRITE_GATED: bool>(
    base: usize,
    in_planes: [&[f32; DEPTH_WIDTH]; 6],
    x_row: &[f32; DEPTH_WIDTH],
    z_row: &[f32; DEPTH_WIDTH],
    edge_row: &[u8; DEPTH_WIDTH],
    params: &DepthProcessorParams,
    raw_depth_out: &mut [f32],
    gated_depth_out: &mut [f32],
    ir_sum_out: &mut [f32],
) {
    let ab_mult = params.ab_multiplier;
    let ind_thresh = params.individual_ab_threshold;
    let ab_thresh = params.ab_threshold;
    let slope = params.ab_confidence_slope;
    let slope_positive = 0.0_f32 < slope;
    let offset = params.ab_confidence_offset;
    let min_conf = params.min_dealias_confidence;
    let max_conf = params.max_dealias_confidence;
    let phase_offset = params.phase_offset;
    let unambig_twice = params.unambiguous_dist * 2.0_f32;

    let va0: [f32; 8] = in_planes[0][base..base + 8].try_into().unwrap_or([0.0; 8]);
    let vb0: [f32; 8] = in_planes[1][base..base + 8].try_into().unwrap_or([0.0; 8]);
    let va1: [f32; 8] = in_planes[2][base..base + 8].try_into().unwrap_or([0.0; 8]);
    let vb1: [f32; 8] = in_planes[3][base..base + 8].try_into().unwrap_or([0.0; 8]);
    let va2: [f32; 8] = in_planes[4][base..base + 8].try_into().unwrap_or([0.0; 8]);
    let vb2: [f32; 8] = in_planes[5][base..base + 8].try_into().unwrap_or([0.0; 8]);

    let mut amp0 = [0.0_f32; 8];
    let mut amp1 = [0.0_f32; 8];
    let mut amp2 = [0.0_f32; 8];
    let mut amp_sum = [0.0_f32; 8];
    let mut thr_ok = [false; 8];
    let mut ir_x_in = [0.0_f32; 8];
    let mut any_ok = false;

    for i in 0..8 {
        let a0 = (va0[i] * va0[i] + vb0[i] * vb0[i]).sqrt() * ab_mult;
        let a1 = (va1[i] * va1[i] + vb1[i] * vb1[i]).sqrt() * ab_mult;
        let a2 = (va2[i] * va2[i] + vb2[i] * vb2[i]).sqrt() * ab_mult;
        amp0[i] = a0;
        amp1[i] = a1;
        amp2[i] = a2;
        let asum = a0 + a1 + a2;
        amp_sum[i] = asum;
        let ir_min = cpp_min(cpp_min(a0, a1), a2);
        let ir_max = cpp_max(cpp_max(a0, a1), a2);
        let ok = (ir_min >= ind_thresh) & (asum >= ab_thresh);
        thr_ok[i] = ok;
        any_ok |= ok;
        ir_x_in[i] = if slope_positive { ir_min } else { ir_max };
    }

    if !any_ok {
        let z_s = &z_row[base..base + 8];
        let raw_s = &mut raw_depth_out[..8];
        for i in 0..8 {
            raw_s[i] = z_s[i] * 0.0_f32;
        }
        if WRITE_GATED {
            let g_s = &mut gated_depth_out[..8];
            let ir_s = &mut ir_sum_out[..8];
            let e_s = &edge_row[base..base + 8];
            for i in 0..8 {
                g_s[i] = if e_s[i] == 1 { raw_s[i] } else { 0.0_f32 };
                ir_s[i] = amp_sum[i];
            }
        }
        return;
    }

    let ph0 = fast_atan2_wrap_x8(vb0, va0);
    let ph1 = fast_atan2_wrap_x8(vb1, va1);
    let ph2 = fast_atan2_wrap_x8(vb2, va2);

    let ln_ir = fast_ln_pos_x8(ir_x_in);
    let mut exp_arg = [0.0_f32; 8];
    for i in 0..8 {
        exp_arg[i] = (ln_ir[i] * slope * 0.301_030_f32 + offset) * 3.321_928_f32;
    }
    let exp_ir = fast_exp_clamped_x8(exp_arg);

    let x_s = &x_row[base..base + 8];
    let z_s = &z_row[base..base + 8];
    let raw_s = &mut raw_depth_out[..8];

    for i in 0..8 {
        let t0 = (f64::from(ph0[i]) / TWO_PI_F64 * 3.0) as f32;
        let t1 = (f64::from(ph1[i]) / TWO_PI_F64 * 15.0) as f32;
        let t2 = (f64::from(ph2[i]) / TWO_PI_F64 * 2.0) as f32;

        let t5 = fast_floor_small((t1 - t0) * 0.333_333_f32 + 0.5_f32) * 3.0_f32 + t0;
        let mut t3 = -t2 + t5;
        let c1 = t3 >= -t3;
        let f1 = if c1 { 2.0_f32 } else { -2.0_f32 };
        let f2 = if c1 { 0.5_f32 } else { -0.5_f32 };
        t3 *= f2;
        t3 = (t3 - fast_floor_small(t3)) * f1;

        let abs_t3 = t3.abs();
        let c2 = (0.5_f32 < abs_t3) & (abs_t3 < 1.5_f32);
        let mut t6 = if c2 { t5 + 15.0_f32 } else { t5 };
        let mut t7 = if c2 { t1 + 15.0_f32 } else { t1 };
        let mut t8 = (fast_floor_small((-t2 + t6) * 0.5_f32 + 0.5_f32) * 2.0_f32 + t2) * 0.5_f32;

        t6 *= 0.333_333_f32;
        t7 *= 0.066_667_f32;
        let t9 = t8 + t6 + t7;
        let t10 = if t9 < 0.0_f32 {
            0.0_f32
        } else {
            t9 * 0.333_333_f32
        };

        t6 = (f64::from(t6) * TWO_PI_F64) as f32;
        t7 = (f64::from(t7) * TWO_PI_F64) as f32;
        t8 = (f64::from(t8) * TWO_PI_F64) as f32;

        let t8n = t7 * 0.826_977_f32 - t8 * 0.110_264_f32;
        let t6n = t8 * 0.551_318_f32 - t6 * 0.826_977_f32;
        let t7n = t6 * 0.110_264_f32 - t7 * 0.551_318_f32;
        let norm = t8n * t8n + t6n * t6n + t7n * t7n;

        let ir_clamped = cpp_min(max_conf, cpp_max(min_conf, exp_ir[i]));
        let mut phase = if thr_ok[i] & (ir_clamped * ir_clamped >= norm) {
            t10
        } else {
            0.0_f32
        };

        if 0.0_f32 < phase {
            phase += phase_offset;
        }

        let zmult = z_s[i];
        let xmult = x_s[i];
        let depth_linear = zmult * phase;
        let max_depth = phase * unambig_twice;
        let cond1 = (0.0_f32 < depth_linear) & (0.0_f32 < max_depth);
        let x_scale =
            (f64::from(xmult * 90.0_f32) / (f64::from(max_depth * max_depth) * 8192.0_f64)) as f32;
        let depth_fit_raw = depth_linear / (-depth_linear * x_scale + 1.0_f32);
        let depth_fit = if depth_fit_raw > 0.0_f32 {
            depth_fit_raw
        } else {
            0.0_f32
        };
        raw_s[i] = if cond1 { depth_fit } else { depth_linear };
    }

    if WRITE_GATED {
        let g_s = &mut gated_depth_out[..8];
        let ir_s = &mut ir_sum_out[..8];
        let e_s = &edge_row[base..base + 8];
        for i in 0..8 {
            g_s[i] = if e_s[i] == 1 { raw_s[i] } else { 0.0_f32 };
            ir_s[i] = amp_sum[i];
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn stage2_row_padded<const WRITE_GATED: bool>(
    in_planes: [&[f32; DEPTH_WIDTH]; 6],
    x_row: &[f32; DEPTH_WIDTH],
    z_row: &[f32; DEPTH_WIDTH],
    edge_row: &[u8; DEPTH_WIDTH],
    params: &DepthProcessorParams,
    raw_depth_out: &mut [f32],
    gated_depth_out: &mut [f32],
    ir_sum_out: &mut [f32],
) {
    if WRITE_GATED {
        for chunk in 0..(DEPTH_WIDTH / 8) {
            let base = chunk * 8;
            let p = base + 1;
            stage2_chunk_x8::<true>(
                base,
                in_planes,
                x_row,
                z_row,
                edge_row,
                params,
                &mut raw_depth_out[p..p + 8],
                &mut gated_depth_out[p..p + 8],
                &mut ir_sum_out[p..p + 8],
            );
        }
    } else {
        let mut dummy_g = [0.0_f32; 8];
        let mut dummy_ir = [0.0_f32; 8];
        for chunk in 0..(DEPTH_WIDTH / 8) {
            let base = chunk * 8;
            stage2_chunk_x8::<false>(
                base,
                in_planes,
                x_row,
                z_row,
                edge_row,
                params,
                &mut raw_depth_out[base..base + 8],
                &mut dummy_g,
                &mut dummy_ir,
            );
        }
    }
}

const FILTER2_NEIGHBORS: [(usize, isize); 8] = [
    (0, -1),
    (0, 0),
    (0, 1),
    (1, -1),
    (1, 1),
    (2, -1),
    (2, 0),
    (2, 1),
];

#[allow(
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::needless_bitwise_bool,
    clippy::manual_midpoint
)]
#[inline]
fn filter2_row_padded(
    y: usize,
    raw_row: &[f32; PAD_WIDTH],
    gated_rows: [&[f32; PAD_WIDTH]; 3],
    ir_rows: [&[f32; PAD_WIDTH]; 3],
    edge_row: &[u8; DEPTH_WIDTH],
    params: &DepthProcessorParams,
    depth_out: &mut [f32; DEPTH_WIDTH],
) {
    let min_d = params.min_depth;
    let max_d = params.max_depth;

    if y == 0 || y == DEPTH_HEIGHT - 1 {
        let rr = &raw_row[1..=DEPTH_WIDTH];
        for x in 0..DEPTH_WIDTH {
            let rd = rr[x];
            depth_out[x] = if rd >= min_d && rd <= max_d {
                rd
            } else {
                0.0_f32
            };
        }
        return;
    }

    let avg_min = params.edge_ab_avg_min_value;
    let std_thr = params.edge_ab_std_dev_threshold;
    let close_thr = params.edge_close_delta_threshold;
    let far_thr = params.edge_far_delta_threshold;
    let max_delta_thr = params.edge_max_delta_threshold;
    let avg_delta_thr = params.edge_avg_delta_threshold;
    let max_edge_neg = 0.0_f32 > params.max_edge_count;

    for chunk in 0..(DEPTH_WIDTH / 8) {
        let x = chunk * 8;
        let p = x + 1;
        let rr: &[f32; 8] = raw_row[p..p + 8].try_into().unwrap_or(&[0.0; 8]);
        let ic: &[f32; 8] = ir_rows[1][p..p + 8].try_into().unwrap_or(&[0.0; 8]);

        let mut ir_acc = *ic;
        let mut ir_sq_acc = [0.0_f32; 8];
        let mut min_nb = *rr;
        let mut max_nb = *rr;
        for i in 0..8 {
            ir_sq_acc[i] = ic[i] * ic[i];
        }

        for (ry, dx) in FILTER2_NEIGHBORS {
            let off = p.wrapping_add_signed(dx);
            let gs: &[f32; 8] = gated_rows[ry][off..off + 8].try_into().unwrap_or(&[0.0; 8]);
            let is: &[f32; 8] = ir_rows[ry][off..off + 8].try_into().unwrap_or(&[0.0; 8]);
            for i in 0..8 {
                let iv = is[i];
                let gv = gs[i];
                ir_acc[i] += iv;
                ir_sq_acc[i] += iv * iv;
                let pos = gv > 0.0_f32;
                let cmin = if pos { gv } else { min_nb[i] };
                let cmax = if pos { gv } else { max_nb[i] };
                min_nb[i] = if cmin < min_nb[i] { cmin } else { min_nb[i] };
                max_nb[i] = if max_nb[i] < cmax { cmax } else { max_nb[i] };
            }
        }

        let dst = &mut depth_out[x..x + 8];
        let er = &edge_row[x..x + 8];
        for i in 0..8 {
            let raw_depth = rr[i];
            let in_range = (raw_depth >= min_d) & (raw_depth <= max_d);
            let tmp0 = (ir_sq_acc[i] * 9.0_f32 - ir_acc[i] * ir_acc[i]).sqrt() / 9.0_f32;
            let edge_avg = cpp_max(ir_acc[i] / 9.0_f32, avg_min);
            let std_ratio = tmp0 / edge_avg;
            let abs_min_diff = (raw_depth - min_nb[i]).abs();
            let abs_max_diff = (raw_depth - max_nb[i]).abs();
            let avg_diff = (abs_min_diff + abs_max_diff) * 0.5_f32;
            let max_abs_diff = cpp_max(abs_min_diff, abs_max_diff);

            let cond0 = (0.0_f32 < raw_depth)
                & (std_ratio >= std_thr)
                & (close_thr < abs_min_diff)
                & (far_thr < abs_max_diff)
                & (max_delta_thr < max_abs_diff)
                & (avg_delta_thr < avg_diff);

            dst[i] = if in_range & (!cond0) & (er[i] == 1) & (!max_edge_neg) {
                raw_depth
            } else {
                0.0_f32
            };
        }
    }

    // Border columns x = 0 and x = 511 only receive min/max range clipping.
    let r0 = raw_row[1];
    depth_out[0] = if r0 >= min_d && r0 <= max_d {
        r0
    } else {
        0.0_f32
    };
    let r_last = raw_row[DEPTH_WIDTH];
    depth_out[DEPTH_WIDTH - 1] = if r_last >= min_d && r_last <= max_d {
        r_last
    } else {
        0.0_f32
    };
}

pub(crate) fn worker_count() -> usize {
    std::thread::available_parallelism()
        .map_or(1, usize::from)
        .clamp(1, MAX_TOF_WORKERS)
}

pub(crate) fn build_row_bands(n_workers: usize) -> [(usize, usize); MAX_TOF_WORKERS] {
    let mut bands = [(0_usize, 0_usize); MAX_TOF_WORKERS];
    let base = DEPTH_HEIGHT / n_workers;
    let rem = DEPTH_HEIGHT % n_workers;
    let mut y = 0;
    for (t, band) in bands.iter_mut().take(n_workers).enumerate() {
        let h = base + usize::from(t < rem);
        *band = (y, y + h);
        y += h;
    }
    bands
}

/// Per-worker L1/L2-resident ring scratch for the fused single-scope streaming `ToF` pipeline.
///
/// Allocated once per worker in [`CpuDepthPacketProcessor::uninitialized`] (~211 KiB/worker) so
/// every frame executes with zero per-frame heap allocations and zero full-frame intermediate
/// DRAM roundtrips.
pub(crate) struct FusedBandScratch {
    /// Unpacked `f32` measurement rows `[0..3]` for one frequency triple.
    m_rows: Box<[[f32; DEPTH_WIDTH]]>,
    /// Stage 1 3-row ring `[freq * 3 + slot]` (`9` padded rows each).
    s1_a: Box<[[f32; PAD_WIDTH]]>,
    s1_b: Box<[[f32; PAD_WIDTH]]>,
    s1_n2: Box<[[f32; PAD_WIDTH]]>,
    s1_na: Box<[[f32; PAD_WIDTH]]>,
    s1_nb: Box<[[f32; PAD_WIDTH]]>,
    /// Downward edge 2-row ring `[(slot * 3 + freq) * 3 + dir]` (`18` padded rows each).
    down_w: Box<[[f32; PAD_WIDTH]]>,
    down_d: Box<[[f32; PAD_WIDTH]]>,
    east_w: Box<[[f32; PAD_WIDTH]]>,
    east_d: Box<[[f32; PAD_WIDTH]]>,
    /// Filter 1 single-row output `[freq]` (`3` rows).
    f1_a: Box<[[f32; DEPTH_WIDTH]]>,
    f1_b: Box<[[f32; DEPTH_WIDTH]]>,
    f1_edge: Box<[[u8; DEPTH_WIDTH]]>,
    /// Stage 2 3-row ring `[slot]` (`3` rows).
    s2_raw: Box<[[f32; PAD_WIDTH]]>,
    s2_gated: Box<[[f32; PAD_WIDTH]]>,
    s2_ir: Box<[[f32; PAD_WIDTH]]>,
    s2_edge: Box<[[u8; DEPTH_WIDTH]]>,
}

static ZERO_DEPTH_ROW: [f32; DEPTH_WIDTH] = [0.0_f32; DEPTH_WIDTH];

#[inline]
fn pad_active_row(row: &[f32; PAD_WIDTH]) -> &[f32; DEPTH_WIDTH] {
    row[1..=DEPTH_WIDTH].try_into().unwrap_or(&ZERO_DEPTH_ROW)
}

impl FusedBandScratch {
    fn new() -> Self {
        Self {
            m_rows: vec![[0.0_f32; DEPTH_WIDTH]; 3].into_boxed_slice(),
            s1_a: vec![[0.0_f32; PAD_WIDTH]; 9].into_boxed_slice(),
            s1_b: vec![[0.0_f32; PAD_WIDTH]; 9].into_boxed_slice(),
            s1_n2: vec![[0.0_f32; PAD_WIDTH]; 9].into_boxed_slice(),
            s1_na: vec![[0.0_f32; PAD_WIDTH]; 9].into_boxed_slice(),
            s1_nb: vec![[0.0_f32; PAD_WIDTH]; 9].into_boxed_slice(),
            down_w: vec![[0.0_f32; PAD_WIDTH]; 18].into_boxed_slice(),
            down_d: vec![[0.0_f32; PAD_WIDTH]; 18].into_boxed_slice(),
            east_w: vec![[0.0_f32; PAD_WIDTH]; 1].into_boxed_slice(),
            east_d: vec![[0.0_f32; PAD_WIDTH]; 1].into_boxed_slice(),
            f1_a: vec![[0.0_f32; DEPTH_WIDTH]; 3].into_boxed_slice(),
            f1_b: vec![[0.0_f32; DEPTH_WIDTH]; 3].into_boxed_slice(),
            f1_edge: vec![[1_u8; DEPTH_WIDTH]; 1].into_boxed_slice(),
            s2_raw: vec![[0.0_f32; PAD_WIDTH]; 3].into_boxed_slice(),
            s2_gated: vec![[0.0_f32; PAD_WIDTH]; 3].into_boxed_slice(),
            s2_ir: vec![[0.0_f32; PAD_WIDTH]; 3].into_boxed_slice(),
            s2_edge: vec![[1_u8; DEPTH_WIDTH]; 3].into_boxed_slice(),
        }
    }
}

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
    trig_planar: Box<[f32]>,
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
            trig_planar: vec![0.0_f32; TRIG_PLANAR_STRIDE].into_boxed_slice(),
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
        let (t0, rest) = self.trig_planar.split_at_mut(DEPTH_PIXELS * 6);
        let (t1, t2) = rest.split_at_mut(DEPTH_PIXELS * 6);
        fill_trig_table(&self.p0_table0, phase, &mut self.trig_table0, t0);
        fill_trig_table(&self.p0_table1, phase, &mut self.trig_table1, t1);
        fill_trig_table(&self.p0_table2, phase, &mut self.trig_table2, t2);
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
    /// parallel scope, invoking `on_row(local_y, y, [&a0, &b0, &a1, &b1, &a2, &b2])` directly from
    /// L1/L2 cache with zero full-frame `stage1_planes` or `filtered_ab` DRAM roundtrips.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_stage1_filter1_streaming<B, F>(
        &mut self,
        packet: &[u8],
        ir_out: &mut [f32],
        depth_len: usize,
        n_workers: usize,
        bands: &[(usize, usize); MAX_TOF_WORKERS],
        band_states: &mut [Option<B>; MAX_TOF_WORKERS],
        on_row: F,
    ) -> Result<(), Freenect2Error>
    where
        B: Send,
        F: Fn(&mut B, usize, usize, [&[f32; DEPTH_WIDTH]; 6]) + Sync,
    {
        type StreamBandWork<'a, B> = (usize, usize, &'a mut [f32], &'a mut FusedBandScratch, B);

        self.validate_process_args(packet, ir_out.len(), depth_len)?;
        let bilateral = self.config.enable_bilateral_filter;
        let params = &self.params;
        let lut_f32 = &self.lut_f32;
        let z_table = &self.z_table;
        let trig_planar = &self.trig_planar;
        let on_row_ref = &on_row;

        let mut rem_ir = ir_out;
        let mut work: [Option<StreamBandWork<'_, B>>; MAX_TOF_WORKERS] =
            [const { None }; MAX_TOF_WORKERS];

        for (((slot, scratch), state_slot), &(y0, y1)) in work
            .iter_mut()
            .zip(self.worker_scratch.iter_mut())
            .zip(band_states.iter_mut())
            .zip(bands.iter().take(n_workers))
        {
            let count = (y1 - y0) * DEPTH_WIDTH;
            let split_ir = rem_ir.len() - count;
            let (head_ir, bir) = rem_ir.split_at_mut(split_ir);
            rem_ir = head_ir;
            if let Some(st) = state_slot.take() {
                *slot = Some((y0, y1, bir, scratch, st));
            }
        }

        std::thread::scope(|scope| {
            let mut iter = work.iter_mut().filter_map(Option::take);
            let first = iter.next();
            for (y0, y1, ir_rev, scratch, mut state) in iter {
                scope.spawn(move || {
                    stream_stage1_filter1_band(
                        y0,
                        y1,
                        packet,
                        lut_f32,
                        z_table,
                        trig_planar,
                        params,
                        bilateral,
                        ir_rev,
                        scratch,
                        |local_y, y, planes| on_row_ref(&mut state, local_y, y, planes),
                    );
                });
            }
            if let Some((y0, y1, ir_rev, scratch, mut state)) = first {
                stream_stage1_filter1_band(
                    y0,
                    y1,
                    packet,
                    lut_f32,
                    z_table,
                    trig_planar,
                    params,
                    bilateral,
                    ir_rev,
                    scratch,
                    |local_y, y, planes| on_row_ref(&mut state, local_y, y, planes),
                );
            }
        });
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

        let n_workers = worker_count();
        let bands = build_row_bands(n_workers);
        let bilateral = self.config.enable_bilateral_filter;
        let edge_aware = self.config.enable_edge_aware_filter;
        let params = &self.params;
        let lut_f32 = &self.lut_f32;
        let x_table = &self.x_table;
        let z_table = &self.z_table;
        let trig_planar = &self.trig_planar;

        let mut rem_ir = ir_out;
        let mut rem_depth = depth_out;
        let mut work: [Option<FusedBand<'_>>; MAX_TOF_WORKERS] = [const { None }; MAX_TOF_WORKERS];

        for ((slot, scratch), &(y0, y1)) in work
            .iter_mut()
            .zip(self.worker_scratch.iter_mut())
            .zip(bands.iter().take(n_workers))
        {
            let count = (y1 - y0) * DEPTH_WIDTH;
            let split_ir = rem_ir.len() - count;
            let (head_ir, bir) = rem_ir.split_at_mut(split_ir);
            rem_ir = head_ir;
            let split_d = rem_depth.len() - count;
            let (head_d, bd) = rem_depth.split_at_mut(split_d);
            rem_depth = head_d;
            *slot = Some(FusedBand {
                y0,
                y1,
                ir_out_rev: bir,
                depth_out_rev: bd,
                scratch,
            });
        }

        std::thread::scope(|scope| {
            let mut iter = work.iter_mut().filter_map(Option::take);
            let first = iter.next();
            for mut band in iter {
                scope.spawn(move || {
                    run_fused_band(
                        &mut band,
                        packet,
                        lut_f32,
                        x_table,
                        z_table,
                        trig_planar,
                        params,
                        bilateral,
                        edge_aware,
                    );
                });
            }
            if let Some(mut band) = first {
                run_fused_band(
                    &mut band,
                    packet,
                    lut_f32,
                    x_table,
                    z_table,
                    trig_planar,
                    params,
                    bilateral,
                    edge_aware,
                );
            }
        });

        Ok(())
    }
}

struct FusedBand<'a> {
    y0: usize,
    y1: usize,
    ir_out_rev: &'a mut [f32],
    depth_out_rev: &'a mut [f32],
    scratch: &'a mut FusedBandScratch,
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn stage1_row_into_slot<const WITH_NORM: bool>(
    y: usize,
    slot: usize,
    packet: &[u8],
    lut_f32: &[f32; DEPTH_LUT_SIZE],
    z_table: &[f32],
    trigs: &[[&[f32]; 6]; 3],
    frq_mult: [f32; 3],
    ab_mult: f32,
    scale_ir: f32,
    scratch: &mut FusedBandScratch,
    ir_dst: Option<&mut [f32; DEPTH_WIDTH]>,
) {
    let src_row = if y < 212 { y + 212 } else { 423 - y };
    let r_off = src_row * DEPTH_SUBFRAME_ROW_BYTES;
    let px_off = y * DEPTH_WIDTH;
    let z_row: &[f32; DEPTH_WIDTH] = z_table[px_off..px_off + DEPTH_WIDTH]
        .try_into()
        .unwrap_or(&[0.0; DEPTH_WIDTH]);

    let (m0_slice, m_rest) = scratch.m_rows.split_at_mut(1);
    let (m1_slice, m2_slice) = m_rest.split_at_mut(1);
    let m0 = &mut m0_slice[0];
    let m1 = &mut m1_slice[0];
    let m2 = &mut m2_slice[0];

    let mut ir_acc = [0.0_f32; DEPTH_WIDTH];
    for f in 0..3 {
        let sf = f * 3;
        let p0_start = sf * DEPTH_SUBFRAME_BYTES + r_off;
        let p1_start = (sf + 1) * DEPTH_SUBFRAME_BYTES + r_off;
        let p2_start = (sf + 2) * DEPTH_SUBFRAME_BYTES + r_off;
        let r0: &[u8; DEPTH_SUBFRAME_ROW_BYTES] = packet
            [p0_start..p0_start + DEPTH_SUBFRAME_ROW_BYTES]
            .try_into()
            .unwrap_or(&[0; DEPTH_SUBFRAME_ROW_BYTES]);
        let r1: &[u8; DEPTH_SUBFRAME_ROW_BYTES] = packet
            [p1_start..p1_start + DEPTH_SUBFRAME_ROW_BYTES]
            .try_into()
            .unwrap_or(&[0; DEPTH_SUBFRAME_ROW_BYTES]);
        let r2: &[u8; DEPTH_SUBFRAME_ROW_BYTES] = packet
            [p2_start..p2_start + DEPTH_SUBFRAME_ROW_BYTES]
            .try_into()
            .unwrap_or(&[0; DEPTH_SUBFRAME_ROW_BYTES]);

        unpack_subframe_row_lut_f32(r0, lut_f32, m0);
        unpack_subframe_row_lut_f32(r1, lut_f32, m1);
        unpack_subframe_row_lut_f32(r2, lut_f32, m2);

        let tc0: &[f32; DEPTH_WIDTH] = trigs[f][0][px_off..px_off + DEPTH_WIDTH]
            .try_into()
            .unwrap_or(&[0.0; DEPTH_WIDTH]);
        let tc1: &[f32; DEPTH_WIDTH] = trigs[f][1][px_off..px_off + DEPTH_WIDTH]
            .try_into()
            .unwrap_or(&[0.0; DEPTH_WIDTH]);
        let tc2: &[f32; DEPTH_WIDTH] = trigs[f][2][px_off..px_off + DEPTH_WIDTH]
            .try_into()
            .unwrap_or(&[0.0; DEPTH_WIDTH]);
        let ts0: &[f32; DEPTH_WIDTH] = trigs[f][3][px_off..px_off + DEPTH_WIDTH]
            .try_into()
            .unwrap_or(&[0.0; DEPTH_WIDTH]);
        let ts1: &[f32; DEPTH_WIDTH] = trigs[f][4][px_off..px_off + DEPTH_WIDTH]
            .try_into()
            .unwrap_or(&[0.0; DEPTH_WIDTH]);
        let ts2: &[f32; DEPTH_WIDTH] = trigs[f][5][px_off..px_off + DEPTH_WIDTH]
            .try_into()
            .unwrap_or(&[0.0; DEPTH_WIDTH]);

        let ring_idx = f * 3 + slot;
        stage1_freq_row_norm::<WITH_NORM>(
            tc0,
            tc1,
            tc2,
            ts0,
            ts1,
            ts2,
            z_row,
            m0,
            m1,
            m2,
            frq_mult[f],
            ab_mult,
            &mut scratch.s1_a[ring_idx],
            &mut scratch.s1_b[ring_idx],
            &mut scratch.s1_n2[ring_idx],
            &mut scratch.s1_na[ring_idx],
            &mut scratch.s1_nb[ring_idx],
            &mut ir_acc,
        );
    }

    if let Some(dst) = ir_dst {
        for x in 0..DEPTH_WIDTH {
            dst[x] = cpp_min(ir_acc[x] * scale_ir, 65_535.0_f32);
        }
    }
}

#[inline]
fn prime_down_edges_from_ring(
    prev_slot: usize,
    cur_slot: usize,
    down_slot: usize,
    base_threshold: f32,
    exp_scale_log2: f32,
    scratch: &mut FusedBandScratch,
) {
    let base_down = down_slot * 9;
    for f in 0..3 {
        let idx_prev = f * 3 + prev_slot;
        let idx_cur = f * 3 + cur_slot;
        let d_off = base_down + f * 3;
        let (dw0, rest_w) = scratch.down_w[d_off..d_off + 3].split_at_mut(1);
        let (dw1, dw2) = rest_w.split_at_mut(1);
        let (dd0, rest_d) = scratch.down_d[d_off..d_off + 3].split_at_mut(1);
        let (dd1, dd2) = rest_d.split_at_mut(1);
        compute_down_edges_padded(
            &scratch.s1_n2[idx_prev],
            &scratch.s1_na[idx_prev],
            &scratch.s1_nb[idx_prev],
            &scratch.s1_n2[idx_cur],
            &scratch.s1_na[idx_cur],
            &scratch.s1_nb[idx_cur],
            base_threshold,
            exp_scale_log2,
            &mut dw0[0],
            &mut dd0[0],
            &mut dw1[0],
            &mut dd1[0],
            &mut dw2[0],
            &mut dd2[0],
        );
    }
}

#[inline]
#[allow(clippy::similar_names)]
fn run_filter1_row_from_ring(
    y: usize,
    params: &DepthProcessorParams,
    base_threshold: f32,
    exp_scale_log2: f32,
    scratch: &mut FusedBandScratch,
) {
    let edge_row = &mut scratch.f1_edge[0];
    edge_row.fill(1);

    let slot_cur = y % 3;
    if y == 0 || y == DEPTH_HEIGHT - 1 {
        for f in 0..3 {
            let idx = f * 3 + slot_cur;
            scratch.f1_a[f].copy_from_slice(&scratch.s1_a[idx][1..=DEPTH_WIDTH]);
            scratch.f1_b[f].copy_from_slice(&scratch.s1_b[idx][1..=DEPTH_WIDTH]);
        }
        return;
    }

    let slot_prev = (y - 1) % 3;
    let slot_next = (y + 1) % 3;
    let cur_down_slot = y & 1;

    let (dw_a, dw_b) = scratch.down_w.split_at_mut(9);
    let (dd_a, dd_b) = scratch.down_d.split_at_mut(9);
    let (prev_dw, cur_dw) = if cur_down_slot == 1 {
        (&*dw_a, dw_b)
    } else {
        (&*dw_b, dw_a)
    };
    let (prev_dd, cur_dd) = if cur_down_slot == 1 {
        (&*dd_a, dd_b)
    } else {
        (&*dd_b, dd_a)
    };
    let east_w = &mut scratch.east_w[0];
    let east_d = &mut scratch.east_d[0];

    for f in 0..3 {
        let base_f = f * 3;
        let ip = base_f + slot_prev;
        let ic = base_f + slot_cur;
        let inx = base_f + slot_next;

        let (cw0, rest_w) = cur_dw[base_f..base_f + 3].split_at_mut(1);
        let (cw1, cw2) = rest_w.split_at_mut(1);
        let (cd0, rest_d) = cur_dd[base_f..base_f + 3].split_at_mut(1);
        let (cd1, cd2) = rest_d.split_at_mut(1);

        compute_forward_edges_padded(
            &scratch.s1_n2[ic],
            &scratch.s1_na[ic],
            &scratch.s1_nb[ic],
            &scratch.s1_n2[inx],
            &scratch.s1_na[inx],
            &scratch.s1_nb[inx],
            base_threshold,
            exp_scale_log2,
            east_w,
            east_d,
            &mut cw0[0],
            &mut cd0[0],
            &mut cw1[0],
            &mut cd1[0],
            &mut cw2[0],
            &mut cd2[0],
        );

        bilateral_freq_row_padded(
            [&scratch.s1_a[ip], &scratch.s1_a[ic], &scratch.s1_a[inx]],
            [&scratch.s1_b[ip], &scratch.s1_b[ic], &scratch.s1_b[inx]],
            [&scratch.s1_n2[ip], &scratch.s1_n2[ic], &scratch.s1_n2[inx]],
            &prev_dw[base_f],
            &prev_dd[base_f],
            &prev_dw[base_f + 1],
            &prev_dd[base_f + 1],
            &prev_dw[base_f + 2],
            &prev_dd[base_f + 2],
            east_w,
            east_d,
            &cw0[0],
            &cd0[0],
            &cw1[0],
            &cd1[0],
            &cw2[0],
            &cd2[0],
            base_threshold,
            params.joint_bilateral_max_edge,
            &params.gaussian_kernel,
            &mut scratch.f1_a[f],
            &mut scratch.f1_b[f],
            edge_row,
        );
    }

    edge_row[0] = 1;
    edge_row[DEPTH_WIDTH - 1] = 1;
}

#[inline]
fn build_trig_views(trig_planar: &[f32]) -> [[&[f32]; 6]; 3] {
    let trig_f = |f: usize| -> [&[f32]; 6] {
        let base = f * DEPTH_PIXELS * 6;
        [
            &trig_planar[base..base + DEPTH_PIXELS],
            &trig_planar[base + DEPTH_PIXELS..base + 2 * DEPTH_PIXELS],
            &trig_planar[base + 2 * DEPTH_PIXELS..base + 3 * DEPTH_PIXELS],
            &trig_planar[base + 3 * DEPTH_PIXELS..base + 4 * DEPTH_PIXELS],
            &trig_planar[base + 4 * DEPTH_PIXELS..base + 5 * DEPTH_PIXELS],
            &trig_planar[base + 5 * DEPTH_PIXELS..base + 6 * DEPTH_PIXELS],
        ]
    };
    [trig_f(0), trig_f(1), trig_f(2)]
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn stream_stage1_filter1_band<F>(
    y0: usize,
    y1: usize,
    packet: &[u8],
    lut_f32: &[f32; DEPTH_LUT_SIZE],
    z_table: &[f32],
    trig_planar: &[f32],
    params: &DepthProcessorParams,
    bilateral: bool,
    ir_out_rev: &mut [f32],
    scratch: &mut FusedBandScratch,
    mut on_row: F,
) where
    F: FnMut(usize, usize, [&[f32; DEPTH_WIDTH]; 6]),
{
    let trigs = build_trig_views(trig_planar);
    let frq_mult = params.ab_multiplier_per_frq;
    let ab_mult = params.ab_multiplier;
    let scale_ir = 0.333_333_3_f32 * params.ab_output_multiplier;

    if !bilateral {
        for y in y0..y1 {
            let ir_dst_off = (y1 - 1 - y) * DEPTH_WIDTH;
            let ir_dst = (&mut ir_out_rev[ir_dst_off..ir_dst_off + DEPTH_WIDTH])
                .try_into()
                .ok();
            stage1_row_into_slot::<false>(
                y, 0, packet, lut_f32, z_table, &trigs, frq_mult, ab_mult, scale_ir, scratch,
                ir_dst,
            );
            let planes: [&[f32; DEPTH_WIDTH]; 6] = [
                pad_active_row(&scratch.s1_a[0]),
                pad_active_row(&scratch.s1_b[0]),
                pad_active_row(&scratch.s1_a[3]),
                pad_active_row(&scratch.s1_b[3]),
                pad_active_row(&scratch.s1_a[6]),
                pad_active_row(&scratch.s1_b[6]),
            ];
            on_row(y - y0, y, planes);
        }
        return;
    }

    let base_threshold = (params.joint_bilateral_ab_threshold
        * params.joint_bilateral_ab_threshold)
        / (params.ab_multiplier * params.ab_multiplier);
    let exp_scale = -CPP_BILATERAL_LOG2_E * params.joint_bilateral_exp;

    let s1_start = y0.saturating_sub(1);
    let s1_end = (y1 + 1).min(DEPTH_HEIGHT);

    for y_s1 in s1_start..s1_end {
        let ir_dst = if y_s1 >= y0 && y_s1 < y1 {
            let ir_dst_off = (y1 - 1 - y_s1) * DEPTH_WIDTH;
            (&mut ir_out_rev[ir_dst_off..ir_dst_off + DEPTH_WIDTH])
                .try_into()
                .ok()
        } else {
            None
        };
        stage1_row_into_slot::<true>(
            y_s1,
            y_s1 % 3,
            packet,
            lut_f32,
            z_table,
            &trigs,
            frq_mult,
            ab_mult,
            scale_ir,
            scratch,
            ir_dst,
        );

        if y_s1 == s1_start + 1 {
            prime_down_edges_from_ring(
                s1_start % 3,
                y_s1 % 3,
                s1_start & 1,
                base_threshold,
                exp_scale,
                scratch,
            );
        }

        if y_s1 == 0 && y0 == 0 {
            run_filter1_row_from_ring(0, params, base_threshold, exp_scale, scratch);
            let planes = [
                &scratch.f1_a[0],
                &scratch.f1_b[0],
                &scratch.f1_a[1],
                &scratch.f1_b[1],
                &scratch.f1_a[2],
                &scratch.f1_b[2],
            ];
            on_row(0, 0, planes);
        }
        if y_s1 >= s1_start + 2 {
            let y_f1 = y_s1 - 1;
            if y_f1 >= y0 && y_f1 < y1 {
                run_filter1_row_from_ring(y_f1, params, base_threshold, exp_scale, scratch);
                let planes = [
                    &scratch.f1_a[0],
                    &scratch.f1_b[0],
                    &scratch.f1_a[1],
                    &scratch.f1_b[1],
                    &scratch.f1_a[2],
                    &scratch.f1_b[2],
                ];
                on_row(y_f1 - y0, y_f1, planes);
            }
        }
        if y_s1 == DEPTH_HEIGHT - 1 && y1 == DEPTH_HEIGHT {
            let y_last = DEPTH_HEIGHT - 1;
            run_filter1_row_from_ring(y_last, params, base_threshold, exp_scale, scratch);
            let planes = [
                &scratch.f1_a[0],
                &scratch.f1_b[0],
                &scratch.f1_a[1],
                &scratch.f1_b[1],
                &scratch.f1_a[2],
                &scratch.f1_b[2],
            ];
            on_row(y_last - y0, y_last, planes);
        }
    }
}

#[inline]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names
)]
fn emit_stage2_and_maybe_filter2(
    y_s2: usize,
    y0: usize,
    y1: usize,
    in_planes: [&[f32; DEPTH_WIDTH]; 6],
    edge_in: &[u8; DEPTH_WIDTH],
    x_table: &[f32],
    z_table: &[f32],
    params: &DepthProcessorParams,
    edge_aware: bool,
    scratch_s2_raw: &mut [[f32; PAD_WIDTH]],
    scratch_s2_gated: &mut [[f32; PAD_WIDTH]],
    scratch_s2_ir: &mut [[f32; PAD_WIDTH]],
    scratch_s2_edge: &mut [[u8; DEPTH_WIDTH]],
    depth_out_rev: &mut [f32],
) {
    let px_off = y_s2 * DEPTH_WIDTH;
    let x_row: &[f32; DEPTH_WIDTH] = x_table[px_off..px_off + DEPTH_WIDTH]
        .try_into()
        .unwrap_or(&[0.0; DEPTH_WIDTH]);
    let z_row: &[f32; DEPTH_WIDTH] = z_table[px_off..px_off + DEPTH_WIDTH]
        .try_into()
        .unwrap_or(&[0.0; DEPTH_WIDTH]);

    if !edge_aware {
        let d_dst_off = (y1 - 1 - y_s2) * DEPTH_WIDTH;
        let mut dummy_g = [0.0_f32; 8];
        let mut dummy_ir = [0.0_f32; 8];
        stage2_row_padded::<false>(
            in_planes,
            x_row,
            z_row,
            edge_in,
            params,
            &mut depth_out_rev[d_dst_off..d_dst_off + DEPTH_WIDTH],
            &mut dummy_g,
            &mut dummy_ir,
        );
        return;
    }

    let s2_slot = y_s2 % 3;
    scratch_s2_edge[s2_slot].copy_from_slice(edge_in);
    stage2_row_padded::<true>(
        in_planes,
        x_row,
        z_row,
        edge_in,
        params,
        &mut scratch_s2_raw[s2_slot],
        &mut scratch_s2_gated[s2_slot],
        &mut scratch_s2_ir[s2_slot],
    );

    if y_s2 == 0 && y0 == 0 {
        let d_dst_off = (y1 - 1) * DEPTH_WIDTH;
        if let Ok(d_dst) = (&mut depth_out_rev[d_dst_off..d_dst_off + DEPTH_WIDTH]).try_into() {
            filter2_row_padded(
                0,
                &scratch_s2_raw[0],
                [
                    &scratch_s2_gated[0],
                    &scratch_s2_gated[0],
                    &scratch_s2_gated[0],
                ],
                [&scratch_s2_ir[0], &scratch_s2_ir[0], &scratch_s2_ir[0]],
                &scratch_s2_edge[0],
                params,
                d_dst,
            );
        }
    }

    if y_s2 >= 2 {
        let y_f2 = y_s2 - 1;
        if y_f2 >= y0 && y_f2 < y1 {
            let sp = (y_f2 - 1) % 3;
            let sc = y_f2 % 3;
            let sn = (y_f2 + 1) % 3;
            let d_dst_off = (y1 - 1 - y_f2) * DEPTH_WIDTH;
            if let Ok(d_dst) = (&mut depth_out_rev[d_dst_off..d_dst_off + DEPTH_WIDTH]).try_into() {
                filter2_row_padded(
                    y_f2,
                    &scratch_s2_raw[sc],
                    [
                        &scratch_s2_gated[sp],
                        &scratch_s2_gated[sc],
                        &scratch_s2_gated[sn],
                    ],
                    [&scratch_s2_ir[sp], &scratch_s2_ir[sc], &scratch_s2_ir[sn]],
                    &scratch_s2_edge[sc],
                    params,
                    d_dst,
                );
            }
        }
    }

    if y_s2 == DEPTH_HEIGHT - 1 && y1 == DEPTH_HEIGHT {
        let y_last = DEPTH_HEIGHT - 1;
        let sl = y_last % 3;
        if let Ok(d_dst) = (&mut depth_out_rev[..DEPTH_WIDTH]).try_into() {
            filter2_row_padded(
                y_last,
                &scratch_s2_raw[sl],
                [
                    &scratch_s2_gated[sl],
                    &scratch_s2_gated[sl],
                    &scratch_s2_gated[sl],
                ],
                [&scratch_s2_ir[sl], &scratch_s2_ir[sl], &scratch_s2_ir[sl]],
                &scratch_s2_edge[sl],
                params,
                d_dst,
            );
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_fused_band(
    band: &mut FusedBand<'_>,
    packet: &[u8],
    lut_f32: &[f32; DEPTH_LUT_SIZE],
    x_table: &[f32],
    z_table: &[f32],
    trig_planar: &[f32],
    params: &DepthProcessorParams,
    bilateral: bool,
    edge_aware: bool,
) {
    let trigs = build_trig_views(trig_planar);
    let frq_mult = params.ab_multiplier_per_frq;
    let ab_mult = params.ab_multiplier;
    let scale_ir = 0.333_333_3_f32 * params.ab_output_multiplier;
    let y0 = band.y0;
    let y1 = band.y1;

    let s2_start = if edge_aware { y0.saturating_sub(1) } else { y0 };
    let s2_end = if edge_aware {
        (y1 + 1).min(DEPTH_HEIGHT)
    } else {
        y1
    };

    if !bilateral {
        let all_ones = [1_u8; DEPTH_WIDTH];
        for y_s2 in s2_start..s2_end {
            let ir_dst = if y_s2 >= y0 && y_s2 < y1 {
                let ir_dst_off = (y1 - 1 - y_s2) * DEPTH_WIDTH;
                (&mut band.ir_out_rev[ir_dst_off..ir_dst_off + DEPTH_WIDTH])
                    .try_into()
                    .ok()
            } else {
                None
            };
            stage1_row_into_slot::<false>(
                y_s2,
                0,
                packet,
                lut_f32,
                z_table,
                &trigs,
                frq_mult,
                ab_mult,
                scale_ir,
                band.scratch,
                ir_dst,
            );
            let s = &mut *band.scratch;
            let in_planes: [&[f32; DEPTH_WIDTH]; 6] = [
                pad_active_row(&s.s1_a[0]),
                pad_active_row(&s.s1_b[0]),
                pad_active_row(&s.s1_a[3]),
                pad_active_row(&s.s1_b[3]),
                pad_active_row(&s.s1_a[6]),
                pad_active_row(&s.s1_b[6]),
            ];
            emit_stage2_and_maybe_filter2(
                y_s2,
                y0,
                y1,
                in_planes,
                &all_ones,
                x_table,
                z_table,
                params,
                edge_aware,
                &mut s.s2_raw,
                &mut s.s2_gated,
                &mut s.s2_ir,
                &mut s.s2_edge,
                band.depth_out_rev,
            );
        }
        return;
    }

    let base_threshold = (params.joint_bilateral_ab_threshold
        * params.joint_bilateral_ab_threshold)
        / (params.ab_multiplier * params.ab_multiplier);
    let exp_scale = -CPP_BILATERAL_LOG2_E * params.joint_bilateral_exp;

    let s1_start = s2_start.saturating_sub(1);
    let s1_end = (s2_end + 1).min(DEPTH_HEIGHT);

    for y_s1 in s1_start..s1_end {
        let ir_dst = if y_s1 >= y0 && y_s1 < y1 {
            let ir_dst_off = (y1 - 1 - y_s1) * DEPTH_WIDTH;
            (&mut band.ir_out_rev[ir_dst_off..ir_dst_off + DEPTH_WIDTH])
                .try_into()
                .ok()
        } else {
            None
        };
        stage1_row_into_slot::<true>(
            y_s1,
            y_s1 % 3,
            packet,
            lut_f32,
            z_table,
            &trigs,
            frq_mult,
            ab_mult,
            scale_ir,
            band.scratch,
            ir_dst,
        );

        if y_s1 == s1_start + 1 {
            prime_down_edges_from_ring(
                s1_start % 3,
                y_s1 % 3,
                s1_start & 1,
                base_threshold,
                exp_scale,
                band.scratch,
            );
        }

        let mut run_y_s2 = |y_s2: usize| {
            run_filter1_row_from_ring(y_s2, params, base_threshold, exp_scale, band.scratch);
            let s = &mut *band.scratch;
            let in_planes = [
                &s.f1_a[0], &s.f1_b[0], &s.f1_a[1], &s.f1_b[1], &s.f1_a[2], &s.f1_b[2],
            ];
            let edge_in = &s.f1_edge[0];
            emit_stage2_and_maybe_filter2(
                y_s2,
                y0,
                y1,
                in_planes,
                edge_in,
                x_table,
                z_table,
                params,
                edge_aware,
                &mut s.s2_raw,
                &mut s.s2_gated,
                &mut s.s2_ir,
                &mut s.s2_edge,
                band.depth_out_rev,
            );
        };

        if y_s1 == 0 && s2_start == 0 {
            run_y_s2(0);
        }
        if y_s1 >= s1_start + 2 {
            let y_s2 = y_s1 - 1;
            if y_s2 >= s2_start && y_s2 < s2_end {
                run_y_s2(y_s2);
            }
        }
        if y_s1 == DEPTH_HEIGHT - 1 && s2_end == DEPTH_HEIGHT {
            run_y_s2(DEPTH_HEIGHT - 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::P0_TABLES_RESPONSE_SIZE;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn test_ir_params() -> IrCameraParams {
        IrCameraParams {
            fx: 365.729_3,
            fy: 365.729_3,
            cx: 257.603_8,
            cy: 206.867,
            k1: 0.086_768_14,
            k2: -0.267_656_4,
            k3: 0.101_132_5,
            p1: 0.0,
            p2: 0.0,
        }
    }

    #[test]
    fn lut11to16_endpoints_and_monotonicity() {
        let lut = IrCameraTables::build_lookup_table();
        assert_eq!(lut[0], 0);
        assert_eq!(lut[1], 1);
        assert_eq!(lut[128], 128);
        assert_eq!(lut[256], 256);
        assert_eq!(lut[1023], 16_320);
        assert_eq!(lut[1024], 32_767);
        assert_eq!(lut[1025], -1);
        assert_eq!(lut[2047], -16_320);
    }

    #[test]
    fn distort_undistort_round_trip() {
        let params = IrCameraParams {
            p1: 0.001_2,
            p2: -0.001_5,
            ..test_ir_params()
        };
        for &(xu, yu) in &[(0.0, 0.0), (0.25, -0.15), (-0.4, 0.35), (0.55, 0.45)] {
            let (xd, yd) = IrCameraTables::distort(&params, xu, yu);
            let (rx, ry, ok) = IrCameraTables::undistort(&params, xd, yd);
            assert!(ok);
            assert!((rx - xu).abs() < 1e-12);
            assert!((ry - yu).abs() < 1e-12);
        }
    }

    #[test]
    fn ir_camera_tables_rejects_invalid_params() {
        assert_eq!(
            IrCameraTables::new(IrCameraParams::default()),
            Err(Freenect2Error::InvalidIrCameraParams {
                reason: "focal lengths fx and fy must be non-zero"
            })
        );
        assert_eq!(
            IrCameraTables::new(IrCameraParams {
                fx: f32::NAN,
                ..test_ir_params()
            }),
            Err(Freenect2Error::InvalidIrCameraParams {
                reason: "all parameters must be finite"
            })
        );
    }

    #[test]
    fn processor_negative_errors_and_border_decode() -> TestResult {
        let mut proc = CpuDepthPacketProcessor::uninitialized();
        let packet = vec![0_u8; DEPTH_MIN_PACKET_BYTES];
        let mut ir = vec![0.0_f32; DEPTH_PIXELS];
        let mut depth = vec![0.0_f32; DEPTH_PIXELS];

        assert_eq!(
            proc.process(&packet, &mut ir, &mut depth),
            Err(Freenect2Error::MissingCalibration(
                MissingCalibration::P0Tables
            ))
        );

        let p0_buf = vec![0_u8; P0_TABLES_RESPONSE_SIZE];
        proc.load_p0_tables_from_command_response(&p0_buf)?;
        assert_eq!(
            proc.process(&packet, &mut ir, &mut depth),
            Err(Freenect2Error::MissingCalibration(
                MissingCalibration::XzTables
            ))
        );

        proc.load_ir_camera_params(test_ir_params())?;
        assert_eq!(
            proc.process(&packet[..DEPTH_MIN_PACKET_BYTES - 1], &mut ir, &mut depth),
            Err(Freenect2Error::Protocol(ProtocolError::PacketTooShort {
                min: DEPTH_MIN_PACKET_BYTES,
                actual: DEPTH_MIN_PACKET_BYTES - 1
            }))
        );
        assert_eq!(
            proc.process(&packet, &mut ir[..DEPTH_PIXELS - 1], &mut depth),
            Err(Freenect2Error::InvalidBufferLength {
                expected: DEPTH_PIXELS,
                actual: DEPTH_PIXELS - 1
            })
        );
        assert_eq!(
            proc.process(&packet, &mut ir, &mut depth[..DEPTH_PIXELS - 1]),
            Err(Freenect2Error::InvalidBufferLength {
                expected: DEPTH_PIXELS,
                actual: DEPTH_PIXELS - 1
            })
        );

        let lut = IrCameraTables::build_lookup_table();
        assert_eq!(decode_pixel_measurement(&packet, &lut, 0, 0, 10)?, 0);
        assert_eq!(decode_pixel_measurement(&packet, &lut, 0, 511, 10)?, 0);
        assert_eq!(decode_pixel_measurement(&packet, &lut, 0, 100, 424)?, 0);
        Ok(())
    }

    #[test]
    fn from_tables_and_set_parameters_sync() -> TestResult {
        let ir_params = test_ir_params();
        let tables = IrCameraTables::new(ir_params)?;
        let p0 = P0Tables::from_command_response(&vec![0x11_u8; P0_TABLES_RESPONSE_SIZE])?;
        let mut proc = CpuDepthPacketProcessor::from_tables(
            &tables,
            &p0,
            DepthProcessorConfig {
                min_depth: 0.8,
                max_depth: 3.5,
                enable_bilateral_filter: true,
                enable_edge_aware_filter: false,
            },
        );
        assert_eq!(proc.x_table(), Some(tables.x_table()));
        assert_eq!(proc.z_table(), Some(tables.z_table()));
        assert_eq!(proc.parameters().min_depth.to_bits(), 800.0_f32.to_bits());
        assert_eq!(proc.parameters().max_depth.to_bits(), 3500.0_f32.to_bits());

        let mut custom_params = *proc.parameters();
        custom_params.phase_in_rad = [0.1, 2.2, 4.3];
        custom_params.min_depth = 1200.0;
        custom_params.max_depth = 4000.0;
        proc.set_parameters(custom_params);
        assert!((proc.configuration().min_depth - 1.2).abs() < 1e-6);
        assert!((proc.configuration().max_depth - 4.0).abs() < 1e-6);
        assert!(proc.trig_tables().is_some());
        Ok(())
    }

    #[test]
    fn fused_streaming_handles_all_filter_modes_band_edges_and_saturation() -> TestResult {
        let ir_params = test_ir_params();
        let p0 = P0Tables::allocated();
        let mut lut = IrCameraTables::build_lookup_table();
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = if i < 1024 {
                i16::try_from(i).unwrap_or(0)
            } else {
                -i16::try_from(i - 1024).unwrap_or(0)
            };
        }
        lut[1024] = SATURATED_RAW_MEASUREMENT;

        let freqs = [3.0_f64, 15.0, 2.0];
        let phase_p = [
            0.0_f64,
            2.0 * std::f64::consts::PI / 3.0,
            4.0 * std::f64::consts::PI / 3.0,
        ];
        let mut pkt = vec![0_u8; DEPTH_MIN_PACKET_BYTES];
        for y in 0..DEPTH_HEIGHT {
            // Vary depth across worker band seams and inject saturated pixels on one row.
            let depth_mm = if y < DEPTH_HEIGHT / 2 { 1600.0 } else { 2800.0 };
            let s_val = depth_mm / 625.0;
            for (f, &freq) in freqs.iter().enumerate() {
                let phi_f = ((s_val % freq) / freq) * TWO_PI_F64;
                for (p, &pp) in phase_p.iter().enumerate() {
                    let sf = f * 3 + p;
                    let sample = (115.0_f64 * (phi_f + pp).cos()).round();
                    #[allow(clippy::cast_possible_truncation)]
                    let s_i16 = sample as i16;
                    let code = if y == 100 && f == 0 && p == 0 {
                        1024_u16 // saturated raw measurement
                    } else if s_i16 >= 0 {
                        u16::try_from(s_i16).unwrap_or(0)
                    } else {
                        1024_u16 + u16::try_from(-s_i16).unwrap_or(0)
                    };
                    let row_base = sf * DEPTH_SUBFRAME_BYTES + y * DEPTH_SUBFRAME_ROW_BYTES;
                    for x in 1..(DEPTH_WIDTH - 1) {
                        let col_perm = (x >> 2) + ((x & 3) << 7);
                        let bit_pos = col_perm * 11;
                        let byte_off = row_base + (bit_pos >> 3);
                        let bit_shift = bit_pos & 7;
                        let cur = u32::from(pkt[byte_off])
                            | (u32::from(pkt[byte_off + 1]) << 8)
                            | (u32::from(*pkt.get(byte_off + 2).unwrap_or(&0)) << 16);
                        let val = cur | (u32::from(code & 0x7FF) << bit_shift);
                        let le = val.to_le_bytes();
                        pkt[byte_off] = le[0];
                        pkt[byte_off + 1] = le[1];
                        if let Some(b2) = pkt.get_mut(byte_off + 2) {
                            *b2 = le[2];
                        }
                    }
                }
            }
        }

        let mut proc =
            CpuDepthPacketProcessor::new(ir_params, &p0, DepthProcessorConfig::default())?;
        let mut params = *proc.parameters();
        params.ab_multiplier_per_frq = [1.0, 1.0, 1.0];
        proc.set_parameters(params);
        proc.load_lookup_table(&lut)?;

        let mut ir = vec![0.0_f32; DEPTH_PIXELS];
        let mut depth = vec![0.0_f32; DEPTH_PIXELS];
        let mut ir_ref = vec![0.0_f32; DEPTH_PIXELS];
        for (idx, (bilat, edge)) in [(true, true), (true, false), (false, true), (false, false)]
            .into_iter()
            .enumerate()
        {
            proc.set_configuration(DepthProcessorConfig {
                enable_bilateral_filter: bilat,
                enable_edge_aware_filter: edge,
                ..DepthProcessorConfig::default()
            });
            proc.process(&pkt, &mut ir, &mut depth)?;
            assert!(ir.iter().all(|v| v.is_finite() && *v >= 0.0));
            assert!(depth.iter().all(|v| v.is_finite() && *v >= 0.0));
            let valid = depth.iter().filter(|&&d| d > 1000.0 && d < 4000.0).count();
            assert!(
                valid > 150_000,
                "expected valid depth count for ({bilat},{edge})"
            );
            // IR output is invariant across bilateral/edge filter settings.
            if idx == 0 {
                ir_ref.copy_from_slice(&ir);
            } else {
                assert_eq!(
                    ir, ir_ref,
                    "IR must be invariant to filter mode ({bilat},{edge})"
                );
            }
        }
        Ok(())
    }
}
