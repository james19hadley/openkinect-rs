#![forbid(unsafe_code)]

//! Raw disparity-to-millimeter lookup tables (`DepthLut`) and RGB registration shifts.

use crate::error::FreenectError;
use crate::types::{
    DEPTH_MM_MAX_VALUE, DEPTH_MM_NO_VALUE, DEPTH_MM_TABLE_LEN, DEPTH_PIXELS, DEPTH_RAW_MAX_VALUE,
    DEPTH_RAW_NO_VALUE,
};
use crate::unpack::for_each_8_pixels_11bit;

/// Fixed-point horizontal shift scale used in registration tables (`REG_X_VAL_SCALE`).
pub(crate) const REG_X_VAL_SCALE: i32 = 256;
pub(crate) const S2D_PIXEL_CONST: f64 = 10.0;
pub(crate) const S2D_CONST_OFFSET: f64 = 0.375;
pub(crate) const DEPTH_SENSOR_X_RES: u16 = 1280;

/// Default `dcmos_rcmos_dist` override applied by `libfreenect` (`cameras.c:836`).
pub const DEFAULT_KINECT_RCMOS_DIST: f32 = 2.4;

/// Zero-plane geometric calibration parameters (`freenect_zero_plane_info`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZeroPlaneInfo {
    /// Distance between IR camera and IR emitter in cm (`dcmos_emitter_dist`).
    pub dcmos_emitter_dist: f32,
    /// Distance between IR camera and RGB camera in cm (`dcmos_rcmos_dist`).
    pub dcmos_rcmos_dist: f32,
    /// Focal length of the IR camera in mm (`reference_distance`).
    pub reference_distance: f32,
    /// Size of a single pixel on the zero plane in mm (`reference_pixel_size`).
    pub reference_pixel_size: f32,
}

impl ZeroPlaneInfo {
    /// Returns a copy with `dcmos_rcmos_dist` overridden to [`DEFAULT_KINECT_RCMOS_DIST`] (`2.4`),
    /// matching `freenect_fetch_zero_plane_info` in `cameras.c`.
    #[must_use]
    pub const fn with_kinect_rcmos_override(mut self) -> Self {
        self.dcmos_rcmos_dist = DEFAULT_KINECT_RCMOS_DIST;
        self
    }
}

/// Convert `f64` to `u16` matching GCC/Clang `x86_64` `(uint16_t)(double)` conversion semantics.
///
/// On `x86_64`, `cvttsd2si` converts finite values in `i32` range toward zero (wrapping modulo
/// 65536 on negative values and values >= 65536), and returns `0` after 16-bit masking for
/// out-of-range / non-finite (`0x8000_0000`) inputs.
#[inline]
#[must_use]
pub(crate) fn c_double_to_u16(val: f64) -> u16 {
    if !val.is_finite() || val <= -2_147_483_648.0 || val >= 2_147_483_648.0 {
        return 0;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        (val as i32) as u16
    }
}

/// Convert `f64` to `i32` matching GCC/Clang `x86_64` `cvttsd2si` conversion semantics.
#[inline]
#[must_use]
pub(crate) fn c_double_to_i32(val: f64) -> i32 {
    if !val.is_finite() || val <= -2_147_483_648.0 || val >= 2_147_483_648.0 {
        return i32::MIN;
    }
    #[allow(clippy::cast_possible_truncation)]
    {
        val as i32
    }
}

/// Convert a single 11-bit raw disparity value to depth in millimeters (`freenect_raw_to_mm`).
#[must_use]
pub fn raw_to_mm(raw: u16, zero_plane: &ZeroPlaneInfo, const_shift: f64) -> u16 {
    const PARAMETER_COEFFICIENT: f64 = 4.0;
    const SHIFT_SCALE: f64 = 10.0;
    const PIXEL_SIZE_FACTOR: f64 = 1.0;

    let fixed_ref_x = ((f64::from(raw)
        - (PARAMETER_COEFFICIENT * const_shift / PIXEL_SIZE_FACTOR))
        / PARAMETER_COEFFICIENT)
        - S2D_CONST_OFFSET;
    let metric = fixed_ref_x * f64::from(zero_plane.reference_pixel_size) * PIXEL_SIZE_FACTOR;
    let val = SHIFT_SCALE
        * ((metric * f64::from(zero_plane.reference_distance)
            / (f64::from(zero_plane.dcmos_emitter_dist) - metric))
            + f64::from(zero_plane.reference_distance));
    c_double_to_u16(val)
}

/// Build the `raw_to_mm_shift` lookup table (`2048` entries) matching `complete_tables`.
#[must_use]
pub fn build_raw_to_mm_table(
    zero_plane: &ZeroPlaneInfo,
    const_shift: f64,
) -> Box<[u16; DEPTH_RAW_MAX_VALUE]> {
    let mut fixed = Box::new([0_u16; DEPTH_RAW_MAX_VALUE]);
    for (i, slot) in fixed.iter_mut().enumerate() {
        #[allow(clippy::cast_possible_truncation)] // `i < 2048` always fits in `u16`.
        let raw = i as u16;
        *slot = raw_to_mm(raw, zero_plane, const_shift);
    }
    fixed[usize::from(DEPTH_RAW_NO_VALUE)] = DEPTH_MM_NO_VALUE;
    fixed
}

/// Build the horizontal RGB-registration shift table (`10_000` entries) matching `freenect_init_depth_to_rgb`.
#[must_use]
pub fn build_depth_to_rgb_shift(zero_plane: &ZeroPlaneInfo) -> Box<[i32]> {
    // In C (`registration.c:64`), `zpi->reference_pixel_size * x_scale * S2D_PIXEL_CONST`
    // is evaluated as `float` (`f32`) before dividing `1.0` (`double`).
    let x_scale = f32::from(DEPTH_SENSOR_X_RES / 640_u16);
    #[allow(clippy::cast_possible_truncation)]
    let denom_f32 = zero_plane.reference_pixel_size * x_scale * (S2D_PIXEL_CONST as f32);
    let pixel_size = 1.0 / f64::from(denom_f32);
    let pixels_between_rgb_and_ir_cmos =
        f64::from(zero_plane.dcmos_rcmos_dist) * pixel_size * S2D_PIXEL_CONST;
    let reference_distance_in_pixels =
        f64::from(zero_plane.reference_distance) * pixel_size * S2D_PIXEL_CONST;

    let mut table = vec![0_i32; DEPTH_MM_TABLE_LEN];
    for (i, slot) in table.iter_mut().enumerate() {
        #[allow(clippy::cast_precision_loss)] // `i < 10_000` is exact in `f64`.
        let current_depth_in_pixels = (i as f64) * pixel_size;
        let val = ((pixels_between_rgb_and_ir_cmos
            * (current_depth_in_pixels - reference_distance_in_pixels)
            / current_depth_in_pixels)
            + S2D_CONST_OFFSET)
            * f64::from(REG_X_VAL_SCALE);
        *slot = c_double_to_i32(val);
    }

    table.into_boxed_slice()
}

/// Validate that every raw 11-bit disparity sample in `input_raw` is `< 2048`.
#[inline]
pub(crate) fn validate_raw_11bit_slice(input_raw: &[u16]) -> Result<(), FreenectError> {
    let mut oor_mask = 0_u16;
    for &raw in input_raw {
        oor_mask |= raw;
    }
    if usize::from(oor_mask) >= DEPTH_RAW_MAX_VALUE
        && let Some(&bad) = input_raw
            .iter()
            .find(|&&raw| usize::from(raw) >= DEPTH_RAW_MAX_VALUE)
    {
        return Err(FreenectError::RawDepthOutOfRange(bad));
    }
    Ok(())
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn map_12_raw_to_mm_into(
    clamped: &[u16; DEPTH_RAW_MAX_VALUE],
    src: &[u16; 12],
    dst: &mut [u16; 12],
) {
    // 12-pixel stride (> LLVM's 8-lane interleave group threshold) plus 3× `u64` GPR loads keeps
    // masking `& 0x7FF` and LUT indexing in scalar GPRs, preventing both SSE2 `pextrw` chains and
    // AVX-512 `vpermt2w` / `vpgather` vectorization regressions.
    let w0 = u64::from(src[0])
        | (u64::from(src[1]) << 16)
        | (u64::from(src[2]) << 32)
        | (u64::from(src[3]) << 48);
    let w1 = u64::from(src[4])
        | (u64::from(src[5]) << 16)
        | (u64::from(src[6]) << 32)
        | (u64::from(src[7]) << 48);
    let w2 = u64::from(src[8])
        | (u64::from(src[9]) << 16)
        | (u64::from(src[10]) << 32)
        | (u64::from(src[11]) << 48);
    dst[0] = clamped[(w0 as usize) & 0x7FF];
    dst[1] = clamped[((w0 >> 16) as usize) & 0x7FF];
    dst[2] = clamped[((w0 >> 32) as usize) & 0x7FF];
    dst[3] = clamped[((w0 >> 48) as usize) & 0x7FF];
    dst[4] = clamped[(w1 as usize) & 0x7FF];
    dst[5] = clamped[((w1 >> 16) as usize) & 0x7FF];
    dst[6] = clamped[((w1 >> 32) as usize) & 0x7FF];
    dst[7] = clamped[((w1 >> 48) as usize) & 0x7FF];
    dst[8] = clamped[(w2 as usize) & 0x7FF];
    dst[9] = clamped[((w2 >> 16) as usize) & 0x7FF];
    dst[10] = clamped[((w2 >> 32) as usize) & 0x7FF];
    dst[11] = clamped[((w2 >> 48) as usize) & 0x7FF];
}

/// Precomputed disparity-to-millimeter lookup table for `FREENECT_DEPTH_MM`.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), freenect::FreenectError> {
/// use freenect::{DEPTH_RAW_NO_VALUE, DepthLut, FreenectError, ZeroPlaneInfo};
///
/// let zpi = ZeroPlaneInfo {
///     dcmos_emitter_dist: 7.5,
///     dcmos_rcmos_dist: 2.4,
///     reference_distance: 120.0,
///     reference_pixel_size: 0.1042,
/// };
/// let lut = DepthLut::new(&zpi, 272.0);
/// assert_eq!(lut.lookup_clamped(DEPTH_RAW_NO_VALUE)?, 0);
/// assert!(matches!(
///     lut.lookup_clamped(2048),
///     Err(FreenectError::RawDepthOutOfRange(2048))
/// ));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DepthLut {
    raw_to_mm_shift: Box<[u16; DEPTH_RAW_MAX_VALUE]>,
    raw_to_mm_clamped: Box<[u16; DEPTH_RAW_MAX_VALUE]>,
}

impl DepthLut {
    /// Precompute the 2048-entry raw-disparity -> millimeter LUT.
    #[must_use]
    pub fn new(zero_plane: &ZeroPlaneInfo, const_shift: f64) -> Self {
        let raw_to_mm_shift = build_raw_to_mm_table(zero_plane, const_shift);
        let mut raw_to_mm_clamped = Box::new([0_u16; DEPTH_RAW_MAX_VALUE]);
        for (dst, &src) in raw_to_mm_clamped.iter_mut().zip(raw_to_mm_shift.iter()) {
            *dst = src.min(DEPTH_MM_MAX_VALUE);
        }
        Self {
            raw_to_mm_shift,
            raw_to_mm_clamped,
        }
    }

    /// Borrow the underlying 2048-entry `raw_to_mm_shift` table.
    #[must_use]
    pub fn raw_to_mm_table(&self) -> &[u16; DEPTH_RAW_MAX_VALUE] {
        &self.raw_to_mm_shift
    }

    /// Look up a single 11-bit raw disparity value (`0..2048`), clamping `>= 10_000` to `10_000`.
    ///
    /// # Errors
    ///
    /// Returns [`FreenectError::RawDepthOutOfRange`] if `raw >= 2048`.
    #[inline]
    pub fn lookup_clamped(&self, raw: u16) -> Result<u16, FreenectError> {
        self.raw_to_mm_clamped
            .get(usize::from(raw))
            .copied()
            .ok_or(FreenectError::RawDepthOutOfRange(raw))
    }

    /// Convert a packed 11-bit depth frame (`422_400` bytes) directly into `output_mm` (`307_200` `u16`s).
    ///
    /// Mirrors `freenect_apply_depth_to_mm` in `registration.c`. Zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`FreenectError::InvalidBufferLength`] if `input_packed.len() < 422_400` or
    /// `output_mm.len() != 307_200`.
    pub fn apply_packed_to_mm(
        &self,
        input_packed: &[u8],
        output_mm: &mut [u16],
    ) -> Result<(), FreenectError> {
        const EXPECTED_PACKED_BYTES: usize = DEPTH_PIXELS * 11 / 8;

        if output_mm.len() != DEPTH_PIXELS {
            return Err(FreenectError::InvalidBufferLength {
                expected: DEPTH_PIXELS,
                actual: output_mm.len(),
            });
        }
        if input_packed.len() < EXPECTED_PACKED_BYTES {
            return Err(FreenectError::InvalidBufferLength {
                expected: EXPECTED_PACKED_BYTES,
                actual: input_packed.len(),
            });
        }

        let clamped = &self.raw_to_mm_clamped;
        for (in_chunk, out_chunk) in input_packed[..EXPECTED_PACKED_BYTES]
            .as_chunks::<11>()
            .0
            .iter()
            .zip(output_mm.as_chunks_mut::<8>().0.iter_mut())
        {
            for_each_8_pixels_11bit(in_chunk, |lane, raw| {
                out_chunk[lane] = clamped[raw & 0x7FF];
            });
        }

        Ok(())
    }

    /// Convert an unpacked 11-bit depth frame (`307_200` `u16`s) into `output_mm` (`307_200` `u16`s).
    ///
    /// Mirrors `freenect_apply_depth_unpacked_to_mm` in `registration.c`. Zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`FreenectError::InvalidBufferLength`] if either slice length is not `307_200`, or
    /// [`FreenectError::RawDepthOutOfRange`] if any input pixel is `>= 2048`.
    pub fn apply_unpacked_to_mm(
        &self,
        input_raw: &[u16],
        output_mm: &mut [u16],
    ) -> Result<(), FreenectError> {
        if input_raw.len() != DEPTH_PIXELS {
            return Err(FreenectError::InvalidBufferLength {
                expected: DEPTH_PIXELS,
                actual: input_raw.len(),
            });
        }
        if output_mm.len() != DEPTH_PIXELS {
            return Err(FreenectError::InvalidBufferLength {
                expected: DEPTH_PIXELS,
                actual: output_mm.len(),
            });
        }
        validate_raw_11bit_slice(input_raw)?;

        let clamped = &self.raw_to_mm_clamped;
        for (src_chunk, dst_chunk) in input_raw
            .as_chunks::<12>()
            .0
            .iter()
            .zip(output_mm.as_chunks_mut::<12>().0.iter_mut())
        {
            map_12_raw_to_mm_into(clamped, src_chunk, dst_chunk);
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_zero_plane() -> ZeroPlaneInfo {
        ZeroPlaneInfo {
            dcmos_emitter_dist: 7.5,
            dcmos_rcmos_dist: 2.4,
            reference_distance: 120.0,
            reference_pixel_size: 0.1042,
        }
    }

    #[test]
    fn no_value_sentinel_is_zero() {
        let lut = DepthLut::new(&sample_zero_plane(), 272.0);
        assert_eq!(lut.raw_to_mm_table()[usize::from(DEPTH_RAW_NO_VALUE)], 0);
    }

    #[test]
    fn unpacked_rejects_out_of_range_raw_pixel_without_mutating_output() {
        let lut = DepthLut::new(&sample_zero_plane(), 272.0);
        let mut input = vec![500_u16; DEPTH_PIXELS];
        input[123] = 2048;
        let mut out = vec![0xBEEF_u16; DEPTH_PIXELS];
        assert!(matches!(
            lut.apply_unpacked_to_mm(&input, &mut out),
            Err(FreenectError::RawDepthOutOfRange(2048))
        ));
        assert!(out.iter().all(|&v| v == 0xBEEF));
    }

    #[test]
    fn lookup_clamped_and_packed_unpacked_match_exactly() -> Result<(), FreenectError> {
        let zpi = sample_zero_plane();
        let lut = DepthLut::new(&zpi, 272.0);
        assert_eq!(lut.lookup_clamped(DEPTH_RAW_NO_VALUE)?, DEPTH_MM_NO_VALUE);
        assert!(matches!(
            lut.lookup_clamped(2048),
            Err(FreenectError::RawDepthOutOfRange(2048))
        ));

        let raw_table = lut.raw_to_mm_table();
        for raw in 0..2048_u16 {
            let expected = raw_table[usize::from(raw)].min(DEPTH_MM_MAX_VALUE);
            assert_eq!(lut.lookup_clamped(raw)?, expected);
        }

        // Verify clamping when raw_to_mm_table produces >= 10_000.
        let large_shift_lut = DepthLut::new(&zpi, 50.0);
        assert!(
            large_shift_lut
                .raw_to_mm_table()
                .iter()
                .any(|&mm| mm > DEPTH_MM_MAX_VALUE)
        );
        for raw in 0..2048_u16 {
            assert!(large_shift_lut.lookup_clamped(raw)? <= DEPTH_MM_MAX_VALUE);
        }

        // Build deterministic packed 11-bit frame covering all 2048 raw values + 2047 sentinel.
        let mut packed = vec![0_u8; DEPTH_PIXELS * 11 / 8];
        for (idx, chunk) in packed.as_chunks_mut::<11>().0.iter_mut().enumerate() {
            let base = u16::try_from((idx * 8) & 0x7FF)
                .map_err(|_| FreenectError::RawDepthOutOfRange(u16::MAX))?;
            let vals = [
                base & 0x7FF,
                (base + 1) & 0x7FF,
                (base + 2) & 0x7FF,
                (base + 3) & 0x7FF,
                (base + 4) & 0x7FF,
                (base + 5) & 0x7FF,
                (base + 6) & 0x7FF,
                if idx == 0 {
                    DEPTH_RAW_NO_VALUE
                } else {
                    (base + 7) & 0x7FF
                },
            ];
            let mut acc = 0_u128;
            for v in vals {
                acc = (acc << 11) | u128::from(v);
            }
            for (b_idx, slot) in chunk.iter_mut().enumerate() {
                let shift = (10 - b_idx) * 8;
                *slot = ((acc >> shift) & 0xFF) as u8;
            }
        }

        let mut unpacked = vec![0_u16; DEPTH_PIXELS];
        crate::unpack::unpack_11bit_to_16bit(&packed, &mut unpacked)?;
        let mut mm_packed = vec![0_u16; DEPTH_PIXELS];
        let mut mm_unpacked = vec![0_u16; DEPTH_PIXELS];
        large_shift_lut.apply_packed_to_mm(&packed, &mut mm_packed)?;
        large_shift_lut.apply_unpacked_to_mm(&unpacked, &mut mm_unpacked)?;
        assert_eq!(mm_packed, mm_unpacked);
        assert_eq!(mm_packed[7], DEPTH_MM_NO_VALUE);

        // Buffer length errors and degenerate zero_plane handling.
        assert!(matches!(
            lut.apply_packed_to_mm(&packed[..10], &mut mm_packed),
            Err(FreenectError::InvalidBufferLength { .. })
        ));
        assert!(matches!(
            lut.apply_packed_to_mm(&packed, &mut mm_packed[..10]),
            Err(FreenectError::InvalidBufferLength { .. })
        ));
        assert!(matches!(
            lut.apply_unpacked_to_mm(&unpacked[..10], &mut mm_unpacked),
            Err(FreenectError::InvalidBufferLength { .. })
        ));
        assert!(matches!(
            lut.apply_unpacked_to_mm(&unpacked, &mut mm_unpacked[..10]),
            Err(FreenectError::InvalidBufferLength { .. })
        ));

        let zero_zpi = ZeroPlaneInfo {
            dcmos_emitter_dist: 0.0,
            dcmos_rcmos_dist: 0.0,
            reference_distance: 0.0,
            reference_pixel_size: 0.0,
        };
        let shift_tbl = build_depth_to_rgb_shift(&zero_zpi);
        assert_eq!(shift_tbl.len(), DEPTH_MM_TABLE_LEN);
        assert_eq!(shift_tbl[0], i32::MIN);
        Ok(())
    }
}
