#![forbid(unsafe_code)]

//! Depth <-> RGB calibration registration tables and pixel scatter/mapping kernels.

use crate::error::FreenectError;
use crate::lut::{
    DepthLut, REG_X_VAL_SCALE, ZeroPlaneInfo, build_depth_to_rgb_shift, c_double_to_i32,
    validate_raw_11bit_slice,
};
use crate::types::{
    DEPTH_HEIGHT, DEPTH_MM_MAX_VALUE, DEPTH_MM_NO_VALUE, DEPTH_MM_TABLE_LEN, DEPTH_PIXELS,
    DEPTH_RAW_MAX_VALUE, DEPTH_WIDTH,
};
use crate::unpack::unpack_8_pixels;

/// Polynomial registration coefficients returned by Kinect firmware (`freenect_reg_info`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RegInfo {
    /// Unused by mapping algorithm.
    pub dx_center: i32,
    /// X 3rd-order polynomial step.
    pub ax: i32,
    /// X 2nd-order vertical step.
    pub bx: i32,
    /// X 2nd-order mixed step.
    pub cx: i32,
    /// X vertical cross-derivative step.
    pub dx: i32,
    /// Initial X shift.
    pub dx_start: i32,
    /// Y 3rd-order polynomial step.
    pub ay: i32,
    /// Y 2nd-order vertical step.
    pub by: i32,
    /// Y 2nd-order mixed step.
    pub cy: i32,
    /// Y vertical cross-derivative step.
    pub dy: i32,
    /// Initial Y shift.
    pub dy_start: i32,
    /// Unused by mapping algorithm.
    pub dx_beta_start: i32,
    /// Unused by mapping algorithm.
    pub dy_beta_start: i32,
    /// Unused by mapping algorithm.
    pub rollout_blank: i32,
    /// Unused by mapping algorithm.
    pub rollout_size: i32,
    /// Unused by mapping algorithm.
    pub dx_beta_inc: i32,
    /// Unused by mapping algorithm.
    pub dy_beta_inc: i32,
    /// Initial `dX/dx`.
    pub dxdx_start: i32,
    /// Initial `dX/dy`.
    pub dxdy_start: i32,
    /// Initial `dY/dx`.
    pub dydx_start: i32,
    /// Initial `dY/dy`.
    pub dydy_start: i32,
    /// Initial `d^2X/dx^2`.
    pub dxdxdx_start: i32,
    /// Initial `d^2Y/dx^2`.
    pub dydxdx_start: i32,
    /// Initial `d^2X/dxdy`.
    pub dxdxdy_start: i32,
    /// Initial `d^2Y/dxdy`.
    pub dydxdy_start: i32,
    /// Unused by mapping algorithm.
    pub back_comp1: i32,
    /// Initial `d^2X/dy^2`.
    pub dydydx_start: i32,
    /// Unused by mapping algorithm.
    pub back_comp2: i32,
    /// Initial `d^2Y/dy^2`.
    pub dydydy_start: i32,
}

/// Registration line padding metadata (`freenect_reg_pad_info`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RegPadInfo {
    /// Leading padding lines.
    pub start_lines: u16,
    /// Trailing padding lines.
    pub end_lines: u16,
    /// Cropped lines.
    pub cropping_lines: u16,
}

/// Invalid entry marker in `scratch_map` (`>= DEPTH_PIXELS`).
const MAP_INVALID: u32 = u32::MAX;
/// Out-of-bounds `row_off` sentinel in `RectifyLookup::Full`: for any `nx in 0..640`,
/// `ROW_OFF_INVALID.wrapping_add(nx) < 0`, which fails the single unsigned `< DEPTH_PIXELS` test.
const ROW_OFF_INVALID: i32 = i32::MIN;
/// Sentinel shift for invalid raw/mm depths (`0` or `>= 10_000`) in `Compact` mode:
/// with `tab_x in 0..=0x000F_FFFF`, `tab_x + INVALID_SHIFT` is always `<= -0x1FF0_0001 < -255`.
const INVALID_SHIFT: i32 = -0x2000_0000;
/// Power-of-two depth-to-shift LUT size (`16_384` entries = 64 KiB) for branchless `& 0x3FFF`
/// lookup whenever all pixels in a row are `< 16_384` (true for every real Kinect v1 frame).
const MAP_SHIFT_LUT_LEN: usize = 16_384;
const MAP_SHIFT_LUT_MASK: usize = MAP_SHIFT_LUT_LEN - 1;
/// Bit mask for lossless 20-bit `tab_x` (`0..=327_680 < 2^19`) in `RectifyLookup::Compact`.
const COMPACT_TAB_X_MASK: u32 = 0x000F_FFFF;
/// Bit shift for `cy_clamped` (`0..=480`) in `RectifyLookup::Compact`.
const COMPACT_CY_SHIFT: u32 = 20;
/// Out-of-bounds row sentinel in `RectifyLookup::Compact`: `480 * 640 + nx >= DEPTH_PIXELS`.
#[allow(clippy::cast_possible_truncation)]
const COMPACT_CY_INVALID: u32 = DEPTH_HEIGHT as u32;
/// 16-lane L1-hot dummy sink (32 bytes = half a cache line) appended to `scratch_z_buffer` so
/// invalid/OOB pixels in Pass 1 write harmlessly to `DEPTH_PIXELS + (x & 15)` without branch
/// mispredictions or store-forwarding stalls across stride-2 even/odd passes (8 lanes per pass).
const Z_SINK_LANES: usize = 16;
/// Power-of-two backing length (`524_288` `u16`s = 1 MiB virtual, upper 434 KiB untouched zero
/// pages) so `scratch_z` indexing uses a single `& SCRATCH_Z_MASK` without bounds checks or
/// `cmp+cmov` clamping. `MAP_INVALID & SCRATCH_Z_MASK` lands on the permanently zeroed final slot.
const SCRATCH_Z_LEN: usize = 1 << 19;
const SCRATCH_Z_MASK: usize = SCRATCH_Z_LEN - 1;
const Z_SINK_END: usize = DEPTH_PIXELS + Z_SINK_LANES;

/// Compact (`1.23 MiB`, L2-resident) or full (`2.46 MiB`) precomputed rectification lookup table.
///
/// For `Compact`, `tab_x` is `0..=327_680` (19 bits) and `cy` is `0..=480` (9 bits). Packing
/// `(cy_clamped << 20) | tab_x_u32` preserves the exact `327_680` OOB sentinel while fitting inside
/// 1.25 MiB L2 cache.
#[derive(Debug, Clone, PartialEq, Eq)]
enum RectifyLookup {
    Compact(Box<[u32]>),
    Full(Box<[(i32, i32)]>),
}

/// Precomputed streaming row schedule for [`Registration::map_rgb_to_depth`].
///
/// Tracks, for each depth row `y`, the last depth row `row_ready_at[y]` that can write to any RGB
/// row touched by `y`, plus which RGB rows `clear_rows` first become active at depth row `y`.
/// This allows Pass 2 to emit depth rows as soon as their RGB z-buffer band is finalized, keeping
/// both `scratch_map` and the active `scratch_z_buffer` band inside L1/L2 cache.
#[derive(Debug, Clone, PartialEq, Eq)]
struct MapRowSchedule {
    /// For each depth row `y in 0..480`, the last depth row `>= y` touching any RGB row used by `y`.
    row_ready_at: [u16; DEPTH_HEIGHT],
    /// Offsets into `clear_rows` for each depth row `y` (`clear_offsets[y]..clear_offsets[y + 1]`).
    clear_offsets: [u16; DEPTH_HEIGHT + 1],
    /// RGB row indices `cy in 0..480` whose `scratch_z_buffer` line must be reset right before row `y`.
    clear_rows: Box<[u16]>,
    /// Number of rows in `scratch_map` ring buffer (`power of 2`, or `DEPTH_HEIGHT` when full-frame).
    ring_rows: usize,
    /// Bitmask (`ring_rows - 1`) when `ring_rows` is a power of two `< DEPTH_HEIGHT`, else `usize::MAX`.
    ring_mask: usize,
    /// True if depth row `y` has any pixel with `cy == DEPTH_HEIGHT - 1` (the only rows that can
    /// ever reference the final RGB pixel `DEPTH_PIXELS - 1`, where a 4-byte RGB load would cross
    /// the end of `rgb_raw`).
    row_may_hit_last_rgb: [bool; DEPTH_HEIGHT],
}

impl MapRowSchedule {
    fn build(rectify_table: &[[i32; 2]], target_offset_rows: usize) -> Self {
        const NONE_ROW: u16 = u16::MAX;
        let mut first_writer = [NONE_ROW; DEPTH_HEIGHT];
        let mut last_writer = [0_u16; DEPTH_HEIGHT];

        for (y, row) in rectify_table
            .as_chunks::<DEPTH_WIDTH>()
            .0
            .iter()
            .enumerate()
        {
            #[allow(clippy::cast_possible_truncation)] // `y < 480` fits in `u16`.
            let y_u16 = y as u16;
            for &[_, tab_y] in row {
                if let Ok(cy_raw) = usize::try_from(tab_y)
                    && let Some(cy) = cy_raw.checked_sub(target_offset_rows)
                    && cy < DEPTH_HEIGHT
                {
                    if first_writer[cy] == NONE_ROW {
                        first_writer[cy] = y_u16;
                    }
                    last_writer[cy] = y_u16;
                }
            }
        }

        let mut row_ready_at = [0_u16; DEPTH_HEIGHT];
        let mut row_may_hit_last_rgb = [false; DEPTH_HEIGHT];
        for (y, ((ready_slot, hits_last), row)) in row_ready_at
            .iter_mut()
            .zip(row_may_hit_last_rgb.iter_mut())
            .zip(rectify_table.as_chunks::<DEPTH_WIDTH>().0.iter())
            .enumerate()
        {
            #[allow(clippy::cast_possible_truncation)]
            let mut ready = y as u16;
            let mut may_last = false;
            for &[_, tab_y] in row {
                if let Ok(cy_raw) = usize::try_from(tab_y)
                    && let Some(cy) = cy_raw.checked_sub(target_offset_rows)
                    && cy < DEPTH_HEIGHT
                {
                    ready = ready.max(last_writer[cy]);
                    if cy == DEPTH_HEIGHT - 1 {
                        may_last = true;
                    }
                }
            }
            *ready_slot = ready;
            *hits_last = may_last;
        }

        // Bucket RGB rows by `first_writer[cy]` in CSR layout.
        let mut counts = [0_u16; DEPTH_HEIGHT];
        let mut total_active_rows = 0_usize;
        for &fw in &first_writer {
            if fw != NONE_ROW {
                counts[usize::from(fw)] += 1;
                total_active_rows += 1;
            }
        }
        let mut clear_offsets = [0_u16; DEPTH_HEIGHT + 1];
        for y in 0..DEPTH_HEIGHT {
            clear_offsets[y + 1] = clear_offsets[y] + counts[y];
        }
        let mut write_pos = clear_offsets;
        let mut clear_rows = vec![0_u16; total_active_rows].into_boxed_slice();
        for (cy, &fw) in first_writer.iter().enumerate() {
            if fw != NONE_ROW {
                let slot = usize::from(write_pos[usize::from(fw)]);
                write_pos[usize::from(fw)] += 1;
                #[allow(clippy::cast_possible_truncation)] // `cy < 480`.
                {
                    clear_rows[slot] = cy as u16;
                }
            }
        }

        // Compute exact peak number of simultaneously pending rows in the streaming window.
        let mut next_emit_y = 0_usize;
        let mut max_pending = 1_usize;
        for (y, _) in row_ready_at.iter().enumerate() {
            let pending = y - next_emit_y + 1;
            if pending > max_pending {
                max_pending = pending;
            }
            while next_emit_y <= y && usize::from(row_ready_at[next_emit_y]) <= y {
                next_emit_y += 1;
            }
        }

        let (ring_rows, ring_mask) = if max_pending <= 256 {
            let pow2 = max_pending.next_power_of_two();
            (pow2, pow2 - 1)
        } else {
            (DEPTH_HEIGHT, usize::MAX)
        };

        Self {
            row_ready_at,
            clear_offsets,
            clear_rows,
            ring_rows,
            ring_mask,
            row_may_hit_last_rgb,
        }
    }

    #[inline]
    const fn ring_slot(&self, y: usize) -> usize {
        if self.ring_mask == usize::MAX {
            y
        } else {
            y & self.ring_mask
        }
    }
}

/// Precomputed Kinect v1 depth <-> RGB registration engine (`freenect_registration`).
///
/// All lookup tables (`raw_to_mm_shift`, `depth_to_rgb_shift`, `registration_table`) and scratch
/// buffers for [`Self::map_rgb_to_depth`] are allocated once in [`Self::new`], so per-frame calls
/// perform zero heap allocations.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), freenect::FreenectError> {
/// use freenect::{DEPTH_PIXELS, RegInfo, RegPadInfo, Registration, ZeroPlaneInfo};
///
/// let zpi = ZeroPlaneInfo {
///     dcmos_emitter_dist: 7.5,
///     dcmos_rcmos_dist: 2.4,
///     reference_distance: 120.0,
///     reference_pixel_size: 0.1042,
/// };
/// let reg = Registration::new(RegInfo::default(), RegPadInfo::default(), zpi, 272.0);
/// let packed = vec![0xFF_u8; DEPTH_PIXELS * 11 / 8];
/// let mut out = vec![0_u16; DEPTH_PIXELS];
/// reg.apply_packed(&packed, &mut out)?;
/// assert!(out.iter().all(|&mm| mm == 0));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Registration {
    reg_info: RegInfo,
    reg_pad_info: RegPadInfo,
    zero_plane_info: ZeroPlaneInfo,
    const_shift: f64,
    depth_lut: DepthLut,
    depth_to_rgb_shift: Box<[i32]>,
    map_depth_shift: Box<[i32]>,
    raw_mm_shift: Box<[u64; DEPTH_RAW_MAX_VALUE]>,
    rectify_table: Vec<[i32; 2]>,
    rectify_lookup: RectifyLookup,
    map_schedule: MapRowSchedule,
    scratch_map: Box<[u32]>,
    scratch_z_buffer: Box<[u16]>,
}

impl Registration {
    /// Precompute all registration tables from firmware calibration parameters.
    #[must_use]
    pub fn new(
        reg_info: RegInfo,
        reg_pad_info: RegPadInfo,
        zero_plane_info: ZeroPlaneInfo,
        const_shift: f64,
    ) -> Self {
        let depth_lut = DepthLut::new(&zero_plane_info, const_shift);
        let depth_to_rgb_shift = build_depth_to_rgb_shift(&zero_plane_info);
        let mut map_depth_shift = vec![INVALID_SHIFT; MAP_SHIFT_LUT_LEN].into_boxed_slice();
        map_depth_shift[1..DEPTH_MM_TABLE_LEN]
            .copy_from_slice(&depth_to_rgb_shift[1..DEPTH_MM_TABLE_LEN]);
        let rectify_table = build_registration_table(&reg_info);
        let raw_table = depth_lut.raw_to_mm_table();
        let invalid_entry = u64::from(INVALID_SHIFT.cast_unsigned()) << 32;
        let mut raw_mm_shift = Box::new([invalid_entry; DEPTH_RAW_MAX_VALUE]);
        for (dst, &mm) in raw_mm_shift.iter_mut().zip(raw_table.iter()) {
            if mm != DEPTH_MM_NO_VALUE && mm < DEPTH_MM_MAX_VALUE {
                let shift = depth_to_rgb_shift[usize::from(mm)];
                *dst = u64::from(mm) | (u64::from(shift.cast_unsigned()) << 32);
            }
        }

        let can_compact = reg_pad_info.start_lines == 0
            && rectify_table
                .iter()
                .all(|&[tab_x, _]| (0..=0x000F_FFFF_i32).contains(&tab_x));
        let rectify_lookup = if can_compact {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let height_i32 = DEPTH_HEIGHT as i32;
            let compact = rectify_table
                .iter()
                .map(|&[tab_x, tab_y]| {
                    let cy = if (0..height_i32).contains(&tab_y) {
                        tab_y.cast_unsigned()
                    } else {
                        COMPACT_CY_INVALID
                    };
                    (cy << COMPACT_CY_SHIFT) | tab_x.cast_unsigned()
                })
                .collect::<Vec<_>>()
                .into_boxed_slice();
            RectifyLookup::Compact(compact)
        } else {
            let target_offset =
                i64::try_from(DEPTH_HEIGHT).unwrap_or(480) * i64::from(reg_pad_info.start_lines);
            let width_i64 = i64::try_from(DEPTH_WIDTH).unwrap_or(640);
            let pixels_i64 = i64::try_from(DEPTH_PIXELS).unwrap_or(307_200);
            let full = rectify_table
                .iter()
                .map(|&[tab_x, tab_y]| {
                    if tab_y < 0 {
                        return (tab_x, ROW_OFF_INVALID);
                    }
                    let off = i64::from(tab_y) * width_i64 - target_offset;
                    if off < -width_i64 || off >= pixels_i64 {
                        (tab_x, ROW_OFF_INVALID)
                    } else {
                        #[allow(clippy::cast_possible_truncation)]
                        (tab_x, off as i32)
                    }
                })
                .collect::<Vec<_>>()
                .into_boxed_slice();
            RectifyLookup::Full(full)
        };

        let target_offset_rows = DEPTH_HEIGHT * usize::from(reg_pad_info.start_lines);
        let map_schedule = MapRowSchedule::build(&rectify_table, target_offset_rows);
        let scratch_map =
            vec![MAP_INVALID; map_schedule.ring_rows * DEPTH_WIDTH].into_boxed_slice();
        // Zero-initialized (`alloc_zeroed`) so the untouched power-of-two tail `[DEPTH_PIXELS..]`
        // stays mapped to zero pages and `scratch_z[MAP_INVALID & SCRATCH_Z_MASK] == 0`.
        let scratch_z_buffer = vec![0_u16; SCRATCH_Z_LEN].into_boxed_slice();

        Self {
            reg_info,
            reg_pad_info,
            zero_plane_info,
            const_shift,
            depth_lut,
            depth_to_rgb_shift,
            map_depth_shift,
            raw_mm_shift,
            rectify_table,
            rectify_lookup,
            map_schedule,
            scratch_map,
            scratch_z_buffer,
        }
    }

    /// Borrow the firmware polynomial registration parameters.
    #[must_use]
    pub const fn reg_info(&self) -> &RegInfo {
        &self.reg_info
    }

    /// Borrow the registration padding info.
    #[must_use]
    pub const fn reg_pad_info(&self) -> &RegPadInfo {
        &self.reg_pad_info
    }

    /// Borrow the zero-plane geometry calibration.
    #[must_use]
    pub const fn zero_plane_info(&self) -> &ZeroPlaneInfo {
        &self.zero_plane_info
    }

    /// Constant disparity shift from firmware.
    #[must_use]
    pub const fn const_shift(&self) -> f64 {
        self.const_shift
    }

    /// Borrow the precomputed `2048`-entry raw disparity -> mm table.
    #[must_use]
    pub fn raw_to_mm_table(&self) -> &[u16; DEPTH_RAW_MAX_VALUE] {
        self.depth_lut.raw_to_mm_table()
    }

    /// Borrow the precomputed `10_000`-entry millimeter -> horizontal shift table.
    #[must_use]
    pub fn depth_to_rgb_shift_table(&self) -> &[i32] {
        &self.depth_to_rgb_shift
    }

    /// Borrow the precomputed `640 * 480` `(x_q8, y)` rectification table.
    #[must_use]
    pub fn registration_table(&self) -> &[[i32; 2]] {
        &self.rectify_table
    }

    /// Register a packed 11-bit depth frame (`422_400` bytes) into `640x480` RGB-aligned
    /// millimeters (`output_mm`, `307_200` `u16`s).
    ///
    /// Mirrors `freenect_apply_registration(..., unpacked = false)`. Zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`FreenectError::InvalidBufferLength`] if `input_packed.len() < 422_400` or
    /// `output_mm.len() != 307_200`.
    pub fn apply_packed(
        &self,
        input_packed: &[u8],
        output_mm: &mut [u16],
    ) -> Result<(), FreenectError> {
        const EXPECTED_PACKED_BYTES: usize = DEPTH_PIXELS * 11 / 8;
        const PACKED_ROW_BYTES: usize = DEPTH_WIDTH * 11 / 8;

        let out_actual = output_mm.len();
        let Ok(out_arr) = <&mut [u16; DEPTH_PIXELS]>::try_from(output_mm) else {
            return Err(FreenectError::InvalidBufferLength {
                expected: DEPTH_PIXELS,
                actual: out_actual,
            });
        };
        if input_packed.len() < EXPECTED_PACKED_BYTES {
            return Err(FreenectError::InvalidBufferLength {
                expected: EXPECTED_PACKED_BYTES,
                actual: input_packed.len(),
            });
        }

        out_arr.fill(DEPTH_MM_NO_VALUE);
        let raw_lut = &self.raw_mm_shift;
        let in_rows = input_packed[..EXPECTED_PACKED_BYTES]
            .as_chunks::<PACKED_ROW_BYTES>()
            .0;

        let mut raw_row = [0_u16; DEPTH_WIDTH];

        match &self.rectify_lookup {
            RectifyLookup::Compact(rect) => {
                let rect_rows = rect[..DEPTH_PIXELS].as_chunks::<DEPTH_WIDTH>().0;
                for (in_row, rect_row) in in_rows.iter().zip(rect_rows.iter()) {
                    unpack_packed_row_11bit(in_row, &mut raw_row);
                    scatter_reg_row_compact(&raw_row, rect_row, raw_lut, out_arr);
                }
            }
            RectifyLookup::Full(rect) => {
                let rect_rows = rect[..DEPTH_PIXELS].as_chunks::<DEPTH_WIDTH>().0;
                for (in_row, rect_row) in in_rows.iter().zip(rect_rows.iter()) {
                    unpack_packed_row_11bit(in_row, &mut raw_row);
                    scatter_reg_row_full(&raw_row, rect_row, raw_lut, out_arr);
                }
            }
        }

        Ok(())
    }

    /// Register an unpacked 11-bit depth frame (`307_200` `u16`s) into `640x480` RGB-aligned
    /// millimeters (`output_mm`, `307_200` `u16`s).
    ///
    /// Mirrors `freenect_apply_registration(..., unpacked = true)`. Zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`FreenectError::InvalidBufferLength`] if either slice length is not `307_200`, or
    /// [`FreenectError::RawDepthOutOfRange`] if any input value is `>= 2048`.
    pub fn apply_unpacked(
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
        let out_actual = output_mm.len();
        let Ok(out_arr) = <&mut [u16; DEPTH_PIXELS]>::try_from(output_mm) else {
            return Err(FreenectError::InvalidBufferLength {
                expected: DEPTH_PIXELS,
                actual: out_actual,
            });
        };
        validate_raw_11bit_slice(input_raw)?;

        out_arr.fill(DEPTH_MM_NO_VALUE);
        let raw_lut = &self.raw_mm_shift;
        let raw_rows = input_raw.as_chunks::<DEPTH_WIDTH>().0;

        match &self.rectify_lookup {
            RectifyLookup::Compact(rect) => {
                let rect_rows = rect[..DEPTH_PIXELS].as_chunks::<DEPTH_WIDTH>().0;
                for (raw_row, rect_row) in raw_rows.iter().zip(rect_rows.iter()) {
                    scatter_reg_row_compact(raw_row, rect_row, raw_lut, out_arr);
                }
            }
            RectifyLookup::Full(rect) => {
                let rect_rows = rect[..DEPTH_PIXELS].as_chunks::<DEPTH_WIDTH>().0;
                for (raw_row, rect_row) in raw_rows.iter().zip(rect_rows.iter()) {
                    scatter_reg_row_full(raw_row, rect_row, raw_lut, out_arr);
                }
            }
        }

        Ok(())
    }

    /// Convert a packed 11-bit depth frame (`422_400` bytes) to unaligned millimeters (`307_200` `u16`s).
    ///
    /// Mirrors `freenect_apply_depth_to_mm`. Zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`FreenectError::InvalidBufferLength`] if buffer lengths are invalid.
    pub fn apply_depth_to_mm(
        &self,
        input_packed: &[u8],
        output_mm: &mut [u16],
    ) -> Result<(), FreenectError> {
        self.depth_lut.apply_packed_to_mm(input_packed, output_mm)
    }

    /// Convert an unpacked 11-bit depth frame (`307_200` `u16`s) to unaligned millimeters.
    ///
    /// Mirrors `freenect_apply_depth_unpacked_to_mm`. Zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`FreenectError::InvalidBufferLength`] or [`FreenectError::RawDepthOutOfRange`].
    pub fn apply_depth_unpacked_to_mm(
        &self,
        input_raw: &[u16],
        output_mm: &mut [u16],
    ) -> Result<(), FreenectError> {
        self.depth_lut.apply_unpacked_to_mm(input_raw, output_mm)
    }

    /// Convert a `(cx, cy, wz_mm)` depth pixel coordinate to world `(wx, wy)` in mm.
    ///
    /// Mirrors `freenect_camera_to_world` in `registration.c`.
    #[must_use]
    pub fn camera_to_world(&self, cx: i32, cy: i32, wz_mm: i32) -> [f64; 2] {
        let ref_pix_size = f64::from(self.zero_plane_info.reference_pixel_size);
        let ref_distance = f64::from(self.zero_plane_info.reference_distance);
        let factor = 2.0 * ref_pix_size * f64::from(wz_mm) / ref_distance;
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let half_w = (DEPTH_WIDTH / 2) as i32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let half_h = (DEPTH_HEIGHT / 2) as i32;
        [
            f64::from(cx - half_w) * factor,
            f64::from(cy - half_h) * factor,
        ]
    }

    /// Map an RGB24 frame (`rgb_raw`) onto the `640x480` depth grid (`depth_mm`), writing into
    /// `rgb_registered` (`640 * 480 * 3` bytes) using internal preallocated scratch buffers.
    ///
    /// Mirrors `freenect_map_rgb_to_depth` in `registration.c` without per-frame allocations.
    ///
    /// # Errors
    ///
    /// Returns [`FreenectError::InvalidBufferLength`] if any slice length mismatches `640x480`.
    pub fn map_rgb_to_depth(
        &mut self,
        depth_mm: &[u16],
        rgb_raw: &[u8],
        rgb_registered: &mut [u8],
    ) -> Result<(), FreenectError> {
        let depth_arr = try_array_ref::<u16, DEPTH_PIXELS>(depth_mm)?;
        let rgb_in = rgb_bytes_ref(rgb_raw)?;
        let rgb_out = rgb_bytes_mut(rgb_registered)?;
        let depth_to_rgb_shift =
            try_array_ref::<i32, DEPTH_MM_TABLE_LEN>(self.depth_to_rgb_shift.as_ref())?;
        let map_depth_shift =
            try_array_ref::<i32, MAP_SHIFT_LUT_LEN>(self.map_depth_shift.as_ref())?;
        let scratch_z = try_array_mut::<u16, SCRATCH_Z_LEN>(self.scratch_z_buffer.as_mut())?;

        let schedule = &self.map_schedule;
        let scratch_map_rows = self.scratch_map.as_chunks_mut::<DEPTH_WIDTH>().0;
        let depth_rows = depth_arr.as_chunks::<DEPTH_WIDTH>().0;
        let rgb_out_rows = rgb_out.as_chunks_mut::<{ DEPTH_WIDTH * 3 }>().0;

        if self.reg_pad_info.start_lines == 0 {
            match &self.rectify_lookup {
                RectifyLookup::Compact(rect) => {
                    let rect_rows = rect[..DEPTH_PIXELS].as_chunks::<DEPTH_WIDTH>().0;
                    let mut shift_row = [0_i32; DEPTH_WIDTH];
                    stream_map_rgb_rows(
                        schedule,
                        depth_rows,
                        scratch_z,
                        scratch_map_rows,
                        rgb_in,
                        rgb_out_rows,
                        |y, z, map_row| {
                            populate_map_row_compact(
                                &depth_rows[y],
                                &rect_rows[y],
                                map_depth_shift,
                                &mut shift_row,
                                z,
                                map_row,
                            );
                        },
                    );
                }
                RectifyLookup::Full(rect) => {
                    let rect_rows = rect[..DEPTH_PIXELS].as_chunks::<DEPTH_WIDTH>().0;
                    stream_map_rgb_rows(
                        schedule,
                        depth_rows,
                        scratch_z,
                        scratch_map_rows,
                        rgb_in,
                        rgb_out_rows,
                        |y, z, map_row| {
                            populate_map_row_zero_pad_full(
                                &depth_rows[y],
                                &rect_rows[y],
                                depth_to_rgb_shift,
                                z,
                                map_row,
                            );
                        },
                    );
                }
            }
        } else {
            let target_offset = DEPTH_HEIGHT * usize::from(self.reg_pad_info.start_lines);
            let rect_rows = self.rectify_table[..DEPTH_PIXELS]
                .as_chunks::<DEPTH_WIDTH>()
                .0;
            stream_map_rgb_rows(
                schedule,
                depth_rows,
                scratch_z,
                scratch_map_rows,
                rgb_in,
                rgb_out_rows,
                |y, z, map_row| {
                    populate_map_row_padded(
                        &depth_rows[y],
                        &rect_rows[y],
                        depth_to_rgb_shift,
                        target_offset,
                        z,
                        map_row,
                    );
                },
            );
        }

        Ok(())
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn stream_map_rgb_rows(
    schedule: &MapRowSchedule,
    depth_rows: &[[u16; DEPTH_WIDTH]],
    scratch_z: &mut [u16; SCRATCH_Z_LEN],
    scratch_map_rows: &mut [[u32; DEPTH_WIDTH]],
    rgb_in: &[u8; DEPTH_PIXELS * 3],
    rgb_out_rows: &mut [[u8; DEPTH_WIDTH * 3]],
    mut populate_row: impl FnMut(usize, &mut [u16; SCRATCH_Z_LEN], &mut [u32; DEPTH_WIDTH]),
) {
    let last_off = (DEPTH_PIXELS - 1) * 3;
    let last_rgb = u32::from(rgb_in[last_off])
        | (u32::from(rgb_in[last_off + 1]) << 8)
        | (u32::from(rgb_in[last_off + 2]) << 16);
    let mut next_emit_y = 0_usize;
    for y in 0..DEPTH_HEIGHT {
        clear_z_rows_for_depth_row(schedule, y, scratch_z);
        let slot = schedule.ring_slot(y);
        populate_row(y, scratch_z, &mut scratch_map_rows[slot]);
        // Zero the 8 dummy sink lanes so `wz.wrapping_sub(1) < scratch_z[z_idx]` rejects every
        // invalid/OOB pixel (`z_idx in DEPTH_PIXELS..Z_SINK_END`, `scratch_z[z_idx] == 0`)
        // in Pass 2 without an extra `cindex < DEPTH_PIXELS` check.
        scratch_z[DEPTH_PIXELS..Z_SINK_END].fill(0);
        emit_ready_rgb_rows(
            schedule,
            y,
            &mut next_emit_y,
            scratch_map_rows,
            depth_rows,
            scratch_z,
            rgb_in,
            last_rgb,
            rgb_out_rows,
        );
    }
}

#[inline]
fn try_array_ref<T, const N: usize>(slice: &[T]) -> Result<&[T; N], FreenectError> {
    <&[T; N]>::try_from(slice).map_err(|_| FreenectError::InvalidBufferLength {
        expected: N,
        actual: slice.len(),
    })
}

#[inline]
fn try_array_mut<T, const N: usize>(slice: &mut [T]) -> Result<&mut [T; N], FreenectError> {
    let actual = slice.len();
    <&mut [T; N]>::try_from(slice).map_err(|_| FreenectError::InvalidBufferLength {
        expected: N,
        actual,
    })
}

#[inline]
fn rgb_bytes_ref(buf: &[u8]) -> Result<&[u8; DEPTH_PIXELS * 3], FreenectError> {
    const RGB_BYTES: usize = DEPTH_PIXELS * 3;
    <&[u8; RGB_BYTES]>::try_from(buf).map_err(|_| FreenectError::InvalidBufferLength {
        expected: RGB_BYTES,
        actual: buf.len(),
    })
}

#[inline]
fn rgb_bytes_mut(buf: &mut [u8]) -> Result<&mut [u8; DEPTH_PIXELS * 3], FreenectError> {
    const RGB_BYTES: usize = DEPTH_PIXELS * 3;
    let actual = buf.len();
    <&mut [u8; RGB_BYTES]>::try_from(buf).map_err(|_| FreenectError::InvalidBufferLength {
        expected: RGB_BYTES,
        actual,
    })
}

/// Compute truncating `x / 256` if `0 <= x / 256 < DEPTH_WIDTH`, else `None`.
///
/// Using truncating `/ 256` + unsigned range check lowers to branchless `cmovns` + `sar $8` +
/// one unsigned compare (`< 640`), avoiding a second branch for negative `x`.
#[inline]
const fn checked_reg_x(x: i32) -> Option<usize> {
    let nx = x / REG_X_VAL_SCALE;
    let ux = nx.cast_unsigned() as usize;
    if ux < DEPTH_WIDTH { Some(ux) } else { None }
}

/// Gather horizontal RGB shifts for one `640`-pixel row into an L1-hot stack buffer using scalar
/// GPR loads (`u64` 4-pixel loads in `20`-pixel chunks so LLVM stays in scalar GPRs without SSE2
/// `pextrw` chains or AVX-512 gathers).
#[inline(never)]
#[allow(clippy::cast_possible_truncation)]
fn gather_depth_shifts_row_masked(
    depth_row: &[u16; DEPTH_WIDTH],
    map_depth_shift: &[i32; MAP_SHIFT_LUT_LEN],
    shift_row: &mut [i32; DEPTH_WIDTH],
) {
    for (src, dst) in depth_row
        .as_chunks::<20>()
        .0
        .iter()
        .zip(shift_row.as_chunks_mut::<20>().0.iter_mut())
    {
        for g in 0..5 {
            let b = g * 4;
            let w = u64::from(src[b])
                | (u64::from(src[b + 1]) << 16)
                | (u64::from(src[b + 2]) << 32)
                | (u64::from(src[b + 3]) << 48);
            dst[b] = map_depth_shift[(w as usize) & MAP_SHIFT_LUT_MASK];
            dst[b + 1] = map_depth_shift[((w >> 16) as usize) & MAP_SHIFT_LUT_MASK];
            dst[b + 2] = map_depth_shift[((w >> 32) as usize) & MAP_SHIFT_LUT_MASK];
            dst[b + 3] = map_depth_shift[((w >> 48) as usize) & MAP_SHIFT_LUT_MASK];
        }
    }
}

#[inline(never)]
fn gather_depth_shifts_row_clamped(
    depth_row: &[u16; DEPTH_WIDTH],
    map_depth_shift: &[i32; MAP_SHIFT_LUT_LEN],
    shift_row: &mut [i32; DEPTH_WIDTH],
) {
    for (&wz, dst) in depth_row.iter().zip(shift_row.iter_mut()) {
        *dst = map_depth_shift[usize::from(wz).min(DEPTH_MM_TABLE_LEN)];
    }
}

/// Vectorizable Pass 1 coordinate calculation: flat 1D loop over `640` pixels so LLVM emits
/// contiguous `movdqu` 4-lane/8-lane SIMD (avoiding SLP strided `movd` gathers) with 16-lane
/// dummy sink indices `DEPTH_PIXELS | (x & 15)`.
#[inline(never)]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::manual_range_contains,
    clippy::needless_bitwise_bool
)]
fn compute_map_row_indices_compact(
    rect_row: &[u32; DEPTH_WIDTH],
    shift_row: &[i32; DEPTH_WIDTH],
    map_row: &mut [u32; DEPTH_WIDTH],
) {
    const MAX_VALID_SUM: i32 = (DEPTH_WIDTH as i32) * REG_X_VAL_SCALE;
    const CY_LIMIT_PACKED: i32 = (DEPTH_HEIGHT as i32) << COMPACT_CY_SHIFT;
    for x in 0..DEPTH_WIDTH {
        let packed_rect = rect_row[x];
        let tab_x = (packed_rect & COMPACT_TAB_X_MASK).cast_signed();
        let cy = packed_rect >> COMPACT_CY_SHIFT;
        let sum = tab_x.wrapping_add(shift_row[x]);
        let ux = sum.max(0).cast_unsigned() >> 8;
        let in_x = (sum >= -255) & (sum < MAX_VALID_SUM);
        let in_y = packed_rect.cast_signed() < CY_LIMIT_PACKED;
        let cindex = ((cy << 9) + (cy << 7)).wrapping_add(ux);
        let sink = (DEPTH_PIXELS as u32) | ((x as u32) & 15);
        map_row[x] = if in_x & in_y { cindex } else { sink };
    }
}

/// Branchless z-buffer minimum scatter split into stride-2 even/odd passes.
///
/// Adjacent depth columns frequently project to the same RGB pixel (~13% of columns under typical
/// Kinect v1 horizontal scale), which triggers x86 memory-disambiguation pipeline clears (~15-20
/// cycles each) in a stride-1 scatter loop. Splitting into even (`0, 2, 4, ...`) and odd
/// (`1, 3, 5, ...`) passes separates consecutive writes by ~1.7+ RGB pixels while remaining
/// mathematically identical (`min` is commutative and associative).
#[inline(never)]
fn scatter_z_min_row(
    depth_row: &[u16; DEPTH_WIDTH],
    map_row: &[u32; DEPTH_WIDTH],
    scratch_z: &mut [u16; SCRATCH_Z_LEN],
) {
    for (m4, d4) in map_row
        .as_chunks::<4>()
        .0
        .iter()
        .zip(depth_row.as_chunks::<4>().0.iter())
    {
        let i0 = (m4[0] as usize) & SCRATCH_Z_MASK;
        let c0 = scratch_z[i0];
        scratch_z[i0] = std::hint::select_unpredictable(d4[0] < c0, d4[0], c0);

        let i2 = (m4[2] as usize) & SCRATCH_Z_MASK;
        let c2 = scratch_z[i2];
        scratch_z[i2] = std::hint::select_unpredictable(d4[2] < c2, d4[2], c2);
    }
    for (m4, d4) in map_row
        .as_chunks::<4>()
        .0
        .iter()
        .zip(depth_row.as_chunks::<4>().0.iter())
    {
        let i1 = (m4[1] as usize) & SCRATCH_Z_MASK;
        let c1 = scratch_z[i1];
        scratch_z[i1] = std::hint::select_unpredictable(d4[1] < c1, d4[1], c1);

        let i3 = (m4[3] as usize) & SCRATCH_Z_MASK;
        let c3 = scratch_z[i3];
        scratch_z[i3] = std::hint::select_unpredictable(d4[3] < c3, d4[3], c3);
    }
}

/// Split Pass 1 for `start_lines == 0` using the compact `u32` rectification table:
/// 1) L1-hot per-row range check + scalar GPR shift gather (avoiding AVX-512 gather penalties),
/// 2) pure 32-bit integer SIMD coordinate projection & bounds check,
/// 3) stride-2 even/odd branchless z-buffer minimum scatter.
#[inline]
fn populate_map_row_compact(
    depth_row: &[u16; DEPTH_WIDTH],
    rect_row: &[u32; DEPTH_WIDTH],
    map_depth_shift: &[i32; MAP_SHIFT_LUT_LEN],
    shift_row: &mut [i32; DEPTH_WIDTH],
    scratch_z: &mut [u16; SCRATCH_Z_LEN],
    map_row: &mut [u32; DEPTH_WIDTH],
) {
    let mut or_row = 0_u16;
    for &wz in depth_row {
        or_row |= wz;
    }
    if usize::from(or_row) < MAP_SHIFT_LUT_LEN {
        gather_depth_shifts_row_masked(depth_row, map_depth_shift, shift_row);
    } else {
        gather_depth_shifts_row_clamped(depth_row, map_depth_shift, shift_row);
    }
    compute_map_row_indices_compact(rect_row, shift_row, map_row);
    scatter_z_min_row(depth_row, map_row, scratch_z);
}

/// Branchless Pass 1 fallback for `start_lines == 0` when `RectifyLookup::Full` is active.
#[inline(never)]
#[allow(clippy::needless_bitwise_bool)]
fn populate_map_row_zero_pad_full(
    depth_row: &[u16; DEPTH_WIDTH],
    rect_row: &[(i32, i32); DEPTH_WIDTH],
    depth_to_rgb_shift: &[i32; DEPTH_MM_TABLE_LEN],
    scratch_z: &mut [u16; SCRATCH_Z_LEN],
    map_row: &mut [u32; DEPTH_WIDTH],
) {
    for (x, ((&wz, &(tab_x, row_off)), map_slot)) in depth_row
        .iter()
        .zip(rect_row.iter())
        .zip(map_row.iter_mut())
        .enumerate()
    {
        let wz_ok = wz.wrapping_sub(1) < DEPTH_MM_MAX_VALUE - 1;
        let wz_idx = usize::from(wz);
        let shift = depth_to_rgb_shift[wz_idx.min(DEPTH_MM_TABLE_LEN - 1)];
        let nx = tab_x.wrapping_add(shift) / REG_X_VAL_SCALE;
        let ux = nx.cast_unsigned() as usize;
        let cindex = row_off.wrapping_add(nx).cast_unsigned() as usize;
        let in_bounds = wz_ok & (ux < DEPTH_WIDTH) & (cindex < DEPTH_PIXELS);
        let z_idx = if in_bounds && cindex < DEPTH_PIXELS {
            cindex
        } else {
            DEPTH_PIXELS + (x & 7)
        };
        let cur_z = scratch_z[z_idx];
        let closer = wz <= cur_z;
        scratch_z[z_idx] = if closer { wz } else { cur_z };
        #[allow(clippy::cast_possible_truncation)]
        {
            *map_slot = if in_bounds & closer {
                cindex as u32
            } else {
                MAP_INVALID
            };
        }
    }
}

#[inline(never)]
fn populate_map_row_padded(
    depth_row: &[u16; DEPTH_WIDTH],
    rect_row: &[[i32; 2]; DEPTH_WIDTH],
    depth_to_rgb_shift: &[i32; DEPTH_MM_TABLE_LEN],
    target_offset: usize,
    scratch_z: &mut [u16; SCRATCH_Z_LEN],
    map_row: &mut [u32; DEPTH_WIDTH],
) {
    let z_pixels = &mut scratch_z[..DEPTH_PIXELS];
    for ((&wz, &[tab_x, tab_y]), map_slot) in depth_row
        .iter()
        .zip(rect_row.iter())
        .zip(map_row.iter_mut())
    {
        if wz.wrapping_sub(1) >= DEPTH_MM_MAX_VALUE - 1 {
            *map_slot = MAP_INVALID;
            continue;
        }
        let Some(cx) = checked_reg_x(tab_x.wrapping_add(depth_to_rgb_shift[usize::from(wz)]))
        else {
            *map_slot = MAP_INVALID;
            continue;
        };
        let Ok(cy_raw) = usize::try_from(tab_y) else {
            *map_slot = MAP_INVALID;
            continue;
        };
        let Some(cy) = cy_raw.checked_sub(target_offset) else {
            *map_slot = MAP_INVALID;
            continue;
        };
        if cy >= DEPTH_HEIGHT {
            *map_slot = MAP_INVALID;
            continue;
        }
        let cindex = cy * DEPTH_WIDTH + cx;
        if let Some(z_slot) = z_pixels.get_mut(cindex)
            && wz <= *z_slot
        {
            *z_slot = wz;
            #[allow(clippy::cast_possible_truncation)]
            {
                *map_slot = cindex as u32;
            }
        } else {
            *map_slot = MAP_INVALID;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn emit_ready_rgb_rows(
    schedule: &MapRowSchedule,
    y: usize,
    next_emit_y: &mut usize,
    scratch_map_rows: &[[u32; DEPTH_WIDTH]],
    depth_rows: &[[u16; DEPTH_WIDTH]],
    scratch_z: &[u16; SCRATCH_Z_LEN],
    rgb_in: &[u8; DEPTH_PIXELS * 3],
    last_rgb: u32,
    rgb_out_rows: &mut [[u8; DEPTH_WIDTH * 3]],
) {
    while *next_emit_y <= y && usize::from(schedule.row_ready_at[*next_emit_y]) <= y {
        let emit_y = *next_emit_y;
        let emit_slot = schedule.ring_slot(emit_y);
        if schedule.row_may_hit_last_rgb[emit_y] {
            emit_mapped_rgb_row::<true>(
                &scratch_map_rows[emit_slot],
                &depth_rows[emit_y],
                scratch_z,
                rgb_in,
                last_rgb,
                &mut rgb_out_rows[emit_y],
            );
        } else {
            emit_mapped_rgb_row::<false>(
                &scratch_map_rows[emit_slot],
                &depth_rows[emit_y],
                scratch_z,
                rgb_in,
                last_rgb,
                &mut rgb_out_rows[emit_y],
            );
        }
        *next_emit_y += 1;
    }
}

#[inline]
fn clear_z_rows_for_depth_row(
    schedule: &MapRowSchedule,
    y: usize,
    scratch_z: &mut [u16; SCRATCH_Z_LEN],
) {
    let c_start = usize::from(schedule.clear_offsets[y]);
    let c_end = usize::from(schedule.clear_offsets[y + 1]);
    let z_rows = scratch_z[..DEPTH_PIXELS].as_chunks_mut::<DEPTH_WIDTH>().0;
    for &cy in &schedule.clear_rows[c_start..c_end] {
        z_rows[usize::from(cy)].fill(u16::MAX);
    }
}

#[inline]
fn fetch_masked_rgb24_word<const MAY_HIT_LAST: bool>(
    mapped: u32,
    wz: u16,
    scratch_z: &[u16; SCRATCH_Z_LEN],
    rgb_in: &[u8; DEPTH_PIXELS * 3],
    last_rgb: u32,
) -> u32 {
    let idx = (mapped as usize) & SCRATCH_Z_MASK;
    let keep = wz.wrapping_sub(1) < scratch_z[idx];
    let safe_px = idx.min(DEPTH_PIXELS - 2);
    let off = safe_px * 3;
    let raw = u32::from_le_bytes([
        rgb_in[off],
        rgb_in[off + 1],
        rgb_in[off + 2],
        rgb_in[off + 3],
    ]);
    let packed = if MAY_HIT_LAST && idx == DEPTH_PIXELS - 1 {
        last_rgb
    } else {
        raw
    };
    std::hint::select_unpredictable(keep, packed, 0)
}

#[inline(never)]
fn emit_mapped_rgb_row<const MAY_HIT_LAST: bool>(
    map_row: &[u32; DEPTH_WIDTH],
    depth_row: &[u16; DEPTH_WIDTH],
    scratch_z: &[u16; SCRATCH_Z_LEN],
    rgb_in: &[u8; DEPTH_PIXELS * 3],
    last_rgb: u32,
    dst_row: &mut [u8; DEPTH_WIDTH * 3],
) {
    // 4x unrolled branchless overlapping 4-byte RGB loads/stores across the first 636 pixels
    // (159 chunks of 12 bytes, each chunk safely overlapping +1 byte into the next chunk since
    // `159 * 12 + 1 = 1909 < 1920`), followed by 3 overlapping pixels + 1 exact 3-byte pixel.
    let mut x = 0_usize;
    while x < DEPTH_WIDTH - 4 {
        let w0 = fetch_masked_rgb24_word::<MAY_HIT_LAST>(
            map_row[x],
            depth_row[x],
            scratch_z,
            rgb_in,
            last_rgb,
        );
        let w1 = fetch_masked_rgb24_word::<MAY_HIT_LAST>(
            map_row[x + 1],
            depth_row[x + 1],
            scratch_z,
            rgb_in,
            last_rgb,
        );
        let w2 = fetch_masked_rgb24_word::<MAY_HIT_LAST>(
            map_row[x + 2],
            depth_row[x + 2],
            scratch_z,
            rgb_in,
            last_rgb,
        );
        let w3 = fetch_masked_rgb24_word::<MAY_HIT_LAST>(
            map_row[x + 3],
            depth_row[x + 3],
            scratch_z,
            rgb_in,
            last_rgb,
        );
        let off = x * 3;
        dst_row[off..off + 4].copy_from_slice(&w0.to_le_bytes());
        dst_row[off + 3..off + 7].copy_from_slice(&w1.to_le_bytes());
        dst_row[off + 6..off + 10].copy_from_slice(&w2.to_le_bytes());
        dst_row[off + 9..off + 13].copy_from_slice(&w3.to_le_bytes());
        x += 4;
    }
    while x < DEPTH_WIDTH - 1 {
        let word = fetch_masked_rgb24_word::<MAY_HIT_LAST>(
            map_row[x],
            depth_row[x],
            scratch_z,
            rgb_in,
            last_rgb,
        );
        let dst_off = x * 3;
        dst_row[dst_off..dst_off + 4].copy_from_slice(&word.to_le_bytes());
        x += 1;
    }

    // Final pixel (`x = DEPTH_WIDTH - 1`): exact 3-byte write so we never touch past `dst_row`.
    let last_x = DEPTH_WIDTH - 1;
    let last_word = fetch_masked_rgb24_word::<MAY_HIT_LAST>(
        map_row[last_x],
        depth_row[last_x],
        scratch_z,
        rgb_in,
        last_rgb,
    );
    let bytes = last_word.to_le_bytes();
    let dst_off = last_x * 3;
    dst_row[dst_off] = bytes[0];
    dst_row[dst_off + 1] = bytes[1];
    dst_row[dst_off + 2] = bytes[2];
}

/// Unpack one `640`-pixel row (`880` bytes) of 11-bit packed depth into an L1-hot stack row.
///
/// Decoupling row unpack from [`scatter_reg_row_compact`] keeps the unpacked row inside L1d
/// (`1280` bytes) while preventing LLVM from SLP-vectorizing `raw_lut` gathers into slow AVX-512
/// `vpgather*` instructions.
#[inline(never)]
fn unpack_packed_row_11bit(in_row: &[u8; DEPTH_WIDTH * 11 / 8], raw_row: &mut [u16; DEPTH_WIDTH]) {
    for (in_chunk, out_chunk) in in_row
        .as_chunks::<11>()
        .0
        .iter()
        .zip(raw_row.as_chunks_mut::<8>().0.iter_mut())
    {
        *out_chunk = unpack_8_pixels(in_chunk);
    }
}

/// Branchless single-row scatter using the compact `u32` rectification table and an 8-lane
/// L1-hot sink (`x & 7`) to avoid store-forwarding stalls on holes.
#[inline(never)]
#[allow(clippy::cast_possible_truncation, clippy::needless_bitwise_bool)]
fn scatter_reg_row_compact(
    raw_row: &[u16; DEPTH_WIDTH],
    rect_row: &[u32; DEPTH_WIDTH],
    raw_lut: &[u64; DEPTH_RAW_MAX_VALUE],
    output_mm: &mut [u16; DEPTH_PIXELS],
) {
    for (x, (&raw, &packed_rect)) in raw_row.iter().zip(rect_row.iter()).enumerate() {
        let entry = raw_lut[usize::from(raw) & 0x7FF];
        let metric_depth = entry as u16;
        let shift = (entry.cast_signed() >> 32) as i32;
        let tab_x = (packed_rect & COMPACT_TAB_X_MASK).cast_signed();
        let cy = (packed_rect >> COMPACT_CY_SHIFT) as usize;
        let nx = tab_x.wrapping_add(shift) / REG_X_VAL_SCALE;
        let ux = nx.cast_unsigned() as usize;
        let target_index = (cy * DEPTH_WIDTH).wrapping_add(ux);
        let valid = (ux < DEPTH_WIDTH) & (target_index < DEPTH_PIXELS);
        let safe_idx = if valid && target_index < DEPTH_PIXELS {
            target_index
        } else {
            x & 7
        };
        let cur = output_mm[safe_idx];
        let take = valid & (cur.wrapping_sub(1) >= metric_depth);
        output_mm[safe_idx] = if take { metric_depth } else { cur };
    }
}

/// Branchless single-row scatter fallback using `(tab_x, row_off)` when `start_lines != 0`.
#[inline(never)]
#[allow(clippy::cast_possible_truncation, clippy::needless_bitwise_bool)]
fn scatter_reg_row_full(
    raw_row: &[u16; DEPTH_WIDTH],
    rect_row: &[(i32, i32); DEPTH_WIDTH],
    raw_lut: &[u64; DEPTH_RAW_MAX_VALUE],
    output_mm: &mut [u16; DEPTH_PIXELS],
) {
    for (x, (&raw, &(tab_x, row_off))) in raw_row.iter().zip(rect_row.iter()).enumerate() {
        let entry = raw_lut[usize::from(raw) & 0x7FF];
        let metric_depth = entry as u16;
        let shift = (entry.cast_signed() >> 32) as i32;
        let nx = tab_x.wrapping_add(shift) / REG_X_VAL_SCALE;
        let ux = nx.cast_unsigned() as usize;
        let target_index = row_off.wrapping_add(nx).cast_unsigned() as usize;
        let valid = (metric_depth != 0) & (ux < DEPTH_WIDTH) & (target_index < DEPTH_PIXELS);
        let safe_idx = if valid && target_index < DEPTH_PIXELS {
            target_index
        } else {
            x & 7
        };
        let cur = output_mm[safe_idx];
        let take = valid & (cur.wrapping_sub(1) >= metric_depth);
        output_mm[safe_idx] = if take { metric_depth } else { cur };
    }
}

/// Row-and-column polynomial accumulator state for one axis (`X` or `Y`) in
/// `freenect_create_dxdy_tables`.
#[derive(Clone, Copy)]
struct PolyAxis {
    a6: i64,
    b6: i64,
    c2: i64,
    d2: i64,
    d0: i64,
    ddx0: i64,
    ddy0: i64,
    dddx0: i64,
    ddyx0: i64,
    ddxy0: i64,
    ddyy0: i64,
}

impl PolyAxis {
    fn step_row(&mut self) -> PolyCol {
        self.dddx0 = self.dddx0.wrapping_add(self.c2);

        self.ddx0 = self.ddx0.wrapping_add(self.ddyx0 >> 8);
        self.ddyx0 = self.ddyx0.wrapping_add(self.d2);

        self.d0 = self.d0.wrapping_add(self.ddy0 >> 6);
        self.ddy0 = self.ddy0.wrapping_add(self.ddyy0 >> 8);
        self.ddyy0 = self.ddyy0.wrapping_add(self.b6);

        PolyCol {
            val: self.d0,
            d1: self.ddx0,
            d2: self.dddx0,
            a6: self.a6,
        }
    }
}

#[derive(Clone, Copy)]
struct PolyCol {
    val: i64,
    d1: i64,
    d2: i64,
    a6: i64,
}

impl PolyCol {
    #[inline]
    fn value_f64(self) -> f64 {
        const INV_SHIFT_17: f64 = 1.0 / ((1_u32 << 17) as f64);
        #[allow(clippy::cast_precision_loss)]
        {
            (self.val as f64) * INV_SHIFT_17
        }
    }

    #[inline]
    fn step(&mut self) {
        self.val = self.val.wrapping_add(self.d1 >> 6);
        self.d1 = self.d1.wrapping_add(self.d2 >> 8);
        self.d2 = self.d2.wrapping_add(self.a6);
    }
}

/// Build the `640 * 480` `(x_q8, y)` rectification table (`freenect_init_registration_table`).
#[must_use]
pub fn build_registration_table(reg_info: &RegInfo) -> Vec<[i32; 2]> {
    const DEPTH_X_OFFSET: f64 = 1.0;
    const DEPTH_Y_OFFSET: f64 = 1.0;
    const WIDTH_F64: f64 = 640.0;
    const HEIGHT_F64: f64 = 480.0;

    // Do not merge the shift operations; 32-bit wrapping shifts match C clamping behavior.
    let mut x_axis = PolyAxis {
        a6: i64::from(reg_info.ax),
        b6: i64::from(reg_info.bx),
        c2: i64::from(reg_info.cx),
        d2: i64::from(reg_info.dx),
        d0: i64::from(reg_info.dx_start.wrapping_shl(13) >> 4),
        ddx0: i64::from(reg_info.dxdx_start.wrapping_shl(11) >> 3),
        ddy0: i64::from(reg_info.dydx_start.wrapping_shl(11) >> 3),
        dddx0: i64::from(reg_info.dxdxdx_start.wrapping_shl(5).wrapping_shl(3)),
        ddyx0: i64::from(reg_info.dydxdx_start.wrapping_shl(5).wrapping_shl(3)),
        ddxy0: 0,
        ddyy0: i64::from(reg_info.dydydx_start.wrapping_shl(5).wrapping_shl(3)),
    };
    // Note: in `freenect_create_dxdy_tables`, the Y axis uses `dxdy_start` for `dXdY0`,
    // `dydy_start` for `dYdY0`, `dxdxdy_start` for `dXdXdY0`, `dydxdy_start` for `dYdXdY0`,
    // and `dydydy_start` for `dYdYdY0`, and shares `BY6` (`regdata->by`).
    let mut y_axis = PolyAxis {
        a6: i64::from(reg_info.ay),
        b6: i64::from(reg_info.by),
        c2: i64::from(reg_info.cy),
        d2: i64::from(reg_info.dy),
        d0: i64::from(reg_info.dy_start.wrapping_shl(13) >> 4),
        ddx0: i64::from(reg_info.dxdy_start.wrapping_shl(11) >> 3),
        ddy0: i64::from(reg_info.dydy_start.wrapping_shl(11) >> 3),
        dddx0: i64::from(reg_info.dxdxdy_start.wrapping_shl(5).wrapping_shl(3)),
        ddyx0: i64::from(reg_info.dydxdy_start.wrapping_shl(5).wrapping_shl(3)),
        ddxy0: 0,
        ddyy0: i64::from(reg_info.dydydy_start.wrapping_shl(5).wrapping_shl(3)),
    };
    let _ = (x_axis.ddxy0, y_axis.ddxy0);

    let mut table = vec![[0_i32; 2]; DEPTH_PIXELS];

    for row in 0..DEPTH_HEIGHT {
        let mut x_col = x_axis.step_row();
        let mut y_col = y_axis.step_row();
        #[allow(clippy::cast_precision_loss)]
        let row_f64 = row as f64;

        for col in 0..DEPTH_WIDTH {
            #[allow(clippy::cast_precision_loss)]
            let col_f64 = col as f64;
            let mut new_x = col_f64 + x_col.value_f64() + DEPTH_X_OFFSET;
            let new_y = row_f64 + y_col.value_f64() + DEPTH_Y_OFFSET;

            if new_x < 0.0 || new_y < 0.0 || new_x >= WIDTH_F64 || new_y >= HEIGHT_F64 {
                new_x = 2.0 * WIDTH_F64;
            }

            table[row * DEPTH_WIDTH + col] = [
                c_double_to_i32(new_x * f64::from(REG_X_VAL_SCALE)),
                c_double_to_i32(new_y),
            ];

            x_col.step();
            y_col.step();
        }
    }

    table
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
    fn camera_to_world_origin_is_zero() {
        let reg = Registration::new(
            RegInfo::default(),
            RegPadInfo::default(),
            sample_zero_plane(),
            272.0,
        );
        let world = reg.camera_to_world(320, 240, 1000);
        assert_eq!(world[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(world[1].to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    #[allow(clippy::cast_possible_truncation)]
    fn apply_packed_and_unpacked_match_with_padding_and_error_guards() -> Result<(), FreenectError>
    {
        let reg_info = RegInfo {
            ax: -145,
            bx: 52,
            cx: -31,
            dx: 19,
            dx_start: 11200,
            ay: 180,
            by: -65,
            cy: 27,
            dy: -14,
            dy_start: -15800,
            dxdx_start: -4200,
            dxdy_start: 650,
            dydx_start: -510,
            dydy_start: -3900,
            dxdxdx_start: 120,
            dydxdx_start: -90,
            dxdxdy_start: 75,
            dydxdy_start: -60,
            dydydx_start: 45,
            dydydy_start: -35,
            ..RegInfo::default()
        };
        let pad_info = RegPadInfo {
            start_lines: 2,
            end_lines: 1,
            cropping_lines: 3,
        };
        let reg = Registration::new(reg_info, pad_info, sample_zero_plane(), 272.0);

        let mut packed = vec![0_u8; DEPTH_PIXELS * 11 / 8];
        for (i, b) in packed.iter_mut().enumerate() {
            *b = ((i * 73 + 19) & 0xFF) as u8;
        }
        let mut unpacked = vec![0_u16; DEPTH_PIXELS];
        crate::unpack::unpack_11bit_to_16bit(&packed, &mut unpacked)?;

        let mut out_packed = vec![0_u16; DEPTH_PIXELS];
        let mut out_unpacked = vec![0_u16; DEPTH_PIXELS];
        reg.apply_packed(&packed, &mut out_packed)?;
        reg.apply_unpacked(&unpacked, &mut out_unpacked)?;
        assert_eq!(out_packed, out_unpacked);
        assert!(out_packed.iter().any(|&v| v != DEPTH_MM_NO_VALUE));

        // Out-of-range raw value must fail cleanly without overwriting `output_mm`.
        unpacked[555] = 2048;
        let mut sentinel_out = vec![0xABCD_u16; DEPTH_PIXELS];
        assert!(matches!(
            reg.apply_unpacked(&unpacked, &mut sentinel_out),
            Err(FreenectError::RawDepthOutOfRange(2048))
        ));
        assert!(sentinel_out.iter().all(|&v| v == 0xABCD));

        // Buffer length errors.
        assert!(matches!(
            reg.apply_packed(&packed[..16], &mut out_packed),
            Err(FreenectError::InvalidBufferLength { .. })
        ));
        assert!(matches!(
            reg.apply_packed(&packed, &mut out_packed[..16]),
            Err(FreenectError::InvalidBufferLength { .. })
        ));
        assert!(matches!(
            reg.apply_unpacked(&unpacked[..16], &mut out_unpacked),
            Err(FreenectError::InvalidBufferLength { .. })
        ));
        assert!(matches!(
            reg.apply_unpacked(&unpacked, &mut out_unpacked[..16]),
            Err(FreenectError::InvalidBufferLength { .. })
        ));
        Ok(())
    }

    #[test]
    fn scatter_z_occlusion_and_extreme_reg_info_do_not_overflow() -> Result<(), FreenectError> {
        // Test z-occlusion in `apply_unpacked`: closer depth must win regardless of arrival order.
        let reg = Registration::new(
            RegInfo::default(),
            RegPadInfo::default(),
            sample_zero_plane(),
            200.0,
        );
        let raw_table = reg.raw_to_mm_table();
        let valid_pair = (0..2047_u16)
            .filter(|&r| {
                let mm = raw_table[usize::from(r)];
                mm > 0 && mm < DEPTH_MM_MAX_VALUE
            })
            .collect::<Vec<_>>();
        let mut near_raw = valid_pair[0];
        let mut far_raw = valid_pair[0];
        for &r in &valid_pair {
            let mm = raw_table[usize::from(r)];
            if mm < raw_table[usize::from(near_raw)] {
                near_raw = r;
            }
            if mm > raw_table[usize::from(far_raw)] {
                far_raw = r;
            }
        }
        let near_mm = raw_table[usize::from(near_raw)];
        let far_mm = raw_table[usize::from(far_raw)];
        assert!(near_mm < far_mm);

        // Find two distinct x columns on row 100 that project to the same RGB x column.
        let shift_near = reg.depth_to_rgb_shift_table()[usize::from(near_mm)];
        let shift_far = reg.depth_to_rgb_shift_table()[usize::from(far_mm)];
        let delta_cols = (shift_far / REG_X_VAL_SCALE) - (shift_near / REG_X_VAL_SCALE);
        let x_far = 300_usize;
        let x_near =
            usize::try_from(i32::try_from(x_far).unwrap_or(300) + delta_cols).unwrap_or(300);
        let mut coll_raw = vec![crate::types::DEPTH_RAW_NO_VALUE; DEPTH_PIXELS];
        coll_raw[100 * DEPTH_WIDTH + x_far] = far_raw;
        coll_raw[100 * DEPTH_WIDTH + x_near] = near_raw;
        let mut coll_out = vec![0_u16; DEPTH_PIXELS];
        reg.apply_unpacked(&coll_raw, &mut coll_out)?;
        let target_nx = usize::try_from(
            (reg.registration_table()[100 * DEPTH_WIDTH + x_near][0] + shift_near)
                / REG_X_VAL_SCALE,
        )
        .unwrap_or(0);
        assert_eq!(coll_out[101 * DEPTH_WIDTH + target_nx], near_mm);

        // Reverse arrival order using negative horizontal step (`dxdx_start = -(1 << 16)` => dx/dcol = -2)
        // so `x_near` arrives before `x_far` and must NOT be overwritten by the farther pixel.
        let rev_reg = Registration::new(
            RegInfo {
                dx_start: 500 << 8,
                dxdx_start: -(1 << 16),
                ..RegInfo::default()
            },
            RegPadInfo::default(),
            sample_zero_plane(),
            200.0,
        );
        let x_near2 = 100_usize;
        let x_far2 =
            usize::try_from(i32::try_from(x_near2).unwrap_or(100) + delta_cols).unwrap_or(100);
        let mut coll_raw_rev = vec![crate::types::DEPTH_RAW_NO_VALUE; DEPTH_PIXELS];
        coll_raw_rev[100 * DEPTH_WIDTH + x_near2] = near_raw;
        coll_raw_rev[100 * DEPTH_WIDTH + x_far2] = far_raw;
        rev_reg.apply_unpacked(&coll_raw_rev, &mut coll_out)?;
        let target_nx2 = usize::try_from(
            (rev_reg.registration_table()[100 * DEPTH_WIDTH + x_near2][0] + shift_near)
                / REG_X_VAL_SCALE,
        )
        .unwrap_or(0);
        assert_eq!(coll_out[101 * DEPTH_WIDTH + target_nx2], near_mm);

        // With `RegInfo::default()`, pixels `(x, 100)` map to `(x + 1 + shift/256, 101)`.
        // Verify `map_rgb_to_depth` handles occlusion + zeros occluded pixels even if output starts dirty.
        let mut reg_mut = reg.clone();
        let mut depth_mm = vec![DEPTH_MM_NO_VALUE; DEPTH_PIXELS];
        depth_mm[100 * DEPTH_WIDTH + 300] = near_mm;
        depth_mm[100 * DEPTH_WIDTH + 301] = far_mm;
        let rgb_raw = vec![0x77_u8; DEPTH_PIXELS * 3];
        let mut rgb_reg = vec![0x99_u8; DEPTH_PIXELS * 3];
        reg_mut.map_rgb_to_depth(&depth_mm, &rgb_raw, &mut rgb_reg)?;
        assert_eq!(rgb_reg[0..3], [0, 0, 0]);

        // Extreme `dy_start`/`dydy_start`/`by` driving `tab_y` past `i32::MAX / 640` must never panic on `row_off + nx`.
        let extreme_reg_info = RegInfo {
            dy_start: 130_000,
            dydy_start: 0x000F_FFFF,
            by: 500_000_000,
            ..RegInfo::default()
        };
        let extreme_reg = Registration::new(
            extreme_reg_info,
            RegPadInfo::default(),
            sample_zero_plane(),
            200.0,
        );
        assert!(
            extreme_reg
                .registration_table()
                .iter()
                .any(|&[_, ty]| ty >= 3_355_443)
        );
        let raw_valid = vec![near_raw; DEPTH_PIXELS];
        let mut out_mm = vec![0_u16; DEPTH_PIXELS];
        extreme_reg.apply_unpacked(&raw_valid, &mut out_mm)?;
        assert!(out_mm.iter().all(|&v| v == DEPTH_MM_NO_VALUE));
        Ok(())
    }

    #[test]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::too_many_lines
    )]
    fn compact_and_streaming_paths_match_naive_oracle_across_all_modes() -> Result<(), FreenectError>
    {
        fn naive_apply_unpacked(reg: &Registration, input_raw: &[u16]) -> Vec<u16> {
            let mut out = vec![DEPTH_MM_NO_VALUE; DEPTH_PIXELS];
            let raw_to_mm = reg.raw_to_mm_table();
            let shift_tbl = reg.depth_to_rgb_shift_table();
            let rect = reg.registration_table();
            let target_offset = i64::try_from(DEPTH_HEIGHT).unwrap_or(480)
                * i64::from(reg.reg_pad_info().start_lines);
            let width_i64 = i64::try_from(DEPTH_WIDTH).unwrap_or(640);

            for (i, &raw) in input_raw.iter().enumerate() {
                let mm = raw_to_mm[usize::from(raw)];
                if mm == DEPTH_MM_NO_VALUE || mm >= DEPTH_MM_MAX_VALUE {
                    continue;
                }
                let [tab_x, tab_y] = rect[i];
                let nx = tab_x.wrapping_add(shift_tbl[usize::from(mm)]) / REG_X_VAL_SCALE;
                if !(0..640).contains(&nx) || tab_y < 0 {
                    continue;
                }
                let idx = i64::from(tab_y) * width_i64 + i64::from(nx) - target_offset;
                if let Ok(target) = usize::try_from(idx)
                    && let Some(dst) = out.get_mut(target)
                    && (*dst == DEPTH_MM_NO_VALUE || *dst > mm)
                {
                    *dst = mm;
                }
            }
            out
        }

        fn naive_map_rgb(reg: &Registration, depth_mm: &[u16], rgb_raw: &[u8]) -> Vec<u8> {
            let shift_tbl = reg.depth_to_rgb_shift_table();
            let rect = reg.registration_table();
            let target_offset = DEPTH_HEIGHT * usize::from(reg.reg_pad_info().start_lines);
            let mut map = vec![-1_i32; DEPTH_PIXELS];
            let mut z = vec![DEPTH_MM_NO_VALUE; DEPTH_PIXELS];

            for (i, &wz) in depth_mm.iter().enumerate() {
                if wz == DEPTH_MM_NO_VALUE || wz >= DEPTH_MM_MAX_VALUE {
                    continue;
                }
                let [tab_x, tab_y] = rect[i];
                let cx_s = tab_x.wrapping_add(shift_tbl[usize::from(wz)]) / REG_X_VAL_SCALE;
                let Ok(cx) = usize::try_from(cx_s) else {
                    continue;
                };
                if cx >= DEPTH_WIDTH {
                    continue;
                }
                let Ok(cy_raw) = usize::try_from(tab_y) else {
                    continue;
                };
                let Some(cy) = cy_raw.checked_sub(target_offset) else {
                    continue;
                };
                if cy >= DEPTH_HEIGHT {
                    continue;
                }
                let cindex = cy * DEPTH_WIDTH + cx;
                map[i] = i32::try_from(cindex).unwrap_or(-1);
                if z[cindex] == DEPTH_MM_NO_VALUE || z[cindex] > wz {
                    z[cindex] = wz;
                }
            }

            let mut out = vec![0_u8; DEPTH_PIXELS * 3];
            let rgb_in = rgb_raw.as_chunks::<3>().0;
            for ((&m, &d), dst) in map
                .iter()
                .zip(depth_mm.iter())
                .zip(out.as_chunks_mut::<3>().0.iter_mut())
            {
                if let Ok(ci) = usize::try_from(m)
                    && ci < DEPTH_PIXELS
                    && d <= z[ci]
                {
                    *dst = rgb_in[ci];
                }
            }
            out
        }

        let realistic_info = RegInfo {
            ax: -145,
            bx: 52,
            cx: -31,
            dx: 19,
            dx_start: 11200,
            ay: 180,
            by: -65,
            cy: 27,
            dy: -14,
            dy_start: -15800,
            dxdx_start: -4200,
            dxdy_start: 650,
            dydx_start: -510,
            dydy_start: -3900,
            dxdxdx_start: 120,
            dydxdx_start: -90,
            dxdxdy_start: 75,
            dydxdy_start: -60,
            dydydx_start: 45,
            dydydy_start: -35,
            ..RegInfo::default()
        };
        // Non-monotone inverted-y polynomial exercises multi-row ring window & out-of-order writers.
        let inverted_y_info = RegInfo {
            dy_start: 470 << 8,
            dydy_start: -(1 << 16),
            ..realistic_info
        };
        // Huge rcmos distance pushes depth_to_rgb_shift into [-327_935, -163_841], forcing `RectifyLookup::Full`.
        let exotic_zpi = ZeroPlaneInfo {
            dcmos_emitter_dist: 7.5,
            dcmos_rcmos_dist: 200.0,
            reference_distance: 120.0,
            reference_pixel_size: 0.1042,
        };

        let cases = [
            (
                RegInfo::default(),
                RegPadInfo::default(),
                sample_zero_plane(),
                272.0,
            ),
            (
                realistic_info,
                RegPadInfo::default(),
                sample_zero_plane(),
                272.0,
            ),
            (
                realistic_info,
                RegPadInfo {
                    start_lines: 2,
                    end_lines: 1,
                    cropping_lines: 3,
                },
                sample_zero_plane(),
                272.0,
            ),
            (
                inverted_y_info,
                RegPadInfo::default(),
                sample_zero_plane(),
                272.0,
            ),
            (realistic_info, RegPadInfo::default(), exotic_zpi, 272.0),
        ];

        // Deterministic packed/unpacked/RGB test frames with ties, occlusions, and sentinels.
        let mut packed = vec![0_u8; DEPTH_PIXELS * 11 / 8];
        for (i, b) in packed.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(131) + 29) & 0xFF) as u8;
        }
        let mut unpacked = vec![0_u16; DEPTH_PIXELS];
        crate::unpack::unpack_11bit_to_16bit(&packed, &mut unpacked)?;
        let mut rgb_raw = vec![0_u8; DEPTH_PIXELS * 3];
        for (i, b) in rgb_raw.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(53) + 11) & 0xFF) as u8;
        }

        let mut saw_zero_pad = false;
        let mut saw_padded = false;

        for (info, pad, zpi, cshift) in cases {
            let mut reg = Registration::new(info, pad, zpi, cshift);
            if pad.start_lines == 0 {
                saw_zero_pad = true;
            } else {
                saw_padded = true;
            }

            let expected_reg = naive_apply_unpacked(&reg, &unpacked);
            let mut got_packed = vec![0xBEEF_u16; DEPTH_PIXELS];
            let mut got_unpacked = vec![0xCAFE_u16; DEPTH_PIXELS];
            reg.apply_packed(&packed, &mut got_packed)?;
            reg.apply_unpacked(&unpacked, &mut got_unpacked)?;
            assert_eq!(got_packed, expected_reg);
            assert_eq!(got_unpacked, expected_reg);

            // Call `map_rgb_to_depth` twice with distinct depth frames (including ties AND
            // very-near 15 mm depths that can wrap OOB sentinel `tab_x = 327_680` back into `0..640`).
            let mut depth_mm_a = vec![0_u16; DEPTH_PIXELS];
            reg.apply_depth_unpacked_to_mm(&unpacked, &mut depth_mm_a)?;
            let mut depth_mm_b = depth_mm_a.clone();
            for (i, d) in depth_mm_b.iter_mut().enumerate() {
                if i % 13 == 0 {
                    *d = 15; // Near depth exercising large negative shift on sentinel `tab_x`.
                } else if i % 7 == 0 {
                    *d = 1200; // Create ties and occlusions
                } else if i % 11 == 0 {
                    *d = DEPTH_MM_NO_VALUE;
                }
            }

            let mut got_rgb = vec![0x55_u8; DEPTH_PIXELS * 3];
            reg.map_rgb_to_depth(&depth_mm_a, &rgb_raw, &mut got_rgb)?;
            assert_eq!(got_rgb, naive_map_rgb(&reg, &depth_mm_a, &rgb_raw));

            got_rgb.fill(0xAA);
            reg.map_rgb_to_depth(&depth_mm_b, &rgb_raw, &mut got_rgb)?;
            assert_eq!(got_rgb, naive_map_rgb(&reg, &depth_mm_b, &rgb_raw));
        }

        assert!(saw_zero_pad && saw_padded);
        Ok(())
    }

    #[test]
    #[allow(clippy::cast_possible_truncation)]
    fn map_rgb_handles_last_rgb_pixel_and_high_depth_sentinels_exact() -> Result<(), FreenectError>
    {
        // `RegInfo::default()` maps `(x, y)` to `(x + 1 + shift/256, y + 1)`, so row `478` hits
        // `cy = 479` (`row_may_hit_last_rgb[478] == true`) and can land on `DEPTH_PIXELS - 1`.
        let mut reg = Registration::new(
            RegInfo::default(),
            RegPadInfo::default(),
            sample_zero_plane(),
            272.0,
        );
        assert!(reg.map_schedule.row_may_hit_last_rgb[DEPTH_HEIGHT - 2]);
        assert!(!reg.map_schedule.row_may_hit_last_rgb[0]);

        let shift_tbl = reg.depth_to_rgb_shift_table().to_vec();
        // Find a valid depth `wz` with `shift / 256 >= 0` so some `x` on row `478` lands on `cx = 639`.
        let mut chosen_wz = 2000_u16;
        let mut chosen_x = None;
        for wz in 500..4000_u16 {
            let sh = shift_tbl[usize::from(wz)];
            for x in 0..DEPTH_WIDTH {
                let tab_x = reg.registration_table()[(DEPTH_HEIGHT - 2) * DEPTH_WIDTH + x][0];
                if tab_x.wrapping_add(sh) / REG_X_VAL_SCALE
                    == i32::try_from(DEPTH_WIDTH - 1).unwrap_or(639)
                {
                    chosen_wz = wz;
                    chosen_x = Some(x);
                    break;
                }
            }
            if chosen_x.is_some() {
                break;
            }
        }
        let target_x = chosen_x.unwrap_or(DEPTH_WIDTH - 2);

        let mut depth_mm = vec![DEPTH_MM_NO_VALUE; DEPTH_PIXELS];
        // Exercise `>= 16_384` depth sentinel (`gather_depth_shifts_row_clamped` fallback path).
        depth_mm[0] = 25_000;
        depth_mm[DEPTH_WIDTH - 1] = 65_535;
        // Exercise `cx = 639, cy = 479` (`DEPTH_PIXELS - 1`, exact 3-byte `last_rgb` path).
        depth_mm[(DEPTH_HEIGHT - 2) * DEPTH_WIDTH + target_x] = chosen_wz;
        // Exercise final column `x = 639` on row 100 (exact 3-byte tail write).
        depth_mm[100 * DEPTH_WIDTH + (DEPTH_WIDTH - 1)] = 1500;

        let mut rgb_raw = vec![0_u8; DEPTH_PIXELS * 3];
        for (i, b) in rgb_raw.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(37) + 7) & 0xFF) as u8;
        }
        let last_off = (DEPTH_PIXELS - 1) * 3;
        rgb_raw[last_off..last_off + 3].copy_from_slice(&[0xDE, 0xAD, 0xBE]);

        let mut out = vec![0xCC_u8; DEPTH_PIXELS * 3];
        reg.map_rgb_to_depth(&depth_mm, &rgb_raw, &mut out)?;

        // Out-of-range depths (`25_000`, `65_535`) must output black `[0, 0, 0]`.
        assert_eq!(&out[0..3], &[0, 0, 0]);
        let row0_last = (DEPTH_WIDTH - 1) * 3;
        assert_eq!(&out[row0_last..row0_last + 3], &[0, 0, 0]);

        // Pixel landing on `DEPTH_PIXELS - 1` must receive exact `[0xDE, 0xAD, 0xBE]`.
        let hit_off = ((DEPTH_HEIGHT - 2) * DEPTH_WIDTH + target_x) * 3;
        assert_eq!(&out[hit_off..hit_off + 3], &[0xDE, 0xAD, 0xBE]);

        // Final column pixel on row 100 must receive exact RGB or `[0, 0, 0]` matching the table.
        let r100_idx = 100 * DEPTH_WIDTH + (DEPTH_WIDTH - 1);
        let [tx, ty] = reg.registration_table()[r100_idx];
        let cx = tx.wrapping_add(shift_tbl[1500]) / REG_X_VAL_SCALE;
        let expected_r100 = if (0..640).contains(&cx) && (0..480).contains(&ty) {
            let ci =
                usize::try_from(ty).unwrap_or(0) * DEPTH_WIDTH + usize::try_from(cx).unwrap_or(0);
            rgb_raw[ci * 3..ci * 3 + 3].to_vec()
        } else {
            vec![0, 0, 0]
        };
        assert_eq!(
            &out[r100_idx * 3..r100_idx * 3 + 3],
            expected_r100.as_slice()
        );

        Ok(())
    }
}
