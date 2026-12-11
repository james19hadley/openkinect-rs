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
use crate::unpack::for_each_8_pixels_11bit;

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
/// Out-of-bounds `row_off` sentinel in `rectify_x_row_off`: for any `nx in 0..640`,
/// `ROW_OFF_INVALID.wrapping_add(nx) < 0`, which fails the single unsigned `< DEPTH_PIXELS` test.
const ROW_OFF_INVALID: i32 = i32::MIN;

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
        for (y, (ready_slot, row)) in row_ready_at
            .iter_mut()
            .zip(rectify_table.as_chunks::<DEPTH_WIDTH>().0.iter())
            .enumerate()
        {
            #[allow(clippy::cast_possible_truncation)]
            let mut ready = y as u16;
            for &[_, tab_y] in row {
                if let Ok(cy_raw) = usize::try_from(tab_y)
                    && let Some(cy) = cy_raw.checked_sub(target_offset_rows)
                    && cy < DEPTH_HEIGHT
                {
                    ready = ready.max(last_writer[cy]);
                }
            }
            *ready_slot = ready;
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
    raw_mm_shift: Box<[(u16, i32); DEPTH_RAW_MAX_VALUE]>,
    rectify_table: Vec<[i32; 2]>,
    rectify_x_row_off: Box<[(i32, i32)]>,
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
        let rectify_table = build_registration_table(&reg_info);
        let raw_table = depth_lut.raw_to_mm_table();
        let mut raw_mm_shift = Box::new([(0_u16, 0_i32); DEPTH_RAW_MAX_VALUE]);
        for (dst, &mm) in raw_mm_shift.iter_mut().zip(raw_table.iter()) {
            if mm != DEPTH_MM_NO_VALUE && mm < DEPTH_MM_MAX_VALUE {
                *dst = (mm, depth_to_rgb_shift[usize::from(mm)]);
            }
        }

        let target_offset =
            i64::try_from(DEPTH_HEIGHT).unwrap_or(480) * i64::from(reg_pad_info.start_lines);
        let width_i64 = i64::try_from(DEPTH_WIDTH).unwrap_or(640);
        let pixels_i64 = i64::try_from(DEPTH_PIXELS).unwrap_or(307_200);
        let rectify_x_row_off = rectify_table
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

        let target_offset_rows = DEPTH_HEIGHT * usize::from(reg_pad_info.start_lines);
        let map_schedule = MapRowSchedule::build(&rectify_table, target_offset_rows);
        let scratch_map =
            vec![MAP_INVALID; map_schedule.ring_rows * DEPTH_WIDTH].into_boxed_slice();
        let scratch_z_buffer = vec![u16::MAX; DEPTH_PIXELS].into_boxed_slice();

        Self {
            reg_info,
            reg_pad_info,
            zero_plane_info,
            const_shift,
            depth_lut,
            depth_to_rgb_shift,
            raw_mm_shift,
            rectify_table,
            rectify_x_row_off,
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
        let rect = &self.rectify_x_row_off[..DEPTH_PIXELS];

        for (in_chunk, rect_chunk) in input_packed[..EXPECTED_PACKED_BYTES]
            .as_chunks::<11>()
            .0
            .iter()
            .zip(rect.as_chunks::<8>().0.iter())
        {
            for_each_8_pixels_11bit(in_chunk, |lane, raw| {
                let (metric_depth, shift) = raw_lut[raw & 0x7FF];
                let (tab_x, row_off) = rect_chunk[lane];
                scatter_reg_pixel(tab_x, row_off, metric_depth, shift, out_arr);
            });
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
        let rect = &self.rectify_x_row_off[..DEPTH_PIXELS];

        for (&raw, &(tab_x, row_off)) in input_raw.iter().zip(rect.iter()) {
            let (metric_depth, shift) = raw_lut[usize::from(raw) & 0x7FF];
            scatter_reg_pixel(tab_x, row_off, metric_depth, shift, out_arr);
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
        let Ok(depth_arr) = <&[u16; DEPTH_PIXELS]>::try_from(depth_mm) else {
            return Err(FreenectError::InvalidBufferLength {
                expected: DEPTH_PIXELS,
                actual: depth_mm.len(),
            });
        };
        let rgb_in = rgb_bytes_as_pixels(rgb_raw)?;
        let rgb_out = rgb_bytes_as_pixels_mut(rgb_registered)?;
        let Ok(depth_to_rgb_shift) =
            <&[i32; DEPTH_MM_TABLE_LEN]>::try_from(self.depth_to_rgb_shift.as_ref())
        else {
            return Err(FreenectError::InvalidBufferLength {
                expected: DEPTH_MM_TABLE_LEN,
                actual: self.depth_to_rgb_shift.len(),
            });
        };
        let Ok(scratch_z) = <&mut [u16; DEPTH_PIXELS]>::try_from(self.scratch_z_buffer.as_mut())
        else {
            return Err(FreenectError::InvalidBufferLength {
                expected: DEPTH_PIXELS,
                actual: self.scratch_z_buffer.len(),
            });
        };

        let schedule = &self.map_schedule;
        let scratch_map_rows = self.scratch_map.as_chunks_mut::<DEPTH_WIDTH>().0;
        let depth_rows = depth_arr.as_chunks::<DEPTH_WIDTH>().0;
        let rgb_out_rows = rgb_out.as_chunks_mut::<DEPTH_WIDTH>().0;
        let mut next_emit_y = 0_usize;

        if self.reg_pad_info.start_lines == 0 {
            let rect_rows = self.rectify_x_row_off[..DEPTH_PIXELS]
                .as_chunks::<DEPTH_WIDTH>()
                .0;
            for y in 0..DEPTH_HEIGHT {
                clear_z_rows_for_depth_row(schedule, y, scratch_z);
                let slot = schedule.ring_slot(y);
                populate_map_row_zero_pad(
                    &depth_rows[y],
                    &rect_rows[y],
                    depth_to_rgb_shift,
                    scratch_z,
                    &mut scratch_map_rows[slot],
                );
                emit_ready_rgb_rows(
                    schedule,
                    y,
                    &mut next_emit_y,
                    scratch_map_rows,
                    depth_rows,
                    scratch_z,
                    rgb_in,
                    rgb_out_rows,
                );
            }
        } else {
            let target_offset = DEPTH_HEIGHT * usize::from(self.reg_pad_info.start_lines);
            let rect_rows = self.rectify_table[..DEPTH_PIXELS]
                .as_chunks::<DEPTH_WIDTH>()
                .0;
            for y in 0..DEPTH_HEIGHT {
                clear_z_rows_for_depth_row(schedule, y, scratch_z);
                let slot = schedule.ring_slot(y);
                populate_map_row_padded(
                    &depth_rows[y],
                    &rect_rows[y],
                    depth_to_rgb_shift,
                    target_offset,
                    scratch_z,
                    &mut scratch_map_rows[slot],
                );
                emit_ready_rgb_rows(
                    schedule,
                    y,
                    &mut next_emit_y,
                    scratch_map_rows,
                    depth_rows,
                    scratch_z,
                    rgb_in,
                    rgb_out_rows,
                );
            }
        }

        Ok(())
    }
}

#[inline]
fn rgb_bytes_as_pixels(buf: &[u8]) -> Result<&[[u8; 3]; DEPTH_PIXELS], FreenectError> {
    const RGB_BYTES: usize = DEPTH_PIXELS * 3;
    let (chunks, rem) = buf.as_chunks::<3>();
    if !rem.is_empty() {
        return Err(FreenectError::InvalidBufferLength {
            expected: RGB_BYTES,
            actual: buf.len(),
        });
    }
    <&[[u8; 3]; DEPTH_PIXELS]>::try_from(chunks).map_err(|_| FreenectError::InvalidBufferLength {
        expected: RGB_BYTES,
        actual: buf.len(),
    })
}

#[inline]
fn rgb_bytes_as_pixels_mut(buf: &mut [u8]) -> Result<&mut [[u8; 3]; DEPTH_PIXELS], FreenectError> {
    const RGB_BYTES: usize = DEPTH_PIXELS * 3;
    let actual = buf.len();
    let (chunks, rem) = buf.as_chunks_mut::<3>();
    if !rem.is_empty() {
        return Err(FreenectError::InvalidBufferLength {
            expected: RGB_BYTES,
            actual,
        });
    }
    <&mut [[u8; 3]; DEPTH_PIXELS]>::try_from(chunks).map_err(|_| {
        FreenectError::InvalidBufferLength {
            expected: RGB_BYTES,
            actual,
        }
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

#[inline(never)]
fn populate_map_row_zero_pad(
    depth_row: &[u16; DEPTH_WIDTH],
    rect_row: &[(i32, i32); DEPTH_WIDTH],
    depth_to_rgb_shift: &[i32; DEPTH_MM_TABLE_LEN],
    scratch_z: &mut [u16; DEPTH_PIXELS],
    map_row: &mut [u32; DEPTH_WIDTH],
) {
    for ((&wz, &(tab_x, row_off)), map_slot) in depth_row
        .iter()
        .zip(rect_row.iter())
        .zip(map_row.iter_mut())
    {
        if wz.wrapping_sub(1) >= DEPTH_MM_MAX_VALUE - 1 {
            *map_slot = MAP_INVALID;
            continue;
        }
        let shift = depth_to_rgb_shift[usize::from(wz)];
        let Some(cx) = checked_reg_x(tab_x.wrapping_add(shift)) else {
            *map_slot = MAP_INVALID;
            continue;
        };
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let cindex = row_off.wrapping_add(cx as i32).cast_unsigned() as usize;
        if let Some(z_slot) = scratch_z.get_mut(cindex)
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

#[inline(never)]
fn populate_map_row_padded(
    depth_row: &[u16; DEPTH_WIDTH],
    rect_row: &[[i32; 2]; DEPTH_WIDTH],
    depth_to_rgb_shift: &[i32; DEPTH_MM_TABLE_LEN],
    target_offset: usize,
    scratch_z: &mut [u16; DEPTH_PIXELS],
    map_row: &mut [u32; DEPTH_WIDTH],
) {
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
        if let Some(z_slot) = scratch_z.get_mut(cindex)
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
    scratch_z: &[u16; DEPTH_PIXELS],
    rgb_in: &[[u8; 3]; DEPTH_PIXELS],
    rgb_out_rows: &mut [[[u8; 3]; DEPTH_WIDTH]],
) {
    while *next_emit_y <= y && usize::from(schedule.row_ready_at[*next_emit_y]) <= y {
        let emit_slot = schedule.ring_slot(*next_emit_y);
        emit_mapped_rgb_row(
            &scratch_map_rows[emit_slot],
            &depth_rows[*next_emit_y],
            scratch_z,
            rgb_in,
            &mut rgb_out_rows[*next_emit_y],
        );
        *next_emit_y += 1;
    }
}

#[inline]
fn clear_z_rows_for_depth_row(
    schedule: &MapRowSchedule,
    y: usize,
    scratch_z: &mut [u16; DEPTH_PIXELS],
) {
    let c_start = usize::from(schedule.clear_offsets[y]);
    let c_end = usize::from(schedule.clear_offsets[y + 1]);
    let z_rows = scratch_z.as_chunks_mut::<DEPTH_WIDTH>().0;
    for &cy in &schedule.clear_rows[c_start..c_end] {
        z_rows[usize::from(cy)].fill(u16::MAX);
    }
}

#[inline(never)]
fn emit_mapped_rgb_row(
    map_row: &[u32; DEPTH_WIDTH],
    depth_row: &[u16; DEPTH_WIDTH],
    scratch_z: &[u16; DEPTH_PIXELS],
    rgb_in: &[[u8; 3]; DEPTH_PIXELS],
    dst_row: &mut [[u8; 3]; DEPTH_WIDTH],
) {
    // Branchless emit avoids mispredictions on depth holes and z-buffer occlusions; index `0` is
    // permanently L1-hot when `in_bounds == false`.
    for ((&mapped, &wz), dst_px) in map_row.iter().zip(depth_row.iter()).zip(dst_row.iter_mut()) {
        let cindex = mapped as usize;
        let in_bounds = cindex < DEPTH_PIXELS;
        let safe_idx = if in_bounds { cindex } else { 0 };
        let keep = u8::from(in_bounds) & u8::from(wz <= scratch_z[safe_idx]);
        let mask = 0_u8.wrapping_sub(keep);
        let px = rgb_in[safe_idx];
        *dst_px = [px[0] & mask, px[1] & mask, px[2] & mask];
    }
}

#[inline]
fn scatter_reg_pixel(
    tab_x: i32,
    row_off: i32,
    metric_depth: u16,
    shift: i32,
    output_mm: &mut [u16; DEPTH_PIXELS],
) {
    if metric_depth == 0 {
        return;
    }
    if let Some(nx) = checked_reg_x(tab_x.wrapping_add(shift)) {
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let target_index = row_off.wrapping_add(nx as i32).cast_unsigned() as usize;
        if let Some(dst) = output_mm.get_mut(target_index)
            && dst.wrapping_sub(1) >= metric_depth
        {
            *dst = metric_depth;
        }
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
}
