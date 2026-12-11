#![forbid(unsafe_code)]

use crate::error::Freenect2Error;
use crate::tof_cpu::validate_ir_camera_params;
use crate::types::{
    COLOR_BGRX_BYTES_PER_PIXEL, COLOR_FRAME_BYTES, COLOR_HEIGHT, COLOR_PIXELS, COLOR_WIDTH,
    ColorCameraParams, DEPTH_HEIGHT, DEPTH_PIXELS, DEPTH_WIDTH, IrCameraParams,
};

/// Width of the `bigdepth` output buffer (`1920`).
pub const BIGDEPTH_WIDTH: usize = COLOR_WIDTH;

/// Height of the `bigdepth` output buffer (`1082`: `1080` active color rows plus `1` blank top
/// and `1` blank bottom guard row, matching `libfreenect2::Registration::apply`).
pub const BIGDEPTH_HEIGHT: usize = COLOR_HEIGHT + 2;

/// Total `f32` element count of the optional `bigdepth` buffer (`1920 * 1082 = 2_077_440`).
pub const BIGDEPTH_PIXELS: usize = BIGDEPTH_WIDTH * BIGDEPTH_HEIGHT;

/// Byte length of the `512x424` registered `BGRX` output frame (`512 * 424 * 4 = 868_352`).
pub const REGISTERED_FRAME_BYTES: usize = DEPTH_PIXELS * COLOR_BGRX_BYTES_PER_PIXEL;

const DEPTH_Q: f32 = 0.01_f32;
const COLOR_Q: f32 = 0.002_199_f32;
const FILTER_WIDTH_HALF: isize = 2;
const FILTER_HEIGHT_HALF: isize = 1;
const FILTER_TOLERANCE: f32 = 0.01_f32;
/// Strict lower-margin tolerance (`< FILTER_TOLERANCE` by `> 1000` ULPs) so strict inequality
/// `z - min_z < SAFE * z` proves `(z - min_z) / z < FILTER_TOLERANCE` for every positive `f32`
/// (normal, subnormal, and `+Inf`) without executing a floating-point division.
///
/// Proof for subnormal `t = fl(SAFE * z) = k * 2^-149`: `0 < diff < t` forces `k >= 2` and
/// `diff <= (k - 1) * 2^-149`, while `SAFE * z >= (k - 0.5) * 2^-149`, giving exact ratio
/// `diff / z <= SAFE * (k - 1) / (k - 0.5) < SAFE < FILTER_TOLERANCE`. When `t == 0.0` or
/// `z == +Inf`, strict `<` is `false` and falls through to the exact division.
const FILTER_TOLERANCE_SAFE_LO: f32 = 0.009_99_f32;
const POINT_XYZ_MIN_DEPTH_M: f64 = 0.001_f64;
const INVALID_DISTORT_U32: u32 = u32::MAX;
const INVALID_ROW_OFF: i32 = i32::MIN;
const COLOR_WIDTH_I32: i32 = 1920;
const COLOR_PIXELS_I64: i64 = 1920 * 1080;

fn validate_color_camera_params(params: &ColorCameraParams) -> Result<(), Freenect2Error> {
    let all_finite = [
        params.fx,
        params.fy,
        params.cx,
        params.cy,
        params.shift_d,
        params.shift_m,
        params.mx_x3y0,
        params.mx_x0y3,
        params.mx_x2y1,
        params.mx_x1y2,
        params.mx_x2y0,
        params.mx_x0y2,
        params.mx_x1y1,
        params.mx_x1y0,
        params.mx_x0y1,
        params.mx_x0y0,
        params.my_x3y0,
        params.my_x0y3,
        params.my_x2y1,
        params.my_x1y2,
        params.my_x2y0,
        params.my_x0y2,
        params.my_x1y1,
        params.my_x1y0,
        params.my_x0y1,
        params.my_x0y0,
    ]
    .iter()
    .all(|v| v.is_finite());

    if !all_finite {
        return Err(Freenect2Error::InvalidColorCameraParams {
            reason: "all parameters must be finite",
        });
    }
    if params.fx == 0.0 {
        return Err(Freenect2Error::InvalidColorCameraParams {
            reason: "focal length fx must be non-zero",
        });
    }
    if params.shift_d == 0.0 {
        return Err(Freenect2Error::InvalidColorCameraParams {
            reason: "shift_d must be non-zero",
        });
    }
    Ok(())
}

/// Truncate `f32` toward zero into `i32` when finite and representable, matching C++ `(int)v`
/// on finite in-range values while returning `None` on `NaN`, `Inf`, or overflow.
#[inline]
fn f32_to_i32_trunc(v: f32) -> Option<i32> {
    if !v.is_finite() || !(-2_147_483_648.0_f32..2_147_483_648.0_f32).contains(&v) {
        return None;
    }
    #[allow(clippy::cast_possible_truncation)]
    Some(v as i32)
}

#[inline]
fn check_buf_len(expected: usize, actual: usize) -> Result<(), Freenect2Error> {
    if actual != expected {
        return Err(Freenect2Error::InvalidBufferLength { expected, actual });
    }
    Ok(())
}

#[inline]
fn distort_ir_pixel(depth: &IrCameraParams, mx: usize, my: usize) -> (f32, f32) {
    #[allow(clippy::cast_precision_loss)]
    let dx = (mx as f32 - depth.cx) / depth.fx;
    #[allow(clippy::cast_precision_loss)]
    let dy = (my as f32 - depth.cy) / depth.fy;
    let dx2 = dx * dx;
    let dy2 = dy * dy;
    let r2 = dx2 + dy2;
    let dxdy2 = 2.0_f32 * dx * dy;
    let kr = 1.0_f32 + ((depth.k3 * r2 + depth.k2) * r2 + depth.k1) * r2;
    let x = depth.fx * (dx * kr + depth.p2 * (r2 + 2.0_f32 * dx2) + depth.p1 * dxdy2) + depth.cx;
    let y = depth.fy * (dy * kr + depth.p1 * (r2 + 2.0_f32 * dy2) + depth.p2 * dxdy2) + depth.cy;
    (x, y)
}

#[inline]
fn depth_to_color_map_coords(
    depth: &IrCameraParams,
    color: &ColorCameraParams,
    col: usize,
    row: usize,
) -> (f32, f32) {
    #[allow(clippy::cast_precision_loss)]
    let mx = (col as f32 - depth.cx) * DEPTH_Q;
    #[allow(clippy::cast_precision_loss)]
    let my = (row as f32 - depth.cy) * DEPTH_Q;

    let wx = (mx * mx * mx * color.mx_x3y0)
        + (my * my * my * color.mx_x0y3)
        + (mx * mx * my * color.mx_x2y1)
        + (my * my * mx * color.mx_x1y2)
        + (mx * mx * color.mx_x2y0)
        + (my * my * color.mx_x0y2)
        + (mx * my * color.mx_x1y1)
        + (mx * color.mx_x1y0)
        + (my * color.mx_x0y1)
        + color.mx_x0y0;

    let wy = (mx * mx * mx * color.my_x3y0)
        + (my * my * my * color.my_x0y3)
        + (mx * mx * my * color.my_x2y1)
        + (my * my * mx * color.my_x1y2)
        + (mx * mx * color.my_x2y0)
        + (my * my * color.my_x0y2)
        + (mx * my * color.my_x1y1)
        + (mx * color.my_x1y0)
        + (my * color.my_x0y1)
        + color.my_x0y0;

    let rx = (wx / (color.fx * COLOR_Q)) - (color.shift_m / color.shift_d);
    let ry = (wy / COLOR_Q) + color.cy;
    (rx, ry)
}

#[inline]
fn update_filter_window(
    filter_map: &mut [f32; BIGDEPTH_PIXELS],
    color_col: i32,
    color_row: i32,
    c_off: usize,
    z: f32,
) -> bool {
    if let (Ok(cx), Ok(cy)) = (usize::try_from(color_col), usize::try_from(color_row))
        && (2..1918).contains(&cx)
        && cy < COLOR_HEIGHT
    {
        let start = c_off - 2;
        if let Some(win) = filter_map.get_mut(start..start + 2 * COLOR_WIDTH + 5) {
            for row_off in [0, COLOR_WIDTH, 2 * COLOR_WIDTH] {
                let r = &mut win[row_off..row_off + 5];
                for cell in r.iter_mut().take(4) {
                    let cur = *cell;
                    *cell = if z < cur { z } else { cur };
                }
                let cur4 = r[4];
                r[4] = if z < cur4 { z } else { cur4 };
            }
            return false;
        }
    }

    let color_width_isize = isize::try_from(COLOR_WIDTH).unwrap_or(1920);
    let base_col = color_col as isize;
    let base_row = color_row as isize;
    for r in -FILTER_HEIGHT_HALF..=FILTER_HEIGHT_HALF {
        let row = base_row + r + FILTER_HEIGHT_HALF;
        let row_base = row * color_width_isize;
        for c in -FILTER_WIDTH_HALF..=FILTER_WIDTH_HALF {
            let flat_idx = row_base + base_col + c;
            if let Some(cell) = usize::try_from(flat_idx)
                .ok()
                .and_then(|u_idx| filter_map.get_mut(u_idx))
                && z < *cell
            {
                *cell = z;
            }
        }
    }
    !(0..COLOR_WIDTH_I32).contains(&color_col)
}

#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
fn project_depth_to_color<const FILTER: bool>(
    color: &ColorCameraParams,
    distort_map_u32: &[u32; DEPTH_PIXELS],
    depth_to_color_map_x: &[f32; DEPTH_PIXELS],
    depth_to_color_map_yi: &[i32; DEPTH_PIXELS],
    depth_to_color_row_off: &[i32; DEPTH_PIXELS],
    depth: &[f32; DEPTH_PIXELS],
    undistorted: &mut [f32; DEPTH_PIXELS],
    map_c_off: &mut [i32; DEPTH_PIXELS],
    mut filter_map: Option<&mut [f32; BIGDEPTH_PIXELS]>,
) -> bool {
    let color_cx = color.cx + 0.5_f32;
    let shift_m = color.shift_m;
    let fx = color.fx;
    let mut dirty_full = false;

    let mut base = 0_usize;
    while base < DEPTH_PIXELS {
        let mut z = [0.0_f32; 4];
        let mut valid_dist = [false; 4];
        for k in 0..4 {
            let d_idx = distort_map_u32[base + k];
            if let Some(&zv) = depth.get(d_idx as usize) {
                z[k] = zv;
                valid_dist[k] = true;
            }
        }
        undistorted[base..base + 4].copy_from_slice(&z);

        let mx4 = [
            depth_to_color_map_x[base],
            depth_to_color_map_x[base + 1],
            depth_to_color_map_x[base + 2],
            depth_to_color_map_x[base + 3],
        ];
        let mut rx = [0.0_f32; 4];
        for k in 0..4 {
            let zk = z[k];
            let safe_z = if zk > 0.0_f32 { zk } else { 1.0_f32 };
            rx[k] = (mx4[k] + (shift_m / safe_z)) * fx + color_cx;
        }

        for k in 0..4 {
            let i = base + k;
            let zk = z[k];
            if !(valid_dist[k] && zk > 0.0_f32) {
                map_c_off[i] = -1;
                continue;
            }
            let rxk = rx[k];
            if !(-2_147_483_648.0_f32..2_147_483_648.0_f32).contains(&rxk) {
                map_c_off[i] = -1;
                continue;
            }
            let cx = rxk as i32;
            let row_off = depth_to_color_row_off[i];
            if row_off == INVALID_ROW_OFF {
                map_c_off[i] = -1;
                continue;
            }
            let c_off_64 = i64::from(row_off) + i64::from(cx);
            if !(0..COLOR_PIXELS_I64).contains(&c_off_64) {
                map_c_off[i] = -1;
                continue;
            }
            let c_off_i32 = c_off_64 as i32;
            map_c_off[i] = c_off_i32;

            if FILTER
                && let Some(fmap) = filter_map.as_deref_mut()
                && update_filter_window(
                    fmap,
                    cx,
                    depth_to_color_map_yi[i],
                    usize::try_from(c_off_64).unwrap_or(0),
                    zk,
                )
            {
                dirty_full = true;
            }
        }
        base += 4;
    }
    dirty_full
}

fn write_registered_pixels(
    rgb_chunks: &[[u8; 4]; COLOR_PIXELS],
    undistorted: &[f32; DEPTH_PIXELS],
    map_c_off: &[i32; DEPTH_PIXELS],
    filter_map: Option<&[f32; BIGDEPTH_PIXELS]>,
    reg_chunks: &mut [[u8; 4]; DEPTH_PIXELS],
) {
    if let Some(fmap) = filter_map {
        let Ok(fmap_active) =
            <&[f32; COLOR_PIXELS]>::try_from(&fmap[COLOR_WIDTH..COLOR_WIDTH + COLOR_PIXELS])
        else {
            return;
        };
        for ((dst, &c_off), &z) in reg_chunks
            .iter_mut()
            .zip(map_c_off.iter())
            .zip(undistorted.iter())
        {
            if let Ok(c_off_u) = usize::try_from(c_off)
                && c_off_u < COLOR_PIXELS
            {
                let min_z = fmap_active[c_off_u];
                let diff = z - min_z;
                let occluded = if diff < FILTER_TOLERANCE_SAFE_LO * z {
                    false
                } else {
                    diff / z > FILTER_TOLERANCE
                };
                *dst = if occluded {
                    [0, 0, 0, 0]
                } else {
                    rgb_chunks[c_off_u]
                };
            } else {
                *dst = [0, 0, 0, 0];
            }
        }
    } else {
        for (dst, &c_off) in reg_chunks.iter_mut().zip(map_c_off.iter()) {
            if let Ok(c_off_u) = usize::try_from(c_off)
                && c_off_u < COLOR_PIXELS
            {
                *dst = rgb_chunks[c_off_u];
            } else {
                *dst = [0, 0, 0, 0];
            }
        }
    }
}

/// Kinect v2 depth <-> color registration engine (`libfreenect2::Registration`).
///
/// Precomputes the `512 * 424` distortion and depth-to-color mapping lookup tables as well as
/// internal scratch buffers once in [`Self::new`], so [`Self::apply`] and all point-cloud /
/// undistortion helpers execute with zero per-frame heap allocations.
#[derive(Debug, Clone, PartialEq)]
pub struct Registration {
    depth: IrCameraParams,
    color: ColorCameraParams,
    distort_map: Box<[i32]>,
    distort_map_u32: Box<[u32]>,
    depth_to_color_map_x: Box<[f32]>,
    depth_to_color_map_y: Box<[f32]>,
    depth_to_color_map_yi: Box<[i32]>,
    depth_to_color_row_off: Box<[i32]>,
    scratch_filter_reset_range: (usize, usize),
    scratch_filter_dirty_full: bool,
    scratch_color_depth_map: Box<[i32]>,
    scratch_filter_map: Box<[f32]>,
}

impl Registration {
    /// Precompute distortion and depth-to-color registration lookup tables from IR and color
    /// camera factory calibration parameters (`Registration::Registration`).
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Freenect2Error::InvalidIrCameraParams`] if `depth` contains non-finite values or
    ///   `fx == 0.0` / `fy == 0.0`.
    /// - [`Freenect2Error::InvalidColorCameraParams`] if `color` contains non-finite values or
    ///   `fx == 0.0` / `shift_d == 0.0`.
    pub fn new(depth: IrCameraParams, color: ColorCameraParams) -> Result<Self, Freenect2Error> {
        validate_ir_camera_params(&depth)?;
        validate_color_camera_params(&color)?;

        let mut distort_map = vec![0_i32; DEPTH_PIXELS].into_boxed_slice();
        let mut distort_map_u32 = vec![INVALID_DISTORT_U32; DEPTH_PIXELS].into_boxed_slice();
        let mut depth_to_color_map_x = vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice();
        let mut depth_to_color_map_y = vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice();
        let mut depth_to_color_map_yi = vec![0_i32; DEPTH_PIXELS].into_boxed_slice();
        let mut depth_to_color_row_off = vec![INVALID_ROW_OFF; DEPTH_PIXELS].into_boxed_slice();
        let mut min_filter_row = BIGDEPTH_HEIGHT;
        let mut max_filter_row = 0_usize;

        let width_i32 = i32::try_from(DEPTH_WIDTH).unwrap_or(512);
        let height_i32 = i32::try_from(DEPTH_HEIGHT).unwrap_or(424);

        for y in 0..DEPTH_HEIGHT {
            let row_off = y * DEPTH_WIDTH;
            for x in 0..DEPTH_WIDTH {
                let idx = row_off + x;
                let (mx, my) = distort_ir_pixel(&depth, x, y);
                let dist_index = match (
                    f32_to_i32_trunc(mx + 0.5_f32),
                    f32_to_i32_trunc(my + 0.5_f32),
                ) {
                    (Some(ix), Some(iy))
                        if (0..width_i32).contains(&ix) && (0..height_i32).contains(&iy) =>
                    {
                        iy * width_i32 + ix
                    }
                    _ => -1,
                };
                distort_map[idx] = dist_index;
                distort_map_u32[idx] = u32::try_from(dist_index).unwrap_or(INVALID_DISTORT_U32);

                let (rx, ry) = depth_to_color_map_coords(&depth, &color, x, y);
                depth_to_color_map_x[idx] = rx;
                depth_to_color_map_y[idx] = ry;
                let cy = f32_to_i32_trunc(ry + 0.5_f32).unwrap_or(-1);
                depth_to_color_map_yi[idx] = cy;
                depth_to_color_row_off[idx] =
                    cy.checked_mul(COLOR_WIDTH_I32).unwrap_or(INVALID_ROW_OFF);

                if dist_index >= 0 && depth_to_color_row_off[idx] != INVALID_ROW_OFF {
                    let cy_isize = cy as isize;
                    // `update_filter_window` writes rows `cy..=cy+2` and edge wraparound can touch
                    // `row - 1` or `row + 1` via `c in -2..=2` on column boundaries.
                    let lo = usize::try_from(cy_isize.saturating_sub(1))
                        .unwrap_or(0)
                        .min(BIGDEPTH_HEIGHT);
                    let hi = usize::try_from(cy_isize.saturating_add(4))
                        .unwrap_or(0)
                        .min(BIGDEPTH_HEIGHT);
                    if lo < min_filter_row {
                        min_filter_row = lo;
                    }
                    if hi > max_filter_row {
                        max_filter_row = hi;
                    }
                }
            }
        }

        let scratch_filter_reset_range = if min_filter_row < max_filter_row {
            (min_filter_row * COLOR_WIDTH, max_filter_row * COLOR_WIDTH)
        } else {
            (0, 0)
        };

        Ok(Self {
            depth,
            color,
            distort_map,
            distort_map_u32,
            depth_to_color_map_x,
            depth_to_color_map_y,
            depth_to_color_map_yi,
            depth_to_color_row_off,
            scratch_filter_reset_range,
            scratch_filter_dirty_full: false,
            scratch_color_depth_map: vec![-1_i32; DEPTH_PIXELS].into_boxed_slice(),
            scratch_filter_map: vec![f32::INFINITY; BIGDEPTH_PIXELS].into_boxed_slice(),
        })
    }

    /// Borrow the IR camera parameters used by this registration instance.
    #[must_use]
    pub const fn ir_params(&self) -> &IrCameraParams {
        &self.depth
    }

    /// Borrow the color camera parameters used by this registration instance.
    #[must_use]
    pub const fn color_params(&self) -> &ColorCameraParams {
        &self.color
    }

    /// Borrow the precomputed `512 * 424` IR distortion index table (`-1` when out of bounds).
    #[must_use]
    pub fn distort_map(&self) -> &[i32] {
        &self.distort_map
    }

    /// Borrow the precomputed `512 * 424` normalized depth-to-color X lookup table.
    #[must_use]
    pub fn depth_to_color_map_x(&self) -> &[f32] {
        &self.depth_to_color_map_x
    }

    /// Borrow the precomputed `512 * 424` color Y coordinate lookup table.
    #[must_use]
    pub fn depth_to_color_map_y(&self) -> &[f32] {
        &self.depth_to_color_map_y
    }

    /// Borrow the precomputed `512 * 424` rounded integer color row lookup table.
    #[must_use]
    pub fn depth_to_color_map_yi(&self) -> &[i32] {
        &self.depth_to_color_map_yi
    }

    #[cfg(feature = "wgpu")]
    #[must_use]
    pub(crate) fn distort_map_u32(&self) -> &[u32] {
        &self.distort_map_u32
    }

    #[cfg(feature = "wgpu")]
    #[must_use]
    pub(crate) fn depth_to_color_row_off(&self) -> &[i32] {
        &self.depth_to_color_row_off
    }

    /// Undistort and project a single undistorted depth pixel `(dx, dy)` with depth `dz_mm` (mm)
    /// into normalized color image coordinates `(cx, cy)` (`Registration::apply(int, int, float, ...)`).
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidPixelCoordinate`] if `dx >= 512` or `dy >= 424`.
    pub fn apply_point(
        &self,
        dx: usize,
        dy: usize,
        dz_mm: f32,
    ) -> Result<(f32, f32), Freenect2Error> {
        if dx >= DEPTH_WIDTH || dy >= DEPTH_HEIGHT {
            return Err(Freenect2Error::InvalidPixelCoordinate {
                x: dx,
                y: dy,
                width: DEPTH_WIDTH,
                height: DEPTH_HEIGHT,
            });
        }
        let index = dx + dy * DEPTH_WIDTH;
        let rx = self.depth_to_color_map_x[index] + (self.color.shift_m / dz_mm);
        let cx = rx * self.color.fx + self.color.cx;
        let cy = self.depth_to_color_map_y[index];
        Ok((cx, cy))
    }

    /// Undistort a `512x424` depth frame without performing RGB registration (`Registration::undistortDepth`).
    ///
    /// Out-of-bounds distorted coordinates (`distort_map[i] < 0`) are filled with `0.0`.
    /// Zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidBufferLength`] if either slice length is not `512 * 424`.
    pub fn undistort_depth(
        &self,
        depth: &[f32],
        undistorted: &mut [f32],
    ) -> Result<(), Freenect2Error> {
        check_buf_len(DEPTH_PIXELS, depth.len())?;
        check_buf_len(DEPTH_PIXELS, undistorted.len())?;

        let Ok(depth_arr) = <&[f32; DEPTH_PIXELS]>::try_from(depth) else {
            return Err(Freenect2Error::InvalidBufferLength {
                expected: DEPTH_PIXELS,
                actual: depth.len(),
            });
        };
        let Ok(undist_arr) = <&mut [f32; DEPTH_PIXELS]>::try_from(undistorted) else {
            return Err(Freenect2Error::InvalidBufferLength {
                expected: DEPTH_PIXELS,
                actual: 0,
            });
        };
        let Ok(dist_u32) = <&[u32; DEPTH_PIXELS]>::try_from(&self.distort_map_u32[..]) else {
            return Err(Freenect2Error::InvalidBufferLength {
                expected: DEPTH_PIXELS,
                actual: self.distort_map_u32.len(),
            });
        };

        for (out, &idx) in undist_arr.iter_mut().zip(dist_u32.iter()) {
            *out = depth_arr.get(idx as usize).copied().unwrap_or(0.0_f32);
        }
        Ok(())
    }

    /// Register a `1920x1080` `BGRX` color frame and a `512x424` depth frame (`Registration::apply`).
    ///
    /// Writes:
    /// - `undistorted`: `512 * 424` `f32` undistorted depth in millimeters (`0.0` where distorted
    ///   coordinates map outside the depth frame).
    /// - `registered_bgrx`: `512 * 424 * 4` (`868_352`) bytes of `BGRX` color aligned to the
    ///   undistorted depth frame (`[0, 0, 0, 0]` where invalid/unmapped/occluded).
    /// - `bigdepth` (optional, `1920 * 1082 = 2_077_440` `f32`s): when `enable_filter == true`,
    ///   stores the color-aligned depth map (`f32::INFINITY` where unmapped, including the top and
    ///   bottom blank rows); when `enable_filter == false`, validated for length and left untouched.
    /// - `color_depth_map` (optional, `512 * 424` `i32`s): linear color pixel index
    ///   (`cx + cy * 1920`) for each undistorted depth pixel, or `-1` when invalid/out of frame.
    ///
    /// Reuses pre-allocated internal scratch buffers whenever `bigdepth` or `color_depth_map` is
    /// `None`, so this hot-path call performs zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidBufferLength`] if any supplied slice does not match its
    /// required element count.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn apply(
        &mut self,
        rgb_bgrx: &[u8],
        depth: &[f32],
        undistorted: &mut [f32],
        registered_bgrx: &mut [u8],
        enable_filter: bool,
        mut bigdepth: Option<&mut [f32]>,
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

        let map_c_off_slice = color_depth_map.unwrap_or(&mut self.scratch_color_depth_map);
        let using_scratch_filter = enable_filter && bigdepth.is_none();
        let filter_map_slice = if enable_filter {
            if let Some(bd) = bigdepth.take() {
                bd.fill(f32::INFINITY);
                Some(bd)
            } else {
                let (lo, hi) = if self.scratch_filter_dirty_full {
                    self.scratch_filter_dirty_full = false;
                    (0, BIGDEPTH_PIXELS)
                } else {
                    self.scratch_filter_reset_range
                };
                self.scratch_filter_map[lo..hi].fill(f32::INFINITY);
                Some(&mut self.scratch_filter_map[..])
            }
        } else {
            None
        };

        let Ok(rgb_chunks) = <&[[u8; 4]; COLOR_PIXELS]>::try_from(rgb_bgrx.as_chunks::<4>().0)
        else {
            return Err(Freenect2Error::InvalidBufferLength {
                expected: COLOR_FRAME_BYTES,
                actual: rgb_bgrx.len(),
            });
        };
        let Ok(reg_chunks) =
            <&mut [[u8; 4]; DEPTH_PIXELS]>::try_from(registered_bgrx.as_chunks_mut::<4>().0)
        else {
            return Err(Freenect2Error::InvalidBufferLength {
                expected: REGISTERED_FRAME_BYTES,
                actual: registered_bgrx.len(),
            });
        };
        let Ok(depth_arr) = <&[f32; DEPTH_PIXELS]>::try_from(depth) else {
            return Err(Freenect2Error::InvalidBufferLength {
                expected: DEPTH_PIXELS,
                actual: depth.len(),
            });
        };
        let Ok(undist_arr) = <&mut [f32; DEPTH_PIXELS]>::try_from(undistorted) else {
            return Err(Freenect2Error::InvalidBufferLength {
                expected: DEPTH_PIXELS,
                actual: 0,
            });
        };
        let Ok(map_c_off_arr) = <&mut [i32; DEPTH_PIXELS]>::try_from(map_c_off_slice) else {
            return Err(Freenect2Error::InvalidBufferLength {
                expected: DEPTH_PIXELS,
                actual: 0,
            });
        };
        let Ok(dist_u32) = <&[u32; DEPTH_PIXELS]>::try_from(&self.distort_map_u32[..]) else {
            return Err(Freenect2Error::InvalidBufferLength {
                expected: DEPTH_PIXELS,
                actual: self.distort_map_u32.len(),
            });
        };
        let Ok(map_x) = <&[f32; DEPTH_PIXELS]>::try_from(&self.depth_to_color_map_x[..]) else {
            return Err(Freenect2Error::InvalidBufferLength {
                expected: DEPTH_PIXELS,
                actual: self.depth_to_color_map_x.len(),
            });
        };
        let Ok(map_yi) = <&[i32; DEPTH_PIXELS]>::try_from(&self.depth_to_color_map_yi[..]) else {
            return Err(Freenect2Error::InvalidBufferLength {
                expected: DEPTH_PIXELS,
                actual: self.depth_to_color_map_yi.len(),
            });
        };
        let Ok(row_off) = <&[i32; DEPTH_PIXELS]>::try_from(&self.depth_to_color_row_off[..]) else {
            return Err(Freenect2Error::InvalidBufferLength {
                expected: DEPTH_PIXELS,
                actual: self.depth_to_color_row_off.len(),
            });
        };

        let mut filter_map_arr = match filter_map_slice {
            Some(s) => {
                let Ok(arr) = <&mut [f32; BIGDEPTH_PIXELS]>::try_from(s) else {
                    return Err(Freenect2Error::InvalidBufferLength {
                        expected: BIGDEPTH_PIXELS,
                        actual: 0,
                    });
                };
                Some(arr)
            }
            None => None,
        };

        let dirty_full = if enable_filter {
            project_depth_to_color::<true>(
                &self.color,
                dist_u32,
                map_x,
                map_yi,
                row_off,
                depth_arr,
                undist_arr,
                map_c_off_arr,
                filter_map_arr.as_deref_mut(),
            )
        } else {
            project_depth_to_color::<false>(
                &self.color,
                dist_u32,
                map_x,
                map_yi,
                row_off,
                depth_arr,
                undist_arr,
                map_c_off_arr,
                None,
            )
        };
        if using_scratch_filter && dirty_full {
            self.scratch_filter_dirty_full = true;
        }
        write_registered_pixels(
            rgb_chunks,
            undist_arr,
            map_c_off_arr,
            filter_map_arr.as_deref(),
            reg_chunks,
        );
        Ok(())
    }

    /// Reconstruct a 3D point `[x, y, z]` in meters for pixel `(row, col)` of an undistorted
    /// `512x424` depth frame (`Registration::getPointXYZ`).
    ///
    /// Returns `[f32::NAN; 3]` when `depth_val` (`undistorted[row * 512 + col] / 1000.0`) is `NaN`
    /// or `<= 0.001` meters (`<= 1.0` mm, compared in `f64` to match `registration.cpp`).
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Freenect2Error::InvalidBufferLength`] if `undistorted.len() != 512 * 424`.
    /// - [`Freenect2Error::InvalidPixelCoordinate`] if `col >= 512` or `row >= 424`.
    pub fn get_point_xyz(
        &self,
        undistorted: &[f32],
        row: usize,
        col: usize,
    ) -> Result<[f32; 3], Freenect2Error> {
        check_buf_len(DEPTH_PIXELS, undistorted.len())?;
        if col >= DEPTH_WIDTH || row >= DEPTH_HEIGHT {
            return Err(Freenect2Error::InvalidPixelCoordinate {
                x: col,
                y: row,
                width: DEPTH_WIDTH,
                height: DEPTH_HEIGHT,
            });
        }

        let x_recip = 1.0_f32 / self.depth.fx;
        let y_recip = 1.0_f32 / self.depth.fy;
        let depth_val = undistorted[row * DEPTH_WIDTH + col] / 1000.0_f32;
        if depth_val.is_nan() || f64::from(depth_val) <= POINT_XYZ_MIN_DEPTH_M {
            return Ok([f32::NAN, f32::NAN, f32::NAN]);
        }

        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let x = ((col as f64 + 0.5_f64 - f64::from(self.depth.cx))
            * f64::from(x_recip)
            * f64::from(depth_val)) as f32;
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let y = ((row as f64 + 0.5_f64 - f64::from(self.depth.cy))
            * f64::from(y_recip)
            * f64::from(depth_val)) as f32;
        Ok([x, y, depth_val])
    }

    /// Reconstruct a 3D point `[x, y, z]` (meters) and its `BGRX` `[b, g, r, x]` pixel color for
    /// pixel `(row, col)` (`Registration::getPointXYZRGB`).
    ///
    /// Returns `([f32::NAN; 3], [0, 0, 0, 0])` when depth is invalid (`z.is_nan()`).
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Freenect2Error::InvalidBufferLength`] if `undistorted.len() != 512 * 424` or
    ///   `registered_bgrx.len() != 512 * 424 * 4`.
    /// - [`Freenect2Error::InvalidPixelCoordinate`] if `col >= 512` or `row >= 424`.
    pub fn get_point_xyz_rgb(
        &self,
        undistorted: &[f32],
        registered_bgrx: &[u8],
        row: usize,
        col: usize,
    ) -> Result<([f32; 3], [u8; 4]), Freenect2Error> {
        check_buf_len(REGISTERED_FRAME_BYTES, registered_bgrx.len())?;
        let xyz = self.get_point_xyz(undistorted, row, col)?;
        if xyz[2].is_nan() {
            return Ok((xyz, [0, 0, 0, 0]));
        }
        let base = (row * DEPTH_WIDTH + col) * COLOR_BGRX_BYTES_PER_PIXEL;
        let bgrx = [
            registered_bgrx[base],
            registered_bgrx[base + 1],
            registered_bgrx[base + 2],
            registered_bgrx[base + 3],
        ];
        Ok((xyz, bgrx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn sample_ir() -> IrCameraParams {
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

    fn sample_color() -> ColorCameraParams {
        ColorCameraParams {
            fx: 1081.372,
            fy: 1081.372,
            cx: 959.5,
            cy: 539.5,
            shift_d: 863.0,
            shift_m: 52.0,
            mx_x1y0: 0.650,
            my_x0y1: 0.650,
            ..ColorCameraParams::default()
        }
    }

    #[test]
    fn registration_rejects_invalid_params_and_bounds() -> TestResult {
        assert_eq!(
            Registration::new(IrCameraParams::default(), sample_color()),
            Err(Freenect2Error::InvalidIrCameraParams {
                reason: "focal lengths fx and fy must be non-zero"
            })
        );
        assert_eq!(
            Registration::new(
                sample_ir(),
                ColorCameraParams {
                    shift_d: 0.0,
                    ..sample_color()
                }
            ),
            Err(Freenect2Error::InvalidColorCameraParams {
                reason: "shift_d must be non-zero"
            })
        );
        assert_eq!(
            Registration::new(
                sample_ir(),
                ColorCameraParams {
                    mx_x0y0: f32::NAN,
                    ..sample_color()
                }
            ),
            Err(Freenect2Error::InvalidColorCameraParams {
                reason: "all parameters must be finite"
            })
        );

        let mut reg = Registration::new(sample_ir(), sample_color())?;
        assert_eq!(
            reg.apply_point(DEPTH_WIDTH, 0, 1000.0),
            Err(Freenect2Error::InvalidPixelCoordinate {
                x: DEPTH_WIDTH,
                y: 0,
                width: DEPTH_WIDTH,
                height: DEPTH_HEIGHT,
            })
        );

        let rgb = vec![0_u8; COLOR_FRAME_BYTES];
        let depth = vec![1000.0_f32; DEPTH_PIXELS];
        let mut undist = vec![0.0_f32; DEPTH_PIXELS];
        let mut reg_bgrx = vec![0_u8; REGISTERED_FRAME_BYTES];
        let mut bad_bigdepth = vec![0.0_f32; BIGDEPTH_PIXELS - 1];
        assert_eq!(
            reg.apply(
                &rgb,
                &depth,
                &mut undist,
                &mut reg_bgrx,
                false,
                Some(&mut bad_bigdepth),
                None,
            ),
            Err(Freenect2Error::InvalidBufferLength {
                expected: BIGDEPTH_PIXELS,
                actual: BIGDEPTH_PIXELS - 1,
            })
        );

        assert_eq!(
            reg.get_point_xyz(&undist, DEPTH_HEIGHT, 0),
            Err(Freenect2Error::InvalidPixelCoordinate {
                x: 0,
                y: DEPTH_HEIGHT,
                width: DEPTH_WIDTH,
                height: DEPTH_HEIGHT,
            })
        );
        assert_eq!(
            reg.get_point_xyz_rgb(&undist, &reg_bgrx[..REGISTERED_FRAME_BYTES - 1], 0, 0),
            Err(Freenect2Error::InvalidBufferLength {
                expected: REGISTERED_FRAME_BYTES,
                actual: REGISTERED_FRAME_BYTES - 1,
            })
        );
        Ok(())
    }

    #[test]
    fn registration_handles_corner_filter_and_nan_depth_without_panic() -> TestResult {
        let ir = IrCameraParams {
            fx: 365.0,
            fy: 365.0,
            cx: 256.0,
            cy: 212.0,
            ..IrCameraParams::default()
        };
        let color = ColorCameraParams {
            fx: 1000.0,
            fy: 1000.0,
            cx: 0.0,
            cy: 0.0,
            shift_d: 1000.0,
            shift_m: 1.0,
            ..ColorCameraParams::default()
        };
        let mut reg = Registration::new(ir, color)?;
        let mut rgb = vec![0_u8; COLOR_FRAME_BYTES];
        rgb[0..4].copy_from_slice(&[10, 20, 30, 255]);
        let mut depth = vec![f32::NAN; DEPTH_PIXELS];
        depth[0] = 1000.0; // maps to cx=1, cy=0 -> 5x3 window touches row=-1, col=-1
        let mut undist = vec![0.0_f32; DEPTH_PIXELS];
        let mut reg_bgrx = vec![0xFF_u8; REGISTERED_FRAME_BYTES];
        let mut bigdepth = vec![0.0_f32; BIGDEPTH_PIXELS];
        let mut cdm = vec![0_i32; DEPTH_PIXELS];

        reg.apply(
            &rgb,
            &depth,
            &mut undist,
            &mut reg_bgrx,
            true,
            Some(&mut bigdepth),
            Some(&mut cdm),
        )?;

        assert_eq!(cdm[0], 0);
        assert_eq!(&reg_bgrx[0..4], &[10, 20, 30, 255]);
        assert_eq!(cdm[1], -1);
        assert_eq!(&reg_bgrx[4..8], &[0, 0, 0, 0]);
        assert!(undist[1].is_nan());
        let (xyz, bgrx) = reg.get_point_xyz_rgb(&undist, &reg_bgrx, 0, 1)?;
        assert!(xyz[0].is_nan() && xyz[1].is_nan() && xyz[2].is_nan());
        assert_eq!(bgrx, [0, 0, 0, 0]);
        assert_eq!(reg.ir_params(), &ir);
        assert_eq!(reg.color_params(), &color);
        assert_eq!(reg.distort_map().len(), DEPTH_PIXELS);
        assert_eq!(reg.depth_to_color_map_x().len(), DEPTH_PIXELS);
        assert_eq!(reg.depth_to_color_map_y().len(), DEPTH_PIXELS);
        assert_eq!(reg.depth_to_color_map_yi().len(), DEPTH_PIXELS);
        Ok(())
    }

    #[test]
    fn registration_scratch_reset_and_occlusion_tolerance_exact() -> TestResult {
        let mut reg = Registration::new(sample_ir(), sample_color())?;
        let mut rgb = vec![0_u8; COLOR_FRAME_BYTES];
        for (idx, px) in rgb.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            px[0] = u8::try_from(idx & 0xFF)?;
            px[1] = u8::try_from((idx >> 8) & 0xFF)?;
            px[2] = u8::try_from((idx >> 4) & 0xFF)?;
            px[3] = 255;
        }

        // Frame 1: close foreground depth (500 mm) with `bigdepth = None` (uses internal scratch).
        let depth_near = vec![500.0_f32; DEPTH_PIXELS];
        let mut undist = vec![0.0_f32; DEPTH_PIXELS];
        let mut reg_near = vec![0_u8; REGISTERED_FRAME_BYTES];
        reg.apply(
            &rgb,
            &depth_near,
            &mut undist,
            &mut reg_near,
            true,
            None,
            None,
        )?;

        // Frame 2: farther depth (3000 mm) with `bigdepth = None` must match fresh `bigdepth = Some`.
        // If `scratch_filter_reset_range` missed any row, stale 500 mm values would falsely occlude.
        let mut depth_far = vec![3000.0_f32; DEPTH_PIXELS];
        depth_far[100 * DEPTH_WIDTH + 200] = f32::INFINITY;
        depth_far[100 * DEPTH_WIDTH + 201] = -10.0;
        depth_far[100 * DEPTH_WIDTH + 202] = 0.0;
        depth_far[100 * DEPTH_WIDTH + 203] = f32::NAN;

        let mut undist_scratch = vec![0.0_f32; DEPTH_PIXELS];
        let mut reg_scratch = vec![0_u8; REGISTERED_FRAME_BYTES];
        reg.apply(
            &rgb,
            &depth_far,
            &mut undist_scratch,
            &mut reg_scratch,
            true,
            None,
            None,
        )?;

        let mut undist_explicit = vec![0.0_f32; DEPTH_PIXELS];
        let mut reg_explicit = vec![0_u8; REGISTERED_FRAME_BYTES];
        let mut bigdepth = vec![0.0_f32; BIGDEPTH_PIXELS];
        reg.apply(
            &rgb,
            &depth_far,
            &mut undist_explicit,
            &mut reg_explicit,
            true,
            Some(&mut bigdepth),
            None,
        )?;
        assert_eq!(reg_scratch, reg_explicit);
        assert!(reg_scratch.iter().any(|&b| b != 0));

        // Verify unfiltered path matches direct lookup and leaves optional `bigdepth` untouched.
        let mut sentinel_bd = vec![42.0_f32; BIGDEPTH_PIXELS];
        let mut reg_unfilt = vec![0_u8; REGISTERED_FRAME_BYTES];
        let mut cdm = vec![0_i32; DEPTH_PIXELS];
        reg.apply(
            &rgb,
            &depth_far,
            &mut undist_explicit,
            &mut reg_unfilt,
            false,
            Some(&mut sentinel_bd),
            Some(&mut cdm),
        )?;
        assert!(
            sentinel_bd
                .iter()
                .all(|&v| v.to_bits() == 42.0_f32.to_bits())
        );
        for (i, &c_off) in cdm.iter().enumerate() {
            let dst = &reg_unfilt[i * 4..(i + 1) * 4];
            if let Ok(u) = usize::try_from(c_off) {
                assert_eq!(dst, &rgb[u * 4..(u + 1) * 4]);
            } else {
                assert_eq!(dst, &[0, 0, 0, 0]);
            }
        }
        Ok(())
    }

    fn assert_wraparound_resets_scratch(
        rgb: &[u8],
        color: ColorCameraParams,
        expect_past_hi: bool,
    ) -> TestResult {
        let mut reg = Registration::new(sample_ir(), color)?;
        let (lo, hi) = reg.scratch_filter_reset_range;
        assert!(lo > 0 && hi < BIGDEPTH_PIXELS);

        let depth_wrap_1 = vec![0.075_f32; DEPTH_PIXELS];
        let mut undist = vec![0.0_f32; DEPTH_PIXELS];
        let mut reg_out = vec![0_u8; REGISTERED_FRAME_BYTES];
        reg.apply(
            rgb,
            &depth_wrap_1,
            &mut undist,
            &mut reg_out,
            true,
            None,
            None,
        )?;
        assert!(reg.scratch_filter_dirty_full);
        if expect_past_hi {
            assert!(reg.scratch_filter_map[hi..].iter().any(|v| v.is_finite()));
        } else {
            assert!(reg.scratch_filter_map[..lo].iter().any(|v| v.is_finite()));
        }

        // An intervening `bigdepth = Some(...)` call must NOT clear `scratch_filter_dirty_full`.
        let depth_mid = vec![1500.0_f32; DEPTH_PIXELS];
        let mut bd_mid = vec![0.0_f32; BIGDEPTH_PIXELS];
        reg.apply(
            rgb,
            &depth_mid,
            &mut undist,
            &mut reg_out,
            true,
            Some(&mut bd_mid),
            None,
        )?;
        assert!(reg.scratch_filter_dirty_full);

        // Frame 2: larger wrapping depth (`0.080`) with `bigdepth = None` must match `bigdepth = Some`
        // byte-for-byte (no stale `0.075` occlusion left outside `[lo..hi]`).
        let depth_wrap_2 = vec![0.080_f32; DEPTH_PIXELS];
        let mut undist_scratch = vec![0.0_f32; DEPTH_PIXELS];
        let mut reg_scratch = vec![0_u8; REGISTERED_FRAME_BYTES];
        reg.apply(
            rgb,
            &depth_wrap_2,
            &mut undist_scratch,
            &mut reg_scratch,
            true,
            None,
            None,
        )?;

        let mut undist_explicit = vec![0.0_f32; DEPTH_PIXELS];
        let mut reg_explicit = vec![0_u8; REGISTERED_FRAME_BYTES];
        let mut bd_explicit = vec![0.0_f32; BIGDEPTH_PIXELS];
        reg.apply(
            rgb,
            &depth_wrap_2,
            &mut undist_explicit,
            &mut reg_explicit,
            true,
            Some(&mut bd_explicit),
            None,
        )?;
        assert_eq!(reg_scratch, reg_explicit);
        assert!(reg_scratch.iter().any(|&b| b != 0));

        // Frame 3: normal depth resets full scratch once more and clears `scratch_filter_dirty_full`.
        reg.apply(
            rgb,
            &depth_mid,
            &mut undist_scratch,
            &mut reg_scratch,
            true,
            None,
            None,
        )?;
        assert!(!reg.scratch_filter_dirty_full);
        assert!(reg.scratch_filter_map[..lo].iter().all(|v| v.is_infinite()));
        assert!(reg.scratch_filter_map[hi..].iter().all(|v| v.is_infinite()));
        Ok(())
    }

    #[test]
    fn registration_cx_wraparound_resets_full_scratch_and_matches_bigdepth() -> TestResult {
        let mut rgb = vec![0_u8; COLOR_FRAME_BYTES];
        for (idx, px) in rgb.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            px[0] = u8::try_from((idx.wrapping_mul(3) + 17) & 0xFF)?;
            px[1] = u8::try_from(((idx >> 6) + 41) & 0xFF)?;
            px[2] = u8::try_from(((idx >> 12) + 89) & 0xFF)?;
            px[3] = 255;
        }

        // Narrower vertical projection (`my_x0y1 = 0.25`) leaves both `[0..lo)` and
        // `[hi..BIGDEPTH_PIXELS)` strictly outside `scratch_filter_reset_range`.
        let mut narrow_color = sample_color();
        narrow_color.my_x0y1 = 0.25;
        assert_wraparound_resets_scratch(&rgb, narrow_color, true)?;

        let mut neg_color = narrow_color;
        neg_color.shift_m = -neg_color.shift_m;
        assert_wraparound_resets_scratch(&rgb, neg_color, false)?;
        Ok(())
    }

    #[test]
    fn registration_subnormal_occlusion_guard_is_exact() -> TestResult {
        // Exhaustively verify fast guard equivalence across subnormals and `+Inf`.
        for z_bits in 1_u32..=1024 {
            let z = f32::from_bits(z_bits);
            for min_bits in 1_u32..=z_bits {
                let min_z = f32::from_bits(min_bits);
                let diff = z - min_z;
                let exact = diff / z > FILTER_TOLERANCE;
                let guarded = if diff < FILTER_TOLERANCE_SAFE_LO * z {
                    false
                } else {
                    diff / z > FILTER_TOLERANCE
                };
                assert_eq!(
                    guarded, exact,
                    "mismatch for z_bits={z_bits}, min_bits={min_bits}"
                );
            }
        }
        for min_z in [f32::from_bits(1), 1.0_f32, f32::INFINITY] {
            let z = f32::INFINITY;
            let diff = z - min_z;
            let exact = diff / z > FILTER_TOLERANCE;
            let guarded = if diff < FILTER_TOLERANCE_SAFE_LO * z {
                false
            } else {
                diff / z > FILTER_TOLERANCE
            };
            assert_eq!(guarded, exact);
        }

        // End-to-end check through `apply` with `shift_m = 0.0` and `mx_x1y0 = 0.25` (so adjacent
        // depth columns land 1 color pixel apart, inside the 5x3 occlusion filter window):
        // `z = from_bits(51)` next to `min_z = from_bits(50)` has `diff / z = 1/51 > 0.01`,
        // so the `51` pixel must be occluded (`[0, 0, 0, 0]`).
        let mut color = sample_color();
        color.shift_m = 0.0;
        color.mx_x1y0 = 0.25;
        let mut reg = Registration::new(sample_ir(), color)?;
        let rgb = vec![0xAB_u8; COLOR_FRAME_BYTES];

        let z50 = f32::from_bits(50);
        let z51 = f32::from_bits(51);
        let mut depth = vec![0.0_f32; DEPTH_PIXELS];
        let center_y = DEPTH_HEIGHT / 2;
        let center_x = DEPTH_WIDTH / 2;
        let p0 = center_y * DEPTH_WIDTH + center_x;
        let p1 = p0 + 1;
        let d0 = usize::try_from(reg.distort_map()[p0])?;
        let d1 = usize::try_from(reg.distort_map()[p1])?;
        depth[d0] = z50;
        depth[d1] = z51;

        let mut undist = vec![0.0_f32; DEPTH_PIXELS];
        let mut reg_out = vec![0_u8; REGISTERED_FRAME_BYTES];
        let mut cdm = vec![-1_i32; DEPTH_PIXELS];
        reg.apply(
            &rgb,
            &depth,
            &mut undist,
            &mut reg_out,
            true,
            None,
            Some(&mut cdm),
        )?;

        assert!(cdm[p0] >= 0 && cdm[p1] >= 0);
        assert_eq!(&reg_out[p0 * 4..(p0 + 1) * 4], &[0xAB, 0xAB, 0xAB, 0xAB]);
        assert_eq!(&reg_out[p1 * 4..(p1 + 1) * 4], &[0, 0, 0, 0]);
        Ok(())
    }
}
