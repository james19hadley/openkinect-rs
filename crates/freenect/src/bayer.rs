#![forbid(unsafe_code)]

//! Zero-allocation GRBG Bayer-to-RGB24 demosaicing matching `libfreenect`.

use crate::error::FreenectError;

#[inline]
const fn avg_u8(a: u8, b: u8) -> u8 {
    // Exact floor `(a + b) >> 1`. Widening via `u16` lets LLVM lower contiguous loops directly
    // to SSE2 `!pavgb(!a, !b)` (3 vector instructions per 16 pixels).
    #[allow(clippy::cast_possible_truncation, clippy::manual_midpoint)]
    {
        ((a as u16 + b as u16) >> 1) as u8
    }
}

const TILE_PIXELS: usize = 256;

/// Pack 16 interior pixels (8 `(even, odd)` pairs) into 48 RGB24 bytes from L1-resident tile
/// buffers (`v`, `cur`, `h_cur`, `h_v`, `g_avg`).
#[inline]
fn pack_rgb_16px<const ODD_Y: bool>(
    cur: &[u8; 18],
    v: &[u8; 18],
    h_cur: &[u8; 16],
    h_v: &[u8; 16],
    g_avg: &[u8; 16],
    dst: &mut [u8; 48],
) {
    let mut r_e = [0_u8; 8];
    let mut g_e = [0_u8; 8];
    let mut b_e = [0_u8; 8];
    let mut r_o = [0_u8; 8];
    let mut g_o = [0_u8; 8];
    let mut b_o = [0_u8; 8];

    if ODD_Y {
        for k in 0..8 {
            let b = 2 * k;
            r_e[k] = h_v[b];
            g_e[k] = g_avg[b];
            b_e[k] = cur[b + 1];
            r_o[k] = v[b + 2];
            g_o[k] = cur[b + 2];
            b_o[k] = h_cur[b + 1];
        }
    } else {
        for k in 0..8 {
            let b = 2 * k;
            r_e[k] = h_cur[b];
            g_e[k] = cur[b + 1];
            b_e[k] = v[b + 1];
            r_o[k] = cur[b + 2];
            g_o[k] = g_avg[b + 1];
            b_o[k] = h_v[b + 1];
        }
    }

    for (k, out) in dst.as_chunks_mut::<6>().0.iter_mut().enumerate() {
        out[0] = r_e[k];
        out[1] = g_e[k];
        out[2] = b_e[k];
        out[3] = r_o[k];
        out[4] = g_o[k];
        out[5] = b_o[k];
    }
}

/// Fixed-256-pixel fast path so LLVM eliminates stack zero-initialization, vector epilogues, and
/// slice length checks across the bulk of `640`-wide and `1280`-wide rows.
#[inline]
fn demosaic_tile_256<const ODD_Y: bool>(
    prev: &[u8; TILE_PIXELS + 2],
    cur: &[u8; TILE_PIXELS + 2],
    next: &[u8; TILE_PIXELS + 2],
    dst: &mut [u8; TILE_PIXELS * 3],
) {
    let mut v = [0_u8; TILE_PIXELS + 2];
    for i in 0..TILE_PIXELS + 2 {
        v[i] = avg_u8(prev[i], next[i]);
    }

    let mut h_cur = [0_u8; TILE_PIXELS];
    for i in 0..TILE_PIXELS {
        h_cur[i] = avg_u8(cur[i], cur[i + 2]);
    }

    let mut h_v = [0_u8; TILE_PIXELS];
    for i in 0..TILE_PIXELS {
        h_v[i] = avg_u8(v[i], v[i + 2]);
    }

    let mut g_avg = [0_u8; TILE_PIXELS];
    for i in 0..TILE_PIXELS {
        g_avg[i] = avg_u8(h_cur[i], v[i + 1]);
    }

    let cur_h_chunks = h_cur.as_chunks::<16>().0;
    let vert_h_chunks = h_v.as_chunks::<16>().0;
    let g_chunks = g_avg.as_chunks::<16>().0;
    let dst_chunks = dst.as_chunks_mut::<48>().0;
    for i in 0..TILE_PIXELS / 16 {
        let off = i * 16;
        if let (Ok(cur18), Ok(v18)) = (
            <&[u8; 18]>::try_from(&cur[off..off + 18]),
            <&[u8; 18]>::try_from(&v[off..off + 18]),
        ) {
            pack_rgb_16px::<ODD_Y>(
                cur18,
                v18,
                &cur_h_chunks[i],
                &vert_h_chunks[i],
                &g_chunks[i],
                &mut dst_chunks[i],
            );
        }
    }
}

/// Demosaic `len` interior pixels (`len` must be a non-zero multiple of 16, `<= TILE_PIXELS`)
/// starting at an even column `x >= 2`, computing all four neighbor averages in contiguous
/// 16-byte SSE2 vector loops over L1-resident stack buffers before packing RGB24.
#[inline]
fn demosaic_tile<const ODD_Y: bool>(
    prev: &[u8],
    cur: &[u8],
    next: &[u8],
    dst: &mut [u8],
    len: usize,
) {
    let mut v = [0_u8; TILE_PIXELS + 2];
    let mut h_cur = [0_u8; TILE_PIXELS];
    let mut h_v = [0_u8; TILE_PIXELS];
    let mut g_avg = [0_u8; TILE_PIXELS];

    let v_slice = &mut v[..len + 2];
    let prev_s = &prev[..len + 2];
    let next_s = &next[..len + 2];
    for ((dst_v, &p), &n) in v_slice.iter_mut().zip(prev_s.iter()).zip(next_s.iter()) {
        *dst_v = avg_u8(p, n);
    }

    let cur_l = &cur[..len];
    let cur_r = &cur[2..len + 2];
    for ((dst_h, &cl), &cr) in h_cur[..len].iter_mut().zip(cur_l.iter()).zip(cur_r.iter()) {
        *dst_h = avg_u8(cl, cr);
    }

    let v_l = &v_slice[..len];
    let v_r = &v_slice[2..len + 2];
    for ((dst_hv, &vl), &vr) in h_v[..len].iter_mut().zip(v_l.iter()).zip(v_r.iter()) {
        *dst_hv = avg_u8(vl, vr);
    }

    let v_m = &v_slice[1..=len];
    for ((dst_g, &hc), &vm) in g_avg[..len]
        .iter_mut()
        .zip(h_cur[..len].iter())
        .zip(v_m.iter())
    {
        *dst_g = avg_u8(hc, vm);
    }

    let n16 = len / 16;
    let cur_h_chunks = h_cur[..len].as_chunks::<16>().0;
    let vert_h_chunks = h_v[..len].as_chunks::<16>().0;
    let g_chunks = g_avg[..len].as_chunks::<16>().0;
    let dst_chunks = dst[..n16 * 48].as_chunks_mut::<48>().0;
    for i in 0..n16 {
        let off = i * 16;
        if let (Ok(cur18), Ok(v18)) = (
            <&[u8; 18]>::try_from(&cur[off..off + 18]),
            <&[u8; 18]>::try_from(&v_slice[off..off + 18]),
        ) {
            pack_rgb_16px::<ODD_Y>(
                cur18,
                v18,
                &cur_h_chunks[i],
                &vert_h_chunks[i],
                &g_chunks[i],
                &mut dst_chunks[i],
            );
        }
    }
}

#[inline]
fn demosaic_bayer_row<const ODD_Y: bool>(
    prev_row: &[u8],
    cur_row: &[u8],
    next_row: &[u8],
    dst_row: &mut [u8],
) {
    let width = cur_row.len();

    // Left border column `x = 0` mirrors `cur[1]` and `v_avg(1)`.
    write_bayer_pixel(
        &mut dst_row[..3],
        ODD_Y,
        true,
        cur_row[1],
        cur_row[0],
        avg_u8(prev_row[0], next_row[0]),
        avg_u8(prev_row[1], next_row[1]),
    );

    let mut x = 1_usize;
    if width >= 3 {
        let v0 = avg_u8(prev_row[0], next_row[0]);
        let v1 = avg_u8(prev_row[1], next_row[1]);
        let v2 = avg_u8(prev_row[2], next_row[2]);
        write_bayer_pixel(
            &mut dst_row[3..6],
            ODD_Y,
            false,
            avg_u8(cur_row[0], cur_row[2]),
            cur_row[1],
            v1,
            avg_u8(v0, v2),
        );
        x = 2;
    }

    let safe_limit = (width - 1) & !1;
    while x + TILE_PIXELS <= safe_limit {
        if let (Ok(p), Ok(c), Ok(n), Ok(d)) = (
            <&[u8; TILE_PIXELS + 2]>::try_from(&prev_row[(x - 1)..=(x + TILE_PIXELS)]),
            <&[u8; TILE_PIXELS + 2]>::try_from(&cur_row[(x - 1)..=(x + TILE_PIXELS)]),
            <&[u8; TILE_PIXELS + 2]>::try_from(&next_row[(x - 1)..=(x + TILE_PIXELS)]),
            <&mut [u8; TILE_PIXELS * 3]>::try_from(&mut dst_row[x * 3..(x + TILE_PIXELS) * 3]),
        ) {
            demosaic_tile_256::<ODD_Y>(p, c, n, d);
        }
        x += TILE_PIXELS;
    }
    if x + 16 <= safe_limit {
        let len = (safe_limit - x) & !15;
        demosaic_tile::<ODD_Y>(
            &prev_row[(x - 1)..=(x + len)],
            &cur_row[(x - 1)..=(x + len)],
            &next_row[(x - 1)..=(x + len)],
            &mut dst_row[x * 3..(x + len) * 3],
            len,
        );
        x += len;
    }

    while x < width - 1 {
        let v_prev = avg_u8(prev_row[x - 1], next_row[x - 1]);
        let v_mid = avg_u8(prev_row[x], next_row[x]);
        let v_next = avg_u8(prev_row[x + 1], next_row[x + 1]);
        write_bayer_pixel(
            &mut dst_row[x * 3..(x + 1) * 3],
            ODD_Y,
            (x & 1) == 0,
            avg_u8(cur_row[x - 1], cur_row[x + 1]),
            cur_row[x],
            v_mid,
            avg_u8(v_prev, v_next),
        );
        x += 1;
    }

    // Right column boundary: mirror second-last column.
    let last = width - 1;
    write_bayer_pixel(
        &mut dst_row[last * 3..width * 3],
        ODD_Y,
        (last & 1) == 0,
        cur_row[last - 1],
        cur_row[last],
        avg_u8(prev_row[last], next_row[last]),
        avg_u8(prev_row[last - 1], next_row[last - 1]),
    );
}

#[inline]
fn write_bayer_pixel(
    out: &mut [u8],
    y_odd: bool,
    x_even: bool,
    h_sum: u8,
    h_mid: u8,
    v_mid: u8,
    v_avg: u8,
) {
    let g_avg = avg_u8(h_sum, v_mid);
    match (y_odd, x_even) {
        (false, true) => {
            out[0] = h_sum;
            out[1] = h_mid;
            out[2] = v_mid;
        }
        (false, false) => {
            out[0] = h_mid;
            out[1] = g_avg;
            out[2] = v_avg;
        }
        (true, true) => {
            out[0] = v_avg;
            out[1] = g_avg;
            out[2] = h_mid;
        }
        (true, false) => {
            out[0] = v_mid;
            out[1] = h_mid;
            out[2] = h_sum;
        }
    }
}

/// Convert a GRBG raw Bayer frame (`width * height` bytes) into RGB24 (`width * height * 3` bytes).
///
/// Mirrors `convert_bayer_to_rgb` in `reference/libfreenect/src/cameras.c` bit-for-bit, using the
/// exact horizontal/vertical shift-buffer integer averaging and mirrored 1-pixel borders.
/// Performs zero heap allocations.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), freenect::FreenectError> {
/// use freenect::bayer::bayer_grbg_to_rgb24;
///
/// let src = [0x80_u8; 4 * 3];
/// let mut dst = [0_u8; 4 * 3 * 3];
/// bayer_grbg_to_rgb24(&src, &mut dst, 4, 3)?;
/// assert!(dst.iter().all(|&b| b == 0x80));
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`FreenectError::InvalidDimensions`] if `width < 2` or `height < 3`, or
/// [`FreenectError::InvalidBufferLength`] if `src` or `dst` is smaller than required.
pub fn bayer_grbg_to_rgb24(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
) -> Result<(), FreenectError> {
    if width < 2 || height < 3 {
        return Err(FreenectError::InvalidDimensions {
            width,
            height,
            reason: "Bayer GRBG demosaicing requires width >= 2 and height >= 3",
        });
    }

    let Some(expected_src) = width.checked_mul(height) else {
        return Err(FreenectError::InvalidDimensions {
            width,
            height,
            reason: "Bayer image dimensions overflow usize",
        });
    };
    if src.len() < expected_src {
        return Err(FreenectError::InvalidBufferLength {
            expected: expected_src,
            actual: src.len(),
        });
    }

    let Some(expected_dst) = expected_src.checked_mul(3) else {
        return Err(FreenectError::InvalidDimensions {
            width,
            height,
            reason: "Bayer RGB24 byte count overflows usize",
        });
    };
    if dst.len() < expected_dst {
        return Err(FreenectError::InvalidBufferLength {
            expected: expected_dst,
            actual: dst.len(),
        });
    }

    let src = &src[..expected_src];
    let dst = &mut dst[..expected_dst];
    let row_rgb = width * 3;

    // Row 0 mirrors row 1 above and below (`y = 0`, even).
    let r1 = &src[width..2 * width];
    demosaic_bayer_row::<false>(r1, &src[..width], r1, &mut dst[..row_rgb]);

    // Interior rows `1..height - 1` processed in odd/even pairs to eliminate row-parity branches.
    let mut y = 1_usize;
    let last_row = height - 1;
    while y + 1 < last_row {
        demosaic_bayer_row::<true>(
            &src[(y - 1) * width..y * width],
            &src[y * width..(y + 1) * width],
            &src[(y + 1) * width..(y + 2) * width],
            &mut dst[y * row_rgb..(y + 1) * row_rgb],
        );
        let y2 = y + 1;
        demosaic_bayer_row::<false>(
            &src[(y2 - 1) * width..y2 * width],
            &src[y2 * width..(y2 + 1) * width],
            &src[(y2 + 1) * width..(y2 + 2) * width],
            &mut dst[y2 * row_rgb..(y2 + 1) * row_rgb],
        );
        y += 2;
    }
    if y < last_row {
        // `y` is always odd here because `y` started at 1 and advanced by 2.
        demosaic_bayer_row::<true>(
            &src[(y - 1) * width..y * width],
            &src[y * width..(y + 1) * width],
            &src[(y + 1) * width..(y + 2) * width],
            &mut dst[y * row_rgb..(y + 1) * row_rgb],
        );
    }

    // Last row mirrors `height - 2` above and below.
    let r_prev = &src[(height - 2) * width..last_row * width];
    let cur_last = &src[last_row * width..expected_src];
    let dst_last = &mut dst[last_row * row_rgb..expected_dst];
    if (last_row & 1) != 0 {
        demosaic_bayer_row::<true>(r_prev, cur_last, r_prev, dst_last);
    } else {
        demosaic_bayer_row::<false>(r_prev, cur_last, r_prev, dst_last);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_gray_pattern_preserves_constant_value() -> Result<(), FreenectError> {
        let src = vec![0x80_u8; 8 * 8];
        let mut dst = vec![0_u8; 8 * 8 * 3];
        bayer_grbg_to_rgb24(&src, &mut dst, 8, 8)?;
        assert!(dst.iter().all(|&b| b == 0x80));
        Ok(())
    }

    #[test]
    fn rejects_too_small_dimensions_and_buffers() {
        assert!(matches!(
            bayer_grbg_to_rgb24(&[0; 4], &mut [0; 12], 2, 2),
            Err(FreenectError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            bayer_grbg_to_rgb24(&[0; 11], &mut [0; 36], 4, 3),
            Err(FreenectError::InvalidBufferLength {
                expected: 12,
                actual: 11
            })
        ));
    }

    #[test]
    #[allow(clippy::cast_possible_truncation)]
    fn chunk16_fast_path_matches_scalar_oracle_for_varied_dimensions() -> Result<(), FreenectError>
    {
        let widths = (2_usize..=80).chain([127, 128, 129, 639, 640, 1280]);
        let mut dims = Vec::new();
        for w in widths {
            dims.push((w, 3_usize));
            dims.push((w, 4_usize));
            if w % 7 == 0 || w >= 127 {
                dims.push((w, 5_usize));
            }
        }
        for (pattern, &(w, h)) in dims.iter().enumerate().map(|(i, d)| (i % 3, d)) {
            let mut src = vec![0_u8; w * h];
            for (i, b) in src.iter_mut().enumerate() {
                *b = match pattern {
                    0 => ((i * 97 + 43) & 0xFF) as u8,
                    1 => 0xFF - ((i * 31) & 0x0F) as u8,
                    _ => ((i.wrapping_mul(2_654_435_761) >> 13) & 0xFF) as u8,
                };
            }
            let mut actual = vec![0_u8; w * h * 3];
            bayer_grbg_to_rgb24(&src, &mut actual, w, h)?;

            let mut expected = vec![0_u8; w * h * 3];
            for y in 0..h {
                let prev = if y == 0 {
                    &src[w..2 * w]
                } else {
                    &src[(y - 1) * w..y * w]
                };
                let cur = &src[y * w..(y + 1) * w];
                let next = if y + 1 == h {
                    &src[(h - 2) * w..(h - 1) * w]
                } else {
                    &src[(y + 1) * w..(y + 2) * w]
                };
                let y_odd = (y & 1) != 0;
                for x in 0..w {
                    let (xm, xp) = if x == 0 {
                        (1, 1)
                    } else if x + 1 == w {
                        (w - 2, w - 2)
                    } else {
                        (x - 1, x + 1)
                    };
                    let v_prev = avg_u8(prev[xm], next[xm]);
                    let v_mid = avg_u8(prev[x], next[x]);
                    let v_next = avg_u8(prev[xp], next[xp]);
                    let off = (y * w + x) * 3;
                    write_bayer_pixel(
                        &mut expected[off..off + 3],
                        y_odd,
                        (x & 1) == 0,
                        avg_u8(cur[xm], cur[xp]),
                        cur[x],
                        v_mid,
                        avg_u8(v_prev, v_next),
                    );
                }
            }
            assert_eq!(actual, expected, "Bayer mismatch on {w}x{h}");
        }
        Ok(())
    }
}
