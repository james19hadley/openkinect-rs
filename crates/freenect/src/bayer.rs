#![forbid(unsafe_code)]

//! Zero-allocation GRBG Bayer-to-RGB24 demosaicing matching `libfreenect`.

use crate::error::FreenectError;

#[inline]
const fn avg_u8(a: u8, b: u8) -> u8 {
    // Exact floor `(a + b) >> 1`.
    #[allow(clippy::cast_possible_truncation, clippy::manual_midpoint)]
    {
        ((a as u16 + b as u16) >> 1) as u8
    }
}

/// Exact ceil `(a + b + 1) >> 1` over `u8`, mapping directly to SSE2 `pavgb` / AVX2 `vpavgb` /
/// NEON `vrhadd`. Paired with `!` (`!avg_ceil_u8(!a, !b) == floor((a + b) / 2)`), double
/// inversions cancel across chained vertical/horizontal averages while staying bit-exact.
#[inline]
const fn avg_ceil_u8(a: u8, b: u8) -> u8 {
    #[allow(clippy::cast_possible_truncation)]
    {
        ((a as u16 + b as u16 + 1) >> 1) as u8
    }
}

/// Demosaic 16 interior pixels (8 `(even, odd)` pairs) directly in SSE2/AVX2/NEON vector
/// registers with zero stack tile buffers, zero `memset` calls, and compact L1i footprint.
///
/// Unpacks each 16-byte input window as 8 `u16` pairs (`lo = even`, `hi = odd`), matching
/// `uyvy_chunk16_to_rgb24`'s proven 8-lane vector pattern so LLVM emits `movdqu`, `pavgb`/`pavgw`
/// averages via `!ceil(!a, !b)`, and vectorized `3× movdqu` RGB24 stores with zero stack spills.
#[inline]
#[allow(clippy::cast_possible_truncation)]
fn demosaic_chunk16<const ODD_Y: bool>(
    prev0: &[u8; 16],
    prev2: &[u8; 16],
    cur0: &[u8; 16],
    cur2: &[u8; 16],
    next0: &[u8; 16],
    next2: &[u8; 16],
    dst: &mut [u8; 48],
) {
    let mut p0 = [0_u16; 8];
    let mut p2 = [0_u16; 8];
    let mut n0 = [0_u16; 8];
    let mut n2 = [0_u16; 8];
    let mut c0 = [0_u16; 8];
    let mut c2 = [0_u16; 8];
    for k in 0..8 {
        let j = 2 * k;
        p0[k] = u16::from_le_bytes([prev0[j], prev0[j + 1]]);
        p2[k] = u16::from_le_bytes([prev2[j], prev2[j + 1]]);
        n0[k] = u16::from_le_bytes([next0[j], next0[j + 1]]);
        n2[k] = u16::from_le_bytes([next2[j], next2[j + 1]]);
        c0[k] = u16::from_le_bytes([cur0[j], cur0[j + 1]]);
        c2[k] = u16::from_le_bytes([cur2[j], cur2[j + 1]]);
    }

    let mut r_e = [0_u8; 8];
    let mut g_e = [0_u8; 8];
    let mut b_e = [0_u8; 8];
    let mut r_o = [0_u8; 8];
    let mut g_o = [0_u8; 8];
    let mut b_o = [0_u8; 8];

    if ODD_Y {
        for k in 0..8 {
            let p0e = (p0[k] & 0xFF) as u8;
            let p0o = (p0[k] >> 8) as u8;
            let p2e = (p2[k] & 0xFF) as u8;
            let n0e = (n0[k] & 0xFF) as u8;
            let n0o = (n0[k] >> 8) as u8;
            let n2e = (n2[k] & 0xFF) as u8;
            let c0e = (c0[k] & 0xFF) as u8;
            let c0o = (c0[k] >> 8) as u8;
            let c2e = (c2[k] & 0xFF) as u8;
            let c2o = (c2[k] >> 8) as u8;

            let v_even_l = avg_ceil_u8(!p0e, !n0e);
            let v_even_r = avg_ceil_u8(!p2e, !n2e);
            let v_odd_l = avg_ceil_u8(!p0o, !n0o);
            let h_even = avg_ceil_u8(!c0e, !c2e);
            let h_odd = avg_ceil_u8(!c0o, !c2o);

            r_e[k] = !avg_ceil_u8(v_even_l, v_even_r);
            g_e[k] = !avg_ceil_u8(h_even, v_odd_l);
            b_e[k] = c0o;
            r_o[k] = !v_even_r;
            g_o[k] = c2e;
            b_o[k] = !h_odd;
        }
    } else {
        for k in 0..8 {
            let p0o = (p0[k] >> 8) as u8;
            let p2e = (p2[k] & 0xFF) as u8;
            let p2o = (p2[k] >> 8) as u8;
            let n0o = (n0[k] >> 8) as u8;
            let n2e = (n2[k] & 0xFF) as u8;
            let n2o = (n2[k] >> 8) as u8;
            let c0e = (c0[k] & 0xFF) as u8;
            let c0o = (c0[k] >> 8) as u8;
            let c2e = (c2[k] & 0xFF) as u8;
            let c2o = (c2[k] >> 8) as u8;

            let v_odd_l = avg_ceil_u8(!p0o, !n0o);
            let v_odd_r = avg_ceil_u8(!p2o, !n2o);
            let v_even_r = avg_ceil_u8(!p2e, !n2e);
            let h_even = avg_ceil_u8(!c0e, !c2e);
            let h_odd = avg_ceil_u8(!c0o, !c2o);

            r_e[k] = !h_even;
            g_e[k] = c0o;
            b_e[k] = !v_odd_l;
            r_o[k] = c2e;
            g_o[k] = !avg_ceil_u8(h_odd, v_even_r);
            b_o[k] = !avg_ceil_u8(v_odd_l, v_odd_r);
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

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn demosaic_interior_16<const ODD_Y: bool>(
    prev0: &[[u8; 16]],
    prev2: &[[u8; 16]],
    cur0: &[[u8; 16]],
    cur2: &[[u8; 16]],
    next0: &[[u8; 16]],
    next2: &[[u8; 16]],
    dst: &mut [[u8; 48]],
) {
    let n = dst
        .len()
        .min(prev0.len())
        .min(prev2.len())
        .min(cur0.len())
        .min(cur2.len())
        .min(next0.len())
        .min(next2.len());
    for i in 0..n {
        demosaic_chunk16::<ODD_Y>(
            &prev0[i],
            &prev2[i],
            &cur0[i],
            &cur2[i],
            &next0[i],
            &next2[i],
            &mut dst[i],
        );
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
    if prev_row.len() < width || next_row.len() < width || dst_row.len() < width * 3 {
        return;
    }
    let prev_row = &prev_row[..width];
    let next_row = &next_row[..width];
    let dst_row = &mut dst_row[..width * 3];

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
    let bulk_chunks = safe_limit.saturating_sub(x) / 16;
    if bulk_chunks > 0 {
        let bulk_px = bulk_chunks * 16;
        let p0 = prev_row[x - 1..x - 1 + bulk_px].as_chunks::<16>().0;
        let p2 = prev_row[x + 1..x + 1 + bulk_px].as_chunks::<16>().0;
        let c0 = cur_row[x - 1..x - 1 + bulk_px].as_chunks::<16>().0;
        let c2 = cur_row[x + 1..x + 1 + bulk_px].as_chunks::<16>().0;
        let n0 = next_row[x - 1..x - 1 + bulk_px].as_chunks::<16>().0;
        let n2 = next_row[x + 1..x + 1 + bulk_px].as_chunks::<16>().0;
        let dst_chunks = dst_row[x * 3..(x + bulk_px) * 3].as_chunks_mut::<48>().0;
        demosaic_interior_16::<ODD_Y>(p0, p2, c0, c2, n0, n2, dst_chunks);
        x += bulk_px;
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
