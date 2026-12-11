#![forbid(unsafe_code)]

//! Bit-packed depth and IR pixel unpackers (`11`-bit, `10`-bit, and generic `1..=16`-bit).

use crate::error::FreenectError;

/// Unpack 8 pixels from 11 bytes of 11-bit big-endian bit-packed Kinect v1 depth data.
///
/// Matches `unpack_8_pixels` (`registration.c`) and `convert_packed11_to_16bit` (`cameras.c`).
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn unpack_8_pixels(raw: &[u8; 11]) -> [u16; 8] {
    const MASK64: u64 = 0x7FF;
    const MASK32: u32 = 0x7FF;

    // Non-overlapping loads (`u64` + `u16` + `u8`) keep the 64-bit `mov` + `bswap` intact.
    let hi = u64::from_be_bytes([
        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
    ]);
    let lo = (u32::from(u16::from_be_bytes([raw[8], raw[9]])) << 8) | u32::from(raw[10]);

    [
        (hi >> 53) as u16,
        ((hi >> 42) & MASK64) as u16,
        ((hi >> 31) & MASK64) as u16,
        ((hi >> 20) & MASK64) as u16,
        ((hi >> 9) & MASK64) as u16,
        (((hi & 0x1FF) << 2) as u16) | ((lo >> 22) as u16),
        ((lo >> 11) & MASK32) as u16,
        (lo & MASK32) as u16,
    ]
}

/// Unpack 8 pixels from 11 bytes of 11-bit big-endian bit-packed depth data directly into `dst`.
///
/// Using an in-place destination keeps extraction in GPRs and avoids cross-domain XMM gather
/// overhead in callers that store directly to memory.
#[inline]
#[allow(clippy::cast_possible_truncation)]
fn unpack_8_pixels_into(raw: &[u8; 11], dst: &mut [u16; 8]) {
    const MASK64: u64 = 0x7FF;
    const MASK32: u32 = 0x7FF;

    let hi = u64::from_be_bytes([
        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
    ]);
    let lo = (u32::from(u16::from_be_bytes([raw[8], raw[9]])) << 8) | u32::from(raw[10]);

    dst[0] = (hi >> 53) as u16;
    dst[1] = ((hi >> 42) & MASK64) as u16;
    dst[2] = ((hi >> 31) & MASK64) as u16;
    dst[3] = ((hi >> 20) & MASK64) as u16;
    dst[4] = ((hi >> 9) & MASK64) as u16;
    dst[5] = (((hi & 0x1FF) << 2) as u16) | ((lo >> 22) as u16);
    dst[6] = ((lo >> 11) & MASK32) as u16;
    dst[7] = (lo & MASK32) as u16;
}

/// Apply `f(lane, raw_11bit_usize)` for each of the 8 pixels in an 11-byte packed block,
/// streaming directly from two scalar registers (`hi: u64`, `lo: u32`) without materializing an
/// intermediate `[u16; 8]` array.
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn for_each_8_pixels_11bit(raw: &[u8; 11], mut f: impl FnMut(usize, usize)) {
    const MASK64: u64 = 0x7FF;
    const MASK32: u32 = 0x7FF;

    let hi = u64::from_be_bytes([
        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
    ]);
    let lo = (u32::from(u16::from_be_bytes([raw[8], raw[9]])) << 8) | u32::from(raw[10]);

    f(0, (hi >> 53) as usize);
    f(1, ((hi >> 42) & MASK64) as usize);
    f(2, ((hi >> 31) & MASK64) as usize);
    f(3, ((hi >> 20) & MASK64) as usize);
    f(4, ((hi >> 9) & MASK64) as usize);
    f(5, (((hi & 0x1FF) << 2) as usize) | ((lo >> 22) as usize));
    f(6, ((lo >> 11) & MASK32) as usize);
    f(7, (lo & MASK32) as usize);
}

/// Unpack 11-bit packed depth data (`(dst.len() / 8) * 11` bytes) into `u16` elements.
///
/// `dst.len()` must be a multiple of 8, matching `convert_packed11_to_16bit` in `cameras.c`.
/// Performs zero heap allocations.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), freenect::FreenectError> {
/// use freenect::unpack::unpack_11bit_to_16bit;
///
/// let packed = [0_u8; 11];
/// let mut out = [0_u16; 8];
/// unpack_11bit_to_16bit(&packed, &mut out)?;
/// assert_eq!(out, [0_u16; 8]);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`FreenectError::InvalidPixelCount`] if `dst.len()` is not divisible by 8, or
/// [`FreenectError::InvalidBufferLength`] if `src` is shorter than `(dst.len() / 8) * 11`.
pub fn unpack_11bit_to_16bit(src: &[u8], dst: &mut [u16]) -> Result<(), FreenectError> {
    if !dst.len().is_multiple_of(8) {
        return Err(FreenectError::InvalidPixelCount {
            count: dst.len(),
            reason: "11-bit unpacker requires output length divisible by 8",
        });
    }

    let expected = (dst.len() / 8) * 11;
    if src.len() < expected {
        return Err(FreenectError::InvalidBufferLength {
            expected,
            actual: src.len(),
        });
    }

    for (in_chunk, out_chunk) in src[..expected]
        .as_chunks::<11>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<8>().0.iter_mut())
    {
        unpack_8_pixels_into(in_chunk, out_chunk);
    }

    Ok(())
}

fn validate_packed_src(
    src_len: usize,
    pixel_count: usize,
    bit_width: u8,
) -> Result<usize, FreenectError> {
    let expected = pixel_count
        .checked_mul(usize::from(bit_width))
        .map_or(usize::MAX, |bits| bits.div_ceil(8));
    if src_len < expected {
        return Err(FreenectError::InvalidBufferLength {
            expected,
            actual: src_len,
        });
    }
    Ok(expected)
}

/// Unpack 4 pixels from 5 bytes of 10-bit big-endian bit-packed Kinect v1 depth/IR data.
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn unpack_4_pixels_10bit(raw: &[u8; 5]) -> [u16; 4] {
    const MASK: u64 = 0x3FF;
    let word = u64::from_be_bytes([0, 0, 0, raw[0], raw[1], raw[2], raw[3], raw[4]]);
    [
        ((word >> 30) & MASK) as u16,
        ((word >> 20) & MASK) as u16,
        ((word >> 10) & MASK) as u16,
        (word & MASK) as u16,
    ]
}

/// Unpack 16 pixels from 20 bytes of 10-bit big-endian bit-packed data using 3 non-overlapping
/// loads (`u64` + `u64` + `u32`).
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation)]
fn unpack_16_pixels_10bit(raw: &[u8; 20]) -> [u16; 16] {
    const MASK64: u64 = 0x3FF;
    const MASK32: u32 = 0x3FF;

    let w0 = u64::from_be_bytes([
        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
    ]);
    let w1 = u64::from_be_bytes([
        raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
    ]);
    let w2 = u32::from_be_bytes([raw[16], raw[17], raw[18], raw[19]]);

    [
        (w0 >> 54) as u16,
        ((w0 >> 44) & MASK64) as u16,
        ((w0 >> 34) & MASK64) as u16,
        ((w0 >> 24) & MASK64) as u16,
        ((w0 >> 14) & MASK64) as u16,
        ((w0 >> 4) & MASK64) as u16,
        (((w0 & 0xF) << 6) | (w1 >> 58)) as u16,
        ((w1 >> 48) & MASK64) as u16,
        ((w1 >> 38) & MASK64) as u16,
        ((w1 >> 28) & MASK64) as u16,
        ((w1 >> 18) & MASK64) as u16,
        ((w1 >> 8) & MASK64) as u16,
        (((w1 & 0xFF) << 2) | u64::from(w2 >> 30)) as u16,
        ((w2 >> 20) & MASK32) as u16,
        ((w2 >> 10) & MASK32) as u16,
        (w2 & MASK32) as u16,
    ]
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn unpack_4_pixels_10bit_to_8bit(raw: [u8; 5]) -> [u8; 4] {
    let lo = u32::from_be_bytes([raw[1], raw[2], raw[3], raw[4]]);
    [raw[0], (lo >> 22) as u8, (lo >> 12) as u8, (lo >> 2) as u8]
}

/// Unpack 16 pixels from 20 bytes of 10-bit big-endian IR data directly to 8-bit grayscale
/// (dropping the 2 LSBs) using 3 non-overlapping loads (`u64` + `u64` + `u32`).
#[inline]
#[allow(clippy::cast_possible_truncation)]
fn unpack_16_pixels_10bit_to_8bit(raw: &[u8; 20]) -> [u8; 16] {
    let w0 = u64::from_be_bytes([
        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
    ]);
    let w1 = u64::from_be_bytes([
        raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
    ]);
    let w2 = u32::from_be_bytes([raw[16], raw[17], raw[18], raw[19]]);

    [
        (w0 >> 56) as u8,
        (w0 >> 46) as u8,
        (w0 >> 36) as u8,
        (w0 >> 26) as u8,
        (w0 >> 16) as u8,
        (w0 >> 6) as u8,
        ((w0 << 4) | (w1 >> 60)) as u8,
        (w1 >> 50) as u8,
        (w1 >> 40) as u8,
        (w1 >> 30) as u8,
        (w1 >> 20) as u8,
        (w1 >> 10) as u8,
        w1 as u8,
        (w2 >> 22) as u8,
        (w2 >> 12) as u8,
        (w2 >> 2) as u8,
    ]
}

fn unpack_packed_generic_to_16bit(src: &[u8], dst: &mut [u16], bit_width: u8) {
    let vw = u32::from(bit_width);
    let mask = (1_u32 << vw) - 1;
    let mut buffer: u32 = 0;
    let mut bits_in: u32 = 0;
    let mut src_idx: usize = 0;

    for out in dst.iter_mut() {
        while bits_in < vw {
            buffer = (buffer << 8) | u32::from(src[src_idx]);
            src_idx += 1;
            bits_in += 8;
        }
        bits_in -= vw;
        #[allow(clippy::cast_possible_truncation)] // `mask <= 0xFFFF` for `bit_width <= 16`.
        {
            *out = ((buffer >> bits_in) & mask) as u16;
        }
    }
}

fn unpack_packed_generic_to_8bit(src: &[u8], dst: &mut [u8], bit_width: u8) {
    let vw = u32::from(bit_width);
    let mut buffer: u32 = 0;
    let mut bits_in: u32 = 0;
    let mut src_idx: usize = 0;

    for out in dst.iter_mut() {
        while bits_in < vw {
            buffer = (buffer << 8) | u32::from(src[src_idx]);
            src_idx += 1;
            bits_in += 8;
        }
        bits_in -= vw;
        #[allow(clippy::cast_possible_truncation)]
        // Matches C `uint8_t` assignment `buffer >> (bitsIn + vw - 8)`.
        {
            *out = ((buffer >> (bits_in + vw - 8)) & 0xFF) as u8;
        }
    }
}

/// Unpack a big-endian bit-packed stream with `bit_width` (`1..=16`) bits per pixel into `u16`.
///
/// Mirrors `convert_packed_to_16bit` in `cameras.c`. Performs zero heap allocations.
///
/// # Errors
///
/// Returns [`FreenectError::InvalidBitWidth`] if `bit_width` is not in `1..=16`, or
/// [`FreenectError::InvalidBufferLength`] if `src` does not contain enough bytes for `dst.len()` elements.
pub fn unpack_packed_to_16bit(
    src: &[u8],
    dst: &mut [u16],
    bit_width: u8,
) -> Result<(), FreenectError> {
    if !(1..=16).contains(&bit_width) {
        return Err(FreenectError::InvalidBitWidth(bit_width));
    }

    let expected = validate_packed_src(src.len(), dst.len(), bit_width)?;
    if bit_width == 10 {
        let chunks16 = dst.len() / 16;
        let bulk16_src = &src[..chunks16 * 20];
        let (dst_chunks16, dst_rem) = dst.as_chunks_mut::<16>();
        for (in_chunk, out_chunk) in bulk16_src.as_chunks::<20>().0.iter().zip(dst_chunks16) {
            *out_chunk = unpack_16_pixels_10bit(in_chunk);
        }
        let rem_src = &src[chunks16 * 20..expected];
        let chunks4 = dst_rem.len() / 4;
        let (dst_chunks4, dst_tail) = dst_rem.as_chunks_mut::<4>();
        for (in_chunk, out_chunk) in rem_src[..chunks4 * 5]
            .as_chunks::<5>()
            .0
            .iter()
            .zip(dst_chunks4)
        {
            *out_chunk = unpack_4_pixels_10bit(in_chunk);
        }
        if !dst_tail.is_empty() {
            unpack_packed_generic_to_16bit(&rem_src[chunks4 * 5..], dst_tail, 10);
        }
        return Ok(());
    }
    if bit_width == 11 {
        let chunks8 = dst.len() / 8;
        let bulk_bytes = chunks8 * 11;
        let (dst_chunks8, dst_tail) = dst.as_chunks_mut::<8>();
        for (in_chunk, out_chunk) in src[..bulk_bytes]
            .as_chunks::<11>()
            .0
            .iter()
            .zip(dst_chunks8)
        {
            unpack_8_pixels_into(in_chunk, out_chunk);
        }
        if !dst_tail.is_empty() {
            unpack_packed_generic_to_16bit(&src[bulk_bytes..expected], dst_tail, 11);
        }
        return Ok(());
    }

    unpack_packed_generic_to_16bit(&src[..expected], dst, bit_width);
    Ok(())
}

/// Unpack 10-bit packed depth or IR data into zero-padded `u16` elements (`0..1024`).
///
/// Mirrors `convert_packed_to_16bit(..., 10, ...)` in `cameras.c`.
///
/// # Errors
///
/// Returns [`FreenectError::InvalidBufferLength`] if `src` is shorter than `(dst.len() * 10).div_ceil(8)`.
pub fn unpack_10bit_to_16bit(src: &[u8], dst: &mut [u16]) -> Result<(), FreenectError> {
    unpack_packed_to_16bit(src, dst, 10)
}

/// Unpack 10-bit packed IR data directly into little-endian `u16` bytes (`dst.len() == pixels * 2`).
///
/// Performs zero heap allocations.
///
/// # Errors
///
/// Returns [`FreenectError::InvalidBufferLength`] if `src` is shorter than `(pixels * 10).div_ceil(8)`.
pub(crate) fn unpack_10bit_to_le_bytes(
    src: &[u8],
    dst: &mut [u8],
    pixels: usize,
) -> Result<(), FreenectError> {
    let expected_dst = pixels.saturating_mul(2);
    if dst.len() < expected_dst {
        return Err(FreenectError::InvalidBufferLength {
            expected: expected_dst,
            actual: dst.len(),
        });
    }
    let expected_src = validate_packed_src(src.len(), pixels, 10)?;

    let chunks16 = pixels / 16;
    let bulk16_src = &src[..chunks16 * 20];
    let (dst_chunks16, dst_rem) = dst[..expected_dst].as_chunks_mut::<32>();
    for (in_chunk, out_chunk) in bulk16_src.as_chunks::<20>().0.iter().zip(dst_chunks16) {
        let p = unpack_16_pixels_10bit(in_chunk);
        for (pair, &val) in out_chunk.as_chunks_mut::<2>().0.iter_mut().zip(&p) {
            *pair = val.to_le_bytes();
        }
    }

    let rem_src = &src[chunks16 * 20..expected_src];
    let rem_pixels = pixels - chunks16 * 16;
    let chunks4 = rem_pixels / 4;
    let (dst_chunks4, dst_tail) = dst_rem.as_chunks_mut::<8>();
    for (in_chunk, out_chunk) in rem_src[..chunks4 * 5]
        .as_chunks::<5>()
        .0
        .iter()
        .zip(dst_chunks4)
    {
        let [p0, p1, p2, p3] = unpack_4_pixels_10bit(in_chunk);
        let [b0, b1] = p0.to_le_bytes();
        let [b2, b3] = p1.to_le_bytes();
        let [b4, b5] = p2.to_le_bytes();
        let [b6, b7] = p3.to_le_bytes();
        *out_chunk = [b0, b1, b2, b3, b4, b5, b6, b7];
    }

    if !dst_tail.is_empty() {
        let tail_pixels = rem_pixels - chunks4 * 4;
        let mut tail_u16 = [0_u16; 3];
        unpack_packed_generic_to_16bit(&rem_src[chunks4 * 5..], &mut tail_u16[..tail_pixels], 10);
        for (out_pair, &val) in dst_tail.as_chunks_mut::<2>().0.iter_mut().zip(&tail_u16) {
            *out_pair = val.to_le_bytes();
        }
    }

    Ok(())
}

/// Unpack a big-endian bit-packed stream with `bit_width` (`8..=16`) bits per pixel into `u8`,
/// keeping the 8 most-significant bits of each element.
///
/// Mirrors `convert_packed_to_8bit` in `cameras.c`. Performs zero heap allocations.
///
/// # Errors
///
/// Returns [`FreenectError::InvalidBitWidth`] if `bit_width` is not in `8..=16`, or
/// [`FreenectError::InvalidBufferLength`] if `src` does not contain enough bytes for `dst.len()` elements.
pub fn unpack_packed_to_8bit(
    src: &[u8],
    dst: &mut [u8],
    bit_width: u8,
) -> Result<(), FreenectError> {
    if !(8..=16).contains(&bit_width) {
        return Err(FreenectError::InvalidBitWidth(bit_width));
    }

    let expected = validate_packed_src(src.len(), dst.len(), bit_width)?;
    if bit_width == 10 {
        let chunks16 = dst.len() / 16;
        let bulk16_src = &src[..chunks16 * 20];
        let (dst_chunks16, dst_rem) = dst.as_chunks_mut::<16>();
        for (in_chunk, out_chunk) in bulk16_src.as_chunks::<20>().0.iter().zip(dst_chunks16) {
            *out_chunk = unpack_16_pixels_10bit_to_8bit(in_chunk);
        }
        let rem_src = &src[chunks16 * 20..expected];
        let chunks4 = dst_rem.len() / 4;
        let (dst_chunks4, dst_tail) = dst_rem.as_chunks_mut::<4>();
        for (in_chunk, out_chunk) in rem_src[..chunks4 * 5]
            .as_chunks::<5>()
            .0
            .iter()
            .zip(dst_chunks4)
        {
            *out_chunk = unpack_4_pixels_10bit_to_8bit(*in_chunk);
        }
        if !dst_tail.is_empty() {
            unpack_packed_generic_to_8bit(&rem_src[chunks4 * 5..], dst_tail, 10);
        }
        return Ok(());
    }

    unpack_packed_generic_to_8bit(&src[..expected], dst, bit_width);
    Ok(())
}

/// Unpack 10-bit packed IR data into 8-bit grayscale by dropping the 2 LSBs.
///
/// # Errors
///
/// Returns [`FreenectError::InvalidBufferLength`] if `src` is shorter than `(dst.len() * 10).div_ceil(8)`.
pub fn unpack_10bit_ir_to_8bit(src: &[u8], dst: &mut [u8]) -> Result<(), FreenectError> {
    unpack_packed_to_8bit(src, dst, 10)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpack_11bit_known_pattern() -> Result<(), FreenectError> {
        let mut packed = [0_u8; 11];
        // Pack 8 alternating 11-bit values: [0x7FF, 0x000, 0x555, 0x2AA, 0x001, 0x400, 0x3FF, 0x7FE]
        let expected = [0x7FF_u16, 0x000, 0x555, 0x2AA, 0x001, 0x400, 0x3FF, 0x7FE];
        let mut acc = 0_u128;
        for &val in &expected {
            acc = (acc << 11) | u128::from(val);
        }
        for (idx, slot) in packed.iter_mut().enumerate() {
            let shift = (10 - idx) * 8;
            *slot = ((acc >> shift) & 0xFF) as u8;
        }

        let mut out = [0_u16; 8];
        unpack_11bit_to_16bit(&packed, &mut out)?;
        assert_eq!(out, expected);
        Ok(())
    }

    #[test]
    fn unpack_10bit_matches_generic_and_8bit_drops_2_lsb() -> Result<(), FreenectError> {
        // 4 pixels * 10 bits = 5 bytes: [0x3FF, 0x000, 0x2AA, 0x155]
        let expected_10 = [0x3FF_u16, 0x000, 0x2AA, 0x155];
        let mut acc = 0_u64;
        for &val in &expected_10 {
            acc = (acc << 10) | u64::from(val);
        }
        let mut packed = [0_u8; 5];
        for (idx, slot) in packed.iter_mut().enumerate() {
            let shift = (4 - idx) * 8;
            *slot = ((acc >> shift) & 0xFF) as u8;
        }

        let mut out16 = [0_u16; 4];
        unpack_10bit_to_16bit(&packed, &mut out16)?;
        assert_eq!(out16, expected_10);

        let mut out8 = [0_u8; 4];
        unpack_10bit_ir_to_8bit(&packed, &mut out8)?;
        assert_eq!(out8, [0xFF, 0x00, 0xAA, 0x55]);
        Ok(())
    }

    #[test]
    fn rejects_invalid_lengths_and_bit_widths() {
        let mut out16 = [0_u16; 7];
        assert!(matches!(
            unpack_11bit_to_16bit(&[0; 11], &mut out16),
            Err(FreenectError::InvalidPixelCount { .. })
        ));

        let mut out16_8 = [0_u16; 8];
        assert!(matches!(
            unpack_11bit_to_16bit(&[0; 10], &mut out16_8),
            Err(FreenectError::InvalidBufferLength {
                expected: 11,
                actual: 10
            })
        ));

        assert!(matches!(
            unpack_packed_to_16bit(&[0; 4], &mut out16_8, 0),
            Err(FreenectError::InvalidBitWidth(0))
        ));
        assert!(matches!(
            unpack_packed_to_8bit(&[0; 4], &mut [0; 4], 7),
            Err(FreenectError::InvalidBitWidth(7))
        ));
    }

    #[test]
    #[allow(clippy::cast_possible_truncation)]
    fn unpack_10bit_fast_paths_match_generic_across_tail_lengths() -> Result<(), FreenectError> {
        let mut src = vec![0_u8; 1024];
        for (i, b) in src.iter_mut().enumerate() {
            *b = ((i * 131 + 17) & 0xFF) as u8;
        }
        for pixels in (0_usize..=64).chain([255, 256, 257, 307_200 / 480]) {
            let mut fast16 = vec![0_u16; pixels];
            let mut ref16 = vec![0_u16; pixels];
            unpack_10bit_to_16bit(&src, &mut fast16)?;
            unpack_packed_generic_to_16bit(&src, &mut ref16, 10);
            assert_eq!(fast16, ref16, "10bit->u16 mismatch at len {pixels}");

            let mut le_bytes = vec![0_u8; pixels * 2];
            unpack_10bit_to_le_bytes(&src, &mut le_bytes, pixels)?;
            for (pair, &expected) in le_bytes.as_chunks::<2>().0.iter().zip(&ref16) {
                assert_eq!(u16::from_le_bytes(*pair), expected);
            }

            let mut fast8 = vec![0_u8; pixels];
            let mut ref8 = vec![0_u8; pixels];
            unpack_10bit_ir_to_8bit(&src, &mut fast8)?;
            unpack_packed_generic_to_8bit(&src, &mut ref8, 10);
            assert_eq!(fast8, ref8, "10bit->u8 mismatch at len {pixels}");

            let mut fast11 = vec![0_u16; pixels];
            let mut ref11 = vec![0_u16; pixels];
            unpack_packed_to_16bit(&src, &mut fast11, 11)?;
            unpack_packed_generic_to_16bit(&src, &mut ref11, 11);
            assert_eq!(fast11, ref11, "11bit generic->u16 mismatch at len {pixels}");

            if pixels.is_multiple_of(8) {
                let mut direct11 = vec![0_u16; pixels];
                unpack_11bit_to_16bit(&src, &mut direct11)?;
                assert_eq!(
                    direct11, ref11,
                    "11bit direct->u16 mismatch at len {pixels}"
                );
            }
        }
        Ok(())
    }
}
