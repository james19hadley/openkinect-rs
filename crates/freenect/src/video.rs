#![forbid(unsafe_code)]

//! Video and IR frame decoding (`UYVY -> RGB24`, `10`-bit IR unpackers, and format dispatch).

use crate::bayer::bayer_grbg_to_rgb24;
use crate::error::FreenectError;
use crate::types::{FrameMode, VideoFormat};
use crate::unpack::{unpack_10bit_ir_to_8bit, unpack_10bit_to_16bit, unpack_10bit_to_le_bytes};

/// Exact signed high-16-bit multiply `(x * m) >> 16`, mapping to SSE2 `pmulhw`.
#[inline]
#[allow(clippy::cast_possible_truncation)]
const fn pmulhw(x: i16, m: i16) -> i16 {
    ((x as i32 * m as i32) >> 16) as i16
}

/// Returns `1` if `x < 0` else `0` (converts arithmetic floor `>> 16` into truncation toward zero
/// for all inputs where `x * coeff` is never a nonzero multiple of `1000`).
#[inline]
const fn neg_sign_bit(x: i16) -> i16 {
    (x.cast_unsigned() >> 15).cast_signed()
}

/// Convert 8 UYVY pairs (`32` bytes = `16` pixels) to RGB24 (`48` bytes) using exact `i16`
/// fixed-point `pmulhw` arithmetic matching `convert_uyvy_to_rgb` bit-for-bit for all `0..=255`.
#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn uyvy_chunk16_to_rgb24(src: &[u8; 32], dst: &mut [u8; 48]) {
    let mut words = [0_u32; 8];
    for (w, bytes) in words.iter_mut().zip(src.as_chunks::<4>().0.iter()) {
        *w = u32::from_le_bytes(*bytes);
    }

    let mut u = [0_i16; 8];
    let mut y1 = [0_i16; 8];
    let mut v = [0_i16; 8];
    let mut y2 = [0_i16; 8];
    for k in 0..8 {
        let w = words[k];
        u[k] = (w & 0xFF) as i16 - 128;
        y1[k] = ((w >> 8) & 0xFF) as i16 - 16;
        v[k] = ((w >> 16) & 0xFF) as i16 - 128;
        y2[k] = (w >> 24) as i16 - 16;
    }

    let mut r1 = [0_u8; 8];
    let mut g1 = [0_u8; 8];
    let mut b1 = [0_u8; 8];
    let mut r2 = [0_u8; 8];
    let mut g2 = [0_u8; 8];
    let mut b2 = [0_u8; 8];

    for k in 0..8 {
        let uk = u[k];
        let vk = v[k];
        let y1k = y1[k];
        let y2k = y2[k];

        let su = neg_sign_bit(uk);
        let sv = neg_sign_bit(vk);

        let y1s = y1k + pmulhw(y1k, 10_748) + neg_sign_bit(y1k);
        let y2s = y2k + pmulhw(y2k, 10_748) + neg_sign_bit(y2k);
        let cr = (vk << 1) + pmulhw(vk, -26_476) + sv;
        let cb = (uk << 1) + pmulhw(uk, 1_180) + su;
        let neg_cg = (vk + pmulhw(vk, -12_256) + sv) + (pmulhw(uk, 25_625) + su);

        r1[k] = (y1s + cr).clamp(0, 255) as u8;
        g1[k] = (y1s - neg_cg).clamp(0, 255) as u8;
        b1[k] = (y1s + cb).clamp(0, 255) as u8;
        r2[k] = (y2s + cr).clamp(0, 255) as u8;
        g2[k] = (y2s - neg_cg).clamp(0, 255) as u8;
        b2[k] = (y2s + cb).clamp(0, 255) as u8;
    }

    for (k, out) in dst.as_chunks_mut::<6>().0.iter_mut().enumerate() {
        out[0] = r1[k];
        out[1] = g1[k];
        out[2] = b1[k];
        out[3] = r2[k];
        out[4] = g2[k];
        out[5] = b2[k];
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn uyvy_pair_to_rgb24(in_pair: [u8; 4], out_pair: &mut [u8; 6]) {
    let uk = i16::from(in_pair[0]) - 128;
    let y1k = i16::from(in_pair[1]) - 16;
    let vk = i16::from(in_pair[2]) - 128;
    let y2k = i16::from(in_pair[3]) - 16;

    let su = neg_sign_bit(uk);
    let sv = neg_sign_bit(vk);

    let y1s = y1k + pmulhw(y1k, 10_748) + neg_sign_bit(y1k);
    let y2s = y2k + pmulhw(y2k, 10_748) + neg_sign_bit(y2k);
    let cr = (vk << 1) + pmulhw(vk, -26_476) + sv;
    let cb = (uk << 1) + pmulhw(uk, 1_180) + su;
    let neg_cg = (vk + pmulhw(vk, -12_256) + sv) + (pmulhw(uk, 25_625) + su);

    out_pair[0] = (y1s + cr).clamp(0, 255) as u8;
    out_pair[1] = (y1s - neg_cg).clamp(0, 255) as u8;
    out_pair[2] = (y1s + cb).clamp(0, 255) as u8;
    out_pair[3] = (y2s + cr).clamp(0, 255) as u8;
    out_pair[4] = (y2s - neg_cg).clamp(0, 255) as u8;
    out_pair[5] = (y2s + cb).clamp(0, 255) as u8;
}

/// Convert raw UYVY (`width * height * 2` bytes) to RGB24 (`width * height * 3` bytes).
///
/// Mirrors `convert_uyvy_to_rgb` in `reference/libfreenect/src/cameras.c` exactly, preserving the
/// per-term integer divisions by `1000` before clamping to `0..=255`.
/// Performs zero heap allocations.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), freenect::FreenectError> {
/// use freenect::video::uyvy_to_rgb24;
///
/// let src = [128_u8, 16, 128, 235];
/// let mut dst = [0_u8; 6];
/// uyvy_to_rgb24(&src, &mut dst, 2, 1)?;
/// assert_eq!(dst, [0, 0, 0, 254, 254, 254]);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`FreenectError::InvalidDimensions`] if `width` is odd, or
/// [`FreenectError::InvalidBufferLength`] if `src` or `dst` is smaller than required.
pub fn uyvy_to_rgb24(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
) -> Result<(), FreenectError> {
    if !width.is_multiple_of(2) {
        return Err(FreenectError::InvalidDimensions {
            width,
            height,
            reason: "UYVY conversion requires even width",
        });
    }

    let Some(pixel_count) = width.checked_mul(height) else {
        return Err(FreenectError::InvalidDimensions {
            width,
            height,
            reason: "UYVY image dimensions overflow usize",
        });
    };
    let Some(expected_src) = pixel_count.checked_mul(2) else {
        return Err(FreenectError::InvalidDimensions {
            width,
            height,
            reason: "UYVY byte count overflows usize",
        });
    };
    if src.len() < expected_src {
        return Err(FreenectError::InvalidBufferLength {
            expected: expected_src,
            actual: src.len(),
        });
    }

    let Some(expected_dst) = pixel_count.checked_mul(3) else {
        return Err(FreenectError::InvalidDimensions {
            width,
            height,
            reason: "UYVY RGB24 byte count overflows usize",
        });
    };
    if dst.len() < expected_dst {
        return Err(FreenectError::InvalidBufferLength {
            expected: expected_dst,
            actual: dst.len(),
        });
    }

    let (src_chunks, src_rem) = src[..expected_src].as_chunks::<32>();
    let (dst_chunks, dst_rem) = dst[..expected_dst].as_chunks_mut::<48>();
    for (in_chunk, out_chunk) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
        uyvy_chunk16_to_rgb24(in_chunk, out_chunk);
    }
    for (&in_pair, out_pair) in src_rem
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst_rem.as_chunks_mut::<6>().0.iter_mut())
    {
        uyvy_pair_to_rgb24(in_pair, out_pair);
    }

    Ok(())
}

/// Unpack 10-bit packed IR bytes into a caller-provided `u16` buffer (`width * height` elements).
///
/// # Errors
///
/// Returns [`FreenectError::InvalidBufferLength`] if `src` or `dst` does not match `width * height`.
pub fn ir_10bit_packed_to_u16(
    src: &[u8],
    dst: &mut [u16],
    width: usize,
    height: usize,
) -> Result<(), FreenectError> {
    let Some(pixel_count) = width.checked_mul(height) else {
        return Err(FreenectError::InvalidDimensions {
            width,
            height,
            reason: "IR image dimensions overflow usize",
        });
    };
    if dst.len() < pixel_count {
        return Err(FreenectError::InvalidBufferLength {
            expected: pixel_count,
            actual: dst.len(),
        });
    }
    unpack_10bit_to_16bit(src, &mut dst[..pixel_count])
}

/// Decode a raw video frame according to `mode`, writing directly into caller-provided `dst`.
///
/// Mirrors `video_process` format dispatch in `cameras.c`. For pass-through formats
/// (`Bayer`, `Ir10BitPacked`, `YuvRaw`), copies the raw bytes into `dst`.
/// Performs zero heap allocations.
///
/// # Errors
///
/// Returns an error if input or output buffers are too small or image dimensions are invalid.
pub fn decode_video_frame(
    mode: FrameMode<VideoFormat>,
    raw: &[u8],
    dst: &mut [u8],
) -> Result<(), FreenectError> {
    let width = mode.width_usize();
    let height = mode.height_usize();
    let pixels = mode.pixel_count();

    if dst.len() < mode.bytes {
        return Err(FreenectError::InvalidBufferLength {
            expected: mode.bytes,
            actual: dst.len(),
        });
    }

    match mode.format {
        VideoFormat::Rgb => bayer_grbg_to_rgb24(raw, dst, width, height),
        VideoFormat::YuvRgb => uyvy_to_rgb24(raw, dst, width, height),
        VideoFormat::Ir8Bit => {
            if dst.len() < pixels {
                return Err(FreenectError::InvalidBufferLength {
                    expected: pixels,
                    actual: dst.len(),
                });
            }
            unpack_10bit_ir_to_8bit(raw, &mut dst[..pixels])
        }
        VideoFormat::Ir10Bit => {
            let Some(expected_dst) = pixels.checked_mul(2) else {
                return Err(FreenectError::InvalidDimensions {
                    width,
                    height,
                    reason: "IR 10-bit output byte count overflows usize",
                });
            };
            if dst.len() < expected_dst {
                return Err(FreenectError::InvalidBufferLength {
                    expected: expected_dst,
                    actual: dst.len(),
                });
            }
            unpack_10bit_to_le_bytes(raw, dst, pixels)
        }
        VideoFormat::Bayer | VideoFormat::Ir10BitPacked | VideoFormat::YuvRaw => {
            if raw.len() < mode.bytes {
                return Err(FreenectError::InvalidBufferLength {
                    expected: mode.bytes,
                    actual: raw.len(),
                });
            }
            dst[..mode.bytes].copy_from_slice(&raw[..mode.bytes]);
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Resolution, find_video_mode};

    #[test]
    fn uyvy_black_and_white_clamping() -> Result<(), FreenectError> {
        // U=128, Y1=16 (black), V=128, Y2=235 (white)
        let src = [128_u8, 16, 128, 235];
        let mut dst = [0_u8; 6];
        uyvy_to_rgb24(&src, &mut dst, 2, 1)?;
        assert_eq!(dst, [0, 0, 0, 254, 254, 254]);
        Ok(())
    }

    #[test]
    fn decode_ir10_matches_u16_le() -> Result<(), FreenectError> {
        let mode = find_video_mode(Resolution::Medium, VideoFormat::Ir10Bit).ok_or_else(|| {
            FreenectError::InvalidMode {
                kind: "video",
                message: "missing Ir10Bit".into(),
            }
        })?;
        let raw = vec![0xAA_u8; mode.pixel_count() * 10 / 8];
        let mut bytes_out = vec![0_u8; mode.bytes];
        decode_video_frame(mode, &raw, &mut bytes_out)?;

        let mut u16_out = vec![0_u16; mode.pixel_count()];
        ir_10bit_packed_to_u16(&raw, &mut u16_out, mode.width_usize(), mode.height_usize())?;

        for (pair, &val) in bytes_out.as_chunks::<2>().0.iter().zip(&u16_out) {
            assert_eq!(u16::from_le_bytes([pair[0], pair[1]]), val);
        }
        Ok(())
    }

    #[test]
    fn decode_video_frame_rejects_forged_small_mode_bytes_without_panicking() {
        let forged_ir8 = FrameMode {
            resolution: Resolution::Medium,
            format: VideoFormat::Ir8Bit,
            bytes: 0,
            width: 640,
            height: 488,
            data_bits_per_pixel: 8,
            padding_bits_per_pixel: 0,
            framerate: 30,
        };
        let raw = vec![0_u8; forged_ir8.pixel_count() * 10 / 8];
        let mut tiny_dst = [0_u8; 4];
        assert!(matches!(
            decode_video_frame(forged_ir8, &raw, &mut tiny_dst),
            Err(FreenectError::InvalidBufferLength {
                expected: 312_320,
                actual: 4
            })
        ));

        let forged_ir10 = FrameMode {
            format: VideoFormat::Ir10Bit,
            ..forged_ir8
        };
        assert!(matches!(
            decode_video_frame(forged_ir10, &raw, &mut tiny_dst),
            Err(FreenectError::InvalidBufferLength {
                expected: 624_640,
                actual: 4
            })
        ));
    }

    #[test]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn uyvy_lut_matches_exact_formula_for_all_byte_values() -> Result<(), FreenectError> {
        let mut src = Vec::with_capacity(256 * 4);
        for i in 0..256_usize {
            src.push(i as u8);
            src.push(((i * 7 + 13) & 0xFF) as u8);
            src.push(((255 - i) & 0xFF) as u8);
            src.push(((i * 11 + 5) & 0xFF) as u8);
        }
        let mut dst = vec![0_u8; 512 * 3];
        uyvy_to_rgb24(&src, &mut dst, 512, 1)?;

        for i in 0..256_usize {
            let u = i32::from(src[i * 4]);
            let y1 = i32::from(src[i * 4 + 1]);
            let v = i32::from(src[i * 4 + 2]);
            let y2 = i32::from(src[i * 4 + 3]);
            let c_r = (v - 128) * 1596 / 1000;
            let c_g = -((v - 128) * 813 / 1000) - ((u - 128) * 391 / 1000);
            let c_b = (u - 128) * 2018 / 1000;
            let y1s = (y1 - 16) * 1164 / 1000;
            let y2s = (y2 - 16) * 1164 / 1000;
            let expected = [
                (y1s + c_r).clamp(0, 255) as u8,
                (y1s + c_g).clamp(0, 255) as u8,
                (y1s + c_b).clamp(0, 255) as u8,
                (y2s + c_r).clamp(0, 255) as u8,
                (y2s + c_g).clamp(0, 255) as u8,
                (y2s + c_b).clamp(0, 255) as u8,
            ];
            assert_eq!(&dst[i * 6..(i + 1) * 6], &expected);
        }

        for width in [2_usize, 4, 6, 14, 16, 18, 30, 34, 512] {
            let pairs = width / 2;
            let mut sub_dst = vec![0_u8; width * 3];
            uyvy_to_rgb24(&src[..pairs * 4], &mut sub_dst, width, 1)?;
            assert_eq!(
                &sub_dst[..],
                &dst[..width * 3],
                "UYVY width {width} mismatch"
            );
        }

        assert!(matches!(
            uyvy_to_rgb24(&[0; 6], &mut [0; 9], 3, 1),
            Err(FreenectError::InvalidDimensions { .. })
        ));
        Ok(())
    }
}
