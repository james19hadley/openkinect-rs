#![forbid(unsafe_code)]

use std::sync::{Mutex, OnceLock, PoisonError};

use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

use crate::error::Freenect2Error;
use crate::types::{COLOR_BGRX_BYTES_PER_PIXEL, COLOR_FRAME_BYTES, COLOR_HEIGHT, COLOR_WIDTH};

/// Decode a Kinect v2 `1920x1080` RGB JPEG bitstream directly into a caller-provided `BGRX`
/// buffer (`8_294_400` bytes = `1920 * 1080 * 4`), avoiding any `8.29 MiB` frame-buffer allocation.
///
/// Matches `TurboJpegRgbPacketProcessor` (`reference/libfreenect2/src/turbo_jpeg_rgb_packet_processor.cpp`),
/// producing `[B, G, R, 0xFF]` pixels in row-major `1920x1080` order.
///
/// # Errors
///
/// Returns:
/// - [`Freenect2Error::InvalidBufferLength`] if `out_bgrx.len() != COLOR_FRAME_BYTES`.
/// - [`Freenect2Error::UnexpectedColorDimensions`] if the JPEG header dimensions are not
///   `1920x1080`.
/// - [`Freenect2Error::JpegDecode`] if the JPEG stream is malformed, truncated, or uses an
///   unsupported coding mode.
pub fn decode_rgb_jpeg_into(jpeg: &[u8], out_bgrx: &mut [u8]) -> Result<(), Freenect2Error> {
    decode_rgb_jpeg_with_options(jpeg, out_bgrx, true)
}

fn decode_rgb_jpeg_with_options(
    jpeg: &[u8],
    out_bgrx: &mut [u8],
    strict_mode: bool,
) -> Result<(), Freenect2Error> {
    if out_bgrx.len() != COLOR_FRAME_BYTES {
        return Err(Freenect2Error::InvalidBufferLength {
            expected: COLOR_FRAME_BYTES,
            actual: out_bgrx.len(),
        });
    }

    // Fast path for baseline `1920x1080` `V=1` YCbCr JPEGs with `DRI` restart markers
    // (Kinect v2 hardware JPEG stream): decode stripes in parallel without paying for a
    // throwaway single-threaded `decode_headers()` pass or copying the bitstream.
    if let Some(res) = try_decode_dri_parallel(jpeg, out_bgrx, strict_mode) {
        return res;
    }

    // `zune-jpeg` accelerates `YCbCr -> RGBA` with AVX2 (whereas `BGRA` falls back to scalar)
    // and supports `Luma -> RGBA` directly; swizzle `R <-> B` in-place afterwards for color inputs.
    let options = DecoderOptions::default()
        .jpeg_set_out_colorspace(ColorSpace::RGBA)
        .set_strict_mode(strict_mode);

    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(jpeg), options);
    decoder.decode_headers()?;

    let (width, height) = decoder
        .dimensions()
        .ok_or_else(|| Freenect2Error::JpegDecode {
            reason: "JPEG headers did not yield frame dimensions".to_owned(),
        })?;

    if width != COLOR_WIDTH || height != COLOR_HEIGHT {
        return Err(Freenect2Error::UnexpectedColorDimensions {
            expected_width: COLOR_WIDTH,
            expected_height: COLOR_HEIGHT,
            actual_width: width,
            actual_height: height,
        });
    }

    let is_luma = decoder.input_colorspace() == Some(ColorSpace::Luma);

    let expected_bytes =
        decoder
            .output_buffer_size()
            .ok_or_else(|| Freenect2Error::JpegDecode {
                reason: "JPEG headers did not yield output buffer size".to_owned(),
            })?;
    if expected_bytes != COLOR_FRAME_BYTES {
        return Err(Freenect2Error::InvalidBufferLength {
            expected: COLOR_FRAME_BYTES,
            actual: expected_bytes,
        });
    }

    decoder.decode_into(out_bgrx)?;
    if !is_luma {
        swizzle_rgba_to_bgra(out_bgrx);
    }
    Ok(())
}

#[inline]
fn swizzle_rgba_to_bgra(buf: &mut [u8]) {
    for px in buf.as_chunks_mut::<4>().0 {
        let v = u32::from_le_bytes(*px);
        let swapped = (v & 0xFF00_FF00) | ((v & 0x00FF_0000) >> 16) | ((v & 0x0000_00FF) << 16);
        *px = swapped.to_le_bytes();
    }
}

const MAX_JPEG_STRIPES: usize = 6;
const MAX_POOLED_STRIPE_CAP: usize = 2 * 1024 * 1024;

static CACHED_PARALLELISM: OnceLock<usize> = OnceLock::new();
static STRIPE_BUF_POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

#[inline]
fn cached_parallelism() -> usize {
    *CACHED_PARALLELISM
        .get_or_init(|| std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get))
}

/// RAII checkout of `MAX_JPEG_STRIPES` reusable stripe bitstream buffers so parallel DRI decode
/// feeds contiguous `ZCursor<&[u8]>` slices to `zune-jpeg` with zero per-frame heap allocations.
struct StripeBufGuard<'a> {
    pool: &'a Mutex<Vec<Vec<u8>>>,
    bufs: [Vec<u8>; MAX_JPEG_STRIPES],
}

impl<'a> StripeBufGuard<'a> {
    fn checkout_from(pool_mutex: &'a Mutex<Vec<Vec<u8>>>, count: usize) -> Self {
        let mut bufs: [Vec<u8>; MAX_JPEG_STRIPES] = std::array::from_fn(|_| Vec::new());
        let mut pool = pool_mutex.lock().unwrap_or_else(PoisonError::into_inner);
        for slot in &mut bufs[..count] {
            if let Some(buf) = pool.pop() {
                *slot = buf;
            }
        }
        Self {
            pool: pool_mutex,
            bufs,
        }
    }

    fn checkout(count: usize) -> Self {
        Self::checkout_from(&STRIPE_BUF_POOL, count)
    }
}

impl Drop for StripeBufGuard<'_> {
    fn drop(&mut self) {
        let mut pool = self.pool.lock().unwrap_or_else(PoisonError::into_inner);
        for slot in &mut self.bufs {
            if slot.capacity() == 0 {
                continue;
            }
            let mut buf = std::mem::take(slot);
            if pool.len() < MAX_JPEG_STRIPES && buf.capacity() <= MAX_POOLED_STRIPE_CAP {
                buf.clear();
                pool.push(buf);
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct DriStripe {
    scan_range: (usize, usize),
    rows: u16,
    out_bytes: usize,
}

struct DriHeader {
    sof_height_off: usize,
    scan_start: usize,
    max_h: usize,
    dri_mcus: usize,
}

struct DriPlan {
    sof_height_off: usize,
    scan_start: usize,
    stripe_count: usize,
    stripes: [DriStripe; MAX_JPEG_STRIPES],
}

const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

const fn lcm(a: usize, b: usize) -> usize {
    let Some(q) = a.checked_div(gcd(a, b)) else {
        return 0;
    };
    q * b
}

fn parse_dri_header(jpeg: &[u8]) -> Option<DriHeader> {
    let mut pos = 2_usize;
    let mut sof_height_off = None;
    let mut max_h = 0_usize;
    let mut dri_mcus = 0_usize;

    loop {
        while jpeg.get(pos) == Some(&0xFF) && jpeg.get(pos + 1) == Some(&0xFF) {
            pos += 1;
        }
        if *jpeg.get(pos)? != 0xFF {
            return None;
        }
        let marker = *jpeg.get(pos + 1)?;
        pos += 2;
        if matches!(marker, 0xD8 | 0xD9 | 0x01) || (0xD0..=0xD7).contains(&marker) {
            return None;
        }
        let seg_len = usize::from(u16::from_be_bytes([*jpeg.get(pos)?, *jpeg.get(pos + 1)?]));
        if seg_len < 2 || pos + seg_len > jpeg.len() {
            return None;
        }
        let body = pos + 2;
        match marker {
            0xC0 => {
                // Reject duplicate SOF0, non-8-bit precision, or non-3-component frames.
                if sof_height_off.is_some()
                    || seg_len != 17
                    || *jpeg.get(body)? != 8
                    || *jpeg.get(body + 5)? != 3
                {
                    return None;
                }
                let h = usize::from(u16::from_be_bytes([
                    *jpeg.get(body + 1)?,
                    *jpeg.get(body + 2)?,
                ]));
                let w = usize::from(u16::from_be_bytes([
                    *jpeg.get(body + 3)?,
                    *jpeg.get(body + 4)?,
                ]));
                if w != COLOR_WIDTH || h != COLOR_HEIGHT {
                    return None;
                }
                let mut comp_ids = [0_u8; 3];
                for (c, id_slot) in comp_ids.iter_mut().enumerate() {
                    *id_slot = *jpeg.get(body + 6 + c * 3)?;
                    let samp = *jpeg.get(body + 7 + c * 3)?;
                    let h_samp = usize::from(samp >> 4);
                    if h_samp == 0 || (samp & 0x0F) != 1 {
                        return None;
                    }
                    max_h = max_h.max(h_samp);
                }
                // Defer RGB-ID JPEGs (jpegli convention) to the standard decoder path.
                if comp_ids == *b"RGB" {
                    return None;
                }
                sof_height_off = Some(body + 1);
            }
            0xC1..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF | 0xEE => {
                // Non-baseline SOF or Adobe APP14 (potential non-YCbCr transform): use standard path.
                return None;
            }
            0xDD => {
                if seg_len != 4 {
                    return None;
                }
                dri_mcus =
                    usize::from(u16::from_be_bytes([*jpeg.get(body)?, *jpeg.get(body + 1)?]));
            }
            0xDA => {
                // Require interleaved 3-component baseline scan (`Ls = 12`, `Ns = 3`, `Ss = 0`, `Se = 63`, `AhAl = 0`).
                if seg_len != 12
                    || *jpeg.get(body)? != 3
                    || *jpeg.get(body + 7)? != 0
                    || *jpeg.get(body + 8)? != 63
                    || *jpeg.get(body + 9)? != 0
                {
                    return None;
                }
                return Some(DriHeader {
                    sof_height_off: sof_height_off?,
                    scan_start: pos + seg_len,
                    max_h,
                    dri_mcus,
                });
            }
            _ => {}
        }
        pos += seg_len;
    }
}

fn scan_dri_split_offsets(
    jpeg: &[u8],
    scan_start: usize,
    total_intervals: usize,
    split_intervals: &[usize],
) -> Option<([(usize, usize); MAX_JPEG_STRIPES], usize)> {
    let mut split_offsets = [(0_usize, 0_usize); MAX_JPEG_STRIPES];
    let mut cur_interval = 0_usize;
    let mut target_idx = 0_usize;
    let mut i = scan_start;
    let bytes_end = jpeg.len().saturating_sub(1);

    loop {
        if i + 8 <= bytes_end {
            let (words, _) = jpeg[i..bytes_end].as_chunks::<8>();
            let mut advanced = 0_usize;
            for word in words {
                let x = !u64::from_le_bytes(*word);
                let mask = x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080;
                if mask != 0 {
                    advanced += (mask.trailing_zeros() / 8) as usize;
                    break;
                }
                advanced += 8;
            }
            i += advanced;
        }
        while i < bytes_end && jpeg[i] != 0xFF {
            i += 1;
        }
        if i >= bytes_end {
            return None;
        }
        let next = jpeg[i + 1];
        if next == 0x00 || next == 0xFF {
            i += if next == 0x00 { 2 } else { 1 };
            continue;
        }
        if (0xD0..=0xD7).contains(&next) {
            if (next & 7) != u8::try_from(cur_interval & 7).ok()? {
                return None;
            }
            cur_interval += 1;
            if target_idx < split_intervals.len() && cur_interval == split_intervals[target_idx] {
                split_offsets[target_idx] = (i, i + 2);
                target_idx += 1;
            }
            i += 2;
            continue;
        }
        if next == 0xD9 {
            return (target_idx == split_intervals.len() && cur_interval + 1 == total_intervals)
                .then_some((split_offsets, i));
        }
        return None;
    }
}

/// Inspect headers and `RST0..RST7` markers of a baseline `V=1` JPEG with `DRI > 0`
/// to partition the scan into balanced, row-aligned independent slices for parallel decoding.
///
/// Performs zero heap allocations.
fn plan_dri_stripes(jpeg: &[u8]) -> Option<DriPlan> {
    if jpeg.len() < 65_536 || jpeg.get(..2) != Some(&[0xFF, 0xD8]) {
        return None;
    }
    let avail = cached_parallelism();
    let workers = if avail <= 4 {
        avail.min(2)
    } else {
        avail.saturating_sub(2).clamp(2, MAX_JPEG_STRIPES)
    };
    if workers < 2 {
        return None;
    }

    let hdr = parse_dri_header(jpeg)?;
    let mcu_w = 8_usize.checked_mul(hdr.max_h)?;
    if hdr.dri_mcus == 0 || !COLOR_WIDTH.is_multiple_of(mcu_w) || !COLOR_HEIGHT.is_multiple_of(8) {
        return None;
    }
    let mcu_cols = COLOR_WIDTH / mcu_w;
    let total_mcus = mcu_cols * (COLOR_HEIGHT / 8);
    if !total_mcus.is_multiple_of(hdr.dri_mcus) {
        return None;
    }
    let total_intervals = total_mcus / hdr.dri_mcus;
    let mcus_per_aligned_row = lcm(hdr.dri_mcus, mcu_cols);
    // `scan_dri_split_offsets` strictly verifies `RST0..RST7` modulo-8 sequencing across the
    // full JPEG, and `zune-jpeg` resets on any `Marker::RST(_)`, so stripes only need MCU-row
    // alignment rather than 8-interval alignment — giving balanced stripe heights and supporting
    // coarse DRI values cleanly.
    let intervals_per_step = mcus_per_aligned_row / hdr.dri_mcus;
    let rows_per_step = u16::try_from((intervals_per_step * hdr.dri_mcus / mcu_cols) * 8).ok()?;
    if total_intervals < intervals_per_step * 2 || rows_per_step == 0 {
        return None;
    }

    let total_steps = total_intervals / intervals_per_step;
    let n_stripes = workers.min(total_steps);
    let mut split_intervals = [0_usize; MAX_JPEG_STRIPES];
    let mut split_count = 0_usize;
    for s in 1..n_stripes {
        let clamped_step =
            ((total_steps * s + n_stripes / 2) / n_stripes).clamp(1, total_steps - 1);
        let iv = clamped_step * intervals_per_step;
        if split_count == 0 || split_intervals[split_count - 1] < iv {
            split_intervals[split_count] = iv;
            split_count += 1;
        }
    }
    if split_count == 0 {
        return None;
    }

    let (split_offsets, eoi_pos) = scan_dri_split_offsets(
        jpeg,
        hdr.scan_start,
        total_intervals,
        &split_intervals[..split_count],
    )?;

    let mut stripes = [DriStripe::default(); MAX_JPEG_STRIPES];
    let mut prev_scan = hdr.scan_start;
    let mut prev_iv = 0_usize;
    let mut rem_rows = u16::try_from(COLOR_HEIGHT).ok()?;
    for idx in 0..split_count {
        let iv = split_intervals[idx];
        let (rst_start, rst_end) = split_offsets[idx];
        let rows = u16::try_from(((iv - prev_iv) * hdr.dri_mcus / mcu_cols) * 8).ok()?;
        stripes[idx] = DriStripe {
            scan_range: (prev_scan, rst_start),
            rows,
            out_bytes: usize::from(rows) * COLOR_WIDTH * COLOR_BGRX_BYTES_PER_PIXEL,
        };
        rem_rows = rem_rows.checked_sub(rows)?;
        prev_scan = rst_end;
        prev_iv = iv;
    }
    stripes[split_count] = DriStripe {
        scan_range: (prev_scan, eoi_pos),
        rows: rem_rows,
        out_bytes: usize::from(rem_rows) * COLOR_WIDTH * COLOR_BGRX_BYTES_PER_PIXEL,
    };

    Some(DriPlan {
        sof_height_off: hdr.sof_height_off,
        scan_start: hdr.scan_start,
        stripe_count: split_count + 1,
        stripes,
    })
}

#[allow(clippy::too_many_arguments)]
fn decode_stripe(
    header_template: &[u8],
    sof_height_off: usize,
    scan_slice: &[u8],
    rows: u16,
    strict_mode: bool,
    buf: &mut Vec<u8>,
    out_bgrx: &mut [u8],
) -> Result<(), Freenect2Error> {
    buf.clear();
    let total = header_template.len() + scan_slice.len() + 2;
    if buf.capacity() < total {
        // Reserve modest growth headroom so normal frame-to-frame JPEG size jitter
        // does not trigger repeated reallocations.
        let target = total
            .checked_next_power_of_two()
            .map_or(total, |pow2| pow2.min(MAX_POOLED_STRIPE_CAP).max(total));
        buf.reserve(target);
    }
    buf.extend_from_slice(header_template);
    let h_bytes = rows.to_be_bytes();
    buf[sof_height_off] = h_bytes[0];
    buf[sof_height_off + 1] = h_bytes[1];
    buf.extend_from_slice(scan_slice);
    buf.extend_from_slice(&[0xFF, 0xD9]);

    let options = DecoderOptions::default()
        .jpeg_set_out_colorspace(ColorSpace::RGBA)
        .set_strict_mode(strict_mode);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(buf.as_slice()), options);
    decoder.decode_into(out_bgrx)?;
    swizzle_rgba_to_bgra(out_bgrx);
    Ok(())
}

fn try_decode_dri_parallel(
    jpeg: &[u8],
    out_bgrx: &mut [u8],
    strict_mode: bool,
) -> Option<Result<(), Freenect2Error>> {
    let plan = plan_dri_stripes(jpeg)?;
    let header_template = &jpeg[..plan.scan_start];
    let sof_height_off = plan.sof_height_off;
    let count = plan.stripe_count;
    let mut buf_guard = StripeBufGuard::checkout(count);

    let first_stripe = plan.stripes[0];
    let (first_out, mut rem_out) = out_bgrx.split_at_mut(first_stripe.out_bytes);
    let (first_buf_slice, rest_bufs) = buf_guard.bufs[..count].split_at_mut(1);
    let first_buf = &mut first_buf_slice[0];

    let first_err = std::thread::scope(|scope| {
        let mut handles: [Option<std::thread::ScopedJoinHandle<'_, Result<(), Freenect2Error>>>;
            MAX_JPEG_STRIPES] = std::array::from_fn(|_| None);

        for ((handle_slot, stripe), stripe_buf) in handles[1..count]
            .iter_mut()
            .zip(&plan.stripes[1..count])
            .zip(rest_bufs.iter_mut())
        {
            let (head, tail) = rem_out.split_at_mut(stripe.out_bytes);
            rem_out = tail;
            let scan = &jpeg[stripe.scan_range.0..stripe.scan_range.1];
            let rows = stripe.rows;
            *handle_slot = Some(scope.spawn(move || {
                decode_stripe(
                    header_template,
                    sof_height_off,
                    scan,
                    rows,
                    strict_mode,
                    stripe_buf,
                    head,
                )
            }));
        }

        let mut error: Option<Freenect2Error> = decode_stripe(
            header_template,
            sof_height_off,
            &jpeg[first_stripe.scan_range.0..first_stripe.scan_range.1],
            first_stripe.rows,
            strict_mode,
            first_buf,
            first_out,
        )
        .err();

        for handle in handles.into_iter().flatten() {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(err)) => {
                    if error.is_none() {
                        error = Some(err);
                    }
                }
                Err(_) => {
                    if error.is_none() {
                        error = Some(Freenect2Error::JpegDecode {
                            reason: "parallel JPEG stripe worker panicked".to_owned(),
                        });
                    }
                }
            }
        }
        error
    });

    match first_err {
        Some(err) => Some(Err(err)),
        None => Some(Ok(())),
    }
}

/// Reusable `1920x1080` `BGRX` JPEG packet processor (`TurboJpegRgbPacketProcessor`).
///
/// Pre-allocates one `1920 * 1080 * 4` (`8_294_400`-byte) `BGRX` output frame buffer at
/// initialization so [`Self::process`] reuses it across frames without reallocating the output image.
#[derive(Debug, Clone)]
pub struct RgbPacketProcessor {
    frame_buf: Box<[u8]>,
    strict_mode: bool,
}

impl RgbPacketProcessor {
    /// Create a new RGB JPEG processor with a pre-allocated `1920x1080` `BGRX` frame buffer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            frame_buf: vec![0_u8; COLOR_FRAME_BYTES].into_boxed_slice(),
            strict_mode: true,
        }
    }

    /// Create an RGB JPEG processor with configurable `zune-jpeg` strict conformance checks.
    #[must_use]
    pub fn with_strict_mode(strict_mode: bool) -> Self {
        Self {
            frame_buf: vec![0_u8; COLOR_FRAME_BYTES].into_boxed_slice(),
            strict_mode,
        }
    }

    /// Returns `true` when `zune-jpeg` strict JPEG conformance checks are enabled.
    #[must_use]
    pub const fn strict_mode(&self) -> bool {
        self.strict_mode
    }

    /// Enable or disable `zune-jpeg` strict JPEG conformance checks.
    pub const fn set_strict_mode(&mut self, strict_mode: bool) {
        self.strict_mode = strict_mode;
    }

    /// Bytes per decoded `BGRX` pixel (`4`).
    #[must_use]
    pub const fn bytes_per_pixel(&self) -> usize {
        COLOR_BGRX_BYTES_PER_PIXEL
    }

    /// Borrow the reusable `1920x1080` `BGRX` frame buffer.
    #[must_use]
    pub fn frame_buffer(&self) -> &[u8] {
        &self.frame_buf
    }

    /// Mutably borrow the reusable `1920x1080` `BGRX` frame buffer.
    pub fn frame_buffer_mut(&mut self) -> &mut [u8] {
        &mut self.frame_buf
    }

    /// Decode a `1920x1080` RGB JPEG packet into a caller-provided `BGRX` slice (`8_294_400` bytes).
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidBufferLength`], [`Freenect2Error::UnexpectedColorDimensions`],
    /// or [`Freenect2Error::JpegDecode`].
    pub fn decode_into(&self, jpeg: &[u8], out_bgrx: &mut [u8]) -> Result<(), Freenect2Error> {
        decode_rgb_jpeg_with_options(jpeg, out_bgrx, self.strict_mode)
    }

    /// Decode a `1920x1080` RGB JPEG packet into the pre-allocated internal `BGRX` buffer and
    /// return a slice view over the decoded pixels.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::UnexpectedColorDimensions`] or [`Freenect2Error::JpegDecode`].
    pub fn process(&mut self, jpeg: &[u8]) -> Result<&[u8], Freenect2Error> {
        decode_rgb_jpeg_with_options(jpeg, &mut self.frame_buf, self.strict_mode)?;
        Ok(&self.frame_buf)
    }
}

impl Default for RgbPacketProcessor {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgb_rejects_short_output_and_invalid_jpegs() {
        let mut short_out = vec![0_u8; COLOR_FRAME_BYTES - 1];
        assert_eq!(
            decode_rgb_jpeg_into(&[0xFF, 0xD8, 0xFF, 0xD9], &mut short_out),
            Err(Freenect2Error::InvalidBufferLength {
                expected: COLOR_FRAME_BYTES,
                actual: COLOR_FRAME_BYTES - 1,
            })
        );

        let mut ok_out = vec![0_u8; COLOR_FRAME_BYTES];
        assert!(matches!(
            decode_rgb_jpeg_into(&[], &mut ok_out),
            Err(Freenect2Error::JpegDecode { .. })
        ));
        assert!(matches!(
            decode_rgb_jpeg_into(b"NOT_A_JPEG", &mut ok_out),
            Err(Freenect2Error::JpegDecode { .. })
        ));
    }

    #[test]
    fn rgb_rejects_wrong_dimensions_without_touching_output() {
        let small_jpeg = build_minimal_jpeg_headers(64, 48);
        let mut out = vec![0xAA_u8; COLOR_FRAME_BYTES];
        let res = decode_rgb_jpeg_into(&small_jpeg, &mut out);
        assert_eq!(
            res,
            Err(Freenect2Error::UnexpectedColorDimensions {
                expected_width: COLOR_WIDTH,
                expected_height: COLOR_HEIGHT,
                actual_width: 64,
                actual_height: 48,
            })
        );
        assert!(out.iter().all(|&b| b == 0xAA));
    }

    #[test]
    fn rgb_processor_accessors_and_decode_into() {
        let mut proc = RgbPacketProcessor::default();
        assert_eq!(proc.bytes_per_pixel(), COLOR_BGRX_BYTES_PER_PIXEL);
        assert_eq!(proc.frame_buffer().len(), COLOR_FRAME_BYTES);
        proc.frame_buffer_mut()[0] = 0x77;
        assert_eq!(proc.frame_buffer()[0], 0x77);

        let mut out = vec![0_u8; COLOR_FRAME_BYTES];
        assert!(matches!(
            proc.decode_into(&[], &mut out),
            Err(Freenect2Error::JpegDecode { .. })
        ));
        let non_strict = RgbPacketProcessor::with_strict_mode(false);
        assert!(matches!(
            non_strict.decode_into(&[], &mut out),
            Err(Freenect2Error::JpegDecode { .. })
        ));
    }

    fn build_minimal_jpeg_headers(width: u16, height: u16) -> Vec<u8> {
        let mut jpg = Vec::new();
        jpg.extend_from_slice(&[0xFF, 0xD8]); // SOI
        // DQT (table 0, all 1s)
        jpg.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
        jpg.extend_from_slice(&[1_u8; 64]);
        // SOF0
        jpg.extend_from_slice(&[0xFF, 0xC0, 0x00, 17, 8]);
        jpg.extend_from_slice(&height.to_be_bytes());
        jpg.extend_from_slice(&width.to_be_bytes());
        jpg.extend_from_slice(&[
            3, // 3 components
            1, 0x11, 0, // Y
            2, 0x11, 0, // Cb
            3, 0x11, 0, // Cr
        ]);
        // SOS (3 components) so decode_headers stops at start of scan
        jpg.extend_from_slice(&[
            0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0x00, 0x3F, 0x00,
        ]);
        jpg.extend_from_slice(&[0xFF, 0xD9]);
        jpg
    }

    struct TestBitWriter<'a> {
        out: &'a mut Vec<u8>,
        bit_buf: u32,
        bits_in: u8,
    }

    impl TestBitWriter<'_> {
        fn push(&mut self, val: u32, cnt: u8) {
            self.bit_buf = (self.bit_buf << cnt) | (val & ((1_u32 << cnt) - 1));
            self.bits_in += cnt;
            while self.bits_in >= 8 {
                self.bits_in -= 8;
                #[allow(clippy::cast_possible_truncation)]
                let b = (self.bit_buf >> self.bits_in) as u8;
                self.out.push(b);
                if b == 0xFF {
                    self.out.push(0x00);
                }
            }
        }

        fn flush(&mut self) {
            if self.bits_in > 0 {
                let pad = 8 - self.bits_in;
                self.push((1_u32 << pad) - 1, pad);
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn build_1080p_test_jpeg(y_h: u8, y_v: u8, dri_mcus: u16) -> Vec<u8> {
        const DC_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
        const DC_SYMS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        const AC_BITS: [u8; 16] = [0, 2, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        const AC_SYMS: [u8; 6] = [0x01, 0x02, 0x00, 0x03, 0x11, 0x12];

        let mut dc_lut = [(0_u16, 0_u8); 256];
        let mut ac_lut = [(0_u16, 0_u8); 256];
        for (bits, syms, lut) in [
            (&DC_BITS, DC_SYMS.as_slice(), &mut dc_lut),
            (&AC_BITS, AC_SYMS.as_slice(), &mut ac_lut),
        ] {
            let mut code = 0_u16;
            let mut idx = 0_usize;
            for (l_idx, &cnt) in bits.iter().enumerate() {
                let len = u8::try_from(l_idx + 1).unwrap_or(16);
                for _ in 0..cnt {
                    lut[usize::from(syms[idx])] = (code, len);
                    code = code.wrapping_add(1);
                    idx += 1;
                }
                code = code.wrapping_shl(1);
            }
        }

        let mut jpg = Vec::with_capacity(200_000);
        jpg.extend_from_slice(&[0xFF, 0xD8]);
        // DQT 0
        jpg.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
        jpg.extend_from_slice(&[4_u8; 64]);
        // SOF0 1920x1080
        jpg.extend_from_slice(&[0xFF, 0xC0, 0x00, 17, 8]);
        jpg.extend_from_slice(&1080_u16.to_be_bytes());
        jpg.extend_from_slice(&1920_u16.to_be_bytes());
        jpg.extend_from_slice(&[3, 1, (y_h << 4) | y_v, 0, 2, 0x11, 0, 3, 0x11, 0]);
        // DHT DC0 + AC0
        for (tc_th, bits, syms) in [
            (0x00_u8, &DC_BITS, DC_SYMS.as_slice()),
            (0x10_u8, &AC_BITS, AC_SYMS.as_slice()),
        ] {
            let len = u16::try_from(3 + 16 + syms.len()).unwrap_or(0);
            jpg.extend_from_slice(&[0xFF, 0xC4]);
            jpg.extend_from_slice(&len.to_be_bytes());
            jpg.push(tc_th);
            jpg.extend_from_slice(bits);
            jpg.extend_from_slice(syms);
        }
        if dri_mcus > 0 {
            jpg.extend_from_slice(&[0xFF, 0xDD, 0x00, 0x04]);
            jpg.extend_from_slice(&dri_mcus.to_be_bytes());
        }
        jpg.extend_from_slice(&[
            0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0x00, 0x3F, 0x00,
        ]);

        let mcu_cols = COLOR_WIDTH / (8 * usize::from(y_h));
        let mcu_rows = COLOR_HEIGHT / (8 * usize::from(y_v));
        let total_mcus = mcu_cols * mcu_rows;
        let dri = usize::from(dri_mcus);
        let mut dc_pred = [0_i32; 3];
        let mut rst_idx = 0_u8;
        let mut bw = TestBitWriter {
            out: &mut jpg,
            bit_buf: 0,
            bits_in: 0,
        };

        for mcu in 0..total_mcus {
            let r = mcu / mcu_cols;
            let c = mcu % mcu_cols;
            let blocks = [
                (0_usize, usize::from(y_h) * usize::from(y_v)),
                (1, 1),
                (2, 1),
            ];
            for (comp, rep) in blocks {
                for rep_i in 0..rep {
                    let target = i32::try_from((r * 7 + c * 3 + comp * 11 + rep_i * 5) % 40)
                        .unwrap_or(0)
                        - 20;
                    let diff = target - dc_pred[comp];
                    dc_pred[comp] = target;
                    let (cat, bits) = if diff == 0 {
                        (0_u8, 0_u32)
                    } else {
                        let a = diff.unsigned_abs();
                        let cat = u8::try_from(32 - a.leading_zeros()).unwrap_or(11);
                        let b = if diff > 0 {
                            a
                        } else {
                            ((1_u32 << cat) - 1) - a
                        };
                        (cat, b)
                    };
                    let (code, clen) = dc_lut[usize::from(cat)];
                    bw.push(u32::from(code), clen);
                    if cat > 0 {
                        bw.push(bits, cat);
                    }
                    // Write 3 AC coefficients so output exceeds 65_536 bytes and exercises DRI split.
                    for step in 0_usize..3 {
                        let sym = if (mcu + step).is_multiple_of(2) {
                            0x02_usize
                        } else {
                            0x12_usize
                        };
                        let (ac_code, ac_len) = ac_lut[sym];
                        bw.push(u32::from(ac_code), ac_len);
                        bw.push(u32::try_from((mcu + step) & 3).unwrap_or(1), 2);
                    }
                    let (eob_code, eob_len) = ac_lut[0x00];
                    bw.push(u32::from(eob_code), eob_len);
                }
            }

            if dri > 0 && (mcu + 1).is_multiple_of(dri) && mcu + 1 < total_mcus {
                bw.flush();
                bw.out.push(0xFF);
                bw.out.push(0xD0 + (rst_idx & 7));
                rst_idx = rst_idx.wrapping_add(1);
                dc_pred = [0; 3];
            }
        }
        bw.flush();
        jpg.extend_from_slice(&[0xFF, 0xD9]);
        jpg
    }

    #[test]
    fn dri_parallel_matches_single_threaded_zune_bit_exact()
    -> Result<(), Box<dyn std::error::Error>> {
        // Cover Kinect v2 YUV422 (fine, standard, coarse DRI), YUV444 DRI, YUV420 fallback, and non-DRI.
        let cases = [
            ("yuv422_dri120", 2_u8, 1_u8, 120_u16, true),
            ("yuv422_dri40", 2, 1, 40, true),
            ("yuv422_dri1800", 2, 1, 1800, true),
            ("yuv444_dri240", 1, 1, 240, true),
            ("yuv420_dri120_fallback", 2, 2, 120, false),
            ("yuv422_nodri", 2, 1, 0, false),
        ];

        let mut par_out = vec![0_u8; COLOR_FRAME_BYTES];
        let mut ref_out = vec![0_u8; COLOR_FRAME_BYTES];

        for (label, y_h, y_v, dri, expect_plan) in cases {
            let jpeg = build_1080p_test_jpeg(y_h, y_v, dri);
            if expect_plan && cached_parallelism() >= 2 && jpeg.len() >= 65_536 {
                let plan = plan_dri_stripes(&jpeg);
                assert!(plan.is_some(), "{label}: expected DRI stripe plan");
            } else if !expect_plan {
                assert!(
                    plan_dri_stripes(&jpeg).is_none(),
                    "{label}: expected fallback"
                );
            }

            // Reference single-threaded decode directly through zune-jpeg + RGBA->BGRA swizzle.
            let options = DecoderOptions::default()
                .jpeg_set_out_colorspace(ColorSpace::RGBA)
                .set_strict_mode(true);
            let mut dec = JpegDecoder::new_with_options(ZCursor::new(&jpeg), options);
            dec.decode_into(&mut ref_out)?;
            swizzle_rgba_to_bgra(&mut ref_out);

            decode_rgb_jpeg_into(&jpeg, &mut par_out)?;
            assert_eq!(
                par_out, ref_out,
                "{label}: parallel decode diverged from single-threaded"
            );
        }
        Ok(())
    }

    #[test]
    fn stripe_buf_pool_reuses_capacity_without_reallocating() {
        let local_pool = Mutex::new(Vec::new());
        let ptrs_first: Vec<*const u8>;
        let caps_first: Vec<usize>;
        {
            let mut guard = StripeBufGuard::checkout_from(&local_pool, 3);
            for (i, buf) in guard.bufs[..3].iter_mut().enumerate() {
                buf.reserve(40_000 + i * 1024);
                buf.extend_from_slice(&[0xAB; 128]);
            }
            ptrs_first = guard.bufs[..3].iter().map(Vec::as_ptr).collect();
            caps_first = guard.bufs[..3].iter().map(Vec::capacity).collect();
        }
        {
            let guard = StripeBufGuard::checkout_from(&local_pool, 3);
            // Buffers return in LIFO order with identical allocations, zero len, preserved capacity.
            for idx in 0..3 {
                assert_eq!(guard.bufs[idx].len(), 0);
                assert_eq!(guard.bufs[idx].as_ptr(), ptrs_first[2 - idx]);
                assert_eq!(guard.bufs[idx].capacity(), caps_first[2 - idx]);
            }
        }
    }
}
