#![forbid(unsafe_code)]

#[cfg(any(feature = "rusb", feature = "nusb"))]
use std::ops::Range;

use crate::error::{Freenect2Error, ProtocolError};
use crate::protocol::LeReader;
use crate::rgb::RgbPacketProcessor;

/// Wire byte length of [`RawRgbPacketHeader`] (`8` bytes).
pub const RGB_RAW_PACKET_HEADER_SIZE: usize = 8;

/// Wire byte length of [`RgbPacketFooter`] (`56` bytes).
pub const RGB_PACKET_FOOTER_SIZE: usize = 56;

/// Combined size of [`RawRgbPacketHeader`] + [`RgbPacketFooter`] (`64` bytes).
pub const RGB_PACKET_MIN_TOTAL_SIZE: usize = RGB_RAW_PACKET_HEADER_SIZE + RGB_PACKET_FOOTER_SIZE;

/// Magic word `'BBBB'` (`0x4242_4242`) used in [`RawRgbPacketHeader`] and [`RgbPacketFooter::magic_footer`].
pub const RGB_PACKET_MAGIC_BBBB: u32 = 0x4242_4242;

/// Magic word `'9999'` (`0x3939_3939`) used in [`RgbPacketFooter::magic_header`].
pub const RGB_PACKET_MAGIC_9999: u32 = 0x3939_3939;

/// Pre-allocated stream reassembly buffer capacity matching `RgbPacketStreamParser` (`2 MiB`).
pub const RGB_STREAM_BUFFER_CAPACITY: usize = 2 * 1024 * 1024;

/// 8-byte header at the start of each Kinect v2 bulk RGB packet (`RawRgbPacket`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawRgbPacketHeader {
    /// Monotonic RGB frame sequence number.
    pub sequence: u32,
    /// Wire header magic word (`0x4242_4242` `'BBBB'`).
    pub magic_header: u32,
}

impl RawRgbPacketHeader {
    /// Serialized header byte length (`8`).
    pub const SIZE: usize = RGB_RAW_PACKET_HEADER_SIZE;

    /// Parse an 8-byte little-endian [`RawRgbPacketHeader`] from `buf`.
    ///
    /// # Errors
    ///
    /// Returns [`ProtocolError::PacketTooShort`] if `buf.len() < 8`.
    pub fn parse(buf: &[u8]) -> Result<Self, ProtocolError> {
        if buf.len() < Self::SIZE {
            return Err(ProtocolError::PacketTooShort {
                min: Self::SIZE,
                actual: buf.len(),
            });
        }
        let mut reader = LeReader::new(buf);
        Ok(Self {
            sequence: reader.read_u32()?,
            magic_header: reader.read_u32()?,
        })
    }

    /// Encode this header in little-endian wire order into `out` (`len >= 8`).
    ///
    /// # Errors
    ///
    /// Returns [`ProtocolError::OutputBufferTooSmall`] if `out.len() < 8`.
    pub fn encode(&self, out: &mut [u8]) -> Result<usize, ProtocolError> {
        if out.len() < Self::SIZE {
            return Err(ProtocolError::OutputBufferTooSmall {
                required: Self::SIZE,
                actual: out.len(),
            });
        }
        out[0..4].copy_from_slice(&self.sequence.to_le_bytes());
        out[4..8].copy_from_slice(&self.magic_header.to_le_bytes());
        Ok(Self::SIZE)
    }
}

/// 56-byte trailing footer on each Kinect v2 bulk RGB packet (`RgbPacketFooter`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RgbPacketFooter {
    /// Leading footer magic word (`0x3939_3939` `'9999'`).
    pub magic_header: u32,
    /// Frame sequence number (validated against [`RawRgbPacketHeader::sequence`]).
    pub sequence: u32,
    /// Trailing `'ZZZZ...'` filler byte count after the `0..=3`-byte `0xA5` alignment padding.
    pub filler_length: u32,
    /// Reserved word (`unknown1`).
    pub unknown1: u32,
    /// Reserved word (`unknown2`).
    pub unknown2: u32,
    /// Hardware device timestamp.
    pub timestamp: u32,
    /// Reported color camera exposure.
    pub exposure: f32,
    /// Reported color camera analog/digital gain.
    pub gain: f32,
    /// Trailing footer magic word (`0x4242_4242` `'BBBB'`).
    pub magic_footer: u32,
    /// Declared total bulk packet length (`header + jpeg + align + filler + footer`).
    pub packet_size: u32,
    /// Reported color camera gamma.
    pub gamma: f32,
    /// Trailing reserved words (`unknown4[3]`).
    pub unknown4: [u32; 3],
}

impl RgbPacketFooter {
    /// Serialized footer byte length (`56`).
    pub const SIZE: usize = RGB_PACKET_FOOTER_SIZE;

    /// Parse a 56-byte little-endian [`RgbPacketFooter`] from `buf`.
    ///
    /// # Errors
    ///
    /// Returns [`ProtocolError::PacketTooShort`] if `buf.len() < 56`.
    pub fn parse(buf: &[u8]) -> Result<Self, ProtocolError> {
        if buf.len() < Self::SIZE {
            return Err(ProtocolError::PacketTooShort {
                min: Self::SIZE,
                actual: buf.len(),
            });
        }
        let mut reader = LeReader::new(buf);
        Ok(Self {
            magic_header: reader.read_u32()?,
            sequence: reader.read_u32()?,
            filler_length: reader.read_u32()?,
            unknown1: reader.read_u32()?,
            unknown2: reader.read_u32()?,
            timestamp: reader.read_u32()?,
            exposure: reader.read_f32()?,
            gain: reader.read_f32()?,
            magic_footer: reader.read_u32()?,
            packet_size: reader.read_u32()?,
            gamma: reader.read_f32()?,
            unknown4: [reader.read_u32()?, reader.read_u32()?, reader.read_u32()?],
        })
    }

    /// Encode this footer in little-endian wire order into `out` (`len >= 56`).
    ///
    /// # Errors
    ///
    /// Returns [`ProtocolError::OutputBufferTooSmall`] if `out.len() < 56`.
    pub fn encode(&self, out: &mut [u8]) -> Result<usize, ProtocolError> {
        if out.len() < Self::SIZE {
            return Err(ProtocolError::OutputBufferTooSmall {
                required: Self::SIZE,
                actual: out.len(),
            });
        }
        out[0..4].copy_from_slice(&self.magic_header.to_le_bytes());
        out[4..8].copy_from_slice(&self.sequence.to_le_bytes());
        out[8..12].copy_from_slice(&self.filler_length.to_le_bytes());
        out[12..16].copy_from_slice(&self.unknown1.to_le_bytes());
        out[16..20].copy_from_slice(&self.unknown2.to_le_bytes());
        out[20..24].copy_from_slice(&self.timestamp.to_le_bytes());
        out[24..28].copy_from_slice(&self.exposure.to_bits().to_le_bytes());
        out[28..32].copy_from_slice(&self.gain.to_bits().to_le_bytes());
        out[32..36].copy_from_slice(&self.magic_footer.to_le_bytes());
        out[36..40].copy_from_slice(&self.packet_size.to_le_bytes());
        out[40..44].copy_from_slice(&self.gamma.to_bits().to_le_bytes());
        out[44..48].copy_from_slice(&self.unknown4[0].to_le_bytes());
        out[48..52].copy_from_slice(&self.unknown4[1].to_le_bytes());
        out[52..56].copy_from_slice(&self.unknown4[2].to_le_bytes());
        Ok(Self::SIZE)
    }
}

/// Borrowed view over one assembled Kinect v2 RGB JPEG packet (`RgbPacket`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RgbStreamPacket<'a> {
    /// Frame sequence number.
    pub sequence: u32,
    /// Hardware device timestamp.
    pub timestamp: u32,
    /// Color camera exposure value from footer.
    pub exposure: f32,
    /// Color camera gain value from footer.
    pub gain: f32,
    /// Color camera gamma value from footer.
    pub gamma: f32,
    /// Extracted JPEG payload ending at `[0xFF, 0xD9]` EOI.
    pub jpeg: &'a [u8],
}

/// Metadata and mutable backing buffer passed to `RgbPacketStreamParser::feed_with_ready_swap`
/// so callers can `O(1)`-swap the `2 MiB` buffer without copying the JPEG payload.
#[cfg(any(feature = "rusb", feature = "nusb"))]
pub(crate) struct RgbSwapPacket<'a> {
    pub(crate) sequence: u32,
    pub(crate) timestamp: u32,
    pub(crate) exposure: f32,
    pub(crate) gain: f32,
    pub(crate) gamma: f32,
    pub(crate) jpeg_range: Range<usize>,
    pub(crate) buf: &'a mut Box<[u8]>,
}

/// Loss and error telemetry accumulated by [`RgbPacketStreamParser`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RgbPacketStats {
    /// Complete RGB JPEG packets delivered to the consumer.
    pub completed_frames: u64,
    /// Valid packets skipped because the consumer reported `ready = false`.
    pub skipped_not_ready: u64,
    /// Buffer resets triggered by exceeding the `2 MiB` packet buffer capacity.
    pub overflow_resets: u64,
    /// Buffer resets triggered by `packet_size` or `sequence` mismatch.
    pub header_mismatch_resets: u64,
    /// Buffer resets triggered when `filler_length` exceeded payload bytes.
    pub filler_error_resets: u64,
    /// Buffer resets triggered when no JPEG EOI (`0xFF 0xD9`) appeared in `0..=3` alignment bytes.
    pub missing_eoi_resets: u64,
    /// Total frame sequence gaps observed across emitted frames.
    pub lost_packets: u64,
}

/// Streaming reassembler for Kinect v2 bulk RGB JPEG packets (`RgbPacketStreamParser`).
///
/// Pre-allocates one `2 MiB` (`2_097_152`-byte) buffer at construction so [`Self::feed`] and
/// [`Self::feed_with_ready`] perform zero per-frame heap allocations.
#[derive(Debug, Clone)]
pub struct RgbPacketStreamParser {
    buf: Box<[u8]>,
    len: usize,
    last_emitted_sequence: Option<u32>,
    stats: RgbPacketStats,
    skipping_frame: bool,
    skip_tail: [u8; RGB_PACKET_FOOTER_SIZE],
    skip_tail_len: usize,
}

impl RgbPacketStreamParser {
    /// Construct a new RGB packet stream parser with a pre-allocated `2 MiB` buffer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: vec![0_u8; RGB_STREAM_BUFFER_CAPACITY].into_boxed_slice(),
            len: 0,
            last_emitted_sequence: None,
            stats: RgbPacketStats::default(),
            skipping_frame: false,
            skip_tail: [0_u8; RGB_PACKET_FOOTER_SIZE],
            skip_tail_len: 0,
        }
    }

    /// Reset buffered stream state while retaining the pre-allocated `2 MiB` buffer.
    pub fn reset(&mut self) {
        self.len = 0;
        self.last_emitted_sequence = None;
        self.stats = RgbPacketStats::default();
        self.skipping_frame = false;
        self.skip_tail_len = 0;
    }

    /// Current buffered byte length (`0..=2_097_152`).
    #[must_use]
    pub const fn buffered_len(&self) -> usize {
        self.len
    }

    /// Accumulated frame, gap, and error statistics.
    #[must_use]
    pub const fn stats(&self) -> RgbPacketStats {
        self.stats
    }

    /// Feed one USB bulk transfer chunk, invoking `on_packet` when a valid JPEG frame completes.
    ///
    /// Zero heap allocations.
    pub fn feed(&mut self, chunk: &[u8], on_packet: impl FnMut(RgbStreamPacket<'_>)) {
        self.feed_with_ready(chunk, true, on_packet);
    }

    /// Feed one USB bulk transfer chunk with explicit consumer readiness (`processor_->ready()`).
    ///
    /// Zero heap allocations.
    pub fn feed_with_ready(
        &mut self,
        chunk: &[u8],
        ready: bool,
        mut on_packet: impl FnMut(RgbStreamPacket<'_>),
    ) {
        self.feed_inner(
            chunk,
            true,
            || ready,
            |sequence, timestamp, exposure, gain, gamma, jpeg_start, jpeg_end, buf| {
                on_packet(RgbStreamPacket {
                    sequence,
                    timestamp,
                    exposure,
                    gain,
                    gamma,
                    jpeg: &buf[jpeg_start..jpeg_end],
                });
            },
        );
    }

    /// Feed one USB bulk transfer chunk, skipping full-frame copies when `has_consumer` is `false`
    /// while preserving frame-boundary synchronization via the 56-byte trailing footer.
    ///
    /// Zero heap allocations.
    pub fn feed_if_active(
        &mut self,
        chunk: &[u8],
        has_consumer: bool,
        mut on_packet: impl FnMut(RgbStreamPacket<'_>),
    ) {
        self.feed_inner(
            chunk,
            has_consumer,
            || has_consumer,
            |sequence, timestamp, exposure, gain, gamma, jpeg_start, jpeg_end, buf| {
                on_packet(RgbStreamPacket {
                    sequence,
                    timestamp,
                    exposure,
                    gain,
                    gamma,
                    jpeg: &buf[jpeg_start..jpeg_end],
                });
            },
        );
    }

    /// Feed one USB bulk transfer chunk with lazy readiness evaluation and `O(1)` mutable access
    /// to the `2 MiB` reassembly buffer so live workers can swap buffers with zero JPEG copy.
    ///
    /// When `has_consumer` is `false`, bulk payload bytes are not copied into the `2 MiB` buffer;
    /// only the trailing 56-byte footer window is inspected to remain synchronized to frame
    /// boundaries.
    ///
    /// If `on_packet` swaps `pkt.buf`, the replacement slice MUST have length
    /// [`RGB_STREAM_BUFFER_CAPACITY`].
    #[cfg(any(feature = "rusb", feature = "nusb"))]
    pub(crate) fn feed_with_ready_swap(
        &mut self,
        chunk: &[u8],
        has_consumer: bool,
        is_ready: impl FnMut() -> bool,
        mut on_packet: impl FnMut(RgbSwapPacket<'_>),
    ) {
        self.feed_inner(
            chunk,
            has_consumer,
            is_ready,
            |sequence, timestamp, exposure, gain, gamma, jpeg_start, jpeg_end, buf| {
                on_packet(RgbSwapPacket {
                    sequence,
                    timestamp,
                    exposure,
                    gain,
                    gamma,
                    jpeg_range: jpeg_start..jpeg_end,
                    buf,
                });
            },
        );
    }

    const fn reset_skip_state(&mut self) {
        self.len = 0;
        self.skipping_frame = false;
        self.skip_tail_len = 0;
    }

    fn feed_skip_chunk(&mut self, chunk: &[u8]) {
        let Some(new_len) = self.len.checked_add(chunk.len()) else {
            self.reset_skip_state();
            self.stats.overflow_resets += 1;
            return;
        };
        if new_len > self.buf.len() {
            self.reset_skip_state();
            self.stats.overflow_resets += 1;
            return;
        }
        self.len = new_len;

        let ftr_opt: Option<&[u8]> = if chunk.len() >= RGB_PACKET_FOOTER_SIZE {
            Some(&chunk[chunk.len() - RGB_PACKET_FOOTER_SIZE..])
        } else {
            let keep = self.skip_tail_len.min(RGB_PACKET_FOOTER_SIZE - chunk.len());
            let src_start = self.skip_tail_len - keep;
            self.skip_tail.copy_within(src_start..self.skip_tail_len, 0);
            self.skip_tail[keep..keep + chunk.len()].copy_from_slice(chunk);
            self.skip_tail_len = keep + chunk.len();
            (self.skip_tail_len == RGB_PACKET_FOOTER_SIZE).then_some(&self.skip_tail[..])
        };

        let footer_match = if self.len > RGB_PACKET_MIN_TOTAL_SIZE {
            ftr_opt.and_then(|ftr| {
                if ftr[0..4] == RGB_PACKET_MAGIC_9999.to_le_bytes()
                    && ftr[32..36] == RGB_PACKET_MAGIC_BBBB.to_le_bytes()
                {
                    Some(u32::from_le_bytes([ftr[36], ftr[37], ftr[38], ftr[39]]))
                } else {
                    None
                }
            })
        } else {
            None
        };

        if let Some(ftr_packet_size) = footer_match {
            if self.len == ftr_packet_size as usize {
                self.stats.skipped_not_ready += 1;
            } else {
                self.stats.header_mismatch_resets += 1;
            }
            self.reset_skip_state();
            return;
        }

        if chunk.len() >= RGB_PACKET_FOOTER_SIZE {
            self.skip_tail
                .copy_from_slice(&chunk[chunk.len() - RGB_PACKET_FOOTER_SIZE..]);
            self.skip_tail_len = RGB_PACKET_FOOTER_SIZE;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn feed_inner(
        &mut self,
        chunk: &[u8],
        has_consumer: bool,
        mut is_ready: impl FnMut() -> bool,
        mut on_packet: impl FnMut(u32, u32, f32, f32, f32, usize, usize, &mut Box<[u8]>),
    ) {
        if chunk.is_empty() {
            return;
        }

        if !self.skipping_frame && !has_consumer {
            let keep = self.len.min(RGB_PACKET_FOOTER_SIZE);
            self.skip_tail[..keep].copy_from_slice(&self.buf[self.len - keep..self.len]);
            self.skip_tail_len = keep;
            self.skipping_frame = true;
        }
        if self.skipping_frame {
            self.feed_skip_chunk(chunk);
            return;
        }

        let Some(new_len) = self.len.checked_add(chunk.len()) else {
            self.len = 0;
            self.stats.overflow_resets += 1;
            return;
        };
        if new_len > self.buf.len() {
            self.len = 0;
            self.stats.overflow_resets += 1;
            return;
        }

        self.buf[self.len..new_len].copy_from_slice(chunk);
        self.len = new_len;

        if self.len <= RGB_PACKET_MIN_TOTAL_SIZE {
            return;
        }

        // Fast reject on intermediate bulk chunks: check the two 4-byte footer magic words
        // (`'9999'` at offset 0 and `'BBBB'` at offset 32) before parsing any remaining fields.
        let ftr = &self.buf[self.len - RGB_PACKET_FOOTER_SIZE..self.len];
        if ftr[0..4] != RGB_PACKET_MAGIC_9999.to_le_bytes()
            || ftr[32..36] != RGB_PACKET_MAGIC_BBBB.to_le_bytes()
        {
            return;
        }

        let ftr_sequence = u32::from_le_bytes([ftr[4], ftr[5], ftr[6], ftr[7]]);
        let ftr_filler_length = u32::from_le_bytes([ftr[8], ftr[9], ftr[10], ftr[11]]);
        let ftr_timestamp = u32::from_le_bytes([ftr[20], ftr[21], ftr[22], ftr[23]]);
        let ftr_exposure = f32::from_le_bytes([ftr[24], ftr[25], ftr[26], ftr[27]]);
        let ftr_gain = f32::from_le_bytes([ftr[28], ftr[29], ftr[30], ftr[31]]);
        let ftr_packet_size = u32::from_le_bytes([ftr[36], ftr[37], ftr[38], ftr[39]]);
        let ftr_gamma = f32::from_le_bytes([ftr[40], ftr[41], ftr[42], ftr[43]]);

        let hdr_sequence = u32::from_le_bytes([self.buf[0], self.buf[1], self.buf[2], self.buf[3]]);

        if self.len != ftr_packet_size as usize || hdr_sequence != ftr_sequence {
            self.len = 0;
            self.stats.header_mismatch_resets += 1;
            return;
        }

        let payload_space = self.len - RGB_PACKET_MIN_TOTAL_SIZE;
        if payload_space < ftr_filler_length as usize {
            self.len = 0;
            self.stats.filler_error_resets += 1;
            return;
        }

        let length_no_filler = payload_space - ftr_filler_length as usize;
        let jpeg_length = {
            let jpeg_buf = &self.buf
                [RGB_RAW_PACKET_HEADER_SIZE..RGB_RAW_PACKET_HEADER_SIZE + length_no_filler];
            let mut found = 0_usize;
            for i in 0..4 {
                if length_no_filler < i + 2 {
                    break;
                }
                let eoi = length_no_filler - i;
                if jpeg_buf[eoi - 2] == 0xFF && jpeg_buf[eoi - 1] == 0xD9 {
                    found = eoi;
                }
            }
            found
        };

        if jpeg_length == 0 {
            self.len = 0;
            self.stats.missing_eoi_resets += 1;
            return;
        }

        if is_ready() {
            self.record_completed_sequence(hdr_sequence);
            on_packet(
                hdr_sequence,
                ftr_timestamp,
                ftr_exposure,
                ftr_gain,
                ftr_gamma,
                RGB_RAW_PACKET_HEADER_SIZE,
                RGB_RAW_PACKET_HEADER_SIZE + jpeg_length,
                &mut self.buf,
            );
        } else {
            self.stats.skipped_not_ready += 1;
        }

        self.len = 0;
    }

    /// Feed one bulk chunk and, if an RGB JPEG packet completes, decode it into `processor`'s
    /// pre-allocated `1920x1080` `BGRX` frame buffer without allocating output frame memory.
    ///
    /// Returns `Ok(Some(sequence))` when a frame completed and decoded, `Ok(None)` otherwise.
    ///
    /// # Errors
    ///
    /// Propagates any [`Freenect2Error`] from [`RgbPacketProcessor::process`].
    pub fn feed_into_processor(
        &mut self,
        chunk: &[u8],
        processor: &mut RgbPacketProcessor,
    ) -> Result<Option<u32>, Freenect2Error> {
        let mut decode_res: Result<Option<u32>, Freenect2Error> = Ok(None);
        self.feed(chunk, |pkt| {
            decode_res = processor.process(pkt.jpeg).map(|_| Some(pkt.sequence));
        });
        decode_res
    }

    fn record_completed_sequence(&mut self, sequence: u32) {
        if let Some(prev) = self.last_emitted_sequence {
            let expected = prev.wrapping_add(1);
            let gap = sequence.wrapping_sub(expected);
            if gap > 0 && gap < (u32::MAX / 2) {
                self.stats.lost_packets += u64::from(gap);
            }
        }
        self.last_emitted_sequence = Some(sequence);
        self.stats.completed_frames += 1;
    }
}

impl Default for RgbPacketStreamParser {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn build_rgb_wire_packet(
        header_seq: u32,
        footer_seq: u32,
        jpeg: &[u8],
        align_pad: usize,
        filler_len: usize,
        packet_size_override: Option<u32>,
    ) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let total = RGB_RAW_PACKET_HEADER_SIZE
            + jpeg.len()
            + align_pad
            + filler_len
            + RGB_PACKET_FOOTER_SIZE;
        let mut out = Vec::with_capacity(total);
        let mut hdr_bytes = [0_u8; RGB_RAW_PACKET_HEADER_SIZE];
        RawRgbPacketHeader {
            sequence: header_seq,
            magic_header: RGB_PACKET_MAGIC_BBBB,
        }
        .encode(&mut hdr_bytes)?;
        out.extend_from_slice(&hdr_bytes);
        out.extend_from_slice(jpeg);
        out.resize(out.len() + align_pad, 0xA5);
        out.resize(out.len() + filler_len, b'Z');

        let mut ftr_bytes = [0_u8; RGB_PACKET_FOOTER_SIZE];
        RgbPacketFooter {
            magic_header: RGB_PACKET_MAGIC_9999,
            sequence: footer_seq,
            filler_length: u32::try_from(filler_len)?,
            unknown1: 0,
            unknown2: 0,
            timestamp: 77_889,
            exposure: 12.5,
            gain: 1.25,
            magic_footer: RGB_PACKET_MAGIC_BBBB,
            packet_size: packet_size_override.unwrap_or(u32::try_from(total)?),
            gamma: 2.2,
            unknown4: [0; 3],
        }
        .encode(&mut ftr_bytes)?;
        out.extend_from_slice(&ftr_bytes);
        Ok(out)
    }

    #[test]
    fn header_footer_roundtrip_and_short_rejections() -> TestResult {
        let hdr = RawRgbPacketHeader {
            sequence: 9,
            magic_header: RGB_PACKET_MAGIC_BBBB,
        };
        let mut hbuf = [0_u8; RGB_RAW_PACKET_HEADER_SIZE];
        hdr.encode(&mut hbuf)?;
        assert_eq!(RawRgbPacketHeader::parse(&hbuf)?, hdr);
        assert_eq!(
            RawRgbPacketHeader::parse(&hbuf[..7]),
            Err(ProtocolError::PacketTooShort { min: 8, actual: 7 })
        );

        let ftr = RgbPacketFooter {
            magic_header: RGB_PACKET_MAGIC_9999,
            sequence: 9,
            filler_length: 12,
            unknown1: 0,
            unknown2: 0,
            timestamp: 1000,
            exposure: -0.0,
            gain: 1.5,
            magic_footer: RGB_PACKET_MAGIC_BBBB,
            packet_size: 200,
            gamma: 3.125,
            unknown4: [1, 2, 3],
        };
        let mut fbuf = [0_u8; RGB_PACKET_FOOTER_SIZE];
        ftr.encode(&mut fbuf)?;
        let parsed = RgbPacketFooter::parse(&fbuf)?;
        assert_eq!(parsed.exposure.to_bits(), (-0.0_f32).to_bits());
        assert_eq!(parsed.unknown4, [1, 2, 3]);
        assert_eq!(
            RgbPacketFooter::parse(&fbuf[..55]),
            Err(ProtocolError::PacketTooShort {
                min: 56,
                actual: 55
            })
        );
        Ok(())
    }

    #[test]
    fn eoi_alignment_fragmentation_and_error_resets() -> TestResult {
        let mut parser = RgbPacketStreamParser::new();
        let fake_jpeg = [0xFF, 0xD8, 0x11, 0x22, 0x33, 0xFF, 0xD9];

        for align in 0..=3 {
            let wire = build_rgb_wire_packet(
                10 + u32::try_from(align)?,
                10 + u32::try_from(align)?,
                &fake_jpeg,
                align,
                16,
                None,
            )?;
            let mut got = Vec::new();
            for chunk in wire.chunks(17) {
                parser.feed(&[], |_| {});
                parser.feed(chunk, |pkt| {
                    got.push((pkt.sequence, pkt.jpeg.to_vec()));
                });
            }
            assert_eq!(got.len(), 1, "align={align}");
            assert_eq!(got[0].1, fake_jpeg);
        }

        // Sequence mismatch resets buffer.
        let bad_seq = build_rgb_wire_packet(20, 21, &fake_jpeg, 1, 4, None)?;
        parser.feed(&bad_seq, |_| {});
        assert_eq!(parser.stats().header_mismatch_resets, 1);
        assert_eq!(parser.buffered_len(), 0);

        // Overflow resets buffer.
        let big = vec![0xAA; RGB_STREAM_BUFFER_CAPACITY + 1];
        parser.feed(&big, |_| {});
        assert_eq!(parser.stats().overflow_resets, 1);
        assert_eq!(parser.buffered_len(), 0);

        // Verify wraparound u32::MAX -> 0 does not report lost packets, and swap transfers pointer.
        parser.reset();
        let p_max = build_rgb_wire_packet(u32::MAX, u32::MAX, &fake_jpeg, 2, 8, None)?;
        let p_zero = build_rgb_wire_packet(0, 0, &fake_jpeg, 1, 12, None)?;
        let mut seqs = Vec::new();
        parser.feed(&p_max, |pkt| seqs.push(pkt.sequence));
        #[cfg(any(feature = "rusb", feature = "nusb"))]
        {
            let mut spare = vec![0_u8; RGB_STREAM_BUFFER_CAPACITY].into_boxed_slice();
            let spare_ptr = spare.as_ptr();
            let mut swapped_range = 0..0;
            parser.feed_with_ready_swap(
                &p_zero,
                true,
                || true,
                |pkt| {
                    seqs.push(pkt.sequence);
                    swapped_range = pkt.jpeg_range;
                    std::mem::swap(pkt.buf, &mut spare);
                },
            );
            assert_ne!(spare.as_ptr(), spare_ptr);
            assert_eq!(&spare[swapped_range], fake_jpeg);
        }
        #[cfg(not(any(feature = "rusb", feature = "nusb")))]
        parser.feed(&p_zero, |pkt| seqs.push(pkt.sequence));

        assert_eq!(seqs, vec![u32::MAX, 0]);
        assert_eq!(parser.stats().lost_packets, 0);
        assert_eq!(parser.stats().completed_frames, 2);
        Ok(())
    }

    #[test]
    fn inactive_consumer_short_circuit_preserves_frame_sync() -> TestResult {
        let mut parser = RgbPacketStreamParser::new();
        let jpeg1 = [0xFF, 0xD8, 0xAA, 0xBB, 0xCC, 0xFF, 0xD9];
        let jpeg2 = [0xFF, 0xD8, 0x11, 0x22, 0x33, 0x44, 0xFF, 0xD9];
        let jpeg3 = [0xFF, 0xD8, 0x55, 0x66, 0x77, 0x88, 0x99, 0xFF, 0xD9];

        let wire1 = build_rgb_wire_packet(100, 100, &jpeg1, 2, 128, None)?;
        let wire2 = build_rgb_wire_packet(101, 101, &jpeg2, 1, 64, None)?;
        let wire3 = build_rgb_wire_packet(102, 102, &jpeg3, 3, 256, None)?;

        let mut emitted = Vec::new();
        // Frame 1: inactive consumer across small chunks splitting the 56-byte footer.
        for chunk in wire1.chunks(19) {
            parser.feed_if_active(chunk, false, |pkt| {
                emitted.push((pkt.sequence, pkt.jpeg.to_vec()));
            });
        }
        assert_eq!(emitted, Vec::new());
        assert_eq!(parser.stats().skipped_not_ready, 1);
        assert_eq!(parser.buffered_len(), 0);

        // Frame 2: starts inactive, becomes active mid-frame -> finishes skipping frame 2 cleanly.
        let split = wire2.len() / 2;
        parser.feed_if_active(&wire2[..split], false, |pkt| {
            emitted.push((pkt.sequence, pkt.jpeg.to_vec()));
        });
        parser.feed_if_active(&wire2[split..], true, |pkt| {
            emitted.push((pkt.sequence, pkt.jpeg.to_vec()));
        });
        assert_eq!(emitted, Vec::new());
        assert_eq!(parser.stats().skipped_not_ready, 2);
        assert_eq!(parser.buffered_len(), 0);

        // Frame 3: active consumer receives complete frame 3 byte-exact!
        for chunk in wire3.chunks(31) {
            parser.feed_if_active(chunk, true, |pkt| {
                emitted.push((pkt.sequence, pkt.jpeg.to_vec()));
            });
        }
        assert_eq!(emitted.len(), 1);
        assert_eq!(emitted[0].0, 102);
        assert_eq!(emitted[0].1, jpeg3);

        // Transition active -> inactive mid-frame also finishes cleanly and syncs next frame.
        emitted.clear();
        let split3 = wire3.len() - 10;
        parser.feed_if_active(&wire3[..split3], true, |pkt| {
            emitted.push((pkt.sequence, pkt.jpeg.to_vec()));
        });
        parser.feed_if_active(&wire3[split3..], false, |pkt| {
            emitted.push((pkt.sequence, pkt.jpeg.to_vec()));
        });
        assert_eq!(emitted, Vec::new());
        assert_eq!(parser.stats().skipped_not_ready, 3);
        assert_eq!(parser.buffered_len(), 0);
        parser.feed_if_active(&wire1, true, |pkt| {
            emitted.push((pkt.sequence, pkt.jpeg.to_vec()));
        });
        assert_eq!(emitted.len(), 1);
        assert_eq!(emitted[0].0, 100);
        assert_eq!(emitted[0].1, jpeg1);
        Ok(())
    }
}
