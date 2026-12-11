#![forbid(unsafe_code)]

use crate::error::{Freenect2Error, ProtocolError};
use crate::protocol::LeReader;
use crate::tof_cpu::{
    CpuDepthPacketProcessor, DEPTH_PACKET_BYTES, DEPTH_PACKET_SUBFRAMES, DEPTH_SUBFRAME_BYTES,
};

/// Wire byte length of [`DepthSubPacketFooter`] (`6 * 4 + 32 * 4 = 152` bytes).
pub const DEPTH_SUBPACKET_FOOTER_SIZE: usize = 152;

/// Expected byte length when a sub-packet finishes in a single transfer (`298_496 + 152 = 298_648`).
pub const DEPTH_SUBPACKET_FULL_SIZE: usize = DEPTH_SUBFRAME_BYTES + DEPTH_SUBPACKET_FOOTER_SIZE;

/// Bitmask indicating all `10` sub-frames (`0..=9`) have been collected (`0x3FF`).
pub const DEPTH_ALL_SUBSEQUENCES_MASK: u32 = (1_u32 << DEPTH_PACKET_SUBFRAMES) - 1;

/// Packet-loss accounting cadence matching `DepthPacketStreamParser::onDataReceived` (`30`).
pub const DEPTH_PACKET_LOSS_INTERVAL: u32 = 30;

/// 152-byte trailing footer on each Kinect v2 isochronous IR/depth sub-frame (`DepthSubPacketFooter`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthSubPacketFooter {
    /// First magic word (`magic0`).
    pub magic0: u32,
    /// Second magic word (`magic1`).
    pub magic1: u32,
    /// Hardware device timestamp.
    pub timestamp: u32,
    /// Frame sequence number.
    pub sequence: u32,
    /// Sub-frame index within the frame (`0..=9`).
    pub subsequence: u32,
    /// Payload byte length (`298_496` for valid `512x424` 11-bit sub-frames).
    pub length: u32,
    /// Trailing 32 diagnostic/status words (`fields[32]`).
    pub fields: [u32; 32],
}

impl DepthSubPacketFooter {
    /// Serialized footer length in bytes (`152`).
    pub const SIZE: usize = DEPTH_SUBPACKET_FOOTER_SIZE;

    /// Parse a little-endian [`DepthSubPacketFooter`] from `buf` (`len >= 152`).
    ///
    /// # Errors
    ///
    /// Returns [`ProtocolError::PacketTooShort`] if `buf.len() < 152`.
    pub fn parse(buf: &[u8]) -> Result<Self, ProtocolError> {
        if buf.len() < Self::SIZE {
            return Err(ProtocolError::PacketTooShort {
                min: Self::SIZE,
                actual: buf.len(),
            });
        }
        let mut reader = LeReader::new(buf);
        let magic0 = reader.read_u32()?;
        let magic1 = reader.read_u32()?;
        let timestamp = reader.read_u32()?;
        let sequence = reader.read_u32()?;
        let subsequence = reader.read_u32()?;
        let length = reader.read_u32()?;
        let mut fields = [0_u32; 32];
        for slot in &mut fields {
            *slot = reader.read_u32()?;
        }
        Ok(Self {
            magic0,
            magic1,
            timestamp,
            sequence,
            subsequence,
            length,
            fields,
        })
    }

    /// Encode this footer in little-endian wire order into `out` (`len >= 152`).
    ///
    /// # Errors
    ///
    /// Returns [`ProtocolError::OutputBufferTooSmall`] if `out.len() < 152`.
    pub fn encode(&self, out: &mut [u8]) -> Result<usize, ProtocolError> {
        if out.len() < Self::SIZE {
            return Err(ProtocolError::OutputBufferTooSmall {
                required: Self::SIZE,
                actual: out.len(),
            });
        }
        let words = [
            self.magic0,
            self.magic1,
            self.timestamp,
            self.sequence,
            self.subsequence,
            self.length,
        ];
        for (idx, word) in words.iter().enumerate() {
            out[idx * 4..idx * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        for (idx, word) in self.fields.iter().enumerate() {
            let off = 24 + idx * 4;
            out[off..off + 4].copy_from_slice(&word.to_le_bytes());
        }
        Ok(Self::SIZE)
    }
}

/// Borrowed view over one assembled `10`-subframe (`2_984_960`-byte) depth packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthStreamPacket<'a> {
    /// Assembled frame sequence number.
    pub sequence: u32,
    /// Timestamp from the footer triggering sequence completion (matches `depth_packet_stream_parser.cpp`).
    pub timestamp: u32,
    /// Raw packed 11-bit sub-frame buffer (`2_984_960` bytes).
    pub data: &'a [u8],
}

/// Loss and error telemetry accumulated by [`DepthPacketStreamParser`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DepthPacketStats {
    /// Complete `10`-subframe packets delivered to the consumer.
    pub completed_frames: u64,
    /// Complete packets skipped because the consumer reported `ready = false`.
    pub skipped_not_ready: u64,
    /// Incomplete frames discarded on sequence transition (`0 < mask != 0x3FF`).
    pub incomplete_frames_dropped: u64,
    /// Total frame sequence gaps observed across emitted frames.
    pub lost_packets: u64,
    /// Sub-packet chunks discarded due to working-buffer capacity overflow.
    pub overflow_subpackets: u64,
    /// Sub-packets discarded because `footer.length != work_len`.
    pub length_mismatch_subpackets: u64,
    /// Sub-packets whose `subsequence` or byte range fell outside the `10`-subframe buffer.
    pub invalid_subsequences: u64,
}

/// Minimal fields needed from [`DepthSubPacketFooter`] on the 30 FPS streaming hot path.
#[derive(Clone, Copy)]
struct FooterHeader {
    timestamp: u32,
    sequence: u32,
    subsequence: u32,
    length: u32,
}

impl FooterHeader {
    #[inline]
    fn parse(buf: &[u8]) -> Option<Self> {
        if buf.len() < DEPTH_SUBPACKET_FOOTER_SIZE {
            return None;
        }
        Some(Self {
            timestamp: u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
            sequence: u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]),
            subsequence: u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]),
            length: u32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]),
        })
    }
}

/// Target sub-frame destination chosen before the trailing 152-byte footer arrives.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TargetSlot {
    /// All 10 valid slots of `front_buf` are occupied; stage incoming bytes in `back_buf[..298_496]`.
    BackBuf,
    /// Lowest unoccupied slot (`0..10`) of `front_buf` — enables zero-copy in-place assembly.
    FrontSlot(usize),
}

/// Streaming reassembler for Kinect v2 isochronous IR/depth sub-packets (`DepthPacketStreamParser`).
///
/// Pre-allocates two `2_984_960`-byte frame buffers at construction so [`Self::feed`] and
/// [`Self::feed_with_ready`] perform zero per-frame heap allocations and assemble in-order
/// sub-frames directly into their final frame slots without an intermediate `work_buf` copy.
#[derive(Debug, Clone)]
pub struct DepthPacketStreamParser {
    front_buf: Box<[u8]>,
    back_buf: Box<[u8]>,
    work_len: usize,
    processed_packets: u32,
    current_sequence: u32,
    current_subsequence: u32,
    last_emitted_sequence: Option<u32>,
    stats: DepthPacketStats,
}

impl DepthPacketStreamParser {
    /// Construct a new depth packet stream parser with pre-allocated front/back buffers.
    #[must_use]
    pub fn new() -> Self {
        Self {
            front_buf: vec![0_u8; DEPTH_PACKET_BYTES].into_boxed_slice(),
            back_buf: vec![0_u8; DEPTH_PACKET_BYTES].into_boxed_slice(),
            work_len: 0,
            processed_packets: u32::MAX,
            current_sequence: 0,
            current_subsequence: 0,
            last_emitted_sequence: None,
            stats: DepthPacketStats::default(),
        }
    }

    /// Reset parser accumulation state while retaining pre-allocated buffers.
    pub fn reset(&mut self) {
        self.work_len = 0;
        self.processed_packets = u32::MAX;
        self.current_sequence = 0;
        self.current_subsequence = 0;
        self.last_emitted_sequence = None;
        self.stats = DepthPacketStats::default();
    }

    /// Current working-buffer byte fill (`0..=298_496`).
    #[must_use]
    pub const fn work_len(&self) -> usize {
        self.work_len
    }

    /// Sequence number of the frame currently being assembled.
    #[must_use]
    pub const fn current_sequence(&self) -> u32 {
        self.current_sequence
    }

    /// Bitmask of sub-frames received for [`Self::current_sequence`].
    #[must_use]
    pub const fn current_subsequence_mask(&self) -> u32 {
        self.current_subsequence
    }

    /// Internal `processed_packets_` tracker matching `depth_packet_stream_parser.cpp`.
    #[must_use]
    pub const fn processed_packets(&self) -> u32 {
        self.processed_packets
    }

    /// Accumulated frame, gap, and error statistics.
    #[must_use]
    pub const fn stats(&self) -> DepthPacketStats {
        self.stats
    }

    /// Feed one USB isochronous packet chunk, invoking `on_packet` whenever a complete
    /// `10`-subframe packet finishes on sequence change.
    ///
    /// Zero heap allocations.
    pub fn feed(&mut self, chunk: &[u8], on_packet: impl FnMut(DepthStreamPacket<'_>)) {
        self.feed_with_ready(chunk, true, on_packet);
    }

    /// Feed one USB isochronous packet chunk with explicit consumer readiness (`processor_->ready()`).
    ///
    /// When `ready` is `false` at a completed sequence transition, the completed frame is skipped
    /// and the incoming sub-frame starts the new sequence cleanly, matching
    /// `DepthPacketStreamParser::onDataReceived`.
    ///
    /// Zero heap allocations.
    pub fn feed_with_ready(
        &mut self,
        chunk: &[u8],
        ready: bool,
        mut on_packet: impl FnMut(DepthStreamPacket<'_>),
    ) {
        self.feed_inner(
            chunk,
            || ready,
            |sequence, timestamp, front_buf| {
                on_packet(DepthStreamPacket {
                    sequence,
                    timestamp,
                    data: front_buf,
                });
            },
        );
    }

    /// Feed one USB isochronous packet chunk with lazy readiness evaluation and `O(1)` mutable
    /// access to the completed `2_984_960`-byte frame buffer for zero-copy handoff swapping.
    ///
    /// If `on_packet` swaps `front_buf`, the replacement slice MUST have length
    /// [`DEPTH_PACKET_BYTES`].
    #[cfg(any(feature = "rusb", feature = "nusb"))]
    pub(crate) fn feed_with_ready_swap(
        &mut self,
        chunk: &[u8],
        is_ready: impl FnMut() -> bool,
        on_packet: impl FnMut(u32, u32, &mut Box<[u8]>),
    ) {
        self.feed_inner(chunk, is_ready, on_packet);
    }

    #[inline]
    const fn active_target_slot(&self) -> TargetSlot {
        let valid_mask = self.current_subsequence & DEPTH_ALL_SUBSEQUENCES_MASK;
        if valid_mask == DEPTH_ALL_SUBSEQUENCES_MASK {
            TargetSlot::BackBuf
        } else {
            // `valid_mask != 0x3FF` guarantees at least one zero bit in `0..10`.
            TargetSlot::FrontSlot((!valid_mask).trailing_zeros() as usize)
        }
    }

    fn feed_inner(
        &mut self,
        chunk: &[u8],
        mut is_ready: impl FnMut() -> bool,
        mut on_packet: impl FnMut(u32, u32, &mut Box<[u8]>),
    ) {
        if chunk.is_empty() {
            // Synchronize to subpacket boundary on zero-length packet.
            self.work_len = 0;
            return;
        }

        let mut data_len = chunk.len();
        let mut parsed_footer: Option<FooterHeader> = None;

        if self.work_len.checked_add(data_len) == Some(DEPTH_SUBPACKET_FULL_SIZE) {
            data_len -= DEPTH_SUBPACKET_FOOTER_SIZE;
            parsed_footer = FooterHeader::parse(&chunk[data_len..]);
        }

        let Some(new_work_len) = self.work_len.checked_add(data_len) else {
            self.work_len = 0;
            self.stats.overflow_subpackets += 1;
            return;
        };
        if new_work_len > DEPTH_SUBFRAME_BYTES {
            self.work_len = 0;
            self.stats.overflow_subpackets += 1;
            return;
        }

        let target = self.active_target_slot();
        let dst = match target {
            TargetSlot::BackBuf => &mut self.back_buf[self.work_len..new_work_len],
            TargetSlot::FrontSlot(slot) => {
                let base = slot * DEPTH_SUBFRAME_BYTES;
                &mut self.front_buf[base + self.work_len..base + new_work_len]
            }
        };
        dst.copy_from_slice(&chunk[..data_len]);
        self.work_len = new_work_len;

        if let Some(footer) = parsed_footer {
            self.handle_footer(target, footer, &mut is_ready, &mut on_packet);
            self.work_len = 0;
        }
    }

    /// Feed one chunk and, if a full depth frame finishes, immediately decode IR and depth into
    /// caller-provided `512x424` slices via [`CpuDepthPacketProcessor::process`].
    ///
    /// Returns `Ok(Some((sequence, timestamp)))` when a frame was processed, or `Ok(None)`
    /// otherwise. Zero heap allocations.
    ///
    /// # Errors
    ///
    /// Propagates any [`Freenect2Error`] from [`CpuDepthPacketProcessor::process`].
    pub fn feed_into_processor(
        &mut self,
        chunk: &[u8],
        processor: &mut CpuDepthPacketProcessor,
        ir_out: &mut [f32],
        depth_out: &mut [f32],
    ) -> Result<Option<(u32, u32)>, Freenect2Error> {
        let mut proc_res: Result<Option<(u32, u32)>, Freenect2Error> = Ok(None);
        self.feed(chunk, |pkt| {
            proc_res = processor
                .process(pkt.data, ir_out, depth_out)
                .map(|()| Some((pkt.sequence, pkt.timestamp)));
        });
        proc_res
    }

    fn handle_footer(
        &mut self,
        target: TargetSlot,
        footer: FooterHeader,
        is_ready: &mut impl FnMut() -> bool,
        on_packet: &mut impl FnMut(u32, u32, &mut Box<[u8]>),
    ) {
        if footer.length as usize != self.work_len {
            self.stats.length_mismatch_subpackets += 1;
            return;
        }

        let seq_changed = self.current_sequence != footer.sequence;
        if seq_changed {
            if self.current_subsequence == DEPTH_ALL_SUBSEQUENCES_MASK {
                if is_ready() {
                    on_packet(self.current_sequence, footer.timestamp, &mut self.front_buf);
                    self.record_completed_sequence();
                } else {
                    self.stats.skipped_not_ready += 1;
                }
            } else if self.current_subsequence != 0 {
                self.stats.incomplete_frames_dropped += 1;
            }

            self.current_sequence = footer.sequence;
            self.current_subsequence = 0;
        }

        let src_slot = match target {
            TargetSlot::BackBuf => {
                if seq_changed {
                    // O(1) swap promotes the staged sub-frame into `front_buf[0..sub_len]`.
                    std::mem::swap(&mut self.front_buf, &mut self.back_buf);
                    Some(0)
                } else {
                    None
                }
            }
            TargetSlot::FrontSlot(pred) => Some(pred),
        };

        let sub_idx = footer.subsequence as usize;
        let sub_len = footer.length as usize;
        if let Some(bit) = 1_u32.checked_shl(footer.subsequence) {
            self.current_subsequence |= bit;
        } else {
            self.current_subsequence |= 1_u32 << 31;
        }

        let dest_end = sub_idx
            .checked_mul(sub_len)
            .and_then(|start| start.checked_add(sub_len));
        match dest_end {
            Some(end) if sub_idx < DEPTH_PACKET_SUBFRAMES && end <= self.front_buf.len() => {
                let start = sub_idx * sub_len;
                match src_slot {
                    Some(pred) if pred == sub_idx => {
                        // Already assembled in-place — zero bytes copied!
                    }
                    Some(pred) => {
                        let src_start = pred * DEPTH_SUBFRAME_BYTES;
                        self.front_buf
                            .copy_within(src_start..src_start + sub_len, start);
                    }
                    None => {
                        self.front_buf[start..end].copy_from_slice(&self.back_buf[..sub_len]);
                    }
                }
            }
            _ => {
                self.stats.invalid_subsequences += 1;
            }
        }
    }

    fn record_completed_sequence(&mut self) {
        self.stats.completed_frames += 1;
        if let Some(prev) = self.last_emitted_sequence {
            let expected = prev.wrapping_add(1);
            let gap = self.current_sequence.wrapping_sub(expected);
            if gap > 0 && gap < (u32::MAX / 2) {
                self.stats.lost_packets += u64::from(gap);
            }
        }
        self.last_emitted_sequence = Some(self.current_sequence);

        self.processed_packets = self.processed_packets.wrapping_add(1);
        if self.processed_packets == 0 {
            self.processed_packets = self.current_sequence;
        }
        let diff = self
            .current_sequence
            .wrapping_sub(self.processed_packets)
            .cast_signed();
        let interval = DEPTH_PACKET_LOSS_INTERVAL.cast_signed();
        if (self
            .current_sequence
            .is_multiple_of(DEPTH_PACKET_LOSS_INTERVAL)
            && diff != 0)
            || diff >= interval
        {
            self.processed_packets = self.current_sequence;
        }
    }
}

impl Default for DepthPacketStreamParser {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn make_subpacket(sequence: u32, subsequence: u32, timestamp: u32, fill: u8) -> Vec<u8> {
        let mut out = vec![fill; DEPTH_SUBPACKET_FULL_SIZE];
        let footer = DepthSubPacketFooter {
            magic0: 0,
            magic1: 0,
            timestamp,
            sequence,
            subsequence,
            length: u32::try_from(DEPTH_SUBFRAME_BYTES).unwrap_or(0),
            fields: [0; 32],
        };
        let _ = footer.encode(&mut out[DEPTH_SUBFRAME_BYTES..]);
        out
    }

    #[test]
    fn footer_roundtrip_and_short_buffer_rejection() -> TestResult {
        let mut footer = DepthSubPacketFooter {
            magic0: 0x1122_3344,
            magic1: 0x5566_7788,
            timestamp: 123_456,
            sequence: 42,
            subsequence: 7,
            length: u32::try_from(DEPTH_SUBFRAME_BYTES)?,
            fields: [0; 32],
        };
        footer.fields[0] = 0xAA55_0001;
        footer.fields[31] = 0xDEAD_BEEF;

        let mut buf = [0_u8; DEPTH_SUBPACKET_FOOTER_SIZE];
        assert_eq!(footer.encode(&mut buf)?, DEPTH_SUBPACKET_FOOTER_SIZE);
        assert_eq!(DepthSubPacketFooter::parse(&buf)?, footer);

        assert_eq!(
            DepthSubPacketFooter::parse(&buf[..DEPTH_SUBPACKET_FOOTER_SIZE - 1]),
            Err(ProtocolError::PacketTooShort {
                min: DEPTH_SUBPACKET_FOOTER_SIZE,
                actual: DEPTH_SUBPACKET_FOOTER_SIZE - 1,
            })
        );
        assert_eq!(
            footer.encode(&mut [0_u8; DEPTH_SUBPACKET_FOOTER_SIZE - 1]),
            Err(ProtocolError::OutputBufferTooSmall {
                required: DEPTH_SUBPACKET_FOOTER_SIZE,
                actual: DEPTH_SUBPACKET_FOOTER_SIZE - 1,
            })
        );
        Ok(())
    }

    #[test]
    fn assembles_out_of_order_subframes_and_rejects_bad_subsequence_safely() -> TestResult {
        let mut parser = DepthPacketStreamParser::new();
        let mut emitted = Vec::new();

        // Feed sequence 5 subframes in reverse order, fragmented across 3 chunks + ZLP sync.
        let overflow = vec![0xAA; DEPTH_SUBFRAME_BYTES + 10];
        parser.feed(&overflow, |_| {});
        assert_eq!(parser.stats().overflow_subpackets, 1);
        assert_eq!(parser.work_len(), 0);

        for sub in (0..DEPTH_PACKET_SUBFRAMES).rev() {
            let sub_u32 = u32::try_from(sub)?;
            let pkt = make_subpacket(5, sub_u32, 999, u8::try_from(sub + 1)?);
            parser.feed(&pkt[..10_000], |_| {});
            parser.feed(&pkt[10_000..], |frame| {
                emitted.push((frame.sequence, frame.timestamp, frame.data.to_vec()));
            });
            parser.feed(&[], |_| {});
        }
        assert_eq!(emitted.len(), 0);

        // Trigger emission of sequence 5 by starting sequence 6.
        let trigger = make_subpacket(6, 0, 12_345, 0x77);
        parser.feed(&trigger, |frame| {
            emitted.push((frame.sequence, frame.timestamp, frame.data.to_vec()));
        });

        assert_eq!(emitted.len(), 1);
        assert_eq!(emitted[0].0, 5);
        assert_eq!(emitted[0].1, 12_345);
        for sub in 0..DEPTH_PACKET_SUBFRAMES {
            let start = sub * DEPTH_SUBFRAME_BYTES;
            let expected_byte = u8::try_from(sub + 1)?;
            assert!(
                emitted[0].2[start..start + DEPTH_SUBFRAME_BYTES]
                    .iter()
                    .all(|&b| b == expected_byte)
            );
        }

        // Invalid subsequence >= 10 (and >= 32) must not panic or allow spurious emission.
        let mut bad_sub = make_subpacket(6, 10, 22_222, 0x11);
        let footer = DepthSubPacketFooter {
            magic0: 0,
            magic1: 0,
            timestamp: 22_222,
            sequence: 6,
            subsequence: 42,
            length: u32::try_from(DEPTH_SUBFRAME_BYTES)?,
            fields: [0; 32],
        };
        footer.encode(&mut bad_sub[DEPTH_SUBFRAME_BYTES..])?;
        parser.feed(&bad_sub, |_| {});
        assert_eq!(parser.stats().invalid_subsequences, 1);
        assert_eq!(parser.stats().completed_frames, 1);

        // Sequence jump while sequence 6 is incomplete counts an incomplete frame drop.
        let seq9 = make_subpacket(9, 0, 33_333, 0x22);
        parser.feed(&seq9, |_| {});
        assert_eq!(parser.stats().incomplete_frames_dropped, 1);
        Ok(())
    }

    #[test]
    fn direct_slot_assembly_handles_duplicates_corrupt_mask_wraparound_and_swap() -> TestResult {
        let mut parser = DepthPacketStreamParser::new();

        // 1. Complete frame at u32::MAX, then overwrite subframe 3 with a duplicate before seq 0.
        for sub in 0..DEPTH_PACKET_SUBFRAMES {
            let sub_u32 = u32::try_from(sub)?;
            let pkt = make_subpacket(u32::MAX, sub_u32, 100 + sub_u32, u8::try_from(sub + 10)?);
            // Inject mid-subpacket ZLP + overflow noise before each valid subframe.
            parser.feed(&[0xEE; 1234], |_| {});
            parser.feed(&[], |_| {});
            parser.feed(&pkt, |_| {});
        }
        // Duplicate subframe 3 on already-complete frame must overwrite slot 3 cleanly.
        let dup3 = make_subpacket(u32::MAX, 3, 199, 0xFE);
        parser.feed(&dup3, |_| {});

        // Trigger emission with seq 0 (u32::MAX -> 0 wraparound, zero lost packets!).
        let mut emitted = Vec::new();
        let seq0_sub0 = make_subpacket(0, 0, 200, 0x31);
        parser.feed(&seq0_sub0, |frame| {
            emitted.push((frame.sequence, frame.timestamp, frame.data.to_vec()));
        });
        assert_eq!(emitted.len(), 1);
        assert_eq!(emitted[0].0, u32::MAX);
        assert_eq!(emitted[0].1, 200);
        assert_eq!(parser.stats().lost_packets, 0);
        for sub in 0..DEPTH_PACKET_SUBFRAMES {
            let start = sub * DEPTH_SUBFRAME_BYTES;
            let expected = if sub == 3 {
                0xFE
            } else {
                u8::try_from(sub + 10)?
            };
            assert!(
                emitted[0].2[start..start + DEPTH_SUBFRAME_BYTES]
                    .iter()
                    .all(|&b| b == expected),
                "subframe {sub} mismatch"
            );
        }

        // 2. Finish seq 0, inject an invalid subsequence 15, then verify seq 0 is NOT emitted
        //    even though all 10 valid subframes 0..=9 arrived (valid_mask == 0x3FF, mask != 0x3FF).
        for sub in 1..DEPTH_PACKET_SUBFRAMES {
            let sub_u32 = u32::try_from(sub)?;
            let pkt = make_subpacket(0, sub_u32, 200 + sub_u32, 0x31);
            parser.feed(&pkt, |_| {});
        }
        let invalid = make_subpacket(0, 15, 299, 0xAA);
        parser.feed(&invalid, |_| {});
        assert_eq!(parser.stats().invalid_subsequences, 1);

        let seq1_sub0 = make_subpacket(1, 0, 300, 0x41);
        let mut seq0_emitted = false;
        parser.feed(&seq1_sub0, |_| {
            seq0_emitted = true;
        });
        assert!(!seq0_emitted);
        assert_eq!(parser.stats().incomplete_frames_dropped, 1);

        // 3. Complete seq 1 and verify O(1) swap callback transfers the exact backing pointer.
        #[cfg(any(feature = "rusb", feature = "nusb"))]
        {
            for sub in 1..DEPTH_PACKET_SUBFRAMES {
                let sub_u32 = u32::try_from(sub)?;
                let pkt = make_subpacket(1, sub_u32, 300 + sub_u32, u8::try_from(0x41 + sub)?);
                parser.feed(&pkt, |_| {});
            }
            let mut spare = vec![0_u8; DEPTH_PACKET_BYTES].into_boxed_slice();
            let spare_ptr_before = spare.as_ptr();
            let seq2_sub0 = make_subpacket(2, 0, 400, 0x55);
            let mut got_meta = None;
            parser.feed_with_ready_swap(
                &seq2_sub0,
                || true,
                |seq, ts, front| {
                    got_meta = Some((seq, ts));
                    std::mem::swap(front, &mut spare);
                },
            );
            assert_eq!(got_meta, Some((1, 400)));
            assert_ne!(spare.as_ptr(), spare_ptr_before);
            for sub in 0..DEPTH_PACKET_SUBFRAMES {
                let start = sub * DEPTH_SUBFRAME_BYTES;
                let expected = u8::try_from(0x41 + sub)?;
                assert!(
                    spare[start..start + DEPTH_SUBFRAME_BYTES]
                        .iter()
                        .all(|&b| b == expected)
                );
            }
        }
        Ok(())
    }
}
