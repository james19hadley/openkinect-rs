#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::similar_names
)]

use std::error::Error;
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use freenect2::depth_packet_stream_parser::{
    DEPTH_SUBPACKET_FULL_SIZE, DepthPacketStreamParser, DepthSubPacketFooter,
};
use freenect2::rgb::{
    RgbOutputFormat, RgbPacketProcessor, active_jpeg_backend, decode_rgb_jpeg_into,
    decode_rgb_jpeg_rgba_into,
};
use freenect2::rgb_packet_stream_parser::{
    RGB_PACKET_FOOTER_SIZE, RGB_PACKET_MAGIC_9999, RGB_PACKET_MAGIC_BBBB,
    RGB_RAW_PACKET_HEADER_SIZE, RawRgbPacketHeader, RgbPacketFooter, RgbPacketStreamParser,
};
use freenect2::sync::{SyncMultiFrameReceiver, SyncedFramePair};
use freenect2::tof_cpu::{DEPTH_PACKET_SUBFRAMES, DEPTH_SUBFRAME_BYTES};
use freenect2::types::{COLOR_FRAME_BYTES, COLOR_HEIGHT, COLOR_WIDTH, DEPTH_PIXELS};
use freenect2::usb::device::{ColorFrameSwap, DepthFrameSwap};
use freenect2::usb::{ColorFrame, DepthFrame};

fn bench_counts(release_warmup: usize, release_iters: usize) -> (usize, usize) {
    if cfg!(debug_assertions) {
        (1, 2)
    } else {
        (release_warmup, release_iters)
    }
}

fn run_bench<F>(
    name: &str,
    release_warmup: usize,
    release_iters: usize,
    mut f: F,
) -> Result<(), Box<dyn Error>>
where
    F: FnMut() -> Result<(), Box<dyn Error>>,
{
    let (warmup, iters) = bench_counts(release_warmup, release_iters);
    for _ in 0..warmup {
        f()?;
    }
    let mut times_ns = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f()?;
        times_ns.push(u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX));
    }
    times_ns.sort_unstable();
    let min_ns = times_ns[0];
    let median_ns = times_ns[times_ns.len() / 2];
    let p95_ns = times_ns[(times_ns.len() * 95) / 100];
    let fps = 1_000_000_000.0 / (median_ns.max(1) as f64);
    println!(
        "freenect2_io/{name:<34} median={:8.3} ms  min={:8.3} ms  p95={:8.3} ms  ({fps:8.2} FPS)",
        median_ns as f64 / 1e6,
        min_ns as f64 / 1e6,
        p95_ns as f64 / 1e6,
    );
    Ok(())
}

/// Minimal deterministic baseline JPEG bitstream builder generating real 1920x1080 JPEGs with
/// rich AC coefficients (exercising full 8x8 IDCT, Huffman decode, upsampling, and YCbCr->BGRX)
/// and optional `DRI` restart markers matching Kinect v2's hardware YUV422 JPEG stream.
struct BitWriter<'a> {
    out: &'a mut Vec<u8>,
    bit_buf: u32,
    bits_in_buf: u8,
}

impl<'a> BitWriter<'a> {
    fn new(out: &'a mut Vec<u8>) -> Self {
        Self {
            out,
            bit_buf: 0,
            bits_in_buf: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, value: u32, count: u8) {
        self.bit_buf = (self.bit_buf << count) | (value & ((1_u32 << count) - 1));
        self.bits_in_buf += count;
        while self.bits_in_buf >= 8 {
            self.bits_in_buf -= 8;
            #[allow(clippy::cast_possible_truncation)]
            let byte = (self.bit_buf >> self.bits_in_buf) as u8;
            self.out.push(byte);
            if byte == 0xFF {
                self.out.push(0x00);
            }
        }
    }

    fn flush_to_byte(&mut self) {
        if self.bits_in_buf > 0 {
            let pad = 8 - self.bits_in_buf;
            self.write_bits((1_u32 << pad) - 1, pad);
        }
    }
}

/// Canonical JPEG Huffman table builder from `(bits[1..=16], symbols)` returning `(code, len)` per symbol.
fn build_huff_lut(bits: &[u8; 16], symbols: &[u8]) -> [(u16, u8); 256] {
    let mut lut = [(0_u16, 0_u8); 256];
    let mut code = 0_u16;
    let mut idx = 0_usize;
    for (len_minus_1, &count) in bits.iter().enumerate() {
        let len = u8::try_from(len_minus_1 + 1).unwrap_or(16);
        for _ in 0..count {
            if let Some(&sym) = symbols.get(idx) {
                lut[usize::from(sym)] = (code, len);
            }
            code = code.wrapping_add(1);
            idx += 1;
        }
        code = code.wrapping_shl(1);
    }
    lut
}

fn push_dht(out: &mut Vec<u8>, tc_th: u8, bits: &[u8; 16], symbols: &[u8]) {
    let seg_len = u16::try_from(2 + 1 + 16 + symbols.len()).unwrap_or(0);
    out.extend_from_slice(&[0xFF, 0xC4]);
    out.extend_from_slice(&seg_len.to_be_bytes());
    out.push(tc_th);
    out.extend_from_slice(bits);
    out.extend_from_slice(symbols);
}

#[inline]
fn encode_vlc(val: i32) -> (u8, u32) {
    if val == 0 {
        return (0, 0);
    }
    let abs_v = val.unsigned_abs();
    let cat = u8::try_from(32 - abs_v.leading_zeros()).unwrap_or(11);
    let bits = if val > 0 {
        abs_v
    } else {
        ((1_u32 << cat) - 1) - abs_v
    };
    (cat, bits)
}

#[allow(clippy::cast_possible_truncation)]
fn build_realistic_1080p_jpeg(y_h: u8, y_v: u8, dri_mcus: u16) -> Vec<u8> {
    // Simple complete Huffman tables:
    // DC table: categories 0..=11 (all valid 8-bit DCT DC deltas).
    const DC_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
    const DC_SYMS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    // AC table: EOB (0x00), ZRL (0xF0), and run=0..3, size=1..6 symbols.
    const AC_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 2, 1, 0, 0, 0, 0, 0];
    const AC_SYMS: [u8; 26] = [
        0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x06, 0x13, 0x22, 0x14, 0x32,
        0x23, 0x15, 0x24, 0x33, 0x16, 0x25, 0x34, 0x26, 0x35, 0x36, 0xF0,
    ];

    let dc_lut = build_huff_lut(&DC_BITS, &DC_SYMS);
    let ac_lut = build_huff_lut(&AC_BITS, &AC_SYMS);

    let mut jpg = Vec::with_capacity(400_000);
    jpg.extend_from_slice(&[0xFF, 0xD8]); // SOI
    // APP0 JFIF
    jpg.extend_from_slice(&[
        0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00,
        0x01, 0x00, 0x00,
    ]);
    // DQT table 0 & table 1
    let mut qtab = [8_u8; 64];
    for (i, slot) in qtab.iter_mut().enumerate() {
        *slot = u8::try_from(4 + (i / 4) * 2).unwrap_or(32);
    }
    jpg.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
    jpg.extend_from_slice(&qtab);
    jpg.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x01]);
    jpg.extend_from_slice(&qtab);

    // SOF0 1920x1080, 3 components
    jpg.extend_from_slice(&[0xFF, 0xC0, 0x00, 17, 8]);
    jpg.extend_from_slice(&u16::try_from(COLOR_HEIGHT).unwrap_or(1080).to_be_bytes());
    jpg.extend_from_slice(&u16::try_from(COLOR_WIDTH).unwrap_or(1920).to_be_bytes());
    let y_samp = (y_h << 4) | y_v;
    jpg.extend_from_slice(&[3, 1, y_samp, 0, 2, 0x11, 1, 3, 0x11, 1]);

    // DHT DC0, AC0, DC1, AC1
    push_dht(&mut jpg, 0x00, &DC_BITS, &DC_SYMS);
    push_dht(&mut jpg, 0x10, &AC_BITS, &AC_SYMS);
    push_dht(&mut jpg, 0x01, &DC_BITS, &DC_SYMS);
    push_dht(&mut jpg, 0x11, &AC_BITS, &AC_SYMS);

    if dri_mcus > 0 {
        jpg.extend_from_slice(&[0xFF, 0xDD, 0x00, 0x04]);
        jpg.extend_from_slice(&dri_mcus.to_be_bytes());
    }

    // SOS (3 interleaved components)
    jpg.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 0x3F, 0x00,
    ]);

    let mcu_cols = COLOR_WIDTH.div_ceil(8 * usize::from(y_h));
    let mcu_rows = COLOR_HEIGHT.div_ceil(8 * usize::from(y_v));
    let total_mcus = mcu_cols * mcu_rows;
    let dri = usize::from(dri_mcus);

    let mut bw = BitWriter::new(&mut jpg);
    let mut dc_pred = [0_i32; 3];
    let mut rst_idx = 0_u8;
    let mut state = 0x1234_5678_9ABC_DEF0_u64;

    let mut next_u32 = || -> u32 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state as u32
    };

    let encode_block =
        |bw: &mut BitWriter<'_>, dc_pred: &mut i32, dc_target: i32, seed: u32, dense: bool| {
            let diff = dc_target - *dc_pred;
            *dc_pred = dc_target;
            let (cat, bits) = encode_vlc(diff);
            let (code, clen) = dc_lut[usize::from(cat)];
            bw.write_bits(u32::from(code), clen);
            if cat > 0 {
                bw.write_bits(bits, cat);
            }

            // Write 14 non-zero AC coefficients for luma (forcing full 8x8 IDCT, not 4x4/1x1)
            // and 6 AC coefficients for chroma to emulate realistic 1080p camera detail (~220 KB).
            let ac_count = if dense { 14_u32 } else { 6_u32 };
            let mut k = 1_usize;
            for step in 0..ac_count {
                let run =
                    usize::try_from((seed.wrapping_add(step * 7) >> (step & 7)) & 1).unwrap_or(0);
                if k + run >= 64 {
                    break;
                }
                k += run;
                let mag = 1 + i32::try_from((seed.wrapping_mul(step + 3) >> 12) % 15).unwrap_or(1);
                let val = if ((seed >> (step & 15)) & 1) == 0 {
                    mag
                } else {
                    -mag
                };
                let (ac_cat, ac_bits) = encode_vlc(val);
                let sym = (u8::try_from(run).unwrap_or(0) << 4) | ac_cat;
                let (ac_code, ac_len) = ac_lut[usize::from(sym)];
                bw.write_bits(u32::from(ac_code), ac_len);
                bw.write_bits(ac_bits, ac_cat);
                k += 1;
            }
            if k < 64 {
                let (eob_code, eob_len) = ac_lut[0x00];
                bw.write_bits(u32::from(eob_code), eob_len);
            }
        };

    for mcu in 0..total_mcus {
        let row = mcu / mcu_cols;
        let col = mcu % mcu_cols;
        for _ in 0..(usize::from(y_h) * usize::from(y_v)) {
            let s = next_u32();
            let dc = i32::try_from((row * 3 + col * 5) % 64).unwrap_or(0) - 32;
            encode_block(&mut bw, &mut dc_pred[0], dc, s, true);
        }
        let cb_seed = next_u32();
        let cb_dc = i32::try_from((row + col * 2) % 32).unwrap_or(0) - 16;
        encode_block(&mut bw, &mut dc_pred[1], cb_dc, cb_seed, false);

        let cr_seed = next_u32();
        let cr_dc = i32::try_from((row * 2 + col) % 32).unwrap_or(0) - 16;
        encode_block(&mut bw, &mut dc_pred[2], cr_dc, cr_seed, false);

        if dri > 0 && (mcu + 1).is_multiple_of(dri) && mcu + 1 < total_mcus {
            bw.flush_to_byte();
            bw.out.push(0xFF);
            bw.out.push(0xD0 + (rst_idx & 7));
            rst_idx = rst_idx.wrapping_add(1);
            dc_pred = [0; 3];
        }
    }

    bw.flush_to_byte();
    jpg.extend_from_slice(&[0xFF, 0xD9]);
    jpg
}

fn make_depth_subpacket(sequence: u32, subsequence: u32, timestamp: u32) -> Vec<u8> {
    let mut out =
        vec![u8::try_from((sequence + subsequence) & 0xFF).unwrap_or(0); DEPTH_SUBPACKET_FULL_SIZE];
    let footer = DepthSubPacketFooter {
        magic0: 0x1122_3344,
        magic1: 0x5566_7788,
        timestamp,
        sequence,
        subsequence,
        length: u32::try_from(DEPTH_SUBFRAME_BYTES).unwrap_or(0),
        fields: [0; 32],
    };
    let _ = footer.encode(&mut out[DEPTH_SUBFRAME_BYTES..]);
    out
}

fn build_rgb_wire_packet(seq: u32, jpeg: &[u8]) -> Result<Vec<u8>, Box<dyn Error>> {
    let align_pad = 2_usize;
    let filler_len = 64_usize;
    let total =
        RGB_RAW_PACKET_HEADER_SIZE + jpeg.len() + align_pad + filler_len + RGB_PACKET_FOOTER_SIZE;
    let mut out = Vec::with_capacity(total);
    let mut hdr = [0_u8; RGB_RAW_PACKET_HEADER_SIZE];
    RawRgbPacketHeader {
        sequence: seq,
        magic_header: RGB_PACKET_MAGIC_BBBB,
    }
    .encode(&mut hdr)?;
    out.extend_from_slice(&hdr);
    out.extend_from_slice(jpeg);
    out.resize(out.len() + align_pad, 0xA5);
    out.resize(out.len() + filler_len, b'Z');

    let mut ftr = [0_u8; RGB_PACKET_FOOTER_SIZE];
    RgbPacketFooter {
        magic_header: RGB_PACKET_MAGIC_9999,
        sequence: seq,
        filler_length: u32::try_from(filler_len)?,
        unknown1: 0,
        unknown2: 0,
        timestamp: seq.wrapping_mul(33_333),
        exposure: 16.0,
        gain: 1.5,
        magic_footer: RGB_PACKET_MAGIC_BBBB,
        packet_size: u32::try_from(total)?,
        gamma: 2.2,
        unknown4: [0; 3],
    }
    .encode(&mut ftr)?;
    out.extend_from_slice(&ftr);
    Ok(out)
}

fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn fnv1a_u32(h: u64, v: u32) -> u64 {
    fnv1a_update(h, &v.to_le_bytes())
}

fn fnv1a_u64(h: u64, v: u64) -> u64 {
    fnv1a_update(h, &v.to_le_bytes())
}

fn verify_stream_parity_digests(
    jpeg_dri120: &[u8],
    jpeg_dri1800: &[u8],
    jpeg_nodri: &[u8],
    jpeg_420: &[u8],
) -> Result<(), Box<dyn Error>> {
    // 1. Depth parser digest over in-order, out-of-order, duplicate, overflow, invalid-subseq,
    //    ready=false, and u32::MAX -> 0 wraparound transitions.
    let mut d_hash = 0xCBF2_9CE4_8422_2325_u64;
    let mut dp = DepthPacketStreamParser::new();
    let mut emit_depth = |seq: u32, ts: u32, data: &[u8]| {
        d_hash = fnv1a_u32(d_hash, seq);
        d_hash = fnv1a_u32(d_hash, ts);
        d_hash = fnv1a_update(d_hash, data);
    };
    let sequences = [
        (u32::MAX - 1, [0_u32, 1, 2, 3, 4, 5, 6, 7, 8, 9], true),
        (u32::MAX, [9, 2, 7, 0, 5, 1, 8, 3, 6, 4], true),
        (0, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], false),
        (1, [4, 5, 6, 7, 8, 9, 0, 1, 2, 3], true),
        (2, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], true),
    ];
    for (seq, order, ready) in sequences {
        for (i, &sub) in order.iter().enumerate() {
            let pkt = make_depth_subpacket(seq, sub, seq.wrapping_mul(100).wrapping_add(sub));
            if i == 3 {
                dp.feed_with_ready(&[0xAB; 1234], ready, |p| {
                    emit_depth(p.sequence, p.timestamp, p.data);
                });
                dp.feed_with_ready(&[], ready, |p| emit_depth(p.sequence, p.timestamp, p.data));
            }
            for chunk in pkt.chunks(0x8400) {
                dp.feed_with_ready(chunk, ready, |p| {
                    emit_depth(p.sequence, p.timestamp, p.data);
                });
            }
        }
        if seq == u32::MAX {
            let dup = make_depth_subpacket(seq, 4, 9999);
            dp.feed_with_ready(&dup, true, |p| emit_depth(p.sequence, p.timestamp, p.data));
        }
    }
    let final_trigger = make_depth_subpacket(3, 0, 3333);
    dp.feed_with_ready(&final_trigger, true, |p| {
        emit_depth(p.sequence, p.timestamp, p.data);
    });
    let ds = dp.stats();
    for stat in [
        ds.completed_frames,
        ds.skipped_not_ready,
        ds.incomplete_frames_dropped,
        ds.lost_packets,
        ds.overflow_subpackets,
        ds.length_mismatch_subpackets,
        ds.invalid_subsequences,
    ] {
        d_hash = fnv1a_u64(d_hash, stat);
    }

    // 2. RGB parser digest over align=0..=3, ready=false, wraparound, and real 1080p payloads.
    let mut r_hash = 0xCBF2_9CE4_8422_2325_u64;
    let mut rp = RgbPacketStreamParser::new();
    for (idx, seq) in [u32::MAX, 0_u32, 1, 2].iter().enumerate() {
        let payload = if idx.is_multiple_of(2) {
            jpeg_dri120
        } else {
            jpeg_nodri
        };
        let wire = build_rgb_wire_packet(*seq, payload)?;
        let ready = *seq != 1;
        for chunk in wire.chunks(65_536) {
            rp.feed_with_ready(chunk, ready, |p| {
                r_hash = fnv1a_u32(r_hash, p.sequence);
                r_hash = fnv1a_u32(r_hash, p.timestamp);
                r_hash = fnv1a_u32(r_hash, p.exposure.to_bits());
                r_hash = fnv1a_u32(r_hash, p.gain.to_bits());
                r_hash = fnv1a_u32(r_hash, p.gamma.to_bits());
                r_hash = fnv1a_update(r_hash, p.jpeg);
            });
        }
    }
    let rs = rp.stats();
    for stat in [
        rs.completed_frames,
        rs.skipped_not_ready,
        rs.overflow_resets,
        rs.header_mismatch_resets,
        rs.filler_error_resets,
        rs.missing_eoi_resets,
        rs.lost_packets,
    ] {
        r_hash = fnv1a_u64(r_hash, stat);
    }

    // 3. 1080p JPEG decode digests across all 4 modes.
    let mut out = vec![0_u8; COLOR_FRAME_BYTES];
    let mut j_hashes = [0_u64; 4];
    for (slot, jpeg) in j_hashes
        .iter_mut()
        .zip([jpeg_dri120, jpeg_dri1800, jpeg_nodri, jpeg_420])
    {
        decode_rgb_jpeg_into(jpeg, &mut out)?;
        *slot = fnv1a_update(0xCBF2_9CE4_8422_2325_u64, &out);
    }

    println!(
        "parity_digests ({}): depth={d_hash:016x} rgb_stream={r_hash:016x} dri120={:016x} dri1800={:016x} nodri={:016x} yuv420={:016x}",
        active_jpeg_backend(),
        j_hashes[0],
        j_hashes[1],
        j_hashes[2],
        j_hashes[3]
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    // 1. Depth packet stream parser (realistic 33_792-byte USB 3.0 iso chunks)
    let mut depth_frames: Vec<Vec<Vec<u8>>> = Vec::new();
    for seq in 0_u32..4 {
        let mut frame_subs = Vec::with_capacity(DEPTH_PACKET_SUBFRAMES);
        for sub in 0..DEPTH_PACKET_SUBFRAMES {
            frame_subs.push(make_depth_subpacket(
                seq,
                u32::try_from(sub)?,
                seq * 33_333 + u32::try_from(sub)?,
            ));
        }
        depth_frames.push(frame_subs);
    }

    let mut depth_parser = DepthPacketStreamParser::new();
    let mut depth_seq = 0_u32;
    // Prime first frame so every bench iteration emits 1 full frame.
    for sub in &depth_frames[0] {
        for chunk in sub.chunks(0x8400) {
            depth_parser.feed(chunk, |_| {});
        }
    }
    run_bench("depth_stream_parser_in_order", 5, 40, || {
        depth_seq = depth_seq.wrapping_add(1);
        let subs = &depth_frames[usize::try_from(depth_seq & 3).unwrap_or(0)];
        let mut emitted = 0_usize;
        for sub in subs {
            for chunk in sub.chunks(0x8400) {
                depth_parser.feed(black_box(chunk), |pkt| {
                    emitted += black_box(pkt.data.len());
                });
            }
        }
        black_box(emitted);
        Ok(())
    })?;

    // 2. RGB packet stream parser (realistic 128 KB bulk chunks)
    let jpeg_422_dri50 = build_realistic_1080p_jpeg(2, 1, 50);
    let jpeg_422_dri = build_realistic_1080p_jpeg(2, 1, 120);
    let jpeg_422_dri1800 = build_realistic_1080p_jpeg(2, 1, 1800);
    let jpeg_422_nodri = build_realistic_1080p_jpeg(2, 1, 0);
    let jpeg_420_nodri = build_realistic_1080p_jpeg(2, 2, 0);
    println!(
        "synthetic 1080p JPEGs: yuv422_dri50={} B, yuv422_dri120={} B, yuv422_dri1800={} B, yuv422_nodri={} B, yuv420_nodri={} B",
        jpeg_422_dri50.len(),
        jpeg_422_dri.len(),
        jpeg_422_dri1800.len(),
        jpeg_422_nodri.len(),
        jpeg_420_nodri.len()
    );
    verify_stream_parity_digests(
        &jpeg_422_dri,
        &jpeg_422_dri1800,
        &jpeg_422_nodri,
        &jpeg_420_nodri,
    )?;

    let rgb_wire = build_rgb_wire_packet(1, &jpeg_422_dri)?;
    let mut rgb_parser = RgbPacketStreamParser::new();
    run_bench("rgb_stream_parser_128k_chunks", 10, 80, || {
        let mut got = 0_usize;
        for chunk in rgb_wire.chunks(0x2_0000) {
            rgb_parser.feed(black_box(chunk), |pkt| {
                got += black_box(pkt.jpeg.len());
            });
        }
        assert_eq!(got, jpeg_422_dri.len());
        Ok(())
    })?;

    run_bench("rgb_stream_parser_512k_skip_idle", 10, 80, || {
        for chunk in rgb_wire.chunks(0x8_0000) {
            rgb_parser.feed_if_active(black_box(chunk), false, |_| {});
        }
        Ok(())
    })?;

    // 3. 1080p RGB JPEG decode (DRI YUV422 fine/coarse, non-DRI YUV422, non-DRI YUV420, RGBA8)
    let mut bgrx_out = vec![0_u8; COLOR_FRAME_BYTES];
    let mut rgb_proc = RgbPacketProcessor::new();

    run_bench("rgb_jpeg_1080p_yuv422_dri50", 5, 40, || {
        decode_rgb_jpeg_into(black_box(&jpeg_422_dri50), black_box(&mut bgrx_out))?;
        Ok(())
    })?;

    run_bench("rgb_jpeg_1080p_yuv422_dri50_rgba", 5, 40, || {
        decode_rgb_jpeg_rgba_into(black_box(&jpeg_422_dri50), black_box(&mut bgrx_out))?;
        Ok(())
    })?;

    run_bench("rgb_jpeg_1080p_yuv422_dri120", 5, 40, || {
        decode_rgb_jpeg_into(black_box(&jpeg_422_dri), black_box(&mut bgrx_out))?;
        Ok(())
    })?;

    run_bench("rgb_jpeg_1080p_yuv422_dri120_rgba", 5, 40, || {
        decode_rgb_jpeg_rgba_into(black_box(&jpeg_422_dri), black_box(&mut bgrx_out))?;
        Ok(())
    })?;

    run_bench("rgb_jpeg_1080p_yuv422_dri1800", 5, 40, || {
        decode_rgb_jpeg_into(black_box(&jpeg_422_dri1800), black_box(&mut bgrx_out))?;
        Ok(())
    })?;

    run_bench("rgb_jpeg_1080p_yuv422_nodri", 5, 30, || {
        let out = rgb_proc.process(black_box(&jpeg_422_nodri))?;
        black_box(out[0]);
        Ok(())
    })?;

    run_bench("rgb_jpeg_1080p_yuv422_nodri_rgba", 5, 30, || {
        decode_rgb_jpeg_rgba_into(black_box(&jpeg_422_nodri), black_box(&mut bgrx_out))?;
        Ok(())
    })?;

    run_bench("rgb_jpeg_1080p_yuv420_nodri", 5, 30, || {
        decode_rgb_jpeg_into(black_box(&jpeg_420_nodri), black_box(&mut bgrx_out))?;
        Ok(())
    })?;

    // 4. SyncMultiFrameReceiver throughput + zero-copy swap + contention latency
    let rx = SyncMultiFrameReceiver::with_max_sync_delta(Some(10));
    let mut synced = SyncedFramePair::new();
    let ir_src = vec![123.0_f32; DEPTH_PIXELS];
    let depth_src = vec![1500.0_f32; DEPTH_PIXELS];
    let bgrx_src = vec![0x55_u8; COLOR_FRAME_BYTES];
    let mut ts = 0_u32;
    run_bench("sync_pair_serial_push_and_swap", 5, 40, || {
        ts = ts.wrapping_add(33);
        rx.on_depth(DepthFrame {
            sequence: ts,
            timestamp: ts,
            ir: black_box(&ir_src),
            depth: black_box(&depth_src),
        });
        rx.on_color(ColorFrame {
            sequence: ts,
            timestamp: ts.wrapping_add(1),
            exposure: 16.0,
            gain: 1.0,
            gamma: 2.2,
            bgrx: black_box(&bgrx_src),
        });
        assert!(rx.wait_for_new_frame(Duration::from_millis(50), &mut synced));
        black_box(synced.bgrx[0]);
        Ok(())
    })?;

    let rx_swap = SyncMultiFrameReceiver::with_max_sync_delta(Some(10));
    let mut ir_swap = vec![123.0_f32; DEPTH_PIXELS];
    let mut depth_swap = vec![1500.0_f32; DEPTH_PIXELS];
    let mut pixels_swap = vec![0x55_u8; COLOR_FRAME_BYTES];
    run_bench("sync_pair_swap_zero_copy", 10, 80, || {
        ts = ts.wrapping_add(33);
        rx_swap.on_depth_swap(DepthFrameSwap {
            sequence: ts,
            timestamp: ts,
            ir: black_box(&mut ir_swap),
            depth: black_box(&mut depth_swap),
            color_depth_map: None,
        });
        rx_swap.on_color_swap(ColorFrameSwap {
            sequence: ts,
            timestamp: ts.wrapping_add(1),
            exposure: 16.0,
            gain: 1.0,
            gamma: 2.2,
            format: RgbOutputFormat::Bgrx,
            pixels: black_box(&mut pixels_swap),
        });
        assert!(rx_swap.wait_for_new_frame(Duration::from_millis(50), &mut synced));
        black_box(synced.bgrx[0]);
        Ok(())
    })?;

    // Measure on_depth latency while a color producer continuously hammers on_color!
    let rx_conc = Arc::new(SyncMultiFrameReceiver::with_max_sync_delta(None));
    let stop_flag = Arc::new(AtomicBool::new(false));
    let ready_barrier = Arc::new(Barrier::new(2));
    let rx_c = Arc::clone(&rx_conc);
    let stop_c = Arc::clone(&stop_flag);
    let barrier_c = Arc::clone(&ready_barrier);
    let color_thread = thread::spawn(move || {
        let bgrx = vec![0x77_u8; COLOR_FRAME_BYTES];
        // Warm up first color push before signaling barrier so allocation/page-faults are done.
        rx_c.on_color(ColorFrame {
            sequence: 0,
            timestamp: 0,
            exposure: 1.0,
            gain: 1.0,
            gamma: 2.2,
            bgrx: &bgrx,
        });
        barrier_c.wait();
        let mut seq = 0_u32;
        while !stop_c.load(Ordering::Relaxed) {
            seq = seq.wrapping_add(1);
            rx_c.on_color(ColorFrame {
                sequence: seq,
                timestamp: seq,
                exposure: 1.0,
                gain: 1.0,
                gamma: 2.2,
                bgrx: &bgrx,
            });
        }
    });
    ready_barrier.wait();
    run_bench("sync_on_depth_under_color_load", 5, 40, || {
        ts = ts.wrapping_add(1);
        rx_conc.on_depth(DepthFrame {
            sequence: ts,
            timestamp: ts,
            ir: black_box(&ir_src),
            depth: black_box(&depth_src),
        });
        Ok(())
    })?;
    stop_flag.store(true, Ordering::Release);
    let _ = color_thread.join();

    Ok(())
}
