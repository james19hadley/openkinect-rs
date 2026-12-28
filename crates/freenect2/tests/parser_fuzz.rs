//! Adversarial and property-based parser, stream, calibration, JPEG, and sync robustness tests
//! for `freenect2`.

#![forbid(unsafe_code)]

use std::sync::Arc;
use std::thread;
use std::time::Duration;

use freenect2::calibration::{
    DepthCameraParamsResponse, P0_TABLES_RESPONSE_SIZE, P0Tables, RgbCameraParamsResponse,
    parse_color_camera_params, parse_ir_camera_params, parse_p0_tables_into,
};
use freenect2::depth_packet_stream_parser::{
    DEPTH_PACKET_LOSS_INTERVAL, DepthPacketStreamParser, DepthSubPacketFooter,
};
use freenect2::error::{Freenect2Error, ProtocolError};
use freenect2::protocol::{
    ColorSettingResponse, CommandWireSpec, FirmwareCommand, FirmwareVersionResponse, RawCommand,
    ResponseComplete, SerialNumberResponse, Status0x090000Response, is_response_complete,
    parse_serial_number, parse_status_0x090000,
};
use freenect2::registration::Registration;
use freenect2::rgb::{
    RgbOutputFormat, RgbPacketProcessor, active_jpeg_backend, decode_rgb_jpeg_into,
    decode_rgb_jpeg_into_format, decode_rgb_jpeg_rgba_into,
};
use freenect2::rgb_packet_stream_parser::{
    RGB_RAW_PACKET_HEADER_SIZE, RGB_STREAM_BUFFER_CAPACITY, RawRgbPacketHeader, RgbPacketFooter,
    RgbPacketStreamParser,
};
use freenect2::sync::{SyncMultiFrameReceiver, SyncedFramePair};
use freenect2::tof_cpu::{
    CpuDepthPacketProcessor, DEPTH_MIN_PACKET_BYTES, DEPTH_PACKET_SUBFRAMES, DEPTH_SUBFRAME_BYTES,
    DepthProcessorConfig, IrCameraTables, decode_pixel_measurement,
};
use freenect2::tof_kde::{KdeDepthPacketProcessor, KdeParams};
use freenect2::usb::{ColorFrameSwap, DepthFrameSwap};
use freenect2::{
    BIGDEPTH_PIXELS, COLOR_FRAME_BYTES, COLOR_HEIGHT, COLOR_WIDTH, ColorCameraParams, ColorFrame,
    DEPTH_LUT_SIZE, DEPTH_PIXELS, DEPTH_SUBPACKET_FOOTER_SIZE, DEPTH_SUBPACKET_FULL_SIZE,
    DepthFrame, IrCameraParams, REGISTERED_FRAME_BYTES, RGB_PACKET_FOOTER_SIZE,
    RGB_PACKET_MAGIC_9999, RGB_PACKET_MAGIC_BBBB,
};

#[derive(Clone, Copy)]
struct Xorshift64(u64);

impl Xorshift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    #[allow(clippy::cast_possible_truncation)]
    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    #[allow(clippy::cast_possible_truncation)]
    fn next_u8(&mut self) -> u8 {
        self.next_u64() as u8
    }

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&v[..n]);
        }
    }

    fn next_f32_weird(&mut self) -> f32 {
        match self.next_u8() % 8 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => 0.0,
            4 => -0.0,
            5 => f32::MIN_POSITIVE * 0.5,
            _ => f32::from_bits(self.next_u32()),
        }
    }
}

#[test]
fn fuzz_protocol_and_calibration_parsers_10k_iterations() {
    let mut rng = Xorshift64(0xF2_4422_9900_0001_u64);
    let mut buf = vec![0_u8; 16_384];

    for i in 0..10_000_usize {
        let len = match i % 10 {
            0 => 0,
            1 => 16,
            2 => 20,
            3 => 24,
            4 => 36,
            5 => 152,
            6 => 176,
            _ => (rng.next_u32() as usize) % buf.len(),
        };
        let slice = &mut buf[..len];
        rng.fill_bytes(slice);

        // Occasionally splice genuine Kinect v2 command/completion magics so deep branches run.
        if len >= 4 && (i & 1) == 0 {
            let magic = match i % 4 {
                0 => 0x0602_2009_u32,
                2 => 0x0A6F_E000_u32,
                _ => rng.next_u32(),
            };
            slice[..4].copy_from_slice(&magic.to_le_bytes());
        }

        let _ = RawCommand::parse(slice);
        let _ = ResponseComplete::parse(slice);
        let _ = is_response_complete(slice);
        let _ = SerialNumberResponse::parse(slice);
        let _ = parse_serial_number(slice);
        let _ = FirmwareVersionResponse::parse(slice);
        let _ = Status0x090000Response::parse(slice);
        let _ = parse_status_0x090000(slice);
        let _ = ColorSettingResponse::parse(slice);

        let _ = DepthCameraParamsResponse::parse(slice);
        let _ = parse_ir_camera_params(slice);
        let _ = parse_color_camera_params(slice);
        let _ = RgbCameraParamsResponse::parse(slice);
        let _ = DepthSubPacketFooter::parse(slice);
        let _ = RawRgbPacketHeader::parse(slice);
        let _ = RgbPacketFooter::parse(slice);

        if i < 64 {
            let mut big_p0 = vec![0_u8; 1_302_600];
            rng.fill_bytes(&mut big_p0[..256]);
            assert!(P0Tables::from_command_response(&slice[..len.min(1024)]).is_err());
            let parsed = P0Tables::from_command_response(&big_p0);
            assert!(parsed.is_ok());
            let parsed_raw = P0Tables::from_command_response_raw(&big_p0);
            assert!(parsed_raw.is_ok());
            let mut p0_0 = vec![0_u16; DEPTH_PIXELS];
            let mut p0_1 = vec![0_u16; DEPTH_PIXELS];
            let mut p0_2 = vec![0_u16; DEPTH_PIXELS];
            assert!(parse_p0_tables_into(&big_p0, &mut p0_0, &mut p0_1, &mut p0_2, true).is_ok());
        }
    }
}

#[test]
fn fuzz_ir_tables_registration_and_decode_pixel_measurement() {
    let mut rng = Xorshift64(0x70F_7AB1_E500_0001_u64);
    let mut lut = [0_i16; DEPTH_LUT_SIZE];
    for (idx, slot) in lut.iter_mut().enumerate() {
        *slot = i16::try_from(idx).unwrap_or(0) - 1024;
    }
    let dummy_pkt = vec![0xAA_u8; DEPTH_SUBPACKET_FULL_SIZE];

    for i in 0..500_usize {
        let ir = IrCameraParams {
            fx: rng.next_f32_weird(),
            fy: rng.next_f32_weird(),
            cx: rng.next_f32_weird(),
            cy: rng.next_f32_weird(),
            k1: rng.next_f32_weird(),
            k2: rng.next_f32_weird(),
            k3: rng.next_f32_weird(),
            p1: rng.next_f32_weird(),
            p2: rng.next_f32_weird(),
        };
        let color = ColorCameraParams {
            fx: rng.next_f32_weird(),
            fy: rng.next_f32_weird(),
            cx: rng.next_f32_weird(),
            cy: rng.next_f32_weird(),
            shift_d: rng.next_f32_weird(),
            shift_m: rng.next_f32_weird(),
            mx_x3y0: rng.next_f32_weird(),
            mx_x0y3: rng.next_f32_weird(),
            mx_x2y1: rng.next_f32_weird(),
            mx_x1y2: rng.next_f32_weird(),
            mx_x2y0: rng.next_f32_weird(),
            mx_x0y2: rng.next_f32_weird(),
            mx_x1y1: rng.next_f32_weird(),
            mx_x1y0: rng.next_f32_weird(),
            mx_x0y1: rng.next_f32_weird(),
            mx_x0y0: rng.next_f32_weird(),
            my_x3y0: rng.next_f32_weird(),
            my_x0y3: rng.next_f32_weird(),
            my_x2y1: rng.next_f32_weird(),
            my_x1y2: rng.next_f32_weird(),
            my_x2y0: rng.next_f32_weird(),
            my_x0y2: rng.next_f32_weird(),
            my_x1y1: rng.next_f32_weird(),
            my_x1y0: rng.next_f32_weird(),
            my_x0y1: rng.next_f32_weird(),
            my_x0y0: rng.next_f32_weird(),
        };
        let _ = IrCameraTables::new(ir);
        let _ = Registration::new(ir, color);

        let sub = i % 15;
        let x = (rng.next_u32() as usize) % 600;
        let y = (rng.next_u32() as usize) % 500;
        let slice_len = (rng.next_u32() as usize) % dummy_pkt.len();
        let _ = decode_pixel_measurement(&dummy_pkt[..slice_len], &lut, sub, x, y);
    }

    // Exercise Registration::apply with non-finite/extreme depth values on valid params.
    let valid_ir = IrCameraParams {
        fx: 365.0,
        fy: 365.0,
        cx: 255.5,
        cy: 211.5,
        k1: 0.09,
        k2: -0.27,
        k3: 0.09,
        p1: 0.0,
        p2: 0.0,
    };
    let valid_color = ColorCameraParams {
        fx: 1081.37,
        fy: 1081.37,
        cx: 959.5,
        cy: 539.5,
        shift_d: 863.0,
        shift_m: 52.0,
        ..Default::default()
    };
    if let Ok(mut reg) = Registration::new(valid_ir, valid_color) {
        let rgb = vec![128_u8; COLOR_FRAME_BYTES];
        let mut depth = vec![0.0_f32; DEPTH_PIXELS];
        for slot in &mut depth {
            *slot = rng.next_f32_weird();
        }
        let mut undist = vec![0.0_f32; DEPTH_PIXELS];
        let mut reg_bgrx = vec![0_u8; REGISTERED_FRAME_BYTES];
        let mut bigdepth = vec![0.0_f32; BIGDEPTH_PIXELS];
        let mut map = vec![0_i32; DEPTH_PIXELS];
        let _ = reg.apply(
            &rgb,
            &depth,
            &mut undist,
            &mut reg_bgrx,
            true,
            Some(&mut bigdepth),
            Some(&mut map),
        );
    }
}

#[test]
fn fuzz_depth_and_rgb_stream_parsers() {
    let mut rng = Xorshift64(0xD397_4574_EA30_u64);
    let mut depth_parser = DepthPacketStreamParser::new();
    let mut rgb_parser = RgbPacketStreamParser::new();
    let mut chunk = vec![0_u8; DEPTH_SUBPACKET_FULL_SIZE + 512];

    for i in 0..1_500_usize {
        if i % 300 == 0 {
            depth_parser.reset();
            rgb_parser.reset();
        }
        let len = match i % 7 {
            0 => 0,
            1 => DEPTH_SUBPACKET_FULL_SIZE,
            2 => DEPTH_SUBPACKET_FOOTER_SIZE,
            3 => 1024,
            _ => (rng.next_u32() as usize) % (8192 + 64),
        };
        rng.fill_bytes(&mut chunk[..len]);

        // Forge corrupt RGB footers with adversarial filler_length and packet_size values.
        if len >= RGB_PACKET_FOOTER_SIZE && (i % 5) == 0 {
            let off = len - RGB_PACKET_FOOTER_SIZE;
            chunk[off..off + 4].copy_from_slice(&RGB_PACKET_MAGIC_9999.to_le_bytes());
            chunk[off + 8..off + 12].copy_from_slice(&u32::MAX.to_le_bytes());
            chunk[off + 32..off + 36].copy_from_slice(&RGB_PACKET_MAGIC_BBBB.to_le_bytes());
            chunk[off + 36..off + 40]
                .copy_from_slice(&u32::try_from(len).unwrap_or(u32::MAX).to_le_bytes());
        }

        depth_parser.feed_with_ready(&chunk[..len], (i & 1) == 0, |pkt| {
            assert_ne!(pkt.data, []);
        });
        rgb_parser.feed_with_ready(&chunk[..len], (i & 1) == 0, |pkt| {
            assert_ne!(pkt.jpeg, []);
        });
    }
}

#[test]
fn fuzz_rgb_jpeg_decoder_2k_corrupt_inputs() {
    let mut rng = Xorshift64(0x1FE9_DECD_0002_u64);
    let mut out = vec![0_u8; COLOR_FRAME_BYTES];
    let mut proc_strict = RgbPacketProcessor::with_strict_mode(true);
    let mut proc_relaxed = RgbPacketProcessor::with_strict_mode(false);
    let mut payload = vec![0_u8; 4096];

    for i in 0..2_000_usize {
        let len = (rng.next_u32() as usize) % payload.len();
        let slice = &mut payload[..len];
        rng.fill_bytes(slice);
        // Frequently prepend JPEG SOI + SOF0 markers so the JPEG entropy/header parser runs deep.
        if len >= 16 && (i % 3) != 0 {
            slice[0] = 0xFF;
            slice[1] = 0xD8;
            slice[2] = 0xFF;
            slice[3] = 0xC0;
        }
        let _ = decode_rgb_jpeg_into(slice, &mut out);
        if (i & 1) == 0 {
            let _ = proc_strict.process(slice);
        } else {
            let _ = proc_relaxed.process(slice);
        }
    }
}

#[test]
fn sync_multi_frame_receiver_concurrency_and_stop() {
    let rx = Arc::new(SyncMultiFrameReceiver::with_max_sync_delta(Some(10)));
    let rx_d = Arc::clone(&rx);
    let rx_c = Arc::clone(&rx);

    let depth_prod = thread::spawn(move || {
        let depth_buf = vec![1200.0_f32; DEPTH_PIXELS];
        let ir_buf = vec![100.0_f32; DEPTH_PIXELS];
        for seq in 0_u32..40 {
            rx_d.on_depth(DepthFrame {
                timestamp: seq * 33,
                sequence: seq,
                depth: &depth_buf,
                ir: &ir_buf,
            });
            thread::sleep(Duration::from_millis(1));
        }
    });

    let color_prod = thread::spawn(move || {
        let rgb_buf = vec![0x44_u8; COLOR_FRAME_BYTES];
        for seq in 0_u32..40 {
            rx_c.on_color(ColorFrame {
                timestamp: seq * 33 + 2,
                sequence: seq,
                bgrx: &rgb_buf,
                exposure: 0.0,
                gain: 1.0,
                gamma: 1.0,
            });
            thread::sleep(Duration::from_millis(1));
        }
    });

    let mut out = SyncedFramePair::new();
    let mut got = 0_usize;
    for _ in 0..40 {
        if rx.wait_for_new_frame(Duration::from_millis(25), &mut out) {
            got += 1;
            assert!(out.depth_timestamp.abs_diff(out.color_timestamp) <= 10);
        }
    }
    assert!(got > 0, "expected synced pairs under concurrent production");

    let _ = depth_prod.join();
    let _ = color_prod.join();

    rx.stop();
    assert!(!rx.wait_for_new_frame(Duration::from_millis(20), &mut out));
    rx.reset();
    assert!(!rx.has_new_frame());
}

fn make_depth_subpacket_into(
    buf: &mut [u8],
    sequence: u32,
    subsequence: u32,
    timestamp: u32,
    length_override: Option<u32>,
    fill: u8,
) {
    buf[..DEPTH_SUBFRAME_BYTES].fill(fill);
    let footer = DepthSubPacketFooter {
        magic0: 0,
        magic1: 0,
        timestamp,
        sequence,
        subsequence,
        length: length_override.unwrap_or_else(|| u32::try_from(DEPTH_SUBFRAME_BYTES).unwrap_or(0)),
        fields: [0; 32],
    };
    let _ = footer.encode(&mut buf[DEPTH_SUBFRAME_BYTES..DEPTH_SUBPACKET_FULL_SIZE]);
}

#[test]
#[allow(clippy::too_many_lines)]
fn fuzz_depth_stream_parser_subsequences_wraparound_and_drops() {
    let mut parser = DepthPacketStreamParser::default();
    assert_eq!(parser.current_sequence(), 0);
    assert_eq!(parser.current_subsequence_mask(), 0);
    assert_eq!(parser.processed_packets(), u32::MAX);

    let mut pkt = vec![0_u8; DEPTH_SUBPACKET_FULL_SIZE];
    let mut emitted_seqs = Vec::new();

    // 1. Sequence wraparound u32::MAX -> 0 -> 1 with zero lost packets.
    for sub in 0..DEPTH_PACKET_SUBFRAMES {
        let sub_u32 = u32::try_from(sub).unwrap_or(0);
        make_depth_subpacket_into(&mut pkt, u32::MAX, sub_u32, 100 + sub_u32, None, 0x11);
        parser.feed(&pkt[..4096], |_| {});
        parser.feed(&pkt[4096..], |_| {});
    }
    assert_eq!(parser.current_sequence(), u32::MAX);
    assert_eq!(parser.current_subsequence_mask(), 0x3FF);

    for sub in 0..DEPTH_PACKET_SUBFRAMES {
        let sub_u32 = u32::try_from(sub).unwrap_or(0);
        make_depth_subpacket_into(&mut pkt, 0, sub_u32, 200 + sub_u32, None, 0x22);
        parser.feed(&pkt, |frame| emitted_seqs.push(frame.sequence));
    }
    // Emit seq 0 with ready = false -> skipped_not_ready increments.
    make_depth_subpacket_into(&mut pkt, 1, 0, 300, None, 0x33);
    parser.feed_with_ready(&pkt, false, |frame| emitted_seqs.push(frame.sequence));
    assert_eq!(emitted_seqs, vec![u32::MAX]);
    assert_eq!(parser.stats().skipped_not_ready, 1);
    assert_eq!(parser.stats().lost_packets, 0);

    // Complete seq 1, then jump to seq = DEPTH_PACKET_LOSS_INTERVAL + 5 (triggering loss resync).
    for sub in 1..DEPTH_PACKET_SUBFRAMES {
        let sub_u32 = u32::try_from(sub).unwrap_or(0);
        make_depth_subpacket_into(&mut pkt, 1, sub_u32, 300 + sub_u32, None, 0x33);
        parser.feed(&pkt, |_| {});
    }
    let jump_seq = DEPTH_PACKET_LOSS_INTERVAL + 5;
    make_depth_subpacket_into(&mut pkt, jump_seq, 0, 400, None, 0x44);
    parser.feed(&pkt, |frame| emitted_seqs.push(frame.sequence));
    assert_eq!(emitted_seqs, vec![u32::MAX, 1]);
    assert_eq!(parser.stats().lost_packets, 1);

    // Complete jump_seq, then emit on seq = 2 * DEPTH_PACKET_LOSS_INTERVAL via `feed_into_processor`.
    for sub in 1..DEPTH_PACKET_SUBFRAMES {
        let sub_u32 = u32::try_from(sub).unwrap_or(0);
        make_depth_subpacket_into(&mut pkt, jump_seq, sub_u32, 400 + sub_u32, None, 0x44);
        parser.feed(&pkt, |_| {});
    }
    let mut cpu = CpuDepthPacketProcessor::uninitialized();
    let mut ir_out = vec![0.0_f32; DEPTH_PIXELS];
    let mut depth_out = vec![0.0_f32; DEPTH_PIXELS];
    make_depth_subpacket_into(&mut pkt, DEPTH_PACKET_LOSS_INTERVAL * 2, 0, 500, None, 0x55);
    let proc_res = parser.feed_into_processor(&pkt, &mut cpu, &mut ir_out, &mut depth_out);
    assert!(matches!(
        proc_res,
        Err(Freenect2Error::MissingCalibration(_))
    ));

    // Footer corruption: wrong length, invalid subsequences (10, 31, 32, u32::MAX), partial + ZLP.
    make_depth_subpacket_into(&mut pkt, 90, 0, 600, Some(1234), 0xAA);
    parser.feed(&pkt, |_| {});
    assert_eq!(parser.stats().length_mismatch_subpackets, 1);

    for bad_sub in [10_u32, 31, 32, u32::MAX] {
        make_depth_subpacket_into(&mut pkt, 90, bad_sub, 601, None, 0xBB);
        parser.feed(&pkt, |_| {});
    }
    assert!(parser.stats().invalid_subsequences >= 4);

    // Back-to-back partial drops + deterministic mutated stream fuzzing.
    let mut rng = Xorshift64(0xD397_4F00_2200_u64);
    let mut fuzz_chunk = vec![0_u8; 4096];
    for step in 0..2_000_usize {
        if step % 20 == 0 {
            // Occasionally feed a full-sized subpacket with mutated footer fields.
            let seq = match step % 60 {
                0 => u32::MAX,
                20 => 0,
                _ => rng.next_u32() % 64,
            };
            let sub = rng.next_u32() % 14;
            let len_ov = if (step % 40) == 0 {
                Some(rng.next_u32())
            } else {
                None
            };
            make_depth_subpacket_into(&mut pkt, seq, sub, rng.next_u32(), len_ov, rng.next_u8());
            parser.feed_with_ready(&pkt, (step % 3) != 0, |frame| {
                assert_eq!(
                    frame.data.len(),
                    DEPTH_SUBFRAME_BYTES * DEPTH_PACKET_SUBFRAMES
                );
            });
        } else {
            let n = match step % 5 {
                0 => 0,
                1 => DEPTH_SUBPACKET_FOOTER_SIZE,
                _ => (rng.next_u32() as usize) % fuzz_chunk.len(),
            };
            rng.fill_bytes(&mut fuzz_chunk[..n]);
            parser.feed_with_ready(&fuzz_chunk[..n], (step & 1) == 0, |frame| {
                assert_eq!(
                    frame.data.len(),
                    DEPTH_SUBFRAME_BYTES * DEPTH_PACKET_SUBFRAMES
                );
            });
        }
    }
}

fn build_rgb_packet(
    hdr_seq: u32,
    ftr_seq: u32,
    payload: &[u8],
    align_pad: usize,
    filler_len: usize,
    filler_field_override: Option<u32>,
    size_override: Option<u32>,
) -> Vec<u8> {
    let total = RGB_RAW_PACKET_HEADER_SIZE
        + payload.len()
        + align_pad
        + filler_len
        + RGB_PACKET_FOOTER_SIZE;
    let mut out = Vec::with_capacity(total);
    let mut hdr = [0_u8; RGB_RAW_PACKET_HEADER_SIZE];
    let _ = RawRgbPacketHeader {
        sequence: hdr_seq,
        magic_header: RGB_PACKET_MAGIC_BBBB,
    }
    .encode(&mut hdr);
    out.extend_from_slice(&hdr);
    out.extend_from_slice(payload);
    out.resize(out.len() + align_pad, 0xA5);
    out.resize(out.len() + filler_len, b'Z');
    let mut ftr = [0_u8; RGB_PACKET_FOOTER_SIZE];
    let _ = RgbPacketFooter {
        magic_header: RGB_PACKET_MAGIC_9999,
        sequence: ftr_seq,
        filler_length: filler_field_override
            .unwrap_or_else(|| u32::try_from(filler_len).unwrap_or(0)),
        unknown1: 0,
        unknown2: 0,
        timestamp: 42_000,
        exposure: 10.0,
        gain: 1.5,
        magic_footer: RGB_PACKET_MAGIC_BBBB,
        packet_size: size_override.unwrap_or_else(|| u32::try_from(total).unwrap_or(0)),
        gamma: 2.2,
        unknown4: [0; 3],
    }
    .encode(&mut ftr);
    out.extend_from_slice(&ftr);
    out
}

#[test]
#[allow(clippy::too_many_lines)]
fn fuzz_rgb_stream_parser_split_boundaries_wraparound_and_skip() {
    // Encode short-buffer error branches on header & footer.
    let mut short_h = [0_u8; RGB_RAW_PACKET_HEADER_SIZE - 1];
    assert_eq!(
        RawRgbPacketHeader {
            sequence: 1,
            magic_header: RGB_PACKET_MAGIC_BBBB,
        }
        .encode(&mut short_h),
        Err(ProtocolError::OutputBufferTooSmall {
            required: RGB_RAW_PACKET_HEADER_SIZE,
            actual: RGB_RAW_PACKET_HEADER_SIZE - 1,
        })
    );
    let mut short_f = [0_u8; RGB_PACKET_FOOTER_SIZE - 1];
    assert_eq!(
        RgbPacketFooter {
            magic_header: RGB_PACKET_MAGIC_9999,
            sequence: 1,
            filler_length: 0,
            unknown1: 0,
            unknown2: 0,
            timestamp: 0,
            exposure: 0.0,
            gain: 0.0,
            magic_footer: RGB_PACKET_MAGIC_BBBB,
            packet_size: 64,
            gamma: 0.0,
            unknown4: [0; 3],
        }
        .encode(&mut short_f),
        Err(ProtocolError::OutputBufferTooSmall {
            required: RGB_PACKET_FOOTER_SIZE,
            actual: RGB_PACKET_FOOTER_SIZE - 1,
        })
    );

    let mut parser = RgbPacketStreamParser::default();
    let valid_jpeg = [0xFF_u8, 0xD8, 0x11, 0x22, 0x33, 0x44, 0xFF, 0xD9];

    // Arbitrary USB chunk boundaries splitting magic headers & footers + u32::MAX -> 0 wrap + gap.
    let mut seqs = Vec::new();
    for (seq, step) in [(u32::MAX, 1_usize), (0, 3), (5, 7), (6, 55)] {
        let pkt = build_rgb_packet(seq, seq, &valid_jpeg, (seq as usize) & 3, 12, None, None);
        for chunk in pkt.chunks(step) {
            parser.feed(chunk, |frame| {
                seqs.push(frame.sequence);
                assert_eq!(frame.jpeg, valid_jpeg);
            });
        }
    }
    assert_eq!(seqs, vec![u32::MAX, 0, 5, 6]);
    assert_eq!(parser.stats().lost_packets, 4);

    // ready = false skips frame cleanly.
    let p_skip = build_rgb_packet(7, 7, &valid_jpeg, 0, 8, None, None);
    let mut emitted_when_not_ready = false;
    parser.feed_with_ready(&p_skip, false, |_| {
        emitted_when_not_ready = true;
    });
    assert!(!emitted_when_not_ready);
    assert_eq!(parser.stats().skipped_not_ready, 1);

    // Filler error reset (`filler_length > payload_space`).
    let p_filler = build_rgb_packet(8, 8, &valid_jpeg, 0, 4, Some(9999), None);
    parser.feed(&p_filler, |_| {});
    assert_eq!(parser.stats().filler_error_resets, 1);

    // Missing EOI resets (both normal payload without FF D9 and 1-byte payload `< 2`).
    let p_no_eoi = build_rgb_packet(9, 9, &[0xFF, 0xD8, 0x12, 0x34, 0x56], 0, 4, None, None);
    parser.feed(&p_no_eoi, |_| {});
    let p_tiny_no_eoi = build_rgb_packet(10, 10, &[0xAA], 0, 0, None, None);
    parser.feed(&p_tiny_no_eoi, |_| {});
    assert_eq!(parser.stats().missing_eoi_resets, 2);

    // Skip-mode (`feed_if_active(_, false, _)`) header mismatch & overflow resets.
    let p_bad_sz = build_rgb_packet(11, 11, &valid_jpeg, 0, 8, None, Some(12345));
    for chunk in p_bad_sz.chunks(13) {
        parser.feed_if_active(chunk, false, |_| {});
    }
    assert_eq!(parser.stats().header_mismatch_resets, 1);

    let oversized = vec![0xCC_u8; RGB_STREAM_BUFFER_CAPACITY + 16];
    parser.feed_if_active(&oversized, false, |_| {});
    assert_eq!(parser.stats().overflow_resets, 1);

    // `feed_into_processor` propagates JPEG decode error on bogus payload.
    let mut rgb_proc = RgbPacketProcessor::new();
    let p_bad_jpg = build_rgb_packet(12, 12, &valid_jpeg, 0, 4, None, None);
    let res = parser.feed_into_processor(&p_bad_jpg, &mut rgb_proc);
    assert!(
        matches!(res, Err(Freenect2Error::JpegDecode { .. })),
        "expected JpegDecode error on bogus JPEG payload, got {res:?}"
    );

    // 3,000-iteration mutated chunk campaign with split headers/footers.
    let mut rng = Xorshift64(0x9999_BBBB_1234_u64);
    let mut chunk = vec![0_u8; 4096];
    for i in 0..3_000_usize {
        if i % 500 == 0 {
            parser.reset();
        }
        let len = (rng.next_u32() as usize) % chunk.len();
        rng.fill_bytes(&mut chunk[..len]);
        if len >= RGB_PACKET_FOOTER_SIZE && (i % 7) == 0 {
            let off = len - RGB_PACKET_FOOTER_SIZE;
            chunk[off..off + 4].copy_from_slice(&RGB_PACKET_MAGIC_9999.to_le_bytes());
            chunk[off + 32..off + 36].copy_from_slice(&RGB_PACKET_MAGIC_BBBB.to_le_bytes());
            let forged_len =
                u32::try_from(parser.buffered_len().saturating_add(len)).unwrap_or(u32::MAX);
            chunk[off + 36..off + 40].copy_from_slice(&forged_len.to_le_bytes());
        }
        parser.feed_if_active(&chunk[..len], (i % 4) != 0, |pkt| {
            assert!(pkt.jpeg.len() >= 2);
            assert_eq!(&pkt.jpeg[pkt.jpeg.len() - 2..], &[0xFF, 0xD9]);
        });
    }
}

#[test]
fn fuzz_protocol_commands_and_calibration_edges() {
    // Exercise all `FirmwareCommand` variants via `encode_fixed()` and `RawCommand::parse`.
    let commands = [
        FirmwareCommand::ReadStatus0x100007 { sequence: 1 },
        FirmwareCommand::ReadStatus0x02006F { sequence: 2 },
        FirmwareCommand::ReadStatus0x020070 { sequence: 3 },
        FirmwareCommand::ReadData0x26 { sequence: 4 },
        FirmwareCommand::Unknown0x46 { sequence: 5 },
        FirmwareCommand::Unknown0x47 { sequence: 6 },
        FirmwareCommand::Shutdown { sequence: 7 },
        FirmwareCommand::SetModeEnabledWith0x00500050 { sequence: 8 },
    ];
    for cmd in commands {
        let (buf, len) = cmd.encode_fixed();
        assert!(RawCommand::parse(&buf[..len]).is_ok());
        let spec = cmd.wire_spec();
        assert!(spec.encode_fixed().is_ok());
    }

    // Unsupported parameter count on `CommandWireSpec::encode`.
    let bad_cmd = CommandWireSpec {
        sequence: 1,
        max_response_length: 0,
        min_response_length: 0,
        command: 0x22,
        param_count: 2,
        params: [0; 4],
    };
    let mut cmd_buf = [0_u8; 64];
    assert!(matches!(
        bad_cmd.encode(&mut cmd_buf),
        Err(ProtocolError::UnsupportedCommandLength(_))
    ));
    assert!(matches!(
        bad_cmd.encode_fixed(),
        Err(ProtocolError::UnsupportedCommandLength(_))
    ));

    // `SerialNumberResponse` (UTF-16LE wire format), `FirmwareVersionResponse`, `Status0x090000Response`.
    let utf16_serial: Vec<u8> = "051864434747"
        .encode_utf16()
        .chain(std::iter::once(0_u16))
        .flat_map(u16::to_le_bytes)
        .collect();
    if let Ok(sn) = SerialNumberResponse::parse(&utf16_serial) {
        assert_eq!(sn.as_str(), "051864434747");
        assert_eq!(format!("{sn}"), "051864434747");
        assert_eq!(sn.into_string(), "051864434747");
    }
    let mut fw_payload = vec![0_u8; 256];
    fw_payload[0..2].copy_from_slice(&4_u16.to_le_bytes());
    fw_payload[2..4].copy_from_slice(&3_u16.to_le_bytes());
    fw_payload[4..8].copy_from_slice(&3911_u32.to_le_bytes());
    if let Ok(fw) = FirmwareVersionResponse::parse(&fw_payload) {
        assert_ne!(fw.subsystems(), []);
        assert_ne!(format!("{fw}"), "");
    }
    if let Ok(st) = Status0x090000Response::parse(&0x1234_5678_u32.to_le_bytes()) {
        assert_eq!(st.to_number(), 0x1234_5678);
    }

    // `parse_p0_tables_into` mismatched output buffer lengths & `P0Tables::tables()`.
    let p0_raw = vec![0_u8; P0_TABLES_RESPONSE_SIZE];
    let mut p0_ok = vec![0_u16; DEPTH_PIXELS];
    let mut p0_ok2 = vec![0_u16; DEPTH_PIXELS];
    let mut p0_short = vec![0_u16; 16];
    assert!(matches!(
        parse_p0_tables_into(&p0_raw, &mut p0_short, &mut p0_ok, &mut p0_ok2, true),
        Err(Freenect2Error::InvalidBufferLength { .. })
    ));
    assert!(matches!(
        parse_p0_tables_into(&p0_raw, &mut p0_ok, &mut p0_short, &mut p0_ok2, true),
        Err(Freenect2Error::InvalidBufferLength { .. })
    ));
    assert!(matches!(
        parse_p0_tables_into(&p0_raw, &mut p0_ok, &mut p0_ok2, &mut p0_short, true),
        Err(Freenect2Error::InvalidBufferLength { .. })
    ));
    if let Ok(p0_tables) = P0Tables::from_command_response(&p0_raw) {
        let arr = p0_tables.tables();
        assert_eq!(arr[0].len(), DEPTH_PIXELS);
        assert_eq!(arr[1].len(), DEPTH_PIXELS);
        assert_eq!(arr[2].len(), DEPTH_PIXELS);
    }
}

struct JpegBitWriter<'a> {
    out: &'a mut Vec<u8>,
    bit_buf: u32,
    bits_in: u8,
}

impl JpegBitWriter<'_> {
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

/// Build a valid baseline `1920x1080` YUV422 (`V=1`, `> 65_536` bytes) JPEG with `dri_mcus`.
#[allow(clippy::too_many_lines)]
fn build_synthetic_1080p_dri_jpeg(dri_mcus: u16) -> Vec<u8> {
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
    jpg.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
    jpg.extend_from_slice(&[4_u8; 64]);
    jpg.extend_from_slice(&[0xFF, 0xC0, 0x00, 17, 8]);
    jpg.extend_from_slice(&1080_u16.to_be_bytes());
    jpg.extend_from_slice(&1920_u16.to_be_bytes());
    jpg.extend_from_slice(&[3, 1, 0x21, 0, 2, 0x11, 0, 3, 0x11, 0]);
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

    let mcu_cols = COLOR_WIDTH / 16;
    let mcu_rows = COLOR_HEIGHT / 8;
    let total_mcus = mcu_cols * mcu_rows;
    let dri = usize::from(dri_mcus);
    let mut dc_pred = [0_i32; 3];
    let mut rst_idx = 0_u8;
    let mut bw = JpegBitWriter {
        out: &mut jpg,
        bit_buf: 0,
        bits_in: 0,
    };

    for mcu in 0..total_mcus {
        let r = mcu / mcu_cols;
        let c = mcu % mcu_cols;
        for (comp, rep) in [(0_usize, 2_usize), (1, 1), (2, 1)] {
            for rep_i in 0..rep {
                let target =
                    i32::try_from((r * 7 + c * 3 + comp * 11 + rep_i * 5) % 40).unwrap_or(0) - 20;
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

fn find_marker_offset(jpeg: &[u8], marker: u8) -> Option<usize> {
    jpeg.windows(2).position(|w| w == [0xFF, marker])
}

fn assert_bgrx_rgba_consistent(label: &str, jpeg: &[u8], bgrx: &mut [u8], rgba: &mut [u8]) {
    let res_bgrx = decode_rgb_jpeg_into(jpeg, bgrx);
    let res_rgba = decode_rgb_jpeg_rgba_into(jpeg, rgba);
    assert_eq!(
        res_bgrx.is_ok(),
        res_rgba.is_ok(),
        "{label}: Bgrx ({res_bgrx:?}) and Rgba ({res_rgba:?}) disagreed on acceptance"
    );
    if res_bgrx.is_ok() {
        for (idx, (b_px, r_px)) in bgrx
            .as_chunks::<4>()
            .0
            .iter()
            .zip(rgba.as_chunks::<4>().0.iter())
            .enumerate()
            .step_by(97)
        {
            assert_eq!(
                [b_px[2], b_px[1], b_px[0], b_px[3]],
                *r_px,
                "{label}: pixel {idx} mismatch between Bgrx and Rgba"
            );
            assert_eq!(r_px[3], 0xFF, "{label}: pixel {idx} alpha != 0xFF");
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn fuzz_synthetic_dri_1080p_jpegs_mutations_and_bgrx_rgba_consistency() {
    assert!(matches!(active_jpeg_backend(), "zune-jpeg" | "turbojpeg"));

    let mut bgrx = vec![0_u8; COLOR_FRAME_BYTES];
    let mut rgba = vec![0_u8; COLOR_FRAME_BYTES];
    let dri50 = build_synthetic_1080p_dri_jpeg(50);
    let dri120 = build_synthetic_1080p_dri_jpeg(120);
    assert!(dri50.len() >= 65_536 && dri120.len() >= 65_536);

    // 1. Valid DRI=50 and DRI=120 decode identically across Bgrx, Rgba, and RgbPacketProcessor.
    assert_bgrx_rgba_consistent("valid_dri50", &dri50, &mut bgrx, &mut rgba);
    assert_bgrx_rgba_consistent("valid_dri120", &dri120, &mut bgrx, &mut rgba);
    let mut proc_rgba = RgbPacketProcessor::with_format(RgbOutputFormat::Rgba);
    assert!(proc_rgba.strict_mode());
    proc_rgba.set_strict_mode(false);
    assert!(!proc_rgba.strict_mode());
    proc_rgba.set_strict_mode(true);
    assert_eq!(proc_rgba.output_format(), RgbOutputFormat::Rgba);
    let res_rgba = decode_rgb_jpeg_into_format(&dri50, &mut rgba, RgbOutputFormat::Rgba);
    assert!(
        res_rgba.is_ok(),
        "valid dri50 Rgba decode failed: {res_rgba:?}"
    );
    let res_proc = proc_rgba.decode_into(&dri120, &mut rgba);
    assert!(
        res_proc.is_ok(),
        "valid dri120 proc decode failed: {res_proc:?}"
    );
    let res_bgrx = proc_rgba.decode_into_format(&dri120, &mut bgrx, RgbOutputFormat::Bgrx);
    assert!(
        res_bgrx.is_ok(),
        "valid dri120 Bgrx decode failed: {res_bgrx:?}"
    );
    let mut short_out = vec![0_u8; 64];
    assert!(matches!(
        decode_rgb_jpeg_rgba_into(&dri50, &mut short_out),
        Err(Freenect2Error::InvalidBufferLength { .. })
    ));

    // 2. Targeted structural mutations on BOTH DRI=50 and DRI=120 bitstreams.
    for (idx, (tag, base)) in [("dri50", &dri50), ("dri120", &dri120)]
        .into_iter()
        .enumerate()
    {
        let sof_off = find_marker_offset(base, 0xC0).unwrap_or(0);
        let dri_off = find_marker_offset(base, 0xDD).unwrap_or(0);
        let scan_hdr_off = find_marker_offset(base, 0xDA).unwrap_or(0);

        // Truncations at every marker boundary (SOI, DQT, SOF0, DHT, DRI, SOS, mid-scan, pre-EOI).
        for &cut in &[
            0_usize,
            1,
            2,
            4,
            sof_off,
            sof_off + 4,
            dri_off,
            dri_off + 3,
            scan_hdr_off,
            scan_hdr_off + 6,
            scan_hdr_off + 14,
            base.len() / 2,
            base.len() - 2,
            base.len() - 1,
        ] {
            if cut < base.len() {
                assert_bgrx_rgba_consistent(
                    &format!("{tag}_trunc_{cut}"),
                    &base[..cut],
                    &mut bgrx,
                    &mut rgba,
                );
            }
        }

        // Flipped RST0..RST7 order in entropy scan.
        let mut flipped_rst = base.clone();
        if let Some(rel) = flipped_rst[scan_hdr_off + 14..]
            .windows(2)
            .position(|w| w == [0xFF, 0xD0])
        {
            flipped_rst[scan_hdr_off + 14 + rel + 1] = 0xD3;
        }
        assert_bgrx_rgba_consistent(
            &format!("{tag}_flipped_rst"),
            &flipped_rst,
            &mut bgrx,
            &mut rgba,
        );

        // Malformed DRI seg_len (fast rejection).
        let mut dri_badlen = base.clone();
        dri_badlen[dri_off + 3] = 3;
        assert_bgrx_rgba_consistent(
            &format!("{tag}_dri_badlen"),
            &dri_badlen,
            &mut bgrx,
            &mut rgba,
        );

        // Wrong dimensions (640x480) -> UnexpectedColorDimensions on both Bgrx and Rgba.
        let mut wrong_dims = base.clone();
        wrong_dims[sof_off + 5..sof_off + 7].copy_from_slice(&480_u16.to_be_bytes());
        wrong_dims[sof_off + 7..sof_off + 9].copy_from_slice(&640_u16.to_be_bytes());
        assert!(matches!(
            decode_rgb_jpeg_into(&wrong_dims, &mut bgrx),
            Err(Freenect2Error::UnexpectedColorDimensions { .. })
        ));
        assert!(matches!(
            decode_rgb_jpeg_rgba_into(&wrong_dims, &mut rgba),
            Err(Freenect2Error::UnexpectedColorDimensions { .. })
        ));

        // Non-baseline SOF2 (0xC2), bad SOS spectral selection (`Ss = 1`), and duplicate SOF0.
        let mut sof2 = base.clone();
        sof2[sof_off + 1] = 0xC2;
        assert_bgrx_rgba_consistent(&format!("{tag}_sof2"), &sof2, &mut bgrx, &mut rgba);

        let mut bad_sos = base.clone();
        bad_sos[scan_hdr_off + 11] = 1;
        assert_bgrx_rgba_consistent(&format!("{tag}_bad_sos"), &bad_sos, &mut bgrx, &mut rgba);

        let mut dup_sof = base.clone();
        let sof_copy = base[sof_off..sof_off + 19].to_vec();
        dup_sof.splice(sof_off..sof_off, sof_copy);
        assert_bgrx_rgba_consistent(&format!("{tag}_dup_sof"), &dup_sof, &mut bgrx, &mut rgba);

        // Mutations that trigger single-threaded fallback (still valid or near-valid 1080p JPEGs):
        // run once (on DRI=50) to keep debug test time fast while hitting every DRI fallback branch.
        if idx == 0 {
            // Duplicate 0xFF padding bytes before SOF0.
            let mut dup_ff = base.clone();
            dup_ff.splice(sof_off..sof_off, [0xFF, 0xFF, 0xFF]);
            assert_bgrx_rgba_consistent(
                &format!("{tag}_dup_ff_header"),
                &dup_ff,
                &mut bgrx,
                &mut rgba,
            );

            // DRI = 0 and non-divisible DRI = 77.
            let mut dri_zero = base.clone();
            dri_zero[dri_off + 4..dri_off + 6].copy_from_slice(&0_u16.to_be_bytes());
            assert_bgrx_rgba_consistent(
                &format!("{tag}_dri_zero"),
                &dri_zero,
                &mut bgrx,
                &mut rgba,
            );

            let mut dri_nondiv = base.clone();
            dri_nondiv[dri_off + 4..dri_off + 6].copy_from_slice(&77_u16.to_be_bytes());
            assert_bgrx_rgba_consistent(
                &format!("{tag}_dri_77"),
                &dri_nondiv,
                &mut bgrx,
                &mut rgba,
            );

            // Adobe APP14 (0xEE) marker injected before SOF0.
            let mut app14 = base.clone();
            let adobe_seg = [
                0xFF_u8, 0xEE, 0x00, 14, b'A', b'd', b'o', b'b', b'e', 0, 100, 0, 0, 0, 0, 1,
            ];
            app14.splice(sof_off..sof_off, adobe_seg);
            assert_bgrx_rgba_consistent(
                &format!("{tag}_adobe_app14"),
                &app14,
                &mut bgrx,
                &mut rgba,
            );

            // RGB component IDs (`b"RGB"`) in SOF0 and SOS.
            let mut rgb_ids = base.clone();
            rgb_ids[sof_off + 10] = b'R';
            rgb_ids[sof_off + 13] = b'G';
            rgb_ids[sof_off + 16] = b'B';
            rgb_ids[scan_hdr_off + 5] = b'R';
            rgb_ids[scan_hdr_off + 7] = b'G';
            rgb_ids[scan_hdr_off + 9] = b'B';
            assert_bgrx_rgba_consistent(
                &format!("{tag}_rgb_comp_ids"),
                &rgb_ids,
                &mut bgrx,
                &mut rgba,
            );
        }
    }

    // 3. Deterministic header-region random mutations over DRI=50 (fast rejection, zero panics).
    let mut rng = Xorshift64(0x1920_1080_0050_u64);
    let sos_end = find_marker_offset(&dri50, 0xDA).unwrap_or(160) + 14;
    let mut mutated = vec![0_u8; sos_end + 128];
    for step in 0..400_usize {
        mutated.clear();
        mutated.extend_from_slice(&dri50[..sos_end + 64]);
        let flips = (step % 4) + 1;
        for _ in 0..flips {
            let pos = (rng.next_u32() as usize) % mutated.len();
            mutated[pos] ^= rng.next_u8().max(1);
        }
        assert_bgrx_rgba_consistent("mut_hdr", &mutated, &mut bgrx, &mut rgba);
    }

    // 4. Pooled decompressor handles must never stay poisoned after corrupt JPEG errors.
    assert!(decode_rgb_jpeg_into(&dri50, &mut bgrx).is_ok());
    assert!(decode_rgb_jpeg_rgba_into(&dri50, &mut rgba).is_ok());
}

#[test]
#[allow(clippy::too_many_lines)]
fn sync_multi_frame_receiver_edge_cases_and_teardown() {
    let rx = Arc::new(SyncMultiFrameReceiver::default());
    let mut out = SyncedFramePair::default();

    // Undersized output buffers are auto-resized cleanly by `wait_for_new_frame`.
    out.ir.clear();
    out.depth.clear();
    out.bgrx.clear();
    assert!(!rx.wait_for_new_frame(Duration::ZERO, &mut out));
    assert_eq!(out.ir.len(), DEPTH_PIXELS);
    assert_eq!(out.depth.len(), DEPTH_PIXELS);
    assert_eq!(out.bgrx.len(), COLOR_FRAME_BYTES);

    // Timeout expiry when only one stream arrives.
    let mut d_vec = vec![1000.0_f32; DEPTH_PIXELS];
    let mut i_vec = vec![50.0_f32; DEPTH_PIXELS];
    let mut c_vec = vec![0x33_u8; COLOR_FRAME_BYTES];
    rx.on_depth_swap(DepthFrameSwap {
        sequence: 1,
        timestamp: 100,
        ir: &mut i_vec,
        depth: &mut d_vec,
        color_depth_map: None,
    });
    assert!(!rx.has_new_frame());
    assert!(!rx.wait_for_new_frame(Duration::from_millis(3), &mut out));

    // Invalid buffer lengths on swap paths are ignored cleanly.
    let mut short_f = vec![0.0_f32; 4];
    let mut short_b = vec![0_u8; 4];
    rx.on_depth_swap(DepthFrameSwap {
        sequence: 2,
        timestamp: 101,
        ir: &mut short_f,
        depth: &mut d_vec,
        color_depth_map: None,
    });
    rx.on_color_swap(ColorFrameSwap {
        sequence: 2,
        timestamp: 101,
        exposure: 1.0,
        gain: 1.0,
        gamma: 1.0,
        format: RgbOutputFormat::Bgrx,
        pixels: &mut short_b,
    });
    assert!(!rx.has_new_frame());

    // Rapid overwrite before consumption delivers latest sequence cleanly.
    for seq in 10_u32..14 {
        rx.on_depth_swap(DepthFrameSwap {
            sequence: seq,
            timestamp: seq * 10,
            ir: &mut i_vec,
            depth: &mut d_vec,
            color_depth_map: None,
        });
        rx.on_color_swap(ColorFrameSwap {
            sequence: seq,
            timestamp: seq * 10,
            exposure: 1.0,
            gain: 1.0,
            gamma: 2.2,
            format: RgbOutputFormat::Bgrx,
            pixels: &mut c_vec,
        });
    }
    assert!(rx.wait_for_new_frame(Duration::from_millis(5), &mut out));
    assert_eq!(out.depth_sequence, 13);
    assert_eq!(out.color_sequence, 13);

    // Concurrent producer + consumer teardown woken by `stop()`.
    let rx_tight = Arc::new(SyncMultiFrameReceiver::with_max_sync_delta(Some(2)));
    let prod_rx = Arc::clone(&rx_tight);
    let stop_rx = Arc::clone(&rx_tight);

    let producer = thread::spawn(move || {
        let mut d = vec![1200.0_f32; DEPTH_PIXELS];
        let mut ir = vec![10.0_f32; DEPTH_PIXELS];
        let mut c = vec![0x55_u8; COLOR_FRAME_BYTES];
        for seq in 0_u32..25 {
            // Deliberately mismatched timestamps (> 2) so consumer stays blocked until `stop()`.
            prod_rx.on_depth_swap(DepthFrameSwap {
                sequence: seq,
                timestamp: seq * 100,
                ir: &mut ir,
                depth: &mut d,
                color_depth_map: None,
            });
            prod_rx.on_color_swap(ColorFrameSwap {
                sequence: seq,
                timestamp: seq * 100 + 50,
                exposure: 1.0,
                gain: 1.0,
                gamma: 1.0,
                format: RgbOutputFormat::Bgrx,
                pixels: &mut c,
            });
            thread::sleep(Duration::from_millis(1));
        }
    });
    let stopper = thread::spawn(move || {
        thread::sleep(Duration::from_millis(8));
        stop_rx.stop();
    });

    assert!(!rx_tight.wait_for_new_frame(Duration::from_secs(2), &mut out));
    assert!(stopper.join().is_ok());
    assert!(producer.join().is_ok());
    // Pushing after stop is a clean no-op.
    rx_tight.on_depth_swap(DepthFrameSwap {
        sequence: 99,
        timestamp: 0,
        ir: &mut i_vec,
        depth: &mut d_vec,
        color_depth_map: None,
    });
    rx_tight.on_color_swap(ColorFrameSwap {
        sequence: 99,
        timestamp: 0,
        exposure: 1.0,
        gain: 1.0,
        gamma: 1.0,
        format: RgbOutputFormat::Bgrx,
        pixels: &mut c_vec,
    });
    assert!(!rx_tight.has_new_frame());
}

#[test]
#[allow(clippy::too_many_lines)]
fn fuzz_cpu_kde_processors_and_registration_edge_cases() {
    let valid_ir = IrCameraParams {
        fx: 365.0,
        fy: 365.0,
        cx: 255.5,
        cy: 211.5,
        k1: 0.09,
        k2: -0.27,
        k3: 0.09,
        p1: 0.0,
        p2: 0.0,
    };
    let valid_color = ColorCameraParams {
        fx: 1081.37,
        fy: 1081.37,
        cx: 959.5,
        cy: 539.5,
        shift_d: 863.0,
        shift_m: 52.0,
        ..Default::default()
    };

    // 1. `IrCameraTables` & `CpuDepthPacketProcessor` missing calibration, bad lengths,
    //    repeated `set_parameters` / `load_p0_tables`, and extreme `min_depth`/`max_depth`.
    let tables = IrCameraTables::new(valid_ir);
    assert!(tables.is_ok());
    if let Ok(t) = tables {
        assert_eq!(t.params(), &valid_ir);
        assert_eq!(t.divergence_count(), 0);

        let mut short_x = vec![0.0_f32; 8];
        let mut ok_z = vec![0.0_f32; DEPTH_PIXELS];
        assert!(matches!(
            IrCameraTables::compute_xz_into(&valid_ir, &mut short_x, &mut ok_z),
            Err(Freenect2Error::InvalidBufferLength { .. })
        ));

        let p0_raw = vec![0_u8; P0_TABLES_RESPONSE_SIZE];
        let mut cpu = CpuDepthPacketProcessor::uninitialized();
        let pkt = vec![0_u8; DEPTH_MIN_PACKET_BYTES];
        let mut ir_out = vec![0.0_f32; DEPTH_PIXELS];
        let mut depth_out = vec![0.0_f32; DEPTH_PIXELS];

        // Missing calibration errors before P0 and XZ are loaded.
        assert!(matches!(
            cpu.process(&pkt, &mut ir_out, &mut depth_out),
            Err(Freenect2Error::MissingCalibration(_))
        ));
        assert!(
            cpu.load_p0_tables_from_command_response(&p0_raw[..64])
                .is_err()
        );
        assert!(cpu.load_p0_tables_from_command_response(&p0_raw).is_ok());
        assert!(matches!(
            cpu.process(&pkt, &mut ir_out, &mut depth_out),
            Err(Freenect2Error::MissingCalibration(_))
        ));

        // Bad lengths on `load_xz_tables` & `load_lookup_table`.
        assert!(matches!(
            cpu.load_xz_tables(&short_x, t.z_table()),
            Err(Freenect2Error::InvalidBufferLength { .. })
        ));
        assert!(cpu.load_xz_tables(t.x_table(), t.z_table()).is_ok());
        assert!(matches!(
            cpu.load_lookup_table(&[0_i16; 10]),
            Err(Freenect2Error::InvalidBufferLength { .. })
        ));
        let lut_copy = *cpu.lookup_table();
        assert!(cpu.load_lookup_table(&lut_copy).is_ok());

        // Bad lengths on `process`.
        assert!(
            cpu.process(&pkt[..100], &mut ir_out, &mut depth_out)
                .is_err()
        );
        assert!(matches!(
            cpu.process(&pkt, &mut short_x, &mut depth_out),
            Err(Freenect2Error::InvalidBufferLength { .. })
        ));
        assert!(matches!(
            cpu.process(&pkt, &mut ir_out, &mut short_x),
            Err(Freenect2Error::InvalidBufferLength { .. })
        ));

        // Repeated `set_parameters` (with phase change + non-finite/extreme depth bounds)
        // and repeated `load_p0_tables` must never panic.
        if let Ok(p0_tables) = P0Tables::from_command_response(&p0_raw) {
            for (min_d, max_d, phase) in [
                (0.0_f32, 0.0_f32, [0.1_f32, 0.2, 0.3]),
                (f32::NAN, f32::INFINITY, [0.0, 0.0, 0.0]),
                (10.0, 0.1, [f32::NEG_INFINITY, f32::NAN, 1.0]),
                (0.5, 4.5, [0.0, 0.0, 0.0]),
            ] {
                let mut params = *cpu.parameters();
                params.min_depth = min_d * 1000.0;
                params.max_depth = max_d * 1000.0;
                params.phase_in_rad = phase;
                cpu.set_parameters(params);
                cpu.load_p0_tables(&p0_tables);
                cpu.set_configuration(DepthProcessorConfig {
                    min_depth: min_d,
                    max_depth: max_d,
                    enable_bilateral_filter: false,
                    enable_edge_aware_filter: false,
                });
                assert!(cpu.process(&pkt, &mut ir_out, &mut depth_out).is_ok());
            }

            // 2. `KdeDepthPacketProcessor`: uninitialized, from_tables, non-finite/extreme params,
            //    2-hypothesis & 3-hypothesis processing, and invalid buffer lengths.
            let mut kde = KdeDepthPacketProcessor::from_tables(
                &t,
                &p0_tables,
                DepthProcessorConfig::default(),
            );
            assert!((kde.configuration().min_depth - 0.5).abs() < 1e-6);
            assert!(
                kde.load_p0_tables_from_command_response(&p0_raw[..16])
                    .is_err()
            );
            assert!(kde.load_p0_tables_from_command_response(&p0_raw).is_ok());
            assert!(kde.load_xz_tables(&short_x, t.z_table()).is_err());
            assert!(kde.load_xz_tables(t.x_table(), t.z_table()).is_ok());
            assert!(kde.load_lookup_table(&[0_i16; 4]).is_err());
            assert!(kde.load_lookup_table(&lut_copy).is_ok());
            assert!(
                kde.process(&pkt[..16], &mut ir_out, &mut depth_out)
                    .is_err()
            );
            assert!(kde.process(&pkt, &mut short_x, &mut depth_out).is_err());

            // Non-finite / extreme `KdeParams` are sanitized safely.
            kde.set_kde_parameters(KdeParams {
                kde_sigma_sqr: f32::NAN,
                unwrapping_likelihood_scale: -1.0,
                phase_confidence_scale: f32::INFINITY,
                kde_threshold: f32::NAN,
                kde_neighborhood_size: 0,
                num_hypotheses: 2,
            });
            let sanitized = kde.kde_parameters();
            assert!(sanitized.kde_sigma_sqr.is_finite() && sanitized.kde_sigma_sqr > 0.0);
            assert_eq!(sanitized.kde_neighborhood_size, 1);
            assert_eq!(sanitized.num_hypotheses, 2);
            assert!(kde.process(&pkt, &mut ir_out, &mut depth_out).is_ok());

            kde.set_kde_parameters(KdeParams {
                kde_neighborhood_size: 99,
                num_hypotheses: 3,
                ..KdeParams::default()
            });
            assert_eq!(kde.kde_parameters().kde_neighborhood_size, 16);
            assert_eq!(kde.kde_parameters().num_hypotheses, 3);
        }
    }

    // 3. `Registration`: invalid ColorCameraParams, bad buffer lengths, OOB point queries,
    //    `enable_filter = false`, and `bigdepth = None` vs `Some`.
    assert!(matches!(
        Registration::new(
            valid_ir,
            ColorCameraParams {
                fx: 0.0,
                ..valid_color
            }
        ),
        Err(Freenect2Error::InvalidColorCameraParams { .. })
    ));
    assert!(matches!(
        Registration::new(
            valid_ir,
            ColorCameraParams {
                shift_d: 0.0,
                ..valid_color
            }
        ),
        Err(Freenect2Error::InvalidColorCameraParams { .. })
    ));
    assert!(matches!(
        Registration::new(
            valid_ir,
            ColorCameraParams {
                cx: f32::NAN,
                ..valid_color
            }
        ),
        Err(Freenect2Error::InvalidColorCameraParams { .. })
    ));

    if let Ok(mut reg) = Registration::new(valid_ir, valid_color) {
        let rgb = vec![0x77_u8; COLOR_FRAME_BYTES];
        let depth = vec![1500.0_f32; DEPTH_PIXELS];
        let mut undist = vec![0.0_f32; DEPTH_PIXELS];
        let mut reg_bgrx = vec![0_u8; REGISTERED_FRAME_BYTES];
        let mut short_f = vec![0.0_f32; 8];
        let mut short_b = vec![0_u8; 8];
        let mut short_i = vec![0_i32; 8];

        assert!(reg.undistort_depth(&short_f, &mut undist).is_err());
        assert!(reg.undistort_depth(&depth, &mut short_f).is_err());
        assert!(reg.undistort_depth(&depth, &mut undist).is_ok());

        assert!(
            reg.apply(
                &short_b,
                &depth,
                &mut undist,
                &mut reg_bgrx,
                false,
                None,
                None
            )
            .is_err()
        );
        assert!(
            reg.apply(
                &rgb,
                &short_f,
                &mut undist,
                &mut reg_bgrx,
                false,
                None,
                None
            )
            .is_err()
        );
        assert!(
            reg.apply(&rgb, &depth, &mut short_f, &mut reg_bgrx, false, None, None)
                .is_err()
        );
        assert!(
            reg.apply(&rgb, &depth, &mut undist, &mut short_b, false, None, None)
                .is_err()
        );
        assert!(
            reg.apply(
                &rgb,
                &depth,
                &mut undist,
                &mut reg_bgrx,
                true,
                Some(&mut short_f),
                None,
            )
            .is_err()
        );
        assert!(
            reg.apply(
                &rgb,
                &depth,
                &mut undist,
                &mut reg_bgrx,
                true,
                None,
                Some(&mut short_i),
            )
            .is_err()
        );

        // Unfiltered and sparse-filtered paths (`bigdepth = None`).
        assert!(
            reg.apply(&rgb, &depth, &mut undist, &mut reg_bgrx, false, None, None)
                .is_ok()
        );
        assert!(
            reg.apply(&rgb, &depth, &mut undist, &mut reg_bgrx, true, None, None)
                .is_ok()
        );

        // Single-point projection & OOB / non-finite / zero depth checks.
        assert!(reg.apply_point(256, 212, 1500.0).is_ok());
        assert!(matches!(
            reg.apply_point(999, 212, 1500.0),
            Err(Freenect2Error::InvalidPixelCoordinate { .. })
        ));
        if let Ok((cx0, _)) = reg.apply_point(256, 212, 0.0) {
            assert!(!cx0.is_finite());
        }
        if let Ok((cx_nan, _)) = reg.apply_point(256, 212, f32::NAN) {
            assert!(cx_nan.is_nan());
        }
        let p_zero = reg.get_point_xyz(&undist, 212, 256);
        assert!(p_zero.is_ok());
        assert!(reg.get_point_xyz(&short_f, 212, 256).is_err());
        assert!(reg.get_point_xyz_rgb(&undist, &reg_bgrx, 212, 256).is_ok());
        assert!(reg.get_point_xyz_rgb(&undist, &short_b, 212, 256).is_err());
    }
}
