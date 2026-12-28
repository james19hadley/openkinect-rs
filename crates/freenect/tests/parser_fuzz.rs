//! Adversarial and property-based parser/unpacker robustness tests for `freenect`.
//!
//! Runs deterministic pseudo-random byte sequences, header/magic mutations, truncated/oversized
//! payloads, non-finite IEEE-754 floats, and `usize` dimension overflows across every public
//! parser and pixel transform in `freenect`.

#![forbid(unsafe_code)]

use freenect::bayer::bayer_grbg_to_rgb24;
use freenect::error::FreenectError;
use freenect::lut::{DepthLut, ZeroPlaneInfo, build_depth_to_rgb_shift, raw_to_mm};
use freenect::protocol::{
    FirmwareHeader, PacketAssembler, StreamPacketHeader, decode_alt_motor_reply,
    decode_alt_tilt_reply, decode_cam_reply, decode_tilt_state, encode_alt_motor_cmd,
    encode_bootloader_cmd, encode_cam_cmd, encode_tilt_wvalue, parse_fixed_params_zero_plane,
    parse_reg_const_shift_reply, parse_reg_info_reply, parse_reg_pad_info_reply,
};
use freenect::registration::{RegInfo, RegPadInfo, Registration};
use freenect::types::{
    DEPTH_MM_MAX_VALUE, DEPTH_PIXELS, DEPTH_PKTDSIZE, DEPTH_PKTSIZE, DEPTH_RAW_NO_VALUE,
    DepthFormat, DeviceFlags, FrameMode, Resolution, SUPPORTED_VIDEO_MODES, TiltStatusCode,
    VIDEO_PKTDSIZE, VIDEO_PKTSIZE, VideoFormat,
};
use freenect::unpack::{
    unpack_8_pixels, unpack_10bit_ir_to_8bit, unpack_10bit_to_16bit, unpack_11bit_to_16bit,
    unpack_packed_to_8bit, unpack_packed_to_16bit,
};
use freenect::video::{decode_video_frame, ir_10bit_packed_to_u16, uyvy_to_rgb24};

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

    fn next_i32(&mut self) -> i32 {
        self.next_u32().cast_signed()
    }

    #[allow(clippy::cast_possible_truncation)]
    fn next_u16(&mut self) -> u16 {
        self.next_u64() as u16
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

    fn next_f64_weird(&mut self) -> f64 {
        match self.next_u8() % 8 {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            3 => 0.0,
            4 => -0.0,
            5 => f64::MIN_POSITIVE * 0.5,
            _ => f64::from_bits(self.next_u64()),
        }
    }
}

#[test]
fn fuzz_protocol_parsers_10k_iterations() {
    let mut rng = Xorshift64(0x5EED_F12E_0001_u64);
    let mut buf = vec![0_u8; 2048];
    let mut cmd_out = vec![0_u8; 1024];

    for i in 0..10_000_usize {
        let len = match i % 10 {
            0 => 0,
            1 => 1,
            2 => 2,
            3 => (i % 16) + 1,
            _ => (rng.next_u32() as usize) % buf.len(),
        };
        let slice = &mut buf[..len];
        rng.fill_bytes(slice);

        // Inject realistic magic prefixes on half the trials so deep validation paths run too.
        if len >= 2 && (i & 1) == 0 {
            slice[0] = b'R';
            slice[1] = b'B';
        }
        if len >= 4 && (i % 5) == 0 {
            slice[..4].copy_from_slice(&0x0A6F_E000_u32.to_le_bytes());
        }

        let _ = StreamPacketHeader::parse(slice);
        let _ = FirmwareHeader::parse(slice);
        let _ = decode_cam_reply(slice, rng.next_u16(), rng.next_u16());
        let _ = parse_reg_info_reply(slice);
        let _ = parse_reg_pad_info_reply(slice);
        let _ = parse_reg_const_shift_reply(slice);
        let _ = parse_fixed_params_zero_plane(slice);
        let _ = decode_tilt_state(slice);
        let _ = decode_alt_motor_reply(slice);
        let _ = decode_alt_tilt_reply(slice);

        let _ = encode_tilt_wvalue(rng.next_f64_weird());
        let _ = encode_alt_motor_cmd(
            rng.next_u32(),
            rng.next_u32(),
            rng.next_u32(),
            rng.next_u32(),
        );

        let cmd = rng.next_u16();
        let tag = rng.next_u16();
        let payload_len = len.min(cmd_out.len());
        if encode_cam_cmd(cmd, tag, &slice[..payload_len], &mut cmd_out).is_ok() {
            // Mutate reply magic and verify roundtrip structure when converted to RB reply.
            let total = 8 + payload_len;
            cmd_out[0] = b'R';
            cmd_out[1] = b'B';
            let decoded = decode_cam_reply(&cmd_out[..total], cmd, tag);
            assert_eq!(decoded.ok(), Some(&slice[..payload_len]));
        }
    }
}

#[test]
fn fuzz_packet_assembler_variable_and_fixed_streams() {
    let mut rng = Xorshift64(0xA55E_4B1E_2026_u64);
    let frame_size = 640 * 480;
    let mut frame_buf = vec![0_u8; frame_size];
    let mut pkt = vec![0_u8; DEPTH_PKTSIZE + 128];

    let mut asm = PacketAssembler::new(0x70, DEPTH_PKTSIZE, frame_size, false);
    for step in 0..2_500_usize {
        if step % 250 == 0 {
            asm.reset(DEPTH_PKTSIZE, frame_size, (step & 1) == 0);
        }
        let len = match step % 6 {
            0 => 0,
            1 => 11,
            2 => DEPTH_PKTSIZE,
            _ => (rng.next_u32() as usize) % pkt.len(),
        };
        let slice = &mut pkt[..len];
        rng.fill_bytes(slice);
        if len >= 12 && (step & 1) == 0 {
            slice[0] = b'R';
            slice[1] = b'B';
            slice[2] = match step % 3 {
                0 => 0x71,
                1 => 0x72,
                _ => 0x75,
            };
            slice[3] = u8::try_from(step & 0xFF).unwrap_or(0);
        }
        if let Some(done) = asm.process_packet(slice, &mut frame_buf) {
            assert!(done.bytes <= frame_buf.len());
        }
    }
}

#[test]
fn fuzz_unpack_bayer_uyvy_and_dimensions() {
    let mut rng = Xorshift64(0x11B1_7700_BEEF_u64);
    let mut src = vec![0_u8; 4096];
    let mut dst16 = vec![0_u16; 4096];
    let mut dst8 = vec![0_u8; 16384];

    assert!(bayer_grbg_to_rgb24(&src, &mut dst8, usize::MAX / 2, 4).is_err());
    assert!(uyvy_to_rgb24(&src, &mut dst8, usize::MAX / 2, 4).is_err());
    assert!(ir_10bit_packed_to_u16(&src, &mut dst16, usize::MAX / 2, 4).is_err());
    assert!(bayer_grbg_to_rgb24(&src, &mut dst8, 0, 10).is_err());
    assert!(bayer_grbg_to_rgb24(&src, &mut dst8, 4, 2).is_err());
    assert!(uyvy_to_rgb24(&src, &mut dst8, 3, 4).is_err());

    for iter in 0..5_000_usize {
        let src_len = (rng.next_u32() as usize) % src.len();
        let dst_len = (rng.next_u32() as usize) % dst16.len();
        rng.fill_bytes(&mut src[..src_len]);

        if src_len >= 11 {
            let chunk: &[u8; 11] = src[..11].try_into().unwrap_or(&[0; 11]);
            let eight = unpack_8_pixels(chunk);
            for v in eight {
                assert!(v < 2048);
            }
        }

        let bit_width = u8::try_from((iter % 20) + 1).unwrap_or(1);
        let _ = unpack_11bit_to_16bit(&src[..src_len], &mut dst16[..dst_len]);
        let _ = unpack_10bit_to_16bit(&src[..src_len], &mut dst16[..dst_len]);
        let _ = unpack_10bit_ir_to_8bit(&src[..src_len], &mut dst8[..dst_len]);
        let _ = unpack_packed_to_8bit(&src[..src_len], &mut dst8[..dst_len], bit_width);

        if unpack_packed_to_16bit(&src[..src_len], &mut dst16[..dst_len], bit_width).is_ok()
            && (1..16).contains(&bit_width)
        {
            let max_val = 1_u16 << bit_width;
            assert!(dst16[..dst_len].iter().all(|&v| v < max_val));
        }

        if iter % 5 == 0 {
            let w = (rng.next_u32() as usize) % 64;
            let h = (rng.next_u32() as usize) % 48;
            let _ = bayer_grbg_to_rgb24(&src[..src_len], &mut dst8, w, h);
            let _ = uyvy_to_rgb24(&src[..src_len], &mut dst8, w, h);
            let _ = ir_10bit_packed_to_u16(&src[..src_len], &mut dst16, w, h);
        }
    }

    let mut small_raw = [0_u8; 64];
    rng.fill_bytes(&mut small_raw);
    let mut small_dst = [0_u8; 64];
    for mode in SUPPORTED_VIDEO_MODES {
        assert!(decode_video_frame(mode, &small_raw, &mut small_dst).is_err());
    }
    let bad_mode = FrameMode {
        resolution: Resolution::High,
        format: VideoFormat::Ir10Bit,
        bytes: 8,
        width: u16::MAX,
        height: u16::MAX,
        data_bits_per_pixel: 10,
        padding_bits_per_pixel: 0,
        framerate: 30,
    };
    assert!(decode_video_frame(bad_mode, &small_raw, &mut small_dst).is_err());
    let _ = DepthFormat::Mm;
}

#[test]
fn fuzz_lut_and_registration_arbitrary_params_do_not_panic() {
    let mut rng = Xorshift64(0xCA1B_4A7E_9999_u64);
    let mut out_mm = vec![0_u16; DEPTH_PIXELS];
    let raw_frame = vec![2047_u16; DEPTH_PIXELS];

    for i in 0..64_u16 {
        let zpi = ZeroPlaneInfo {
            dcmos_emitter_dist: rng.next_f32_weird(),
            dcmos_rcmos_dist: rng.next_f32_weird(),
            reference_distance: rng.next_f32_weird(),
            reference_pixel_size: rng.next_f32_weird(),
        };
        let const_shift = rng.next_f64_weird();
        let _ = raw_to_mm((i * 37) & 0x7FF, &zpi, const_shift);

        if i < 12 {
            let _lut = DepthLut::new(&zpi, const_shift);
            let _shift = build_depth_to_rgb_shift(&zpi);
            let reg_info = RegInfo {
                dx_center: rng.next_i32(),
                ax: rng.next_i32(),
                bx: rng.next_i32(),
                cx: rng.next_i32(),
                dx: rng.next_i32(),
                dx_start: rng.next_i32(),
                ay: rng.next_i32(),
                by: rng.next_i32(),
                cy: rng.next_i32(),
                dy: rng.next_i32(),
                dy_start: rng.next_i32(),
                dx_beta_start: rng.next_i32(),
                dy_beta_start: rng.next_i32(),
                rollout_blank: rng.next_i32(),
                rollout_size: rng.next_i32(),
                dx_beta_inc: rng.next_i32(),
                dy_beta_inc: rng.next_i32(),
                dxdx_start: rng.next_i32(),
                dxdy_start: rng.next_i32(),
                dydx_start: rng.next_i32(),
                dydy_start: rng.next_i32(),
                dxdxdx_start: rng.next_i32(),
                dydxdx_start: rng.next_i32(),
                dxdxdy_start: rng.next_i32(),
                dydxdy_start: rng.next_i32(),
                back_comp1: rng.next_i32(),
                dydydx_start: rng.next_i32(),
                back_comp2: rng.next_i32(),
                dydydy_start: rng.next_i32(),
            };
            let pad = RegPadInfo {
                start_lines: rng.next_u16(),
                end_lines: rng.next_u16(),
                cropping_lines: rng.next_u16(),
            };
            let reg = Registration::new(reg_info, pad, zpi, const_shift);
            let _ = reg.apply_unpacked(&raw_frame, &mut out_mm);
        }
    }
}

fn build_stream_pkt(flag: u8, seq: u8, timestamp: u32, payload: &[u8]) -> Vec<u8> {
    let mut pkt = Vec::with_capacity(12 + payload.len());
    pkt.extend_from_slice(b"RB");
    pkt.push(0);
    pkt.push(flag);
    pkt.push(0);
    pkt.push(seq);
    pkt.push(0);
    pkt.push(0);
    pkt.extend_from_slice(&timestamp.to_le_bytes());
    pkt.extend_from_slice(payload);
    pkt
}

#[test]
#[allow(clippy::too_many_lines)]
fn fuzz_depth_and_video_stream_assemblers_wraparound_and_mutations() {
    // 1. Zero pkt_size defensive construction must not divide-by-zero or panic.
    let mut zero_asm = PacketAssembler::new(0x70, 0, 64, false);
    assert_eq!(zero_asm.frame_size(), 64);
    let mut tiny_buf = [0_u8; 64];
    let sof_empty = build_stream_pkt(0x71, 0, 1, &[]);
    let _ = zero_asm.process_packet(&sof_empty, &mut tiny_buf);

    // 2. Fixed-length stream: exact sequence wraparound `0xFE -> 0xFF -> 0x00 -> 0x01` +
    //    small packet loss crossing a frame boundary (`left <= lost`), + >5 loss desync,
    //    + short frame_buf rejection + custom chunk callback.
    let mut asm = PacketAssembler::new(0x70, 8, 20, false); // 3 pkts: 8 + 8 + 4
    let mut frame_buf = [0_u8; 20];

    let p0 = build_stream_pkt(0x71, 0xFE, 1000, &[1; 8]);
    let p1 = build_stream_pkt(0x72, 0xFF, 1000, &[2; 8]);
    let p2 = build_stream_pkt(0x75, 0x00, 1000, &[3; 4]);
    assert!(asm.process_packet(&p0, &mut frame_buf).is_none());
    assert!(asm.is_synced());
    assert!(asm.process_packet(&p1, &mut frame_buf).is_none());
    let done = asm.process_packet(&p2, &mut frame_buf);
    assert_eq!(done.map(|c| (c.bytes, c.timestamp)), Some((20, 1000)));
    assert_eq!(asm.last_completed_timestamp(), 1000);
    assert_eq!(asm.valid_frames(), 1);
    assert_eq!(asm.valid_packets_last_frame(), 3);
    assert_eq!(asm.lost_packets(), 0);
    assert_eq!(&frame_buf[..8], &[1; 8]);
    assert_eq!(&frame_buf[8..16], &[2; 8]);
    assert_eq!(&frame_buf[16..20], &[3; 4]);

    // Frame 2: start at seq 0x01 (SOF), then drop MOF (0x02) + EOF (0x03) + next SOF (0x04)
    // -> receive MOF (0x05) of frame 3 (`lost = 3`, `left = 2`, so `left <= lost` completes frame 2!).
    let frame2_start = build_stream_pkt(0x71, 0x01, 2000, &[4; 8]);
    assert!(asm.process_packet(&frame2_start, &mut frame_buf).is_none());
    let frame3_mid = build_stream_pkt(0x72, 0x05, 3000, &[5; 8]);
    let boundary_done = asm.process_packet(&frame3_mid, &mut frame_buf);
    assert_eq!(
        boundary_done.map(|c| (c.bytes, c.timestamp)),
        Some((20, 2000))
    );
    assert_eq!(asm.valid_frames(), 2);
    assert_eq!(asm.lost_packets(), 3);
    assert!(asm.is_synced());

    // Wrong flag on expected EOF causes desync cleanly.
    let bad_flag = build_stream_pkt(0x72, 0x06, 3000, &[6; 4]);
    assert!(asm.process_packet(&bad_flag, &mut frame_buf).is_none());
    assert!(!asm.is_synced());

    // Frame buffer too small causes clean desync without panic.
    let mut too_small = [0_u8; 4];
    let resync_sof = build_stream_pkt(0x71, 0x10, 4000, &[7; 8]);
    assert!(asm.process_packet(&resync_sof, &mut too_small).is_none());
    assert!(!asm.is_synced());

    // Variable-length stream: short mid-packet (not EOF) desyncs; valid variable EOF completes;
    // custom `process_packet_with` callback receives chunk indices.
    let mut vasm = PacketAssembler::new(0x80, 8, 24, true);
    let mut cb_calls = 0_usize;
    let mut cb = |dst: &mut [u8], data: &[u8], pkt_idx: usize| {
        cb_calls += 1;
        let off = pkt_idx * 8;
        if off + data.len() <= dst.len() {
            dst[off..off + data.len()].copy_from_slice(data);
        }
    };
    let mut vframe = [0_u8; 24];
    let var_start = build_stream_pkt(0x81, 0xFF, 5000, &[9; 8]);
    let var_end = build_stream_pkt(0x85, 0x00, 5000, &[10; 3]);
    assert!(
        vasm.process_packet_with(&var_start, &mut vframe, Some(&mut cb))
            .is_none()
    );
    let v_done = vasm.process_packet_with(&var_end, &mut vframe, Some(&mut cb));
    assert_eq!(v_done.map(|c| c.bytes), Some(11));
    assert_eq!(cb_calls, 2);

    // Variable-length short non-EOF packet desyncs cleanly.
    let v_sof2 = build_stream_pkt(0x81, 0x01, 6000, &[1; 8]);
    let v_short_mof = build_stream_pkt(0x82, 0x02, 6000, &[2; 5]);
    assert!(vasm.process_packet(&v_sof2, &mut vframe).is_none());
    assert!(vasm.is_synced());
    assert!(vasm.process_packet(&v_short_mof, &mut vframe).is_none());
    assert!(!vasm.is_synced());

    // 3. 8,000-iteration deterministic mutated packet campaign across depth (0x70) and video (0x80)
    //    assemblers in fixed and variable modes, with sequence wraparound and random truncations.
    let mut rng = Xorshift64(0xD397_71DE_00F1_u64);
    let mut depth_asm = PacketAssembler::new(0x70, DEPTH_PKTDSIZE, DEPTH_PKTDSIZE * 4, false);
    let mut video_asm = PacketAssembler::new(0x80, VIDEO_PKTDSIZE, VIDEO_PKTDSIZE * 4, true);
    let mut depth_frame = vec![0_u8; DEPTH_PKTDSIZE * 4];
    let mut video_frame = vec![0_u8; VIDEO_PKTDSIZE * 4];
    let mut raw_pkt = vec![0_u8; VIDEO_PKTSIZE + 64];

    for step in 0..8_000_usize {
        let is_video = (step & 1) == 1;
        let base_flag = if is_video { 0x80_u8 } else { 0x70_u8 };
        let max_pkt = if is_video {
            VIDEO_PKTSIZE
        } else {
            DEPTH_PKTSIZE
        };
        let len = match step % 9 {
            0 => 0,
            1 => 11,
            2 => 12,
            3 => max_pkt,
            4 => max_pkt + 17,
            _ => (rng.next_u32() as usize) % raw_pkt.len(),
        };
        let slice = &mut raw_pkt[..len];
        rng.fill_bytes(slice);
        if len >= 12 && (step % 4) != 0 {
            slice[0] = b'R';
            slice[1] = b'B';
            slice[3] = match step % 5 {
                0 => base_flag | 1,
                1 | 2 => base_flag | 2,
                3 => base_flag | 5,
                _ => rng.next_u8(),
            };
            // Exercise wraparound around 0xFF -> 0x00 and small/large gaps.
            slice[5] = u8::try_from((0xFC_usize + step) & 0xFF).unwrap_or(0);
        }
        if is_video {
            if let Some(done) = video_asm.process_packet(slice, &mut video_frame) {
                assert!(done.bytes <= video_frame.len());
            }
        } else if let Some(done) = depth_asm.process_packet(slice, &mut depth_frame) {
            assert!(done.bytes <= depth_frame.len());
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn fuzz_lut_registration_and_full_rectify_edges() {
    let valid_zpi = ZeroPlaneInfo {
        dcmos_emitter_dist: 7.5,
        dcmos_rcmos_dist: 2.4,
        reference_distance: 120.0,
        reference_pixel_size: 0.1042,
    };
    let lut = DepthLut::new(&valid_zpi, 272.0);
    assert_eq!(lut.raw_to_mm_table().len(), 2048);
    assert_eq!(lut.lookup_clamped(DEPTH_RAW_NO_VALUE).ok(), Some(0));
    assert!(matches!(
        lut.lookup_clamped(2048),
        Err(FreenectError::RawDepthOutOfRange(2048))
    ));
    assert!(matches!(
        lut.lookup_clamped(u16::MAX),
        Err(FreenectError::RawDepthOutOfRange(u16::MAX))
    ));
    for raw in 0..2048_u16 {
        let mm = lut.lookup_clamped(raw).unwrap_or(u16::MAX);
        assert!(mm <= DEPTH_MM_MAX_VALUE);
    }

    let packed_len = DEPTH_PIXELS * 11 / 8;
    let packed = vec![0x55_u8; packed_len];
    let mut out_mm = vec![0_u16; DEPTH_PIXELS];
    let mut short_mm = vec![0_u16; 16];
    assert!(matches!(
        lut.apply_packed_to_mm(&packed[..100], &mut out_mm),
        Err(FreenectError::InvalidBufferLength { .. })
    ));
    assert!(matches!(
        lut.apply_packed_to_mm(&packed, &mut short_mm),
        Err(FreenectError::InvalidBufferLength { .. })
    ));
    assert!(lut.apply_packed_to_mm(&packed, &mut out_mm).is_ok());

    let mut unpacked_bad = vec![100_u16; DEPTH_PIXELS];
    unpacked_bad[DEPTH_PIXELS - 1] = 2048;
    assert!(matches!(
        lut.apply_unpacked_to_mm(&unpacked_bad, &mut out_mm),
        Err(FreenectError::RawDepthOutOfRange(2048))
    ));
    assert!(matches!(
        lut.apply_unpacked_to_mm(&unpacked_bad[..10], &mut out_mm),
        Err(FreenectError::InvalidBufferLength { .. })
    ));
    assert!(matches!(
        lut.apply_unpacked_to_mm(&unpacked_bad, &mut short_mm),
        Err(FreenectError::InvalidBufferLength { .. })
    ));

    // Extreme `RegInfo` forces `RectifyLookup::Full` (non-compact tab_x / row schedule)
    // and exercises `apply_depth_to_mm`, `map_rgb_to_depth`, and accessor getters.
    let extreme_info = RegInfo {
        dx_start: 600_000 * 256,
        dy_start: -100_000,
        dxdx_start: -500_000,
        dxdy_start: 200_000,
        dydx_start: 100_000,
        dydy_start: 2_000_000,
        ..RegInfo::default()
    };
    let mut reg_full = Registration::new(extreme_info, RegPadInfo::default(), valid_zpi, 272.0);
    assert_eq!(reg_full.reg_info(), &extreme_info);
    assert_eq!(reg_full.zero_plane_info(), &valid_zpi);
    assert!((reg_full.const_shift() - 272.0).abs() < 1e-12);
    assert!(reg_full.apply_depth_to_mm(&packed, &mut out_mm).is_ok());
    assert!(reg_full.apply_packed(&packed, &mut out_mm).is_ok());

    // Error paths on `Registration` methods.
    assert!(matches!(
        reg_full.apply_packed(&packed[..8], &mut out_mm),
        Err(FreenectError::InvalidBufferLength { .. })
    ));
    assert!(matches!(
        reg_full.apply_packed(&packed, &mut short_mm),
        Err(FreenectError::InvalidBufferLength { .. })
    ));
    assert!(matches!(
        reg_full.apply_unpacked(&unpacked_bad[..8], &mut out_mm),
        Err(FreenectError::InvalidBufferLength { .. })
    ));
    assert!(matches!(
        reg_full.apply_unpacked(&unpacked_bad, &mut out_mm),
        Err(FreenectError::RawDepthOutOfRange(2048))
    ));

    let rgb_in = vec![0x66_u8; DEPTH_PIXELS * 3];
    let mut rgb_out = vec![0_u8; DEPTH_PIXELS * 3];
    assert!(
        reg_full
            .map_rgb_to_depth(&out_mm, &rgb_in, &mut rgb_out)
            .is_ok()
    );
    assert!(matches!(
        reg_full.map_rgb_to_depth(&out_mm[..10], &rgb_in, &mut rgb_out),
        Err(FreenectError::InvalidBufferLength { .. })
    ));
    assert!(matches!(
        reg_full.map_rgb_to_depth(&out_mm, &rgb_in[..10], &mut rgb_out),
        Err(FreenectError::InvalidBufferLength { .. })
    ));
    assert!(matches!(
        reg_full.map_rgb_to_depth(&out_mm, &rgb_in, &mut rgb_out[..10]),
        Err(FreenectError::InvalidBufferLength { .. })
    ));

    // Also run `map_rgb_to_depth` under non-zero `RegPadInfo` + extreme `ZeroPlaneInfo` (`NaN`/`Inf`).
    let nan_zpi = ZeroPlaneInfo {
        dcmos_emitter_dist: f32::NAN,
        dcmos_rcmos_dist: f32::INFINITY,
        reference_distance: f32::NEG_INFINITY,
        reference_pixel_size: 0.0,
    };
    let mut reg_nan = Registration::new(
        RegInfo {
            dx_start: 1000,
            dy_start: 1000,
            dxdx_start: 1 << 16,
            dydy_start: 1 << 16,
            ..RegInfo::default()
        },
        RegPadInfo {
            start_lines: 4,
            end_lines: 4,
            cropping_lines: 8,
        },
        nan_zpi,
        f64::NAN,
    );
    assert!(
        reg_nan
            .map_rgb_to_depth(&out_mm, &rgb_in, &mut rgb_out)
            .is_ok()
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn video_decode_bayer_uyvy_and_types_edge_branches() {
    let tiny_src = [0_u8; 64];
    let mut tiny_dst = [0_u8; 16];
    let mut tiny_u16 = [0_u16; 8];

    // Overflow and short-buffer checks across Bayer, UYVY, and IR unpackers.
    assert!(matches!(
        bayer_grbg_to_rgb24(&tiny_src, &mut tiny_dst, usize::MAX / 3 + 2, 2),
        Err(FreenectError::InvalidDimensions { .. })
    ));
    assert!(matches!(
        bayer_grbg_to_rgb24(&tiny_src, &mut tiny_dst, 4, 4),
        Err(FreenectError::InvalidBufferLength { .. })
    ));
    assert!(matches!(
        uyvy_to_rgb24(&tiny_src, &mut tiny_dst, usize::MAX / 2, 4),
        Err(FreenectError::InvalidDimensions { .. })
    ));
    assert!(matches!(
        uyvy_to_rgb24(&tiny_src, &mut tiny_dst, usize::MAX / 2 + 1, 2),
        Err(FreenectError::InvalidDimensions { .. })
    ));
    assert!(matches!(
        uyvy_to_rgb24(&tiny_src, &mut tiny_dst, (usize::MAX / 3) & !1, 2),
        Err(FreenectError::InvalidDimensions { .. })
    ));
    assert!(matches!(
        uyvy_to_rgb24(&tiny_src, &mut tiny_dst, 4, 4),
        Err(FreenectError::InvalidBufferLength { .. })
    ));
    assert!(matches!(
        ir_10bit_packed_to_u16(&tiny_src, &mut tiny_u16, 4, 4),
        Err(FreenectError::InvalidBufferLength { .. })
    ));

    // Exercise every `VideoFormat` arm of `decode_video_frame` on valid and truncated inputs.
    let make_mode = |format: VideoFormat, width: u16, height: u16, bytes: usize| FrameMode {
        resolution: Resolution::Medium,
        format,
        bytes,
        width,
        height,
        data_bits_per_pixel: 8,
        padding_bits_per_pixel: 0,
        framerate: 30,
    };

    let uyvy_raw = [128_u8, 64, 128, 192, 128, 32, 128, 224];
    let mut rgb_out = [0_u8; 12];
    assert!(
        decode_video_frame(
            make_mode(VideoFormat::YuvRgb, 4, 1, 12),
            &uyvy_raw,
            &mut rgb_out
        )
        .is_ok()
    );

    let ir10_raw = [0xAA_u8; 20];
    let mut ir8_out = [0_u8; 16];
    let mut ir16_bytes = [0_u8; 32];
    assert!(
        decode_video_frame(
            make_mode(VideoFormat::Ir8Bit, 4, 4, 16),
            &ir10_raw,
            &mut ir8_out
        )
        .is_ok()
    );
    assert!(matches!(
        decode_video_frame(
            make_mode(VideoFormat::Ir8Bit, 4, 4, 8),
            &ir10_raw,
            &mut ir8_out[..8]
        ),
        Err(FreenectError::InvalidBufferLength { .. })
    ));
    assert!(
        decode_video_frame(
            make_mode(VideoFormat::Ir10Bit, 4, 4, 32),
            &ir10_raw,
            &mut ir16_bytes
        )
        .is_ok()
    );
    assert!(matches!(
        decode_video_frame(
            make_mode(VideoFormat::Ir10Bit, 4, 4, 8),
            &ir10_raw,
            &mut ir16_bytes[..8]
        ),
        Err(FreenectError::InvalidBufferLength { .. })
    ));

    for passthrough in [
        VideoFormat::Bayer,
        VideoFormat::Ir10BitPacked,
        VideoFormat::YuvRaw,
    ] {
        let mode = make_mode(passthrough, 4, 4, 16);
        let mut dst = [0_u8; 16];
        assert!(decode_video_frame(mode, &ir10_raw, &mut dst).is_ok());
        assert_eq!(dst, ir10_raw[..16]);
        assert!(matches!(
            decode_video_frame(mode, &ir10_raw[..8], &mut dst),
            Err(FreenectError::InvalidBufferLength { .. })
        ));
    }

    // Exercise `DeviceFlags` bitflag helpers, `TiltStatusCode` conversions, and bootloader encoder.
    let mut flags = DeviceFlags::from_bits_truncate(0xFF);
    assert_eq!(flags.bits(), DeviceFlags::ALL.bits());
    assert!(flags.contains(DeviceFlags::CAMERA));
    assert!(flags.intersects(DeviceFlags::MOTOR));
    flags.remove(DeviceFlags::AUDIO);
    assert!(!flags.contains(DeviceFlags::AUDIO));
    flags.insert(DeviceFlags::AUDIO);
    assert!(flags.contains(DeviceFlags::AUDIO));
    let mut combined = DeviceFlags::CAMERA | DeviceFlags::MOTOR;
    combined |= DeviceFlags::AUDIO;
    assert_eq!(combined, DeviceFlags::ALL);
    let mut masked = combined & DeviceFlags::CAMERA;
    masked &= DeviceFlags::ALL;
    assert_eq!(masked, DeviceFlags::CAMERA);

    assert_eq!(u8::from(TiltStatusCode::Stopped), 0x00);
    assert_eq!(u8::from(TiltStatusCode::Limit), 0x01);
    assert_eq!(u8::from(TiltStatusCode::Moving), 0x04);
    assert_eq!(u8::from(TiltStatusCode::Unknown(0x2A)), 0x2A);

    let boot = encode_bootloader_cmd(1, 2, 3, 4);
    assert_eq!(&boot[0..4], &0x0602_2009_u32.to_le_bytes());
    assert_eq!(&boot[20..24], &[0, 0, 0, 0]);
}
