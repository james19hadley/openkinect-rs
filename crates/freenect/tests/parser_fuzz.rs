//! Adversarial and property-based parser/unpacker robustness tests for `freenect`.
//!
//! Runs deterministic pseudo-random byte sequences, header/magic mutations, truncated/oversized
//! payloads, non-finite IEEE-754 floats, and `usize` dimension overflows across every public
//! parser and pixel transform in `freenect`.

#![forbid(unsafe_code)]

use freenect::bayer::bayer_grbg_to_rgb24;
use freenect::lut::{DepthLut, ZeroPlaneInfo, build_depth_to_rgb_shift, raw_to_mm};
use freenect::protocol::{
    FirmwareHeader, PacketAssembler, StreamPacketHeader, decode_alt_motor_reply,
    decode_alt_tilt_reply, decode_cam_reply, decode_tilt_state, encode_alt_motor_cmd,
    encode_cam_cmd, encode_tilt_wvalue, parse_fixed_params_zero_plane, parse_reg_const_shift_reply,
    parse_reg_info_reply, parse_reg_pad_info_reply,
};
use freenect::registration::{RegInfo, RegPadInfo, Registration};
use freenect::types::{
    DEPTH_PIXELS, DEPTH_PKTSIZE, DepthFormat, FrameMode, Resolution, SUPPORTED_VIDEO_MODES,
    VideoFormat,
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
