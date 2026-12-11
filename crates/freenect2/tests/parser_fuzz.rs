//! Adversarial and property-based parser, stream, calibration, JPEG, and sync robustness tests
//! for `freenect2`.

#![forbid(unsafe_code)]

use std::sync::Arc;
use std::thread;
use std::time::Duration;

use freenect2::calibration::{
    DepthCameraParamsResponse, P0Tables, RgbCameraParamsResponse, parse_color_camera_params,
    parse_ir_camera_params, parse_p0_tables_into,
};
use freenect2::depth_packet_stream_parser::{DepthPacketStreamParser, DepthSubPacketFooter};
use freenect2::protocol::{
    ColorSettingResponse, FirmwareVersionResponse, RawCommand, ResponseComplete,
    SerialNumberResponse, Status0x090000Response, is_response_complete, parse_serial_number,
    parse_status_0x090000,
};
use freenect2::registration::Registration;
use freenect2::rgb::{RgbPacketProcessor, decode_rgb_jpeg_into};
use freenect2::rgb_packet_stream_parser::{
    RawRgbPacketHeader, RgbPacketFooter, RgbPacketStreamParser,
};
use freenect2::sync::{SyncMultiFrameReceiver, SyncedFramePair};
use freenect2::tof_cpu::{IrCameraTables, decode_pixel_measurement};
use freenect2::{
    BIGDEPTH_PIXELS, COLOR_FRAME_BYTES, ColorCameraParams, ColorFrame, DEPTH_LUT_SIZE,
    DEPTH_PIXELS, DEPTH_SUBPACKET_FOOTER_SIZE, DEPTH_SUBPACKET_FULL_SIZE, DepthFrame,
    IrCameraParams, REGISTERED_FRAME_BYTES, RGB_PACKET_FOOTER_SIZE, RGB_PACKET_MAGIC_9999,
    RGB_PACKET_MAGIC_BBBB,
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
