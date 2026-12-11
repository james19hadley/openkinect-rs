#![allow(clippy::cast_precision_loss, clippy::too_many_lines)]

use std::env;
use std::error::Error;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

use freenect::bayer::bayer_grbg_to_rgb24;
use freenect::lut::{DepthLut, ZeroPlaneInfo};
use freenect::protocol::PacketAssembler;
use freenect::registration::{RegInfo, RegPadInfo, Registration};
use freenect::types::{
    DEPTH_HEIGHT, DEPTH_PIXELS, DEPTH_WIDTH, Resolution, VideoFormat, find_video_mode,
};
use freenect::unpack::{unpack_10bit_ir_to_8bit, unpack_10bit_to_16bit, unpack_11bit_to_16bit};
use freenect::video::{decode_video_frame, uyvy_to_rgb24};

fn read_le_u16(src: &[u8]) -> Vec<u16> {
    src.as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(u16::from_le_bytes)
        .collect()
}

fn read_le_i32(b: &[u8], idx: usize) -> Result<i32, Box<dyn Error>> {
    let off = idx * 4;
    let slice: [u8; 4] = b.get(off..off + 4).ok_or("short i32 slice")?.try_into()?;
    Ok(i32::from_le_bytes(slice))
}

fn read_le_u16_at(b: &[u8], idx: usize) -> Result<u16, Box<dyn Error>> {
    let off = idx * 2;
    let slice: [u8; 2] = b.get(off..off + 2).ok_or("short u16 slice")?.try_into()?;
    Ok(u16::from_le_bytes(slice))
}

fn read_le_f32_at(b: &[u8], idx: usize) -> Result<f32, Box<dyn Error>> {
    let off = idx * 4;
    let slice: [u8; 4] = b.get(off..off + 4).ok_or("short f32 slice")?.try_into()?;
    Ok(f32::from_le_bytes(slice))
}

fn load_reg_info(b: &[u8]) -> Result<RegInfo, Box<dyn Error>> {
    Ok(RegInfo {
        dx_center: read_le_i32(b, 0)?,
        ax: read_le_i32(b, 1)?,
        bx: read_le_i32(b, 2)?,
        cx: read_le_i32(b, 3)?,
        dx: read_le_i32(b, 4)?,
        dx_start: read_le_i32(b, 5)?,
        ay: read_le_i32(b, 6)?,
        by: read_le_i32(b, 7)?,
        cy: read_le_i32(b, 8)?,
        dy: read_le_i32(b, 9)?,
        dy_start: read_le_i32(b, 10)?,
        dx_beta_start: read_le_i32(b, 11)?,
        dy_beta_start: read_le_i32(b, 12)?,
        rollout_blank: read_le_i32(b, 13)?,
        rollout_size: read_le_i32(b, 14)?,
        dx_beta_inc: read_le_i32(b, 15)?,
        dy_beta_inc: read_le_i32(b, 16)?,
        dxdx_start: read_le_i32(b, 17)?,
        dxdy_start: read_le_i32(b, 18)?,
        dydx_start: read_le_i32(b, 19)?,
        dydy_start: read_le_i32(b, 20)?,
        dxdxdx_start: read_le_i32(b, 21)?,
        dydxdx_start: read_le_i32(b, 22)?,
        dxdxdy_start: read_le_i32(b, 23)?,
        dydxdy_start: read_le_i32(b, 24)?,
        back_comp1: read_le_i32(b, 25)?,
        dydydx_start: read_le_i32(b, 26)?,
        back_comp2: read_le_i32(b, 27)?,
        dydydy_start: read_le_i32(b, 28)?,
    })
}

fn load_reg_pad_info(b: &[u8]) -> Result<RegPadInfo, Box<dyn Error>> {
    Ok(RegPadInfo {
        start_lines: read_le_u16_at(b, 0)?,
        end_lines: read_le_u16_at(b, 1)?,
        cropping_lines: read_le_u16_at(b, 2)?,
    })
}

fn load_zero_plane_info(b: &[u8]) -> Result<ZeroPlaneInfo, Box<dyn Error>> {
    Ok(ZeroPlaneInfo {
        dcmos_emitter_dist: read_le_f32_at(b, 0)?,
        dcmos_rcmos_dist: read_le_f32_at(b, 1)?,
        reference_distance: read_le_f32_at(b, 2)?,
        reference_pixel_size: read_le_f32_at(b, 3)?,
    })
}

fn run_bench<F>(name: &str, warmup: usize, iters: usize, mut f: F) -> Result<(), Box<dyn Error>>
where
    F: FnMut() -> Result<(), Box<dyn Error>>,
{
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
    let fps = 1_000_000_000.0 / (median_ns as f64);
    println!(
        "freenect/{name:<30} median={:8.3} ms  min={:8.3} ms  p95={:8.3} ms  ({fps:8.1} FPS)",
        median_ns as f64 / 1e6,
        min_ns as f64 / 1e6,
        p95_ns as f64 / 1e6,
    );
    Ok(())
}

/// Deterministic xorshift byte stream so the extended benches exercise data-dependent branches
/// (mixed valid/invalid depth, full UYVY clamping range) instead of constant frames.
fn pseudo_random_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut s = seed | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s.to_le_bytes()[3]
        })
        .collect()
}

/// Smooth synthetic depth scene in millimeters with ~10% holes and a near occluder, matching
/// the statistics of a real indoor Kinect v1 frame.
fn synthetic_depth_mm() -> Vec<u16> {
    let noise = pseudo_random_bytes(DEPTH_PIXELS, 0x00C0_FFEE);
    (0..DEPTH_PIXELS)
        .map(|i| {
            let (x, y) = (i % DEPTH_WIDTH, i / DEPTH_WIDTH);
            if noise[i] < 26 {
                return 0;
            }
            let occluder = (200..360).contains(&x) && (150..330).contains(&y);
            let base = if occluder {
                900
            } else {
                2200 + u16::try_from(y).unwrap_or(0) * 2
            };
            base + u16::from(noise[i] & 0x1F)
        })
        .collect()
}

/// Realistic distorted firmware polynomial (same shape as `registration` unit tests).
fn realistic_reg_info() -> RegInfo {
    RegInfo {
        ax: -145,
        bx: 52,
        cx: -31,
        dx: 19,
        dx_start: 11200,
        ay: 180,
        by: -65,
        cy: 27,
        dy: -14,
        dy_start: -15800,
        dxdx_start: -4200,
        dxdy_start: 650,
        dydx_start: -510,
        dydy_start: -3900,
        dxdxdx_start: 120,
        dydxdx_start: -90,
        dxdxdy_start: 75,
        dydxdy_start: -60,
        dydydx_start: 45,
        dydydy_start: -35,
        ..RegInfo::default()
    }
}

/// Split a packed 11-bit depth frame into `1748`-byte isochronous packets (`RB` header,
/// SOF `0x71` / MOF `0x72` / EOF `0x75`), exactly as the Kinect streams them.
fn packetize_depth_frame(frame: &[u8], pkt_size: usize) -> Vec<Vec<u8>> {
    let n = frame.len().div_ceil(pkt_size);
    frame
        .chunks(pkt_size)
        .enumerate()
        .map(|(i, payload)| {
            let flag = if i == 0 {
                0x71
            } else if i + 1 == n {
                0x75
            } else {
                0x72
            };
            let mut pkt = Vec::with_capacity(12 + payload.len());
            pkt.extend_from_slice(b"RB");
            pkt.push(0);
            pkt.push(flag);
            pkt.push(0);
            pkt.push(u8::try_from(i & 0xFF).unwrap_or(0));
            pkt.push(0);
            pkt.push(0);
            pkt.extend_from_slice(&1234_u32.to_le_bytes());
            pkt.extend_from_slice(payload);
            pkt
        })
        .collect()
}

fn dump_dir() -> PathBuf {
    if let Ok(p) = env::var("OPENKINECT_DUMP_DIR") {
        return PathBuf::from(p).join("v1");
    }
    let local = Path::new("/tmp/openkinect_dumps/v1");
    if local.exists() {
        return local.to_path_buf();
    }
    env::var("HOME").map_or_else(
        |_| PathBuf::from("live_dumps/v1"),
        |h| PathBuf::from(h).join("live_dumps/v1"),
    )
}

fn main() -> Result<(), Box<dyn Error>> {
    let dir = dump_dir();
    let packed_len = DEPTH_PIXELS * 11 / 8;
    let (packed, bayer, reg, ref_mm, ref_reg) = if dir.join("depth_packed11_0.bin").exists() {
        let packed = fs::read(dir.join("depth_packed11_0.bin"))?;
        let bayer = fs::read(dir.join("bayer_grbg_0.bin"))?;
        let reg_info = load_reg_info(&fs::read(dir.join("reg_info.bin"))?)?;
        let reg_pad = load_reg_pad_info(&fs::read(dir.join("reg_pad_info.bin"))?)?;
        let zpi = load_zero_plane_info(&fs::read(dir.join("zero_plane_info.bin"))?)?;
        let shift_bytes: [u8; 8] = fs::read(dir.join("const_shift.f64"))?
            .try_into()
            .map_err(|_| "bad const_shift")?;
        let const_shift = f64::from_le_bytes(shift_bytes);
        let reg = Registration::new(reg_info, reg_pad, zpi, const_shift);
        let ref_mm = read_le_u16(&fs::read(dir.join("ref_depth_mm_0.u16"))?);
        let ref_reg = read_le_u16(&fs::read(dir.join("ref_reg_mm_0.u16"))?);
        (packed, bayer, reg, Some(ref_mm), Some(ref_reg))
    } else {
        println!(
            "NOTE: v1 dumps not found at {}, using synthetic frame",
            dir.display()
        );
        let packed = vec![0x5A_u8; packed_len];
        let bayer = vec![0x80_u8; DEPTH_PIXELS];
        let zpi = ZeroPlaneInfo {
            dcmos_emitter_dist: 7.5,
            dcmos_rcmos_dist: 2.4,
            reference_distance: 120.0,
            reference_pixel_size: 0.1042,
        };
        let reg = Registration::new(RegInfo::default(), RegPadInfo::default(), zpi, 200.0);
        (packed, bayer, reg, None, None)
    };

    let mut reg = reg;
    let lut = DepthLut::new(reg.zero_plane_info(), reg.const_shift());
    let mut unpacked_u16 = vec![0_u16; DEPTH_PIXELS];
    let mut mm_out = vec![0_u16; DEPTH_PIXELS];
    let mut reg_out = vec![0_u16; DEPTH_PIXELS];
    let mut rgb_out = vec![0_u8; DEPTH_PIXELS * 3];
    let mut rgb_reg_out = vec![0_u8; DEPTH_PIXELS * 3];
    let ir10_mode = find_video_mode(Resolution::Medium, VideoFormat::Ir10Bit)
        .ok_or("missing Medium/Ir10Bit mode")?;
    let ir_pixels = ir10_mode.pixel_count();
    let ir10_packed = vec![0xA5_u8; ir_pixels * 10 / 8];
    let mut ir10_u16 = vec![0_u16; ir_pixels];
    let mut ir10_le_bytes = vec![0_u8; ir10_mode.bytes];
    let mut ir8_u8 = vec![0_u8; ir_pixels];
    let uyvy_src = vec![0x80_u8; DEPTH_PIXELS * 2];

    // Verify exact parity before benchmarking.
    unpack_11bit_to_16bit(&packed, &mut unpacked_u16)?;
    lut.apply_packed_to_mm(&packed, &mut mm_out)?;
    if let Some(ref expected) = ref_mm {
        let diffs = mm_out.iter().zip(expected).filter(|(a, b)| a != b).count();
        println!("parity v1 depth_mm diffs = {diffs}");
    }
    reg.apply_packed(&packed, &mut reg_out)?;
    if let Some(ref expected) = ref_reg {
        let diffs = reg_out.iter().zip(expected).filter(|(a, b)| a != b).count();
        println!("parity v1 reg_mm   diffs = {diffs}");
    }

    run_bench("unpack_11bit_to_16bit", 50, 500, || {
        unpack_11bit_to_16bit(black_box(&packed), black_box(&mut unpacked_u16))?;
        Ok(())
    })?;
    run_bench("apply_packed_to_mm", 50, 500, || {
        lut.apply_packed_to_mm(black_box(&packed), black_box(&mut mm_out))?;
        Ok(())
    })?;
    run_bench("apply_unpacked_to_mm", 50, 500, || {
        lut.apply_unpacked_to_mm(black_box(&unpacked_u16), black_box(&mut mm_out))?;
        Ok(())
    })?;
    run_bench("registration_apply_packed", 30, 300, || {
        reg.apply_packed(black_box(&packed), black_box(&mut reg_out))?;
        Ok(())
    })?;
    run_bench("registration_apply_unpacked", 30, 300, || {
        reg.apply_unpacked(black_box(&unpacked_u16), black_box(&mut reg_out))?;
        Ok(())
    })?;
    run_bench("bayer_grbg_to_rgb24", 50, 500, || {
        bayer_grbg_to_rgb24(
            black_box(&bayer),
            black_box(&mut rgb_out),
            DEPTH_WIDTH,
            DEPTH_HEIGHT,
        )?;
        Ok(())
    })?;
    run_bench("unpack_10bit_to_16bit", 50, 500, || {
        unpack_10bit_to_16bit(black_box(&ir10_packed), black_box(&mut ir10_u16))?;
        Ok(())
    })?;
    run_bench("unpack_10bit_ir_to_8bit", 50, 500, || {
        unpack_10bit_ir_to_8bit(black_box(&ir10_packed), black_box(&mut ir8_u8))?;
        Ok(())
    })?;
    run_bench("decode_video_ir10", 50, 500, || {
        decode_video_frame(
            ir10_mode,
            black_box(&ir10_packed),
            black_box(&mut ir10_le_bytes),
        )?;
        Ok(())
    })?;
    run_bench("uyvy_to_rgb24", 50, 500, || {
        uyvy_to_rgb24(
            black_box(&uyvy_src),
            black_box(&mut rgb_out),
            DEPTH_WIDTH,
            DEPTH_HEIGHT,
        )?;
        Ok(())
    })?;
    run_bench("registration_map_rgb_to_depth", 30, 300, || {
        reg.map_rgb_to_depth(
            black_box(&mm_out),
            black_box(&rgb_out),
            black_box(&mut rgb_reg_out),
        )?;
        Ok(())
    })?;

    // ---- Extended benches (added in the perf audit; the 11 above are unchanged) ----
    let zpi_real = ZeroPlaneInfo {
        dcmos_emitter_dist: 7.5,
        dcmos_rcmos_dist: 2.4,
        reference_distance: 120.0,
        reference_pixel_size: 0.1042,
    };
    let mut reg_real =
        Registration::new(realistic_reg_info(), RegPadInfo::default(), zpi_real, 200.0);
    let lut_real = DepthLut::new(&zpi_real, 200.0);
    let raw_varied: Vec<u16> = pseudo_random_bytes(DEPTH_PIXELS * 2, 0x5EED)
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(|c| (u16::from_le_bytes(c) % 1100) + 300)
        .collect();
    let mut packed_varied = vec![0_u8; packed_len];
    for (dst, src) in packed_varied
        .as_chunks_mut::<11>()
        .0
        .iter_mut()
        .zip(raw_varied.as_chunks::<8>().0)
    {
        let mut acc: u128 = 0;
        for &v in src {
            acc = (acc << 11) | u128::from(v & 0x7FF);
        }
        dst.copy_from_slice(&acc.to_be_bytes()[5..16]);
    }
    let depth_scene = synthetic_depth_mm();
    let rgb_varied = pseudo_random_bytes(DEPTH_PIXELS * 3, 0xBEEF);
    let uyvy_varied = pseudo_random_bytes(DEPTH_PIXELS * 2, 0xFACE);
    let (sxga_w, sxga_h) = (1280_usize, 1024_usize);
    let bayer_sxga = pseudo_random_bytes(sxga_w * sxga_h, 0xBA7E);
    let mut rgb_sxga = vec![0_u8; sxga_w * sxga_h * 3];
    let mut depth_pkts = packetize_depth_frame(&packed_varied, 1748);
    let mut asm = PacketAssembler::new(0x70, 1748, packed_len, false);
    let mut frame_buf = vec![0_u8; packed_len];
    // Kinect sequence numbers are a continuous wrapping `u8` across frames; re-stamp byte 5 of
    // each packet so successive frames stay in sync like a live stream.
    let mut next_seq = 0_u8;
    let mut restamp = |pkts: &mut [Vec<u8>]| {
        for pkt in pkts.iter_mut() {
            pkt[5] = next_seq;
            next_seq = next_seq.wrapping_add(1);
        }
    };
    for _ in 0..2 {
        restamp(&mut depth_pkts);
        let completed = depth_pkts
            .iter()
            .filter(|pkt| asm.process_packet(pkt, &mut frame_buf).is_some())
            .count();
        if completed != 1 || frame_buf != packed_varied {
            return Err("packet assembler bench did not reassemble the frame exactly".into());
        }
    }
    run_bench("apply_packed_to_mm_varied", 50, 500, || {
        lut_real.apply_packed_to_mm(black_box(&packed_varied), black_box(&mut mm_out))?;
        Ok(())
    })?;
    run_bench("registration_apply_packed_real", 30, 300, || {
        reg_real.apply_packed(black_box(&packed_varied), black_box(&mut reg_out))?;
        Ok(())
    })?;
    run_bench("registration_map_rgb_real", 30, 300, || {
        reg_real.map_rgb_to_depth(
            black_box(&depth_scene),
            black_box(&rgb_varied),
            black_box(&mut rgb_reg_out),
        )?;
        Ok(())
    })?;
    run_bench("bayer_grbg_to_rgb24_sxga", 20, 200, || {
        bayer_grbg_to_rgb24(
            black_box(&bayer_sxga),
            black_box(&mut rgb_sxga),
            sxga_w,
            sxga_h,
        )?;
        Ok(())
    })?;
    run_bench("uyvy_to_rgb24_varied", 50, 500, || {
        uyvy_to_rgb24(
            black_box(&uyvy_varied),
            black_box(&mut rgb_out),
            DEPTH_WIDTH,
            DEPTH_HEIGHT,
        )?;
        Ok(())
    })?;
    run_bench("packet_assembler_depth_frame", 50, 500, || {
        restamp(&mut depth_pkts);
        let mut done = 0_usize;
        for pkt in &depth_pkts {
            if asm
                .process_packet(black_box(pkt), black_box(&mut frame_buf))
                .is_some()
            {
                done += 1;
            }
        }
        if black_box(done) != 1 {
            return Err("packet assembler lost sync during bench".into());
        }
        Ok(())
    })?;

    Ok(())
}
