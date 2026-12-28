//! Steady-state zero-allocation enforcement tests for `freenect` hot-path frame processing.
//!
//! Uses a custom `#[global_allocator]` wrapping `std::alloc::System` to assert exact zero heap
//! allocations (`alloc_count == 0 && realloc_count == 0`) after warmup across all unpackers,
//! LUT transforms, registration kernels, color demosaic/conversion kernels, and USB packet
//! assemblers.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

use freenect::bayer::bayer_grbg_to_rgb24;
use freenect::lut::{DepthLut, ZeroPlaneInfo};
use freenect::protocol::PacketAssembler;
use freenect::registration::{RegInfo, RegPadInfo, Registration};
use freenect::types::{
    DEPTH_HEIGHT, DEPTH_PIXELS, DEPTH_PKTDSIZE, DEPTH_WIDTH, PKT_HDR_SIZE, Resolution,
    VIDEO_PKTDSIZE, VideoFormat, find_video_mode,
};
use freenect::unpack::{unpack_10bit_ir_to_8bit, unpack_10bit_to_16bit, unpack_11bit_to_16bit};
use freenect::video::{decode_video_frame, ir_10bit_packed_to_u16, uyvy_to_rgb24};

type TestResult = Result<(), Box<dyn std::error::Error>>;

struct CountingAllocator;

static COUNTING_ENABLED: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static REALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static MEASURE_LOCK: Mutex<()> = Mutex::new(());

// SAFETY: Delegates directly to `std::alloc::System` with lock-free atomic bookkeeping only.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING_ENABLED.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        // SAFETY: Forwarded directly to `System::alloc` with the caller's layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if COUNTING_ENABLED.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        // SAFETY: Forwarded directly to `System::alloc_zeroed` with the caller's layout.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING_ENABLED.load(Ordering::Relaxed) {
            REALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        // SAFETY: Forwarded directly to `System::realloc` with the caller's arguments.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarded directly to `System::dealloc` with the caller's arguments.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AllocStats {
    alloc_count: usize,
    realloc_count: usize,
    alloc_bytes: usize,
}

impl AllocStats {
    const fn is_zero(self) -> bool {
        self.alloc_count == 0 && self.realloc_count == 0
    }
}

struct CountingGuard;

impl Drop for CountingGuard {
    fn drop(&mut self) {
        COUNTING_ENABLED.store(false, Ordering::SeqCst);
    }
}

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, AllocStats) {
    let _lock = MEASURE_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    REALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    COUNTING_ENABLED.store(true, Ordering::SeqCst);
    let guard = CountingGuard;
    let out = f();
    drop(guard);
    let stats = AllocStats {
        alloc_count: ALLOC_COUNT.load(Ordering::SeqCst),
        realloc_count: REALLOC_COUNT.load(Ordering::SeqCst),
        alloc_bytes: ALLOC_BYTES.load(Ordering::SeqCst),
    };
    (out, stats)
}

fn assert_zero_allocs(label: &str, f: impl FnOnce() -> TestResult) -> TestResult {
    let (res, stats) = measure_allocs(f);
    res?;
    if !stats.is_zero() {
        return Err(format!(
            "{label}: expected 0 steady-state allocations, got alloc_count={}, realloc_count={}, alloc_bytes={}",
            stats.alloc_count, stats.realloc_count, stats.alloc_bytes
        )
        .into());
    }
    Ok(())
}

fn verify_allocator_self_test() -> TestResult {
    let ((), stats) = measure_allocs(|| {
        let mut v = Vec::with_capacity(black_box(4_usize));
        for i in 0_u64..32 {
            v.push(black_box(i));
        }
        black_box(&v);
    });
    if stats.alloc_count == 0 || stats.realloc_count == 0 || stats.alloc_bytes == 0 {
        return Err(format!(
            "CountingAllocator self-test failed: expected nonzero alloc/realloc/bytes, got {stats:?}"
        )
        .into());
    }
    Ok(())
}

fn fill_pattern(buf: &mut [u8], mut seed: u64) {
    for chunk in buf.chunks_mut(8) {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let bytes = seed.to_le_bytes();
        chunk.copy_from_slice(&bytes[..chunk.len()]);
    }
}

fn sample_zero_plane() -> ZeroPlaneInfo {
    ZeroPlaneInfo {
        dcmos_emitter_dist: 7.5,
        dcmos_rcmos_dist: 2.4,
        reference_distance: 120.0,
        reference_pixel_size: 0.1042,
    }
}

fn sample_reg_info() -> RegInfo {
    RegInfo {
        ax: 3,
        bx: -2,
        cx: 1,
        dx: 2,
        dx_start: 16_000,
        ay: -2,
        by: 3,
        cy: -1,
        dy: 1,
        dy_start: 8_000,
        dxdx_start: 1_048_576,
        dxdy_start: 128,
        dydx_start: -64,
        dydy_start: 1_048_576,
        ..RegInfo::default()
    }
}

fn verify_unpackers() -> TestResult {
    let mut packed11 = vec![0_u8; DEPTH_PIXELS * 11 / 8];
    let mut packed10 = vec![0_u8; DEPTH_PIXELS * 10 / 8];
    fill_pattern(&mut packed11, 0x1111_2222_3333_4444);
    fill_pattern(&mut packed10, 0x5555_6666_7777_8888);

    let mut dst_u16 = vec![0_u16; DEPTH_PIXELS];
    let mut dst_u8 = vec![0_u8; DEPTH_PIXELS];

    // Warmup
    unpack_11bit_to_16bit(&packed11, &mut dst_u16)?;
    unpack_10bit_to_16bit(&packed10, &mut dst_u16)?;
    ir_10bit_packed_to_u16(&packed10, &mut dst_u16, DEPTH_WIDTH, DEPTH_HEIGHT)?;
    unpack_10bit_ir_to_8bit(&packed10, &mut dst_u8)?;

    assert_zero_allocs("freenect::unpack_11bit_to_16bit", || {
        for _ in 0..2 {
            unpack_11bit_to_16bit(&packed11, &mut dst_u16)?;
            black_box(&dst_u16[0]);
        }
        Ok(())
    })?;

    assert_zero_allocs("freenect::unpack_10bit_to_16bit", || {
        for _ in 0..2 {
            unpack_10bit_to_16bit(&packed10, &mut dst_u16)?;
            black_box(&dst_u16[0]);
        }
        Ok(())
    })?;

    assert_zero_allocs("freenect::ir_10bit_packed_to_u16", || {
        for _ in 0..2 {
            ir_10bit_packed_to_u16(&packed10, &mut dst_u16, DEPTH_WIDTH, DEPTH_HEIGHT)?;
            black_box(&dst_u16[0]);
        }
        Ok(())
    })?;

    assert_zero_allocs("freenect::unpack_10bit_ir_to_8bit", || {
        for _ in 0..2 {
            unpack_10bit_ir_to_8bit(&packed10, &mut dst_u8)?;
            black_box(&dst_u8[0]);
        }
        Ok(())
    })?;

    let ir10_mode = find_video_mode(Resolution::Medium, VideoFormat::Ir10Bit)
        .ok_or("missing Medium Ir10Bit video mode")?;
    let mut ir10_raw = vec![0_u8; (ir10_mode.pixel_count() * 10).div_ceil(8)];
    fill_pattern(&mut ir10_raw, 0x3141_5926_5358_9793);
    let mut video_dst = vec![0_u8; ir10_mode.bytes];
    decode_video_frame(ir10_mode, &ir10_raw, &mut video_dst)?;
    assert_zero_allocs("freenect::decode_video_frame(Ir10Bit)", || {
        for _ in 0..2 {
            decode_video_frame(ir10_mode, &ir10_raw, &mut video_dst)?;
            black_box(&video_dst[0]);
        }
        Ok(())
    })?;

    Ok(())
}

fn verify_depth_lut() -> TestResult {
    let zpi = sample_zero_plane();
    let lut = DepthLut::new(&zpi, 272.0);
    let mut packed11 = vec![0_u8; DEPTH_PIXELS * 11 / 8];
    fill_pattern(&mut packed11, 0xABCD_EF01_2345_6789);
    let mut unpacked = vec![0_u16; DEPTH_PIXELS];
    unpack_11bit_to_16bit(&packed11, &mut unpacked)?;
    let mut mm_out = vec![0_u16; DEPTH_PIXELS];

    // Warmup
    lut.apply_packed_to_mm(&packed11, &mut mm_out)?;
    lut.apply_unpacked_to_mm(&unpacked, &mut mm_out)?;

    assert_zero_allocs("freenect::DepthLut::apply_packed_to_mm", || {
        for _ in 0..2 {
            lut.apply_packed_to_mm(&packed11, &mut mm_out)?;
            black_box(&mm_out[0]);
        }
        Ok(())
    })?;

    assert_zero_allocs("freenect::DepthLut::apply_unpacked_to_mm", || {
        for _ in 0..2 {
            lut.apply_unpacked_to_mm(&unpacked, &mut mm_out)?;
            black_box(&mm_out[0]);
        }
        Ok(())
    })?;

    Ok(())
}

fn verify_registration() -> TestResult {
    let zpi = sample_zero_plane();
    let reg_info = sample_reg_info();

    let mut reg_compact = Registration::new(reg_info, RegPadInfo::default(), zpi, 272.0);
    let mut reg_padded = Registration::new(
        reg_info,
        RegPadInfo {
            start_lines: 12,
            end_lines: 12,
            cropping_lines: 0,
        },
        zpi,
        272.0,
    );

    let mut packed11 = vec![0_u8; DEPTH_PIXELS * 11 / 8];
    fill_pattern(&mut packed11, 0xCAFE_BABE_1234_5678);
    let mut unpacked = vec![0_u16; DEPTH_PIXELS];
    unpack_11bit_to_16bit(&packed11, &mut unpacked)?;

    let mut depth_mm = vec![0_u16; DEPTH_PIXELS];
    let mut rgb_raw = vec![0_u8; DEPTH_PIXELS * 3];
    fill_pattern(&mut rgb_raw, 0x9999_AAAA_BBBB_CCCC);
    let mut rgb_reg = vec![0_u8; DEPTH_PIXELS * 3];

    // Warmup
    reg_compact.apply_packed(&packed11, &mut depth_mm)?;
    reg_compact.apply_unpacked(&unpacked, &mut depth_mm)?;
    reg_compact.apply_depth_to_mm(&packed11, &mut depth_mm)?;
    reg_compact.apply_depth_unpacked_to_mm(&unpacked, &mut depth_mm)?;
    reg_compact.map_rgb_to_depth(&depth_mm, &rgb_raw, &mut rgb_reg)?;
    reg_padded.apply_packed(&packed11, &mut depth_mm)?;
    reg_padded.map_rgb_to_depth(&depth_mm, &rgb_raw, &mut rgb_reg)?;

    assert_zero_allocs("freenect::Registration::apply_packed(compact)", || {
        for _ in 0..2 {
            reg_compact.apply_packed(&packed11, &mut depth_mm)?;
            black_box(&depth_mm[0]);
        }
        Ok(())
    })?;

    assert_zero_allocs("freenect::Registration::apply_unpacked(compact)", || {
        for _ in 0..2 {
            reg_compact.apply_unpacked(&unpacked, &mut depth_mm)?;
            black_box(&depth_mm[0]);
        }
        Ok(())
    })?;

    assert_zero_allocs("freenect::Registration::apply_packed(padded)", || {
        for _ in 0..2 {
            reg_padded.apply_packed(&packed11, &mut depth_mm)?;
            black_box(&depth_mm[0]);
        }
        Ok(())
    })?;

    assert_zero_allocs("freenect::Registration::apply_unpacked(padded)", || {
        for _ in 0..2 {
            reg_padded.apply_unpacked(&unpacked, &mut depth_mm)?;
            black_box(&depth_mm[0]);
        }
        Ok(())
    })?;

    assert_zero_allocs("freenect::Registration::apply_depth_to_mm", || {
        for _ in 0..2 {
            reg_compact.apply_depth_to_mm(&packed11, &mut depth_mm)?;
            black_box(&depth_mm[0]);
        }
        Ok(())
    })?;

    assert_zero_allocs("freenect::Registration::apply_depth_unpacked_to_mm", || {
        for _ in 0..2 {
            reg_compact.apply_depth_unpacked_to_mm(&unpacked, &mut depth_mm)?;
            black_box(&depth_mm[0]);
        }
        Ok(())
    })?;

    assert_zero_allocs("freenect::Registration::map_rgb_to_depth(compact)", || {
        for _ in 0..2 {
            reg_compact.map_rgb_to_depth(&depth_mm, &rgb_raw, &mut rgb_reg)?;
            black_box(&rgb_reg[0]);
        }
        Ok(())
    })?;

    assert_zero_allocs("freenect::Registration::map_rgb_to_depth(padded)", || {
        for _ in 0..2 {
            reg_padded.map_rgb_to_depth(&depth_mm, &rgb_raw, &mut rgb_reg)?;
            black_box(&rgb_reg[0]);
        }
        Ok(())
    })?;

    Ok(())
}

fn verify_bayer_and_uyvy() -> TestResult {
    let mut bayer = vec![0_u8; DEPTH_PIXELS];
    let mut uyvy = vec![0_u8; DEPTH_PIXELS * 2];
    fill_pattern(&mut bayer, 0x1020_3040_5060_7080);
    fill_pattern(&mut uyvy, 0x8070_6050_4030_2010);
    let mut rgb24 = vec![0_u8; DEPTH_PIXELS * 3];

    // Warmup
    bayer_grbg_to_rgb24(&bayer, &mut rgb24, DEPTH_WIDTH, DEPTH_HEIGHT)?;
    uyvy_to_rgb24(&uyvy, &mut rgb24, DEPTH_WIDTH, DEPTH_HEIGHT)?;

    assert_zero_allocs("freenect::bayer_grbg_to_rgb24", || {
        for _ in 0..2 {
            bayer_grbg_to_rgb24(&bayer, &mut rgb24, DEPTH_WIDTH, DEPTH_HEIGHT)?;
            black_box(&rgb24[0]);
        }
        Ok(())
    })?;

    assert_zero_allocs("freenect::uyvy_to_rgb24", || {
        for _ in 0..2 {
            uyvy_to_rgb24(&uyvy, &mut rgb24, DEPTH_WIDTH, DEPTH_HEIGHT)?;
            black_box(&rgb24[0]);
        }
        Ok(())
    })?;

    Ok(())
}

fn build_stream_packets(
    flag_base: u8,
    pkt_data_size: usize,
    frame_size: usize,
    num_frames: usize,
) -> Vec<Vec<u8>> {
    let pkts_per_frame = frame_size.div_ceil(pkt_data_size);
    let last_size = match frame_size % pkt_data_size {
        0 => pkt_data_size,
        rem => rem,
    };
    let mut packets = Vec::with_capacity(pkts_per_frame * num_frames);
    let mut seq = 0_u8;
    for frame_idx in 0..num_frames {
        let ts = u32::try_from(frame_idx).unwrap_or(0).wrapping_mul(33_333);
        for pkt_idx in 0..pkts_per_frame {
            let (flag, payload_len) = if pkt_idx == 0 {
                (flag_base | 1, pkt_data_size)
            } else if pkt_idx + 1 == pkts_per_frame {
                (flag_base | 5, last_size)
            } else {
                (flag_base | 2, pkt_data_size)
            };
            let mut pkt = vec![0_u8; PKT_HDR_SIZE + payload_len];
            pkt[0] = b'R';
            pkt[1] = b'B';
            pkt[3] = flag;
            pkt[5] = seq;
            pkt[8..12].copy_from_slice(&ts.to_le_bytes());
            pkt[PKT_HDR_SIZE..].fill(seq);
            packets.push(pkt);
            seq = seq.wrapping_add(1);
        }
    }
    packets
}

fn verify_packet_assemblers() -> TestResult {
    // Depth stream assembler (`0x70`, 11-bit packed 640x480 = 422_400 bytes)
    let depth_frame_size = DEPTH_PIXELS * 11 / 8;
    let depth_pkts = build_stream_packets(0x70, DEPTH_PKTDSIZE, depth_frame_size, 3);
    let mut depth_asm = PacketAssembler::new(0x70, DEPTH_PKTDSIZE, depth_frame_size, false);
    let mut depth_frame_buf = vec![0_u8; depth_frame_size];

    let pkts_per_depth = depth_frame_size.div_ceil(DEPTH_PKTDSIZE);
    // Warmup frame 0
    let mut warmup_done = 0_usize;
    for pkt in &depth_pkts[..pkts_per_depth] {
        if depth_asm
            .process_packet(pkt, &mut depth_frame_buf)
            .is_some()
        {
            warmup_done += 1;
        }
    }
    if warmup_done != 1 {
        return Err(format!("expected 1 warmup depth frame, got {warmup_done}").into());
    }

    assert_zero_allocs("freenect::PacketAssembler::process_packet(depth)", || {
        let mut completed = 0_usize;
        for pkt in &depth_pkts[pkts_per_depth..] {
            if depth_asm
                .process_packet(pkt, &mut depth_frame_buf)
                .is_some()
            {
                completed += 1;
            }
        }
        if completed != 2 {
            return Err(format!("expected 2 steady-state depth frames, got {completed}").into());
        }
        black_box(&depth_frame_buf[0]);
        Ok(())
    })?;

    // Video stream assembler (`0x80`, 640x480 Bayer = 307_200 bytes)
    let video_frame_size = DEPTH_PIXELS;
    let video_pkts = build_stream_packets(0x80, VIDEO_PKTDSIZE, video_frame_size, 3);
    let mut video_asm = PacketAssembler::new(0x80, VIDEO_PKTDSIZE, video_frame_size, false);
    let mut video_frame_buf = vec![0_u8; video_frame_size];

    let pkts_per_video = video_frame_size.div_ceil(VIDEO_PKTDSIZE);
    let mut warmup_video_done = 0_usize;
    for pkt in &video_pkts[..pkts_per_video] {
        if video_asm
            .process_packet(pkt, &mut video_frame_buf)
            .is_some()
        {
            warmup_video_done += 1;
        }
    }
    if warmup_video_done != 1 {
        return Err(format!("expected 1 warmup video frame, got {warmup_video_done}").into());
    }

    assert_zero_allocs("freenect::PacketAssembler::process_packet(video)", || {
        let mut completed = 0_usize;
        for pkt in &video_pkts[pkts_per_video..] {
            if video_asm
                .process_packet(pkt, &mut video_frame_buf)
                .is_some()
            {
                completed += 1;
            }
        }
        if completed != 2 {
            return Err(format!("expected 2 steady-state video frames, got {completed}").into());
        }
        black_box(&video_frame_buf[0]);
        Ok(())
    })?;

    Ok(())
}

/// Runs all `freenect` steady-state zero-allocation checks in a single serialized test entry
/// point so `libtest` never spawns concurrent test threads that could pollute process-wide
/// allocator counters.
#[test]
fn freenect_zero_alloc_hot_paths() -> TestResult {
    verify_allocator_self_test()?;
    verify_unpackers()?;
    verify_depth_lut()?;
    verify_registration()?;
    verify_bayer_and_uyvy()?;
    verify_packet_assemblers()?;
    Ok(())
}
