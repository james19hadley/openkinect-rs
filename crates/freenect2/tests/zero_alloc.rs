//! Steady-state zero-allocation enforcement tests for `freenect2` hot-path processing.
//!
//! Installs a `#[global_allocator]` wrapping `std::alloc::System` to measure allocations across
//! BOTH the calling thread and `freenect2`'s internal `ZeroSpinPool` worker threads.
//!
//! - All pure-Rust `freenect2` hot paths (`CpuDepthPacketProcessor`, `KdeDepthPacketProcessor`,
//!   `Registration`, `DepthPacketStreamParser`, `RgbPacketStreamParser`, `SyncMultiFrameReceiver`,
//!   and our `turbojpeg` wrapper) are strictly asserted at **0 allocations** (`alloc_count == 0
//!   && realloc_count == 0`) after warmup.
//! - Third-party crates (`zune-jpeg` and `wgpu` command-encoder internals) are measured
//!   empirically and asserted to stay strictly bounded and constant across steady-state frames
//!   with zero user-buffer or pool growth.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use freenect2::calibration::{P0_TABLES_RESPONSE_SIZE, P0Tables};
use freenect2::depth_packet_stream_parser::{
    DEPTH_SUBPACKET_FOOTER_SIZE, DEPTH_SUBPACKET_FULL_SIZE, DepthPacketStreamParser,
    DepthSubPacketFooter,
};
#[cfg(feature = "wgpu")]
use freenect2::error::Freenect2Error;
use freenect2::registration::{BIGDEPTH_PIXELS, REGISTERED_FRAME_BYTES, Registration};
#[cfg(feature = "wgpu")]
use freenect2::registration_wgpu::WgpuRegistration;
use freenect2::rgb::{
    RgbOutputFormat, RgbPacketProcessor, decode_rgb_jpeg_into, decode_rgb_jpeg_rgba_into,
};
use freenect2::rgb_packet_stream_parser::{
    RGB_PACKET_FOOTER_SIZE, RGB_PACKET_MAGIC_9999, RGB_PACKET_MAGIC_BBBB,
    RGB_RAW_PACKET_HEADER_SIZE, RawRgbPacketHeader, RgbPacketFooter, RgbPacketStreamParser,
};
use freenect2::sync::{SyncMultiFrameReceiver, SyncedFramePair};
use freenect2::tof_cpu::{
    CpuDepthPacketProcessor, DEPTH_MIN_PACKET_BYTES, DEPTH_PACKET_SUBFRAMES, DEPTH_SUBFRAME_BYTES,
    DepthProcessorConfig,
};
use freenect2::tof_kde::KdeDepthPacketProcessor;
#[cfg(feature = "wgpu")]
use freenect2::tof_wgpu::WgpuDepthPacketProcessor;
use freenect2::types::{
    COLOR_FRAME_BYTES, COLOR_HEIGHT, COLOR_WIDTH, ColorCameraParams, DEPTH_HEIGHT, DEPTH_PIXELS,
    DEPTH_WIDTH, IrCameraParams,
};
use freenect2::usb::{ColorFrame, ColorFrameSwap, DepthFrame, DepthFrameSwap};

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

fn sample_ir_params() -> IrCameraParams {
    IrCameraParams {
        fx: 365.729_3,
        fy: 365.729_3,
        cx: 257.603_8,
        cy: 206.867,
        k1: 0.086_768_14,
        k2: -0.267_656_4,
        k3: 0.101_132_5,
        p1: 0.0,
        p2: 0.0,
    }
}

fn sample_color_params() -> ColorCameraParams {
    ColorCameraParams {
        fx: 1_081.372_1,
        fy: 1_081.372_1,
        cx: 959.5,
        cy: 539.5,
        shift_d: 863.0,
        shift_m: 52.0,
        mx_x3y0: 0.000_25,
        mx_x0y3: -0.000_05,
        mx_x2y1: 0.000_02,
        mx_x1y2: 0.000_21,
        mx_x2y0: -0.000_4,
        mx_x0y2: -0.000_3,
        mx_x1y1: 0.000_1,
        mx_x1y0: 0.637,
        mx_x0y1: 0.005,
        mx_x0y0: 0.175,
        my_x3y0: 0.000_03,
        my_x0y3: 0.000_22,
        my_x2y1: 0.000_18,
        my_x1y2: -0.000_02,
        my_x2y0: 0.000_1,
        my_x0y2: -0.000_2,
        my_x1y1: 0.000_05,
        my_x1y0: -0.004,
        my_x0y1: 0.637,
        my_x0y0: -0.013,
    }
}

fn sample_p0_tables() -> Result<P0Tables, Box<dyn std::error::Error>> {
    let mut raw = vec![0_u8; P0_TABLES_RESPONSE_SIZE];
    fill_pattern(&mut raw, 0x0123_4567_89AB_CDEF);
    Ok(P0Tables::from_command_response(&raw)?)
}

fn sample_depth_packet() -> Vec<u8> {
    let mut pkt = vec![0_u8; DEPTH_MIN_PACKET_BYTES];
    fill_pattern(&mut pkt, 0xDEAD_BEEF_CAFE_BABE);
    pkt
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

/// Build a valid baseline `1920x1080` YUV422 JPEG with `DRI` restart markers matching the
/// Kinect v2 hardware color stream format so both parallel DRI (`zune-jpeg`) and single-threaded
/// (`turbojpeg`) decoders exercise their real hot paths.
#[allow(clippy::too_many_lines)]
fn build_1080p_test_jpeg(dri_mcus: u16) -> Vec<u8> {
    const Y_H: u8 = 2;
    const Y_V: u8 = 1;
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
    jpg.extend_from_slice(&[3, 1, (Y_H << 4) | Y_V, 0, 2, 0x11, 0, 3, 0x11, 0]);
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

    let mcu_cols = COLOR_WIDTH.div_ceil(8 * usize::from(Y_H));
    let mcu_rows = COLOR_HEIGHT.div_ceil(8 * usize::from(Y_V));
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
            (0_usize, usize::from(Y_H) * usize::from(Y_V)),
            (1, 1),
            (2, 1),
        ];
        for (comp, rep) in blocks {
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

fn verify_cpu_tof(p0: &P0Tables, ir_params: IrCameraParams, packet: &[u8]) -> TestResult {
    let mut cpu = CpuDepthPacketProcessor::new(ir_params, p0, DepthProcessorConfig::default())?;
    let mut ir_out = vec![0.0_f32; DEPTH_PIXELS];
    let mut depth_out = vec![0.0_f32; DEPTH_PIXELS];

    // Warmup `ZeroSpinPool` worker threads and all bilateral + edge-aware scratch paths.
    cpu.process(packet, &mut ir_out, &mut depth_out)?;

    let combos = [
        (false, false, "bilateral=false, edge_aware=false"),
        (true, false, "bilateral=true, edge_aware=false"),
        (false, true, "bilateral=false, edge_aware=true"),
        (true, true, "bilateral=true, edge_aware=true"),
    ];
    for (bilateral, edge_aware, desc) in combos {
        let cfg = DepthProcessorConfig {
            enable_bilateral_filter: bilateral,
            enable_edge_aware_filter: edge_aware,
            ..DepthProcessorConfig::default()
        };
        cpu.set_configuration(cfg);

        let label = format!("freenect2::CpuDepthPacketProcessor::process({desc})");
        assert_zero_allocs(&label, || {
            for _ in 0..2 {
                cpu.process(packet, &mut ir_out, &mut depth_out)?;
                black_box(depth_out[DEPTH_PIXELS / 2]);
            }
            Ok(())
        })?;
    }

    Ok(())
}

fn verify_kde_tof(p0: &P0Tables, ir_params: IrCameraParams, packet: &[u8]) -> TestResult {
    let mut kde = KdeDepthPacketProcessor::new(ir_params, p0, DepthProcessorConfig::default())?;
    let mut ir_out = vec![0.0_f32; DEPTH_PIXELS];
    let mut depth_out = vec![0.0_f32; DEPTH_PIXELS];

    // Warmup
    kde.process(packet, &mut ir_out, &mut depth_out)?;

    assert_zero_allocs("freenect2::KdeDepthPacketProcessor::process", || {
        for _ in 0..2 {
            kde.process(packet, &mut ir_out, &mut depth_out)?;
            black_box(depth_out[DEPTH_PIXELS / 2]);
        }
        Ok(())
    })?;

    Ok(())
}

#[allow(clippy::too_many_lines)]
fn verify_registration(ir_params: IrCameraParams, color_params: ColorCameraParams) -> TestResult {
    let mut reg = Registration::new(ir_params, color_params)?;

    let mut rgb_bgrx = vec![0_u8; COLOR_FRAME_BYTES];
    fill_pattern(&mut rgb_bgrx, 0x1122_3344_5566_7788);
    let mut depth = vec![0.0_f32; DEPTH_PIXELS];
    for y in 0..DEPTH_HEIGHT {
        for x in 0..DEPTH_WIDTH {
            let idx = y * DEPTH_WIDTH + x;
            #[allow(clippy::cast_precision_loss)]
            let d = 1200.0_f32 + ((x * 3 + y * 5) % 800) as f32;
            depth[idx] = if x == 0 || y == 0 { 0.0 } else { d };
        }
    }

    let mut undistorted = vec![0.0_f32; DEPTH_PIXELS];
    let mut registered = vec![0_u8; REGISTERED_FRAME_BYTES];
    let mut bigdepth = vec![0.0_f32; BIGDEPTH_PIXELS];
    let mut cdm = vec![-1_i32; DEPTH_PIXELS];
    let mut points_xyz = vec![[0.0_f32; 3]; DEPTH_PIXELS];
    let mut colors_out = vec![[0_u8; 4]; DEPTH_PIXELS];

    // Warmup `ZeroSpinPool` + `pulp` CPUID dispatch once; `Registration::new` preallocates all
    // internal scratch tables.
    reg.apply(
        &rgb_bgrx,
        &depth,
        &mut undistorted,
        &mut registered,
        true,
        Some(&mut bigdepth),
        Some(&mut cdm),
    )?;
    reg.get_points_xyz_into(&undistorted, &mut points_xyz)?;

    assert_zero_allocs("freenect2::Registration::undistort_depth", || {
        for _ in 0..2 {
            reg.undistort_depth(&depth, &mut undistorted)?;
            black_box(undistorted[DEPTH_PIXELS / 2]);
        }
        Ok(())
    })?;

    assert_zero_allocs(
        "freenect2::Registration::apply(filtered+bigdepth+cdm)",
        || {
            for _ in 0..2 {
                reg.apply(
                    &rgb_bgrx,
                    &depth,
                    &mut undistorted,
                    &mut registered,
                    true,
                    Some(&mut bigdepth),
                    Some(&mut cdm),
                )?;
                black_box(bigdepth[BIGDEPTH_PIXELS / 2]);
            }
            Ok(())
        },
    )?;

    assert_zero_allocs(
        "freenect2::Registration::apply(filtered, no bigdepth)",
        || {
            for _ in 0..2 {
                reg.apply(
                    &rgb_bgrx,
                    &depth,
                    &mut undistorted,
                    &mut registered,
                    true,
                    None,
                    None,
                )?;
                black_box(registered[0]);
            }
            Ok(())
        },
    )?;

    assert_zero_allocs("freenect2::Registration::apply(unfiltered)", || {
        for _ in 0..2 {
            reg.apply(
                &rgb_bgrx,
                &depth,
                &mut undistorted,
                &mut registered,
                false,
                None,
                None,
            )?;
            black_box(registered[0]);
        }
        Ok(())
    })?;

    assert_zero_allocs(
        "freenect2::Registration::gather_registered_rgb_from_cdm",
        || {
            for _ in 0..2 {
                Registration::gather_registered_rgb_from_cdm(&cdm, &rgb_bgrx, &mut registered)?;
                black_box(registered[0]);
            }
            Ok(())
        },
    )?;

    assert_zero_allocs("freenect2::Registration::get_points_xyz_into", || {
        for _ in 0..2 {
            reg.get_points_xyz_into(&undistorted, &mut points_xyz)?;
            black_box(points_xyz[DEPTH_PIXELS / 2]);
        }
        Ok(())
    })?;

    assert_zero_allocs("freenect2::Registration::get_points_xyz_rgb_into", || {
        for _ in 0..2 {
            reg.get_points_xyz_rgb_into(
                &undistorted,
                &registered,
                &mut points_xyz,
                &mut colors_out,
            )?;
            black_box(colors_out[DEPTH_PIXELS / 2]);
        }
        Ok(())
    })?;

    Ok(())
}

fn build_depth_subpacket(
    sequence: u32,
    subsequence: u32,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut sub = vec![0_u8; DEPTH_SUBPACKET_FULL_SIZE];
    sub[..DEPTH_SUBFRAME_BYTES].fill(u8::try_from(subsequence & 0xFF).unwrap_or(0));
    let footer = DepthSubPacketFooter {
        magic0: 0,
        magic1: 9,
        timestamp: sequence.wrapping_mul(33_333),
        sequence,
        subsequence,
        length: u32::try_from(DEPTH_SUBFRAME_BYTES)?,
        fields: [0_u32; 32],
    };
    footer.encode(
        &mut sub[DEPTH_SUBFRAME_BYTES..DEPTH_SUBFRAME_BYTES + DEPTH_SUBPACKET_FOOTER_SIZE],
    )?;
    Ok(sub)
}

fn build_rgb_wire_packet(
    sequence: u32,
    jpeg: &[u8],
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let align_pad = (4 - (jpeg.len() % 4)) % 4;
    let filler_len = 16_usize;
    let total =
        RGB_RAW_PACKET_HEADER_SIZE + jpeg.len() + align_pad + filler_len + RGB_PACKET_FOOTER_SIZE;
    let mut out = Vec::with_capacity(total);
    let mut hdr = [0_u8; RGB_RAW_PACKET_HEADER_SIZE];
    RawRgbPacketHeader {
        sequence,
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
        sequence,
        filler_length: u32::try_from(filler_len)?,
        unknown1: 0,
        unknown2: 0,
        timestamp: sequence.wrapping_mul(33_333),
        exposure: 12.5,
        gain: 1.0,
        magic_footer: RGB_PACKET_MAGIC_BBBB,
        packet_size: u32::try_from(total)?,
        gamma: 1.0,
        unknown4: [0; 3],
    }
    .encode(&mut ftr)?;
    out.extend_from_slice(&ftr);
    Ok(out)
}

fn verify_stream_parsers(jpeg: &[u8]) -> TestResult {
    // 1. DepthPacketStreamParser
    let mut depth_parser = DepthPacketStreamParser::new();
    let mut seq0_subpackets = Vec::with_capacity(DEPTH_PACKET_SUBFRAMES);
    let mut seq1_subpackets = Vec::with_capacity(DEPTH_PACKET_SUBFRAMES);
    let mut seq2_subpackets = Vec::with_capacity(DEPTH_PACKET_SUBFRAMES);
    for s in 0..DEPTH_PACKET_SUBFRAMES {
        let sub_u32 = u32::try_from(s)?;
        seq0_subpackets.push(build_depth_subpacket(1, sub_u32)?);
        seq1_subpackets.push(build_depth_subpacket(2, sub_u32)?);
        seq2_subpackets.push(build_depth_subpacket(3, sub_u32)?);
    }
    let seq3_trigger = build_depth_subpacket(4, 0)?;

    // Warmup: assemble seq 1 and flush via seq 2 subpacket 0.
    let mut warmup_emitted = 0_usize;
    for sub in &seq0_subpackets {
        depth_parser.feed(sub, |_| warmup_emitted += 1);
    }
    depth_parser.feed(&seq1_subpackets[0], |_| warmup_emitted += 1);
    if warmup_emitted != 1 {
        return Err(format!("expected 1 warmup depth packet, got {warmup_emitted}").into());
    }

    assert_zero_allocs("freenect2::DepthPacketStreamParser::feed", || {
        let mut emitted = 0_usize;
        for sub in &seq1_subpackets[1..] {
            depth_parser.feed(sub, |pkt| {
                black_box(pkt.data[0]);
                emitted += 1;
            });
        }
        for sub in &seq2_subpackets {
            depth_parser.feed(sub, |pkt| {
                black_box(pkt.data[0]);
                emitted += 1;
            });
        }
        depth_parser.feed_with_ready(&seq3_trigger, true, |pkt| {
            black_box(pkt.data[0]);
            emitted += 1;
        });
        if emitted != 2 {
            return Err(format!("expected 2 steady-state depth packets, got {emitted}").into());
        }
        Ok(())
    })?;

    // 2. RgbPacketStreamParser
    let mut rgb_parser = RgbPacketStreamParser::new();
    let pkt1 = build_rgb_wire_packet(1, jpeg)?;
    let pkt2 = build_rgb_wire_packet(2, jpeg)?;
    let pkt3 = build_rgb_wire_packet(3, jpeg)?;
    let pkt4 = build_rgb_wire_packet(4, jpeg)?;

    // Warmup
    let mut rgb_warmup = 0_usize;
    rgb_parser.feed(&pkt1, |_| rgb_warmup += 1);
    if rgb_warmup != 1 {
        return Err(format!("expected 1 warmup RGB packet, got {rgb_warmup}").into());
    }

    assert_zero_allocs("freenect2::RgbPacketStreamParser::feed", || {
        let mut emitted = 0_usize;
        for chunk in pkt2.chunks(32_768) {
            rgb_parser.feed(chunk, |pkt| {
                black_box(pkt.jpeg[0]);
                emitted += 1;
            });
        }
        for chunk in pkt3.chunks(32_768) {
            rgb_parser.feed_with_ready(chunk, true, |pkt| {
                black_box(pkt.jpeg[0]);
                emitted += 1;
            });
        }
        for chunk in pkt4.chunks(32_768) {
            rgb_parser.feed_if_active(chunk, false, |_| {
                emitted += 1;
            });
        }
        if emitted != 2 {
            return Err(format!("expected 2 steady-state RGB packets, got {emitted}").into());
        }
        Ok(())
    })?;

    Ok(())
}

fn verify_sync_receiver() -> TestResult {
    let rx = SyncMultiFrameReceiver::new();
    let mut out = SyncedFramePair::new();

    // Swap-based zero-copy path
    let mut depth_buf = vec![1500.0_f32; DEPTH_PIXELS];
    let mut ir_buf = vec![500.0_f32; DEPTH_PIXELS];
    let mut color_buf = vec![0x7F_u8; COLOR_FRAME_BYTES];

    // Warmup swap path
    rx.on_depth_swap(DepthFrameSwap {
        sequence: 1,
        timestamp: 1000,
        ir: &mut ir_buf,
        depth: &mut depth_buf,
        color_depth_map: None,
    });
    rx.on_color_swap(ColorFrameSwap {
        sequence: 1,
        timestamp: 1000,
        exposure: 10.0,
        gain: 1.0,
        gamma: 1.0,
        format: RgbOutputFormat::Bgrx,
        pixels: &mut color_buf,
    });
    if !rx.wait_for_new_frame(Duration::from_millis(50), &mut out) {
        return Err("SyncMultiFrameReceiver swap warmup did not deliver pair".into());
    }

    assert_zero_allocs("freenect2::SyncMultiFrameReceiver(swap cycle)", || {
        for seq in 2_u32..=5 {
            rx.on_depth_swap(DepthFrameSwap {
                sequence: seq,
                timestamp: seq * 1000,
                ir: &mut ir_buf,
                depth: &mut depth_buf,
                color_depth_map: None,
            });
            rx.on_color_swap(ColorFrameSwap {
                sequence: seq,
                timestamp: seq * 1000,
                exposure: 10.0,
                gain: 1.0,
                gamma: 1.0,
                format: RgbOutputFormat::Bgrx,
                pixels: &mut color_buf,
            });
            if !rx.wait_for_new_frame(Duration::from_millis(50), &mut out) {
                return Err("SyncMultiFrameReceiver swap cycle timed out".into());
            }
            black_box(out.depth[0]);
            black_box(out.bgrx[0]);
        }
        Ok(())
    })?;

    // Borrowing path (`on_depth` / `on_color` lazily allocate staging buffers on first call,
    // then perform 0 allocations in steady state).
    rx.on_depth(DepthFrame {
        sequence: 10,
        timestamp: 10_000,
        ir: &ir_buf,
        depth: &depth_buf,
    });
    rx.on_color(ColorFrame {
        sequence: 10,
        timestamp: 10_000,
        exposure: 10.0,
        gain: 1.0,
        gamma: 1.0,
        bgrx: &color_buf,
    });
    if !rx.wait_for_new_frame(Duration::from_millis(50), &mut out) {
        return Err("SyncMultiFrameReceiver borrow warmup did not deliver pair".into());
    }

    assert_zero_allocs("freenect2::SyncMultiFrameReceiver(borrow cycle)", || {
        for seq in 11_u32..=13 {
            rx.on_depth(DepthFrame {
                sequence: seq,
                timestamp: seq * 1000,
                ir: &ir_buf,
                depth: &depth_buf,
            });
            rx.on_color(ColorFrame {
                sequence: seq,
                timestamp: seq * 1000,
                exposure: 10.0,
                gain: 1.0,
                gamma: 1.0,
                bgrx: &color_buf,
            });
            if !rx.wait_for_new_frame(Duration::from_millis(50), &mut out) {
                return Err("SyncMultiFrameReceiver borrow cycle timed out".into());
            }
            black_box(out.depth[0]);
            black_box(out.bgrx[0]);
        }
        Ok(())
    })?;

    Ok(())
}

fn verify_jpeg_decode(jpeg: &[u8]) -> TestResult {
    let mut bgrx = vec![0_u8; COLOR_FRAME_BYTES];
    let mut rgba = vec![0_u8; COLOR_FRAME_BYTES];
    let mut processor = RgbPacketProcessor::new();

    // Warmup initializes `TURBOJPEG_POOL` (under `turbojpeg`) or `STRIPE_BUF_POOL` + `ZeroSpinPool`
    // (under `zune-jpeg`) as well as `RgbPacketProcessor`'s internal frame buffer.
    decode_rgb_jpeg_into(jpeg, &mut bgrx)?;
    let _ = processor.process(jpeg)?;

    #[cfg(feature = "turbojpeg")]
    {
        // Note: `libturbojpeg` is a C library whose internal scratch allocations go directly to
        // libc `malloc` rather than Rust's `#[global_allocator]`. Here we assert that our Rust
        // wrapper (`TURBOJPEG_POOL`, header checks, `RgbPacketProcessor`) performs 0 Rust heap
        // allocations in steady state.
        assert_zero_allocs("freenect2::decode_rgb_jpeg_into(turbojpeg)", || {
            for _ in 0..2 {
                decode_rgb_jpeg_into(jpeg, &mut bgrx)?;
                black_box(bgrx[0]);
            }
            Ok(())
        })?;
        assert_zero_allocs("freenect2::decode_rgb_jpeg_rgba_into(turbojpeg)", || {
            for _ in 0..2 {
                decode_rgb_jpeg_rgba_into(jpeg, &mut rgba)?;
                black_box(rgba[0]);
            }
            Ok(())
        })?;
        assert_zero_allocs("freenect2::RgbPacketProcessor::process(turbojpeg)", || {
            for _ in 0..2 {
                let frame = processor.process(jpeg)?;
                black_box(frame[0]);
            }
            Ok(())
        })?;
    }

    #[cfg(not(feature = "turbojpeg"))]
    {
        const MAX_ZUNE_ALLOCS_PER_FRAME: usize = 256;
        const MAX_ZUNE_BYTES_PER_FRAME: usize = 2_500_000;

        // `zune-jpeg` creates fresh per-stripe internal scratch buffers (Huffman tables, MCU
        // component planes, upsampling row buffers) inside `JpegDecoder::decode_into`, while our
        // wrapper's `STRIPE_BUF_POOL` and `ZeroSpinPool` contribute 0 steady-state allocations.
        // Empirical steady-state baseline on Linux x86_64 (DRI=50 1920x1080 YUV422, 6 stripes):
        //   alloc_count = 102, realloc_count = 0, alloc_bytes = 1_276_128 (~1.22 MiB vs 8.29 MiB
        //   output frame), identical across `Bgrx`, `Rgba`, and `RgbPacketProcessor::process`.
        // Verify that:
        // 1. Per-frame allocations stay far below the 8.29 MiB full-frame output size and perform
        //    0 reallocations (proving `STRIPE_BUF_POOL` never grows in steady state).
        // 2. Two consecutive steady-state frames have identical/bounded allocation profiles
        //    (zero pool leakage or unbounded growth).
        let (r1, s1) = measure_allocs(|| decode_rgb_jpeg_into(jpeg, &mut bgrx));
        r1?;
        let (r2, s2) = measure_allocs(|| decode_rgb_jpeg_into(jpeg, &mut bgrx));
        r2?;

        let (r3, s3) = measure_allocs(|| decode_rgb_jpeg_rgba_into(jpeg, &mut rgba));
        r3?;

        let (r4, s4) = measure_allocs(|| processor.process(jpeg).map(|f| f[0]));
        black_box(r4?);

        for (name, stats) in [
            ("decode_rgb_jpeg_into#1", s1),
            ("decode_rgb_jpeg_into#2", s2),
            ("decode_rgb_jpeg_rgba_into", s3),
            ("RgbPacketProcessor::process", s4),
        ] {
            if stats.alloc_count > MAX_ZUNE_ALLOCS_PER_FRAME
                || stats.realloc_count > 0
                || stats.alloc_bytes > MAX_ZUNE_BYTES_PER_FRAME
            {
                return Err(format!(
                    "{name}: zune-jpeg steady-state allocs exceeded bound: {stats:?}"
                )
                .into());
            }
        }
        if s2.alloc_count > s1.alloc_count + 4 || s2.alloc_bytes > s1.alloc_bytes + 4096 {
            return Err(format!(
                "decode_rgb_jpeg_into grew between steady-state frames: f1={s1:?}, f2={s2:?}"
            )
            .into());
        }
        if s3.alloc_count > s1.alloc_count + 4 || s3.alloc_bytes > s1.alloc_bytes + 4096 {
            return Err(format!(
                "decode_rgb_jpeg_rgba_into exceeded decode_rgb_jpeg_into: bgrx={s1:?}, rgba={s3:?}"
            )
            .into());
        }
    }

    Ok(())
}

#[cfg(feature = "wgpu")]
fn gpu_or_skip<T>(
    test_name: &str,
    res: Result<T, Freenect2Error>,
) -> Result<Option<T>, Box<dyn std::error::Error>> {
    match res {
        Ok(v) => Ok(Some(v)),
        Err(Freenect2Error::GpuAdapterUnavailable(reason)) => {
            if std::env::var("OPENKINECT_REQUIRE_GPU").as_deref() == Ok("1") {
                Err(format!(
                    "GPU adapter required (OPENKINECT_REQUIRE_GPU=1) for {test_name}: {reason}"
                )
                .into())
            } else {
                eprintln!("SKIP {test_name}: no wgpu adapter available ({reason})");
                Ok(None)
            }
        }
        Err(err) => Err(err.into()),
    }
}

#[cfg(feature = "wgpu")]
#[allow(clippy::too_many_lines)]
fn verify_wgpu_hot_paths(
    p0: &P0Tables,
    ir_params: IrCameraParams,
    color_params: ColorCameraParams,
    packet: &[u8],
) -> TestResult {
    const MAX_WGPU_ALLOCS_PER_FRAME: usize = 512;
    const MAX_WGPU_BYTES_PER_FRAME: usize = 256 * 1024;

    let Some(mut tof) = gpu_or_skip(
        "freenect2::zero_alloc::wgpu",
        WgpuDepthPacketProcessor::new(ir_params, p0, DepthProcessorConfig::default()),
    )?
    else {
        return Ok(());
    };
    let mut reg = WgpuRegistration::from_depth_processor(&tof, ir_params, color_params)?;

    let mut ir_out = vec![0.0_f32; DEPTH_PIXELS];
    let mut depth_out = vec![0.0_f32; DEPTH_PIXELS];
    let mut undistorted = vec![0.0_f32; DEPTH_PIXELS];
    let mut registered = vec![0_u8; REGISTERED_FRAME_BYTES];
    let mut bigdepth = vec![0.0_f32; BIGDEPTH_PIXELS];
    let mut cdm = vec![-1_i32; DEPTH_PIXELS];
    let mut rgb_bgrx = vec![0_u8; COLOR_FRAME_BYTES];
    fill_pattern(&mut rgb_bgrx, 0xA1B2_C3D4_E5F6_0718);

    // Warmup GPU pipelines, staging buffers, and wgpu internal pools.
    // Empirical steady-state `wgpu` command-encoder/submit overhead on Linux Vulkan:
    //   `WgpuDepthPacketProcessor::process`: ~45 allocs, 2 reallocs, ~10.9 KiB/frame (identical f1/f2)
    //   `WgpuDepthPacketProcessor::process_into_opt`: ~55 allocs, 4 reallocs, ~12.3 KiB/frame
    //   `WgpuRegistration::undistort_depth`: ~50 allocs, 2 reallocs, ~10.8 KiB/frame
    //   `WgpuRegistration::apply`: ~64 allocs, 5 reallocs, ~14.8 KiB/frame
    //   `WgpuRegistration::process_tof_and_undistort`: ~68 allocs, 5 reallocs, ~13.3 KiB/frame
    // All stay tiny and constant with zero user-buffer or GPU-buffer reallocation.
    tof.process(packet, &mut ir_out, &mut depth_out)?;
    reg.apply(
        &rgb_bgrx,
        &depth_out,
        &mut undistorted,
        &mut registered,
        true,
        Some(&mut bigdepth),
        Some(&mut cdm),
    )?;

    let (r1, s1) = measure_allocs(|| tof.process(packet, &mut ir_out, &mut depth_out));
    r1?;
    let (r2, s2) = measure_allocs(|| tof.process(packet, &mut ir_out, &mut depth_out));
    r2?;

    let (r3, s3) = measure_allocs(|| tof.process_into_opt(packet, None, &mut depth_out));
    r3?;
    let (r4, s4) = measure_allocs(|| reg.undistort_depth(&depth_out, &mut undistorted));
    r4?;
    let (r5, s5) = measure_allocs(|| {
        reg.apply(
            &rgb_bgrx,
            &depth_out,
            &mut undistorted,
            &mut registered,
            true,
            Some(&mut bigdepth),
            Some(&mut cdm),
        )
    });
    r5?;
    let (r6, s6) = measure_allocs(|| {
        reg.process_tof_and_undistort(&mut tof, packet, Some(&mut ir_out), &mut undistorted)
    });
    r6?;

    for (name, stats) in [
        ("WgpuDepthPacketProcessor::process#1", s1),
        ("WgpuDepthPacketProcessor::process#2", s2),
        ("WgpuDepthPacketProcessor::process_into_opt", s3),
        ("WgpuRegistration::undistort_depth", s4),
        ("WgpuRegistration::apply", s5),
        ("WgpuRegistration::process_tof_and_undistort", s6),
    ] {
        if stats.alloc_count > MAX_WGPU_ALLOCS_PER_FRAME
            || stats.alloc_bytes > MAX_WGPU_BYTES_PER_FRAME
        {
            return Err(
                format!("{name}: wgpu steady-state allocs exceeded bound: {stats:?}").into(),
            );
        }
    }
    if s2.alloc_count > s1.alloc_count + 8 || s2.alloc_bytes > s1.alloc_bytes + 8192 {
        return Err(format!(
            "WgpuDepthPacketProcessor::process grew between steady-state frames: f1={s1:?}, f2={s2:?}"
        )
        .into());
    }

    Ok(())
}

/// Single serialized integration test entry point covering every `freenect2` hot path so
/// `libtest` never runs concurrent test threads while the process-wide `CountingAllocator`
/// tracks allocations across the calling thread and `ZeroSpinPool` worker threads.
#[test]
fn freenect2_zero_alloc_hot_paths() -> TestResult {
    verify_allocator_self_test()?;

    let p0 = sample_p0_tables()?;
    let ir_params = sample_ir_params();
    let color_params = sample_color_params();
    let depth_packet = sample_depth_packet();
    let jpeg = build_1080p_test_jpeg(50);

    verify_cpu_tof(&p0, ir_params, &depth_packet)?;
    verify_kde_tof(&p0, ir_params, &depth_packet)?;
    verify_registration(ir_params, color_params)?;
    verify_stream_parsers(&jpeg)?;
    verify_sync_receiver()?;
    verify_jpeg_decode(&jpeg)?;

    #[cfg(feature = "wgpu")]
    verify_wgpu_hot_paths(&p0, ir_params, color_params, &depth_packet)?;

    Ok(())
}
