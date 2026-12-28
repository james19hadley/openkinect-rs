//! Steady-state zero-allocation enforcement tests for `openkinect` facade hot paths.
//!
//! Installs a `#[global_allocator]` wrapping `std::alloc::System` to assert exact zero heap
//! allocations (`alloc_count == 0 && realloc_count == 0`) after warmup across `MockDepthSource`
//! push/poll/recycle streaming cycles and all depth, IR, color (`Rgb24`/`Bgrx32`/`Rgba8`), and
//! point-cloud projection helpers.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use openkinect::{
    ColorPixels, DepthFrame, DepthIntrinsics, DepthPixels, DepthSource, FrameDimensions,
    FrameTimestamp, IrPixels, MockDepthSource, SensorGeneration,
};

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

fn sample_intrinsics() -> DepthIntrinsics {
    DepthIntrinsics {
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

#[allow(clippy::similar_names, clippy::too_many_lines)]
fn verify_mock_depth_source_cycles() -> TestResult {
    // 1. V1-style U16 depth + U16 IR + Rgb24 color cycle
    let v1_dims = FrameDimensions::new(640, 480);
    let v1_pixels = v1_dims.width * v1_dims.height;
    let depth_u16: Vec<u16> = (0..v1_pixels)
        .map(|i| u16::try_from(800 + (i % 3000)).unwrap_or(1000))
        .collect();
    let ir_u16: Vec<u16> = (0..v1_pixels)
        .map(|i| u16::try_from(i % 1024).unwrap_or(0))
        .collect();
    let mut rgb24 = vec![0_u8; v1_pixels * 3];
    fill_pattern(&mut rgb24, 0x1111_2222_3333_4444);

    let depth_hits = Arc::new(AtomicUsize::new(0));
    let color_hits = Arc::new(AtomicUsize::new(0));
    let mut v1_src = MockDepthSource::new(
        SensorGeneration::V1,
        "mock-v1-zero-alloc",
        Some(sample_intrinsics()),
        Some(v1_dims),
    );
    let dh = Arc::clone(&depth_hits);
    v1_src.set_depth_callback(Box::new(move |frame| {
        black_box(frame.pixels.len());
        dh.fetch_add(1, Ordering::Relaxed);
    }));
    let ch = Arc::clone(&color_hits);
    v1_src.set_color_callback(Box::new(move |frame| {
        black_box(frame.pixels.pixel_count());
        ch.fetch_add(1, Ordering::Relaxed);
    }));
    v1_src.start()?;

    let ts = FrameTimestamp {
        device_ticks: 1000,
        monotonic_ns: Some(1_000_000),
        sequence: Some(1),
    };

    // Warmup allocates pool buffers once and recycles them on `poll_events`.
    v1_src.push_frame_from_slices(
        v1_dims,
        DepthPixels::MillimetersU16(&depth_u16),
        Some(IrPixels::U16(&ir_u16)),
        Some((v1_dims, ColorPixels::Rgb24(&rgb24))),
        ts,
    )?;
    v1_src.poll_events(Some(Duration::ZERO))?;

    assert_zero_allocs(
        "openkinect::MockDepthSource(V1 U16+Rgb24 push/poll/recycle)",
        || {
            for seq in 2_u32..=6 {
                let frame_ts = FrameTimestamp {
                    device_ticks: u64::from(seq) * 1000,
                    monotonic_ns: Some(u64::from(seq) * 1_000_000),
                    sequence: Some(seq),
                };
                v1_src.push_frame_from_slices(
                    v1_dims,
                    DepthPixels::MillimetersU16(&depth_u16),
                    Some(IrPixels::U16(&ir_u16)),
                    Some((v1_dims, ColorPixels::Rgb24(&rgb24))),
                    frame_ts,
                )?;
                v1_src.poll_events(Some(Duration::ZERO))?;
            }
            Ok(())
        },
    )?;
    if depth_hits.load(Ordering::Relaxed) != 6 || color_hits.load(Ordering::Relaxed) != 6 {
        return Err("MockDepthSource V1 callback count mismatch".into());
    }
    v1_src.stop()?;

    // 2. V2-style F32 depth + F32 IR + Bgrx32 and Rgba8 color cycles
    let v2_depth_dims = FrameDimensions::new(512, 424);
    let v2_color_dims = FrameDimensions::new(640, 360);
    let v2_depth_pixels = v2_depth_dims.width * v2_depth_dims.height;
    let v2_color_bytes = v2_color_dims.width * v2_color_dims.height * 4;

    let depth_f32: Vec<f32> = (0..v2_depth_pixels)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let v = 900.0_f32 + (i % 3200) as f32;
            v
        })
        .collect();
    let ir_f32: Vec<f32> = (0..v2_depth_pixels)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let v = (i % 4096) as f32;
            v
        })
        .collect();
    let mut bgrx32 = vec![0_u8; v2_color_bytes];
    let mut rgba8 = vec![0_u8; v2_color_bytes];
    fill_pattern(&mut bgrx32, 0xAAAA_BBBB_CCCC_DDDD);
    fill_pattern(&mut rgba8, 0xDDDD_CCCC_BBBB_AAAA);

    let v2_depth_hits = Arc::new(AtomicUsize::new(0));
    let v2_color_hits = Arc::new(AtomicUsize::new(0));
    let mut v2_src = MockDepthSource::new(
        SensorGeneration::V2,
        "mock-v2-zero-alloc",
        Some(sample_intrinsics()),
        Some(v2_color_dims),
    );
    let dh2 = Arc::clone(&v2_depth_hits);
    v2_src.set_depth_callback(Box::new(move |frame| {
        black_box(frame.pixels.len());
        dh2.fetch_add(1, Ordering::Relaxed);
    }));
    let ch2 = Arc::clone(&v2_color_hits);
    v2_src.set_color_callback(Box::new(move |frame| {
        black_box(frame.pixels.pixel_count());
        ch2.fetch_add(1, Ordering::Relaxed);
    }));
    v2_src.start()?;

    // Warmup both Bgrx32 and Rgba8 through the shared recycled `color_u8` pool.
    v2_src.push_frame_from_slices(
        v2_depth_dims,
        DepthPixels::MillimetersF32(&depth_f32),
        Some(IrPixels::F32(&ir_f32)),
        Some((v2_color_dims, ColorPixels::Bgrx32(&bgrx32))),
        ts,
    )?;
    v2_src.poll_events(Some(Duration::ZERO))?;

    assert_zero_allocs(
        "openkinect::MockDepthSource(V2 F32+Bgrx32/Rgba8 push/poll/recycle)",
        || {
            for seq in 2_u32..=7 {
                let frame_ts = FrameTimestamp {
                    device_ticks: u64::from(seq) * 1000,
                    monotonic_ns: Some(u64::from(seq) * 1_000_000),
                    sequence: Some(seq),
                };
                let color_view = if seq.is_multiple_of(2) {
                    ColorPixels::Bgrx32(&bgrx32)
                } else {
                    ColorPixels::Rgba8(&rgba8)
                };
                v2_src.push_frame_from_slices(
                    v2_depth_dims,
                    DepthPixels::MillimetersF32(&depth_f32),
                    Some(IrPixels::F32(&ir_f32)),
                    Some((v2_color_dims, color_view)),
                    frame_ts,
                )?;
                v2_src.poll_events(Some(Duration::ZERO))?;
            }
            // Empty queue poll must also perform 0 allocations.
            v2_src.poll_events(Some(Duration::ZERO))?;
            Ok(())
        },
    )?;
    if v2_depth_hits.load(Ordering::Relaxed) != 7 || v2_color_hits.load(Ordering::Relaxed) != 7 {
        return Err("MockDepthSource V2 callback count mismatch".into());
    }
    v2_src.stop()?;

    Ok(())
}

#[allow(clippy::similar_names, clippy::too_many_lines)]
fn verify_pixel_and_point_cloud_helpers() -> TestResult {
    let dims = FrameDimensions::new(512, 424);
    let npix = dims.width * dims.height;
    let intrinsics = sample_intrinsics();

    let depth_u16: Vec<u16> = (0..npix)
        .map(|i| {
            if i % 17 == 0 {
                0
            } else {
                u16::try_from(600 + (i % 3500)).unwrap_or(1000)
            }
        })
        .collect();
    let depth_f32: Vec<f32> = depth_u16.iter().map(|&d| f32::from(d)).collect();

    let ir_u16: Vec<u16> = (0..npix)
        .map(|i| u16::try_from(i % 4096).unwrap_or(0))
        .collect();
    let ir_f32: Vec<f32> = ir_u16.iter().map(|&v| f32::from(v)).collect();
    let ir_u8: Vec<u8> = (0..npix)
        .map(|i| u8::try_from(i & 0xFF).unwrap_or(0))
        .collect();

    let mut rgb24_src = vec![0_u8; npix * 3];
    let mut bgrx32_src = vec![0_u8; npix * 4];
    let mut rgba8_src = vec![0_u8; npix * 4];
    fill_pattern(&mut rgb24_src, 0x0102_0304_0506_0708);
    fill_pattern(&mut bgrx32_src, 0x1112_1314_1516_1718);
    fill_pattern(&mut rgba8_src, 0x2122_2324_2526_2728);

    let mut dst_u16 = vec![0_u16; npix];
    let mut dst_f32 = vec![0.0_f32; npix];
    let mut dst_rgba8 = vec![0_u8; npix * 4];
    let mut dst_rgb24 = vec![0_u8; npix * 3];
    let mut dst_xyz = vec![0.0_f32; npix * 3];

    let ts = FrameTimestamp {
        device_ticks: 100,
        monotonic_ns: Some(100_000),
        sequence: Some(1),
    };
    let frame_u16 = DepthFrame {
        dimensions: dims,
        pixels: DepthPixels::MillimetersU16(&depth_u16),
        ir: Some(IrPixels::U16(&ir_u16)),
        timestamp: ts,
    };
    let frame_f32 = DepthFrame {
        dimensions: dims,
        pixels: DepthPixels::MillimetersF32(&depth_f32),
        ir: Some(IrPixels::F32(&ir_f32)),
        timestamp: ts,
    };

    // Warmup all SIMD-dispatched helpers (`pulp::Arch::new()` caches CPUID once).
    DepthPixels::MillimetersU16(&depth_u16).write_mm_u16_into(&mut dst_u16)?;
    DepthPixels::MillimetersU16(&depth_u16).write_mm_f32_into(&mut dst_f32)?;
    DepthPixels::MillimetersF32(&depth_f32).write_mm_u16_into(&mut dst_u16)?;
    DepthPixels::MillimetersF32(&depth_f32).write_mm_f32_into(&mut dst_f32)?;
    IrPixels::U16(&ir_u16).write_f32_into(&mut dst_f32)?;
    IrPixels::U16(&ir_u16).write_u16_into(&mut dst_u16)?;
    IrPixels::F32(&ir_f32).write_f32_into(&mut dst_f32)?;
    IrPixels::F32(&ir_f32).write_u16_into(&mut dst_u16)?;
    IrPixels::U8(&ir_u8).write_f32_into(&mut dst_f32)?;
    IrPixels::U8(&ir_u8).write_u16_into(&mut dst_u16)?;
    ColorPixels::Rgb24(&rgb24_src).write_rgba_into(&mut dst_rgba8)?;
    ColorPixels::Rgb24(&rgb24_src).write_rgb_into(&mut dst_rgb24)?;
    ColorPixels::Bgrx32(&bgrx32_src).write_rgba_into(&mut dst_rgba8)?;
    ColorPixels::Bgrx32(&bgrx32_src).write_rgb_into(&mut dst_rgb24)?;
    ColorPixels::Rgba8(&rgba8_src).write_rgba_into(&mut dst_rgba8)?;
    ColorPixels::Rgba8(&rgba8_src).write_rgb_into(&mut dst_rgb24)?;
    intrinsics.project_depth_to_xyz_into(
        dims,
        DepthPixels::MillimetersU16(&depth_u16),
        &mut dst_xyz,
    )?;
    intrinsics.project_depth_to_xyz_into(
        dims,
        DepthPixels::MillimetersF32(&depth_f32),
        &mut dst_xyz,
    )?;
    frame_u16.project_to_xyz_into(&intrinsics, &mut dst_xyz)?;
    frame_f32.project_to_xyz_into(&intrinsics, &mut dst_xyz)?;

    // Depth conversion assertions
    assert_zero_allocs(
        "openkinect::DepthPixels::write_mm_u16_into(U16 & F32)",
        || {
            for _ in 0..2 {
                DepthPixels::MillimetersU16(&depth_u16).write_mm_u16_into(&mut dst_u16)?;
                DepthPixels::MillimetersF32(&depth_f32).write_mm_u16_into(&mut dst_u16)?;
                black_box(dst_u16[npix / 2]);
            }
            Ok(())
        },
    )?;

    assert_zero_allocs(
        "openkinect::DepthPixels::write_mm_f32_into(U16 & F32)",
        || {
            for _ in 0..2 {
                DepthPixels::MillimetersU16(&depth_u16).write_mm_f32_into(&mut dst_f32)?;
                DepthPixels::MillimetersF32(&depth_f32).write_mm_f32_into(&mut dst_f32)?;
                black_box(dst_f32[npix / 2]);
            }
            Ok(())
        },
    )?;

    // IR conversion assertions
    assert_zero_allocs("openkinect::IrPixels::write_f32_into(U16, F32, U8)", || {
        for _ in 0..2 {
            IrPixels::U16(&ir_u16).write_f32_into(&mut dst_f32)?;
            IrPixels::F32(&ir_f32).write_f32_into(&mut dst_f32)?;
            IrPixels::U8(&ir_u8).write_f32_into(&mut dst_f32)?;
            black_box(dst_f32[npix / 2]);
        }
        Ok(())
    })?;

    assert_zero_allocs("openkinect::IrPixels::write_u16_into(U16, F32, U8)", || {
        for _ in 0..2 {
            IrPixels::U16(&ir_u16).write_u16_into(&mut dst_u16)?;
            IrPixels::F32(&ir_f32).write_u16_into(&mut dst_u16)?;
            IrPixels::U8(&ir_u8).write_u16_into(&mut dst_u16)?;
            black_box(dst_u16[npix / 2]);
        }
        Ok(())
    })?;

    // Color conversion assertions (`Rgb24`, `Bgrx32`, and `Rgba8`)
    assert_zero_allocs("openkinect::ColorPixels::write_rgba_into(Rgb24)", || {
        for _ in 0..2 {
            ColorPixels::Rgb24(&rgb24_src).write_rgba_into(&mut dst_rgba8)?;
            black_box(dst_rgba8[0]);
        }
        Ok(())
    })?;

    assert_zero_allocs("openkinect::ColorPixels::write_rgba_into(Bgrx32)", || {
        for _ in 0..2 {
            ColorPixels::Bgrx32(&bgrx32_src).write_rgba_into(&mut dst_rgba8)?;
            black_box(dst_rgba8[0]);
        }
        Ok(())
    })?;

    assert_zero_allocs("openkinect::ColorPixels::write_rgba_into(Rgba8)", || {
        for _ in 0..2 {
            ColorPixels::Rgba8(&rgba8_src).write_rgba_into(&mut dst_rgba8)?;
            black_box(dst_rgba8[0]);
        }
        Ok(())
    })?;

    assert_zero_allocs("openkinect::ColorPixels::write_rgb_into(Rgb24)", || {
        for _ in 0..2 {
            ColorPixels::Rgb24(&rgb24_src).write_rgb_into(&mut dst_rgb24)?;
            black_box(dst_rgb24[0]);
        }
        Ok(())
    })?;

    assert_zero_allocs("openkinect::ColorPixels::write_rgb_into(Bgrx32)", || {
        for _ in 0..2 {
            ColorPixels::Bgrx32(&bgrx32_src).write_rgb_into(&mut dst_rgb24)?;
            black_box(dst_rgb24[0]);
        }
        Ok(())
    })?;

    assert_zero_allocs("openkinect::ColorPixels::write_rgb_into(Rgba8)", || {
        for _ in 0..2 {
            ColorPixels::Rgba8(&rgba8_src).write_rgb_into(&mut dst_rgb24)?;
            black_box(dst_rgb24[0]);
        }
        Ok(())
    })?;

    // Point-cloud projection assertions
    assert_zero_allocs(
        "openkinect::DepthIntrinsics::project_depth_to_xyz_into(U16)",
        || {
            for _ in 0..2 {
                intrinsics.project_depth_to_xyz_into(
                    dims,
                    DepthPixels::MillimetersU16(&depth_u16),
                    &mut dst_xyz,
                )?;
                black_box(dst_xyz[npix]);
            }
            Ok(())
        },
    )?;

    assert_zero_allocs(
        "openkinect::DepthIntrinsics::project_depth_to_xyz_into(F32)",
        || {
            for _ in 0..2 {
                intrinsics.project_depth_to_xyz_into(
                    dims,
                    DepthPixels::MillimetersF32(&depth_f32),
                    &mut dst_xyz,
                )?;
                black_box(dst_xyz[npix]);
            }
            Ok(())
        },
    )?;

    assert_zero_allocs(
        "openkinect::DepthFrame::project_to_xyz_into(U16 & F32)",
        || {
            for _ in 0..2 {
                frame_u16.project_to_xyz_into(&intrinsics, &mut dst_xyz)?;
                frame_f32.project_to_xyz_into(&intrinsics, &mut dst_xyz)?;
                black_box(dst_xyz[npix]);
            }
            Ok(())
        },
    )?;

    Ok(())
}

/// Single serialized integration test entry point covering all `openkinect` facade hot paths
/// so `libtest` never runs concurrent test threads while `CountingAllocator` is active.
#[test]
fn openkinect_zero_alloc_hot_paths() -> TestResult {
    verify_allocator_self_test()?;
    verify_mock_depth_source_cycles()?;
    verify_pixel_and_point_cloud_helpers()?;
    Ok(())
}
