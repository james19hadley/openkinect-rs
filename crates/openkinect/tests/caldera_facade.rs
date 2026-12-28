use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use openkinect::{
    ColorPixels, DepthComputeMode, DepthIntrinsics, DepthPixels, DepthSource, DepthSourceOptions,
    FrameDimensions, FrameTimestamp, MockColorBuffer, MockDepthBuffer, MockDepthSource, MockFrame,
    MockIrBuffer, OpenKinectError, SensorGeneration, UsbDriverBackend, discover_devices,
    host_monotonic_ns, open_default_source, open_source_by_index, open_source_by_serial,
};
#[cfg(any(feature = "rusb", feature = "nusb"))]
use openkinect::{DiscoveredDevice, open_source};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const KINT_MAGIC: u32 = 0x4B49_4E54;

struct KintFrame {
    timestamp_ns: u64,
    depth_width: usize,
    depth_height: usize,
    depth_mm: Vec<u16>,
    color_width: usize,
    color_height: usize,
    color_rgb: Vec<u8>,
}

fn clips_dir() -> Result<PathBuf, Box<dyn std::error::Error>> {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest
        .parent()
        .and_then(Path::parent)
        .ok_or("failed to locate workspace root")?;
    Ok(root.join("testdata/caldera_kint/clips"))
}

fn read_u32_le(r: &mut impl Read) -> Result<u32, Box<dyn std::error::Error>> {
    let mut b = [0_u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le(r: &mut impl Read) -> Result<u64, Box<dyn std::error::Error>> {
    let mut b = [0_u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_kint_clip(
    path: &Path,
    max_frames: Option<usize>,
) -> Result<(usize, Vec<KintFrame>), Box<dyn std::error::Error>> {
    let mut f = File::open(path)?;
    let magic = read_u32_le(&mut f)?;
    if magic != KINT_MAGIC {
        return Err(format!("unexpected KINT magic 0x{magic:08x}").into());
    }
    let version = read_u32_le(&mut f)?;
    if version != 1 {
        return Err(format!("unexpected KINT version {version}").into());
    }
    let header_frames = read_u32_le(&mut f)? as usize;
    let mut reserved = [0_u8; 20];
    f.read_exact(&mut reserved)?;

    let take_frames = max_frames.map_or(header_frames, |limit| header_frames.min(limit));
    let mut out = Vec::with_capacity(take_frames);
    for _ in 0..take_frames {
        let timestamp_ns = read_u64_le(&mut f)?;
        let dw = read_u32_le(&mut f)? as usize;
        let dh = read_u32_le(&mut f)? as usize;
        let dsize = read_u32_le(&mut f)? as usize;
        let mut depth_bytes = vec![0_u8; dsize * 2];
        f.read_exact(&mut depth_bytes)?;
        let depth_mm = depth_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| u16::from_le_bytes(*p))
            .collect();

        let cw = read_u32_le(&mut f)? as usize;
        let ch = read_u32_le(&mut f)? as usize;
        let csize = read_u32_le(&mut f)? as usize;
        let mut color_rgb = vec![0_u8; csize];
        if csize > 0 {
            f.read_exact(&mut color_rgb)?;
        }

        out.push(KintFrame {
            timestamp_ns,
            depth_width: dw,
            depth_height: dh,
            depth_mm,
            color_width: cw,
            color_height: ch,
            color_rgb,
        });
    }
    Ok((header_frames, out))
}

fn json_f32(json: &str, key: &str) -> Result<f32, Box<dyn std::error::Error>> {
    let needle = format!("\"{key}\":");
    let pos = json
        .find(&needle)
        .ok_or_else(|| format!("missing JSON key {key}"))?;
    let after = json[pos + needle.len()..].trim_start();
    let end = after
        .find([',', '\n', '}'])
        .ok_or_else(|| format!("unterminated JSON key {key}"))?;
    let val_f64: f64 = after[..end].trim().parse()?;
    #[allow(clippy::cast_possible_truncation)]
    Ok(val_f64 as f32)
}

fn rgb_to_bgrx(rgb: &[u8]) -> Vec<u8> {
    let (triplets, _) = rgb.as_chunks::<3>();
    let mut out = Vec::with_capacity(triplets.len() * 4);
    for px in triplets {
        out.extend_from_slice(&[px[2], px[1], px[0], 0xFF]);
    }
    out
}

fn build_v1_mock_source(
    dir: &Path,
) -> Result<(MockDepthSource, Vec<KintFrame>), Box<dyn std::error::Error>> {
    let (_, v1_frames) = read_kint_clip(&dir.join("v1_charuco_rgb_5f.cdump"), None)?;
    assert_eq!(v1_frames.len(), 5);

    let mut v1_mock = MockDepthSource::new(
        SensorGeneration::V1,
        "KINECTV1-A00363A01039120A",
        Some(DepthIntrinsics {
            fx: 580.0,
            fy: 580.0,
            cx: 320.0,
            cy: 240.0,
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
        }),
        Some(FrameDimensions::new(640, 480)),
    );
    for (seq, f) in v1_frames.iter().enumerate() {
        let idx_u32 = u32::try_from(seq)?;
        v1_mock.push_frame(MockFrame {
            depth_dimensions: FrameDimensions::new(f.depth_width, f.depth_height),
            depth: MockDepthBuffer::U16(f.depth_mm.clone()),
            ir: None,
            color: Some((
                FrameDimensions::new(f.color_width, f.color_height),
                MockColorBuffer::Rgb24(f.color_rgb.clone()),
            )),
            timestamp: FrameTimestamp {
                device_ticks: u64::from(idx_u32 * 33),
                monotonic_ns: Some(f.timestamp_ns),
                sequence: Some(idx_u32),
            },
        });
    }
    Ok((v1_mock, v1_frames))
}

fn build_v2_mock_source(dir: &Path) -> Result<MockDepthSource, Box<dyn std::error::Error>> {
    let v2_meta = fs::read_to_string(dir.join("v2_charuco_rgb_5f.cdump.meta.json"))?;
    let v2_intr = DepthIntrinsics {
        fx: json_f32(&v2_meta, "fx")?,
        fy: json_f32(&v2_meta, "fy")?,
        cx: json_f32(&v2_meta, "cx")?,
        cy: json_f32(&v2_meta, "cy")?,
        k1: json_f32(&v2_meta, "k1")?,
        k2: json_f32(&v2_meta, "k2")?,
        k3: json_f32(&v2_meta, "k3")?,
        p1: json_f32(&v2_meta, "p1")?,
        p2: json_f32(&v2_meta, "p2")?,
    };
    let (_, v2_frames) = read_kint_clip(&dir.join("v2_charuco_rgb_5f.cdump"), None)?;
    assert_eq!(v2_frames.len(), 5);

    let mut v2_mock = MockDepthSource::new(
        SensorGeneration::V2,
        "051864434747",
        Some(v2_intr),
        Some(FrameDimensions::new(512, 424)),
    );
    for (seq, f) in v2_frames.iter().enumerate() {
        let idx_u32 = u32::try_from(seq)?;
        let depth_f32: Vec<f32> = f.depth_mm.iter().map(|&mm| f32::from(mm)).collect();
        let ir_f32 = vec![1000.0_f32; depth_f32.len()];
        v2_mock.push_frame(MockFrame {
            depth_dimensions: FrameDimensions::new(f.depth_width, f.depth_height),
            depth: MockDepthBuffer::F32(depth_f32),
            ir: Some(MockIrBuffer::F32(ir_f32)),
            color: Some((
                FrameDimensions::new(f.color_width, f.color_height),
                MockColorBuffer::Bgrx32(rgb_to_bgrx(&f.color_rgb)),
            )),
            timestamp: FrameTimestamp {
                device_ticks: u64::from(idx_u32 * 33),
                monotonic_ns: Some(f.timestamp_ns),
                sequence: Some(idx_u32),
            },
        });
    }
    Ok(v2_mock)
}

fn verify_polymorphic_replay(mut src: Box<dyn DepthSource>, frame_count: usize) -> TestResult {
    let expected_dims = src.metadata().depth_dimensions;
    let pixel_count = expected_dims.pixel_count().ok_or("overflow")?;
    let depth_scratch = Arc::new(Mutex::new(vec![0.0_f32; pixel_count]));
    let rgba_scratch = Arc::new(Mutex::new(vec![0_u8; pixel_count * 4]));
    let depth_count = Arc::new(Mutex::new(0_usize));
    let color_count = Arc::new(Mutex::new(0_usize));

    let d_buf = Arc::clone(&depth_scratch);
    let d_cnt = Arc::clone(&depth_count);
    src.set_depth_callback(Box::new(move |frame| {
        assert_eq!(frame.dimensions, expected_dims);
        assert!(frame.timestamp.monotonic_ns.is_some());
        if let Ok(mut dst) = d_buf.lock() {
            assert!(frame.pixels.write_mm_f32_into(&mut dst).is_ok());
        }
        if let Ok(mut c) = d_cnt.lock() {
            *c += 1;
        }
    }));

    let c_buf = Arc::clone(&rgba_scratch);
    let c_cnt = Arc::clone(&color_count);
    src.set_color_callback(Box::new(move |frame| {
        if let Ok(mut dst) = c_buf.lock() {
            assert!(frame.pixels.write_rgba_into(&mut dst).is_ok());
            let (rgba_px, _) = dst.as_chunks::<4>();
            assert!(rgba_px.iter().all(|px| px[3] == 0xFF));
        }
        if let Ok(mut c) = c_cnt.lock() {
            *c += 1;
        }
    }));

    assert!(!src.is_streaming());
    src.start()?;
    assert!(src.is_streaming());
    for _ in 0..frame_count {
        src.poll_events(Some(Duration::from_millis(1)))?;
    }
    src.stop()?;
    assert!(!src.is_streaming());

    assert_eq!(*depth_count.lock().map_err(|_| "poisoned")?, frame_count);
    assert_eq!(*color_count.lock().map_err(|_| "poisoned")?, frame_count);
    Ok(())
}

#[test]
fn dyn_depth_source_replays_synthetic_v1_and_v2_frames_offline() -> TestResult {
    let v1_dims = FrameDimensions::new(16, 12);
    let v1_px = v1_dims.pixel_count().ok_or("overflow")?;
    let mut v1_mock = MockDepthSource::new(SensorGeneration::V1, "SYNTH-V1", None, Some(v1_dims));
    v1_mock.set_depth_dimensions(v1_dims);

    let v2_dims = FrameDimensions::new(16, 12);
    let v2_px = v2_dims.pixel_count().ok_or("overflow")?;
    let mut v2_mock = MockDepthSource::new(SensorGeneration::V2, "SYNTH-V2", None, Some(v2_dims));
    v2_mock.set_depth_dimensions(v2_dims);

    for seq in 0..3_u32 {
        let ts_ns = host_monotonic_ns();
        v1_mock.push_frame(MockFrame {
            depth_dimensions: v1_dims,
            depth: MockDepthBuffer::U16(vec![900 + u16::try_from(seq)?; v1_px]),
            ir: None,
            color: Some((v1_dims, MockColorBuffer::Rgb24(vec![128_u8; v1_px * 3]))),
            timestamp: FrameTimestamp {
                device_ticks: u64::from(seq * 33),
                monotonic_ns: Some(ts_ns),
                sequence: Some(seq),
            },
        });
        v2_mock.push_frame(MockFrame {
            depth_dimensions: v2_dims,
            depth: MockDepthBuffer::F32(vec![1100.0 + f32::from(u16::try_from(seq)?); v2_px]),
            ir: Some(MockIrBuffer::F32(vec![500.0; v2_px])),
            color: Some((v2_dims, MockColorBuffer::Bgrx32(vec![64_u8; v2_px * 4]))),
            timestamp: FrameTimestamp {
                device_ticks: u64::from(seq * 33),
                monotonic_ns: Some(ts_ns),
                sequence: Some(seq),
            },
        });
    }

    let sources: Vec<Box<dyn DepthSource>> = vec![Box::new(v1_mock), Box::new(v2_mock)];
    for src in sources {
        verify_polymorphic_replay(src, 3)?;
    }
    Ok(())
}

#[test]
fn dyn_depth_source_replays_v1_and_v2_caldera_clips_zero_alloc() -> TestResult {
    let dir = clips_dir()?;
    let v1_path = dir.join("v1_charuco_rgb_5f.cdump");
    let v2_path = dir.join("v2_charuco_rgb_5f.cdump");
    if !v1_path.exists() || !v2_path.exists() {
        eprintln!(
            "SKIP dyn_depth_source_replays_v1_and_v2_caldera_clips_zero_alloc: missing gitignored .cdump fixtures in {}",
            dir.display()
        );
        return Ok(());
    }

    let (v1_mock, v1_frames) = build_v1_mock_source(&dir)?;
    let v2_mock = build_v2_mock_source(&dir)?;

    let sources: Vec<Box<dyn DepthSource>> = vec![Box::new(v1_mock), Box::new(v2_mock)];
    for src in sources {
        verify_polymorphic_replay(src, 5)?;
    }

    // Verify ColorPixels::Rgb24 vs ColorPixels::Bgrx32 roundtrip parity directly.
    let rgb_sample = &v1_frames[0].color_rgb;
    let bgrx_sample = rgb_to_bgrx(rgb_sample);
    let mut back_rgb = vec![0_u8; rgb_sample.len()];
    ColorPixels::Bgrx32(&bgrx_sample).write_rgb_into(&mut back_rgb)?;
    assert_eq!(&back_rgb, rgb_sample);

    // Zero-copy slice pattern check on DepthPixels.
    let raw_u16 = &v1_frames[0].depth_mm;
    assert_eq!(
        DepthPixels::MillimetersU16(raw_u16)
            .as_mm_u16()
            .map(<[u16]>::len),
        Some(raw_u16.len())
    );
    Ok(())
}

fn load_intrinsics_from_sidecar(
    cdump_path: &Path,
    generation: SensorGeneration,
) -> Result<DepthIntrinsics, Box<dyn std::error::Error>> {
    let mut meta_os = cdump_path.as_os_str().to_os_string();
    meta_os.push(".meta.json");
    let meta_path = PathBuf::from(meta_os);
    if meta_path.exists() {
        let json = fs::read_to_string(&meta_path)?;
        if let (Ok(fx), Ok(fy), Ok(cx), Ok(cy)) = (
            json_f32(&json, "fx"),
            json_f32(&json, "fy"),
            json_f32(&json, "cx"),
            json_f32(&json, "cy"),
        ) && fx > 0.0
            && fy > 0.0
        {
            let intr = DepthIntrinsics {
                fx,
                fy,
                cx,
                cy,
                k1: json_f32(&json, "k1").unwrap_or(0.0),
                k2: json_f32(&json, "k2").unwrap_or(0.0),
                k3: json_f32(&json, "k3").unwrap_or(0.0),
                p1: json_f32(&json, "p1").unwrap_or(0.0),
                p2: json_f32(&json, "p2").unwrap_or(0.0),
            };
            if intr.validate().is_ok() {
                return Ok(intr);
            }
        }
    }
    Ok(match generation {
        SensorGeneration::V1 => DepthIntrinsics {
            fx: 580.0,
            fy: 580.0,
            cx: 320.0,
            cy: 240.0,
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
        },
        SensorGeneration::V2 => DepthIntrinsics {
            fx: 365.45,
            fy: 365.45,
            cx: 256.0,
            cy: 212.0,
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
        },
    })
}

struct ReplayScratch {
    depth_f32: Vec<f32>,
    depth_u16: Vec<u16>,
    ir_u16: Vec<u16>,
    xyz: Vec<f32>,
    rgb_buf: Vec<u8>,
    alpha_buf: Vec<u8>,
    f32_addr: usize,
    xyz_addr: usize,
    rgb_addr: usize,
    alpha_addr: usize,
    depth_count: usize,
    color_count: usize,
    prev_ts: u64,
    valid_samples: usize,
}

impl ReplayScratch {
    fn new(depth_pixels: usize, color_pixels: usize) -> Self {
        let depth_f32 = vec![0.0; depth_pixels];
        let xyz = vec![0.0; depth_pixels * 3];
        let rgb_buf = vec![0; color_pixels * 3];
        let alpha_buf = vec![0; color_pixels * 4];
        let f32_addr = depth_f32.as_ptr() as usize;
        let xyz_addr = xyz.as_ptr() as usize;
        let rgb_addr = rgb_buf.as_ptr() as usize;
        let alpha_addr = alpha_buf.as_ptr() as usize;
        Self {
            depth_f32,
            depth_u16: vec![0; depth_pixels],
            ir_u16: vec![0; depth_pixels],
            xyz,
            rgb_buf,
            alpha_buf,
            f32_addr,
            xyz_addr,
            rgb_addr,
            alpha_addr,
            depth_count: 0,
            color_count: 0,
            prev_ts: 0,
            valid_samples: 0,
        }
    }
}

struct PreparedCdumpMock {
    source: MockDepthSource,
    dimensions: FrameDimensions,
    frame_count: usize,
    intrinsics: DepthIntrinsics,
    color_pixels: usize,
}

fn build_cdump_mock_source(
    path: &Path,
    generation: SensorGeneration,
    as_v2_float: bool,
) -> Result<PreparedCdumpMock, Box<dyn std::error::Error>> {
    let (header_frames, frames) = read_kint_clip(path, Some(8))?;
    assert!(header_frames >= frames.len());
    assert_ne!(frames.len(), 0);

    let dims = FrameDimensions::new(frames[0].depth_width, frames[0].depth_height);
    let npix = dims.pixel_count().ok_or("overflow")?;
    assert_eq!(dims, generation.default_depth_dimensions());

    let intr = load_intrinsics_from_sidecar(path, generation)?;
    let has_color = !frames[0].color_rgb.is_empty();
    let color_dims =
        has_color.then(|| FrameDimensions::new(frames[0].color_width, frames[0].color_height));
    let color_pixels = color_dims
        .and_then(FrameDimensions::pixel_count)
        .unwrap_or(0);

    let mut mock = MockDepthSource::new(generation, "caldera-cdump", Some(intr), color_dims);
    mock.set_depth_dimensions(dims);
    mock.set_color_dimensions(color_dims);
    mock.set_depth_intrinsics(Some(intr));

    for (seq, fr) in frames.iter().enumerate() {
        let seq_u32 = u32::try_from(seq)?;
        let depth_buf = if as_v2_float {
            MockDepthBuffer::F32(fr.depth_mm.iter().map(|&d| f32::from(d)).collect())
        } else {
            MockDepthBuffer::U16(fr.depth_mm.clone())
        };
        let ir = as_v2_float.then(|| MockIrBuffer::F32(vec![400.0_f32; npix]));
        let color = if fr.color_rgb.is_empty() {
            None
        } else {
            let cdims = FrameDimensions::new(fr.color_width, fr.color_height);
            let cbuf = if as_v2_float {
                MockColorBuffer::Bgrx32(rgb_to_bgrx(&fr.color_rgb))
            } else {
                MockColorBuffer::Rgb24(fr.color_rgb.clone())
            };
            Some((cdims, cbuf))
        };
        mock.push_frame(MockFrame {
            depth_dimensions: dims,
            depth: depth_buf,
            ir,
            color,
            timestamp: FrameTimestamp {
                device_ticks: u64::from(seq_u32 * 33),
                monotonic_ns: Some(fr.timestamp_ns),
                sequence: Some(seq_u32),
            },
        });
    }

    Ok(PreparedCdumpMock {
        source: mock,
        dimensions: dims,
        frame_count: frames.len(),
        intrinsics: intr,
        color_pixels,
    })
}

fn verify_cdump_clip_zero_alloc(
    path: &Path,
    generation: SensorGeneration,
    as_v2_float: bool,
) -> TestResult {
    let prepared = build_cdump_mock_source(path, generation, as_v2_float)?;
    let dims = prepared.dimensions;
    let intr = prepared.intrinsics;
    let frame_count = prepared.frame_count;
    let color_pixels = prepared.color_pixels;
    let npix = dims.pixel_count().ok_or("overflow")?;
    let scratch = Arc::new(Mutex::new(ReplayScratch::new(npix, color_pixels)));

    let mut src: Box<dyn DepthSource> = Box::new(prepared.source);
    let d_scratch = Arc::clone(&scratch);
    src.set_depth_callback(Box::new(move |frame| {
        if let Ok(mut st) = d_scratch.lock() {
            let ts = frame.timestamp.monotonic_ns.unwrap_or(0);
            assert!(ts >= st.prev_ts);
            st.prev_ts = ts;
            assert!(frame.pixels.write_mm_f32_into(&mut st.depth_f32).is_ok());
            assert!(frame.pixels.write_mm_u16_into(&mut st.depth_u16).is_ok());
            assert!(frame.project_to_xyz_into(&intr, &mut st.xyz).is_ok());
            if let Some(ir) = frame.ir {
                assert!(ir.write_u16_into(&mut st.ir_u16).is_ok());
            }

            assert_eq!(st.depth_f32.as_ptr() as usize, st.f32_addr);
            assert_eq!(st.xyz.as_ptr() as usize, st.xyz_addr);

            // Cross-check batch XYZ against scalar project_pixel_to_3d on sampled pixels.
            for y in (0..dims.height).step_by(37) {
                for x in (0..dims.width).step_by(41) {
                    let idx = y * dims.width + x;
                    let d = st.depth_f32[idx];
                    #[allow(clippy::cast_precision_loss)]
                    let single = intr.project_pixel_to_3d(x as f32, y as f32, d);
                    let batch = &st.xyz[idx * 3..idx * 3 + 3];
                    assert!((batch[0] - single[0]).abs() <= 1e-3);
                    assert!((batch[1] - single[1]).abs() <= 1e-3);
                    assert!((batch[2] - single[2]).abs() <= 1e-4);
                    if d > 0.0 {
                        st.valid_samples += 1;
                    }
                }
            }
            st.depth_count += 1;
        }
    }));

    let c_scratch = Arc::clone(&scratch);
    src.set_color_callback(Box::new(move |frame| {
        if let Ok(mut st) = c_scratch.lock() {
            assert!(frame.pixels.write_rgb_into(&mut st.rgb_buf).is_ok());
            assert!(frame.pixels.write_rgba_into(&mut st.alpha_buf).is_ok());
            assert_eq!(st.rgb_buf.as_ptr() as usize, st.rgb_addr);
            assert_eq!(st.alpha_buf.as_ptr() as usize, st.alpha_addr);
            assert!(
                st.alpha_buf
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|px| px[3] == 0xFF)
            );
            st.color_count += 1;
        }
    }));

    src.start()?;
    for _ in 0..frame_count {
        src.poll_events(Some(Duration::from_millis(1)))?;
    }
    src.stop()?;

    let final_st = scratch.lock().map_err(|_| "poisoned")?;
    assert_eq!(final_st.depth_count, frame_count);
    if color_pixels > 0 {
        assert_eq!(final_st.color_count, frame_count);
    }
    assert!(final_st.valid_samples > 0);
    Ok(())
}

#[test]
fn caldera_recordings_replay_and_batch_xyz_projection() -> TestResult {
    let Some(recordings_dir) = std::env::var_os("OPENKINECT_RECORDINGS_DIR")
        .or_else(|| std::env::var_os("CALDERA_RECORDINGS_DIR"))
        .map(PathBuf::from)
    else {
        eprintln!(
            "SKIP caldera_recordings_replay_and_batch_xyz_projection: set OPENKINECT_RECORDINGS_DIR or CALDERA_RECORDINGS_DIR to run"
        );
        return Ok(());
    };
    if !recordings_dir.exists() {
        eprintln!(
            "SKIP caldera_recordings_replay_and_batch_xyz_projection: missing {}",
            recordings_dir.display()
        );
        return Ok(());
    }

    let cases = [
        ("01_static_flat.cdump", SensorGeneration::V2, true),
        ("02_sculpted_terrain.cdump", SensorGeneration::V2, false),
        ("03_hands_moving.cdump", SensorGeneration::V2, true),
        (
            "office_2026_11_25/dual_06_charuco_rgb_v1.cdump",
            SensorGeneration::V1,
            false,
        ),
        (
            "office_2026_11_25/dual_06_charuco_rgb_v2.cdump",
            SensorGeneration::V2,
            true,
        ),
        (
            "office_2026_12_07/01_flat_v1.cdump",
            SensorGeneration::V1,
            false,
        ),
        (
            "office_2026_12_07/01_flat_v2.cdump",
            SensorGeneration::V2,
            true,
        ),
        (
            "office_2026_12_07/04_canyon_valley_v1.cdump",
            SensorGeneration::V1,
            false,
        ),
        (
            "office_2026_12_07/04_canyon_valley_v2.cdump",
            SensorGeneration::V2,
            false,
        ),
    ];

    let mut replayed = 0_usize;
    for (rel, generation, as_v2_float) in cases {
        let p = recordings_dir.join(rel);
        if p.exists() {
            verify_cdump_clip_zero_alloc(&p, generation, as_v2_float)?;
            replayed += 1;
        }
    }
    assert!(
        replayed > 0,
        "expected at least one .cdump recording in {}",
        recordings_dir.display()
    );
    Ok(())
}

#[cfg(feature = "v1")]
#[test]
fn v1_intrinsics_conversion_matches_caldera_calibration() -> TestResult {
    let zp = freenect::ZeroPlaneInfo {
        dcmos_emitter_dist: 7.5,
        dcmos_rcmos_dist: 2.4,
        reference_distance: 120.0,
        reference_pixel_size: 0.1042,
    };
    let intr = DepthIntrinsics::from_v1_zero_plane(&zp)?;
    assert!((intr.fx - 575.8157).abs() < 1e-3);
    assert_eq!(intr.cx.to_bits(), 320.0_f32.to_bits());
    assert_eq!(intr.cy.to_bits(), 240.0_f32.to_bits());

    let bad = freenect::ZeroPlaneInfo {
        reference_distance: 0.0,
        ..zp
    };
    assert!(matches!(
        DepthIntrinsics::from_v1_zero_plane(&bad),
        Err(OpenKinectError::InvalidIntrinsics { .. })
    ));
    Ok(())
}

#[cfg(feature = "v2")]
#[test]
fn v2_intrinsics_conversion_from_caldera_meta_succeeds() -> TestResult {
    let dir = clips_dir()?;
    let meta_path = dir.join("v2_flat_depth_5f.cdump.meta.json");
    if !meta_path.exists() {
        eprintln!(
            "SKIP v2_intrinsics_conversion_from_caldera_meta_succeeds: missing gitignored fixture {}",
            meta_path.display()
        );
        return Ok(());
    }
    let meta = fs::read_to_string(&meta_path)?;
    let ir = freenect2::IrCameraParams {
        fx: json_f32(&meta, "fx")?,
        fy: json_f32(&meta, "fy")?,
        cx: json_f32(&meta, "cx")?,
        cy: json_f32(&meta, "cy")?,
        k1: json_f32(&meta, "k1")?,
        k2: json_f32(&meta, "k2")?,
        k3: json_f32(&meta, "k3")?,
        p1: json_f32(&meta, "p1")?,
        p2: json_f32(&meta, "p2")?,
    };
    let intr = DepthIntrinsics::from_v2_ir(&ir)?;
    assert_eq!(intr.fx.to_bits(), ir.fx.to_bits());
    assert_eq!(intr.k3.to_bits(), ir.k3.to_bits());
    Ok(())
}

#[test]
fn discovery_and_backend_feature_checks_handle_no_hardware() {
    #[cfg(not(any(feature = "rusb", feature = "nusb")))]
    {
        assert!(matches!(
            discover_devices(UsbDriverBackend::Default),
            Err(OpenKinectError::UnsupportedBackend(_))
        ));
        assert!(matches!(
            open_default_source(DepthSourceOptions::default()),
            Err(OpenKinectError::UnsupportedBackend(_))
        ));
        assert!(matches!(
            open_source_by_index(SensorGeneration::V1, 0, DepthSourceOptions::default()),
            Err(OpenKinectError::UnsupportedBackend(_))
        ));
    }

    #[cfg(any(feature = "rusb", feature = "nusb"))]
    {
        let _ = discover_devices(UsbDriverBackend::Default);

        let opts = DepthSourceOptions {
            depth_compute: DepthComputeMode::Wgpu,
            ..Default::default()
        };
        if !cfg!(all(feature = "v2", feature = "wgpu")) {
            let res = open_default_source(opts);
            assert!(matches!(
                res,
                Err(OpenKinectError::DeviceNotFound(_) | OpenKinectError::UnsupportedBackend(_))
            ));
        }
    }

    #[cfg(not(feature = "nusb"))]
    {
        assert!(matches!(
            discover_devices(UsbDriverBackend::Nusb),
            Err(OpenKinectError::UnsupportedBackend(_))
        ));
        assert!(matches!(
            open_default_source(DepthSourceOptions {
                usb_backend: UsbDriverBackend::Nusb,
                ..Default::default()
            }),
            Err(OpenKinectError::UnsupportedBackend(_))
        ));
    }

    #[cfg(not(feature = "rusb"))]
    {
        assert!(matches!(
            discover_devices(UsbDriverBackend::Rusb),
            Err(OpenKinectError::UnsupportedBackend(_))
        ));
        assert!(matches!(
            open_default_source(DepthSourceOptions {
                usb_backend: UsbDriverBackend::Rusb,
                ..Default::default()
            }),
            Err(OpenKinectError::UnsupportedBackend(_))
        ));
    }
}

#[test]
fn serial_and_option_validation_checks_handle_no_hardware() {
    let defaults = DepthSourceOptions::default();
    assert_eq!(defaults.depth_compute, DepthComputeMode::Cpu);
    assert!(!defaults.v1_registered_depth);
    assert!(!defaults.v2_undistort_depth);
    assert!(!defaults.v2_register_color_to_depth);

    let invalid_opts = DepthSourceOptions {
        min_depth_mm: 5000.0,
        max_depth_mm: 4500.0,
        ..Default::default()
    };

    #[cfg(not(any(feature = "rusb", feature = "nusb")))]
    {
        assert!(matches!(
            open_source_by_serial(
                SensorGeneration::V2,
                "NONEXISTENT",
                DepthSourceOptions::default()
            ),
            Err(OpenKinectError::UnsupportedBackend(_))
        ));
        assert!(matches!(
            open_source_by_serial(SensorGeneration::V2, "NONEXISTENT", invalid_opts),
            Err(OpenKinectError::UnsupportedBackend(_))
        ));
    }

    #[cfg(any(feature = "rusb", feature = "nusb"))]
    {
        assert!(matches!(
            open_default_source(invalid_opts),
            Err(OpenKinectError::InvalidOption(_))
        ));
        assert!(matches!(
            open_source_by_serial(SensorGeneration::V2, "NONEXISTENT", invalid_opts),
            Err(OpenKinectError::InvalidOption(_))
        ));
        assert!(matches!(
            open_source_by_index(SensorGeneration::V1, 0, invalid_opts),
            Err(OpenKinectError::InvalidOption(_))
        ));

        let fake_v2 = DiscoveredDevice {
            generation: SensorGeneration::V2,
            index: 99,
            serial: "NONEXISTENT-SERIAL-9999".into(),
            vendor_id: Some(0x045E),
            product_id: Some(0x02C4),
        };
        let res = open_source(
            &fake_v2,
            DepthSourceOptions {
                depth_compute: DepthComputeMode::Auto,
                ..Default::default()
            },
        );
        #[cfg(feature = "v2")]
        assert!(matches!(
            res,
            Err(OpenKinectError::DeviceNotFound(_)
                | OpenKinectError::UnsupportedBackend(_)
                | OpenKinectError::V2(_))
        ));
        #[cfg(not(feature = "v2"))]
        assert!(matches!(res, Err(OpenKinectError::UnsupportedBackend(_))));
    }
}
