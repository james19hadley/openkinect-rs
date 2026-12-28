use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use freenect::lut::ZeroPlaneInfo;
use freenect::registration::{RegInfo, RegPadInfo, Registration};
use freenect::types::{DEPTH_MM_MAX_VALUE, DEPTH_PIXELS, DepthFormat, Resolution, VideoFormat};
use freenect::{find_depth_mode, find_video_mode};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const KINT_MAGIC: u32 = 0x4B49_4E54;

struct KintFrame {
    _timestamp_ns: u64,
    depth_width: u32,
    depth_height: u32,
    depth_mm: Vec<u16>,
    color_width: u32,
    color_height: u32,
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

fn read_kint_v1_clip(path: &Path) -> Result<Vec<KintFrame>, Box<dyn std::error::Error>> {
    let mut f = File::open(path)?;
    let magic = read_u32_le(&mut f)?;
    if magic != KINT_MAGIC {
        return Err(format!("unexpected KINT magic 0x{magic:08x} in {}", path.display()).into());
    }
    let version = read_u32_le(&mut f)?;
    if version != 1 {
        return Err(format!("unexpected KINT version {version}").into());
    }
    let frame_count = read_u32_le(&mut f)?;
    let mut reserved = [0_u8; 20];
    f.read_exact(&mut reserved)?;

    let mut frames = Vec::with_capacity(frame_count as usize);
    for _ in 0..frame_count {
        let ts = read_u64_le(&mut f)?;
        let dw = read_u32_le(&mut f)?;
        let dh = read_u32_le(&mut f)?;
        let dsize = read_u32_le(&mut f)? as usize;

        let mut depth_bytes = vec![0_u8; dsize * 2];
        f.read_exact(&mut depth_bytes)?;
        let depth_mm = depth_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u16::from_le_bytes(*pair))
            .collect();

        let cw = read_u32_le(&mut f)?;
        let ch = read_u32_le(&mut f)?;
        let csize = read_u32_le(&mut f)? as usize;
        let mut color_rgb = vec![0_u8; csize];
        f.read_exact(&mut color_rgb)?;

        frames.push(KintFrame {
            _timestamp_ns: ts,
            depth_width: dw,
            depth_height: dh,
            depth_mm,
            color_width: cw,
            color_height: ch,
            color_rgb,
        });
    }

    Ok(frames)
}

#[test]
fn v1_cdump_clips_match_freenect_mode_dimensions_and_bounds() -> TestResult {
    let dir = clips_dir()?;
    let clip_specs = [
        ("v1_flat_depth_5f.cdump", false),
        ("v1_canyon_depth_5f.cdump", false),
        ("v1_charuco_rgb_5f.cdump", true),
    ];
    for &(name, _) in &clip_specs {
        let path = dir.join(name);
        if !path.exists() {
            eprintln!(
                "SKIP v1_cdump_clips_match_freenect_mode_dimensions_and_bounds: fixture {} not found",
                path.display()
            );
            return Ok(());
        }
    }

    let depth_mm_mode = find_depth_mode(Resolution::Medium, DepthFormat::Mm)
        .ok_or("missing Medium/Mm depth mode")?;
    let depth_reg_mode = find_depth_mode(Resolution::Medium, DepthFormat::Registered)
        .ok_or("missing Medium/Registered depth mode")?;
    let rgb_mode =
        find_video_mode(Resolution::Medium, VideoFormat::Rgb).ok_or("missing Medium/Rgb mode")?;

    assert_eq!(depth_mm_mode.width, 640);
    assert_eq!(depth_mm_mode.height, 480);
    assert_eq!(depth_mm_mode.bytes, DEPTH_PIXELS * 2);
    assert_eq!(depth_reg_mode.bytes, DEPTH_PIXELS * 2);
    assert_eq!(rgb_mode.width, 640);
    assert_eq!(rgb_mode.height, 480);
    assert_eq!(rgb_mode.bytes, DEPTH_PIXELS * 3);

    for &(name, expect_color) in &clip_specs {
        let frames = read_kint_v1_clip(&dir.join(name))?;
        assert_eq!(frames.len(), 5, "{name} expected 5 frames");

        for (idx, frame) in frames.iter().enumerate() {
            assert_eq!(frame.depth_width, u32::from(depth_mm_mode.width));
            assert_eq!(frame.depth_height, u32::from(depth_mm_mode.height));
            assert_eq!(frame.depth_mm.len(), depth_mm_mode.pixel_count());
            assert_eq!(frame.depth_mm.len() * 2, depth_mm_mode.bytes);
            assert!(
                frame.depth_mm.iter().all(|&d| d <= DEPTH_MM_MAX_VALUE),
                "{name} frame {idx} has depth > {DEPTH_MM_MAX_VALUE}"
            );

            if expect_color {
                assert_eq!(frame.color_width, u32::from(rgb_mode.width));
                assert_eq!(frame.color_height, u32::from(rgb_mode.height));
                assert_eq!(frame.color_rgb.len(), rgb_mode.bytes);
            } else {
                assert_eq!(frame.color_width, 0);
                assert_eq!(frame.color_height, 0);
                assert_eq!(frame.color_rgb, [] as [u8; 0]);
            }
        }
    }

    Ok(())
}

#[test]
fn v1_sample_frames_match_frame0_and_run_through_registration() -> TestResult {
    let dir = clips_dir()?;
    let charuco_path = dir.join("v1_charuco_rgb_5f.cdump");
    let sample_depth_path = dir.join("sample_frames/v1_frame0_depth_640x480_u16le.bin");
    let sample_rgb_path = dir.join("sample_frames/v1_frame0_rgb_640x480_u8.bin");
    for path in [&charuco_path, &sample_depth_path, &sample_rgb_path] {
        if !path.exists() {
            eprintln!(
                "SKIP v1_sample_frames_match_frame0_and_run_through_registration: fixture {} not found",
                path.display()
            );
            return Ok(());
        }
    }

    let charuco = read_kint_v1_clip(&charuco_path)?;
    let frame0 = charuco.first().ok_or("missing frame 0")?;

    let sample_depth_bytes = std::fs::read(sample_depth_path)?;
    let sample_rgb_bytes = std::fs::read(sample_rgb_path)?;

    let depth_mode = find_depth_mode(Resolution::Medium, DepthFormat::Mm)
        .ok_or("missing Medium/Mm depth mode")?;
    let rgb_mode =
        find_video_mode(Resolution::Medium, VideoFormat::Rgb).ok_or("missing Medium/Rgb mode")?;

    assert_eq!(sample_depth_bytes.len(), depth_mode.bytes);
    assert_eq!(sample_rgb_bytes.len(), rgb_mode.bytes);
    assert_eq!(sample_rgb_bytes, frame0.color_rgb);

    let sample_depth_u16: Vec<u16> = sample_depth_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect();
    assert_eq!(sample_depth_u16, frame0.depth_mm);

    let mut reg = Registration::new(
        RegInfo::default(),
        RegPadInfo::default(),
        ZeroPlaneInfo {
            dcmos_emitter_dist: 7.5,
            dcmos_rcmos_dist: 2.4,
            reference_distance: 120.0,
            reference_pixel_size: 0.1042,
        },
        272.0,
    );

    let mut mapped_rgb = vec![0_u8; rgb_mode.bytes];
    reg.map_rgb_to_depth(&sample_depth_u16, &sample_rgb_bytes, &mut mapped_rgb)?;
    let nonzero_rgb_pixels = mapped_rgb
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|px| **px != [0, 0, 0])
        .count();
    assert!(nonzero_rgb_pixels > 200_000);

    let center_depth = i32::from(sample_depth_u16[240 * 640 + 320]);
    let world = reg.camera_to_world(320, 240, center_depth);
    assert_eq!(world[0].to_bits(), 0.0_f64.to_bits());
    assert_eq!(world[1].to_bits(), 0.0_f64.to_bits());

    Ok(())
}
