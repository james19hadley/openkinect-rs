//! Lifecycle, state-machine, buffer-conversion, projection, and options validation edge-case tests
//! for `openkinect`.

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};
use std::time::Duration;

use openkinect::{
    ColorCallback, ColorFormat, ColorPixels, DepthCallback, DepthComputeMode, DepthIntrinsics,
    DepthPixels, DepthSource, DepthSourceOptions, DiscoveredDevice, FrameDimensions,
    FrameTimestamp, IrPixels, MockColorBuffer, MockDepthBuffer, MockDepthSource, MockFrame,
    MockIrBuffer, OpenKinectError, SensorGeneration, SensorMetadata, UsbDriverBackend,
    discover_devices, host_monotonic_ns, open_default_source, open_source, open_source_by_index,
    open_source_by_serial,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn sample_intrinsics() -> DepthIntrinsics {
    DepthIntrinsics {
        fx: 365.0,
        fy: 365.0,
        cx: 255.5,
        cy: 211.5,
        k1: 0.09,
        k2: -0.27,
        k3: 0.09,
        p1: 0.0,
        p2: 0.0,
    }
}

#[test]
fn mock_source_full_lifecycle_state_machine() -> TestResult {
    let dims = FrameDimensions::new(4, 3);
    let mut mock = MockDepthSource::new(SensorGeneration::V2, "LIFE-V2", None, None);

    assert_eq!(mock.generation(), SensorGeneration::V2);
    assert!(!mock.is_streaming());
    assert_eq!(mock.queued_frames(), 0);

    // Metadata setters update exposed metadata cleanly.
    mock.set_depth_dimensions(dims);
    mock.set_color_dimensions(Some(dims));
    mock.set_depth_intrinsics(Some(sample_intrinsics()));
    assert_eq!(mock.metadata().depth_dimensions, dims);
    assert_eq!(mock.metadata().color_dimensions, Some(dims));
    assert_eq!(mock.metadata().depth_intrinsics, Some(sample_intrinsics()));

    // `stop()` before `start()` is a clean no-op.
    mock.stop()?;
    assert!(!mock.is_streaming());

    // `poll_events` before `start()` must return `InvalidState`.
    assert!(matches!(
        mock.poll_events(Some(Duration::ZERO)),
        Err(OpenKinectError::InvalidState(_))
    ));
    assert!(matches!(
        mock.poll_events(None),
        Err(OpenKinectError::InvalidState(_))
    ));

    // `start()` -> double `start()` fails with `InvalidState`.
    mock.start()?;
    assert!(mock.is_streaming());
    assert!(matches!(
        mock.start(),
        Err(OpenKinectError::InvalidState(_))
    ));

    // Empty queue `poll_events(Some(Duration::ZERO))` and `None` return `Ok(())` without callback.
    let count = Arc::new(Mutex::new(0_usize));
    let cb_count = Arc::clone(&count);
    mock.set_depth_callback(Box::new(move |_| {
        if let Ok(mut g) = cb_count.lock() {
            *g += 1;
        }
    }));
    mock.poll_events(Some(Duration::ZERO))?;
    mock.poll_events(None)?;
    assert_eq!(*count.lock().map_err(|_| "poisoned")?, 0);

    // Push 2 frames, consume 1, stop, double-stop, restart, and verify frame 2 is delivered.
    for seq in 0_u32..2 {
        mock.push_frame(MockFrame {
            depth_dimensions: dims,
            depth: MockDepthBuffer::F32(vec![1000.0 + f32::from(u16::try_from(seq)?); 12]),
            ir: Some(MockIrBuffer::F32(vec![50.0; 12])),
            color: None,
            timestamp: FrameTimestamp {
                device_ticks: u64::from(seq),
                monotonic_ns: Some(host_monotonic_ns()),
                sequence: Some(seq),
            },
        });
    }
    assert_eq!(mock.queued_frames(), 2);
    mock.poll_events(Some(Duration::ZERO))?;
    assert_eq!(mock.queued_frames(), 1);
    assert_eq!(*count.lock().map_err(|_| "poisoned")?, 1);

    // `start -> stop -> double stop -> poll error -> restart -> consume remaining`.
    mock.stop()?;
    assert!(!mock.is_streaming());
    mock.stop()?;
    assert!(matches!(
        mock.poll_events(Some(Duration::ZERO)),
        Err(OpenKinectError::InvalidState(_))
    ));

    mock.start()?;
    assert!(mock.is_streaming());
    mock.poll_events(Some(Duration::ZERO))?;
    assert_eq!(mock.queued_frames(), 0);
    assert_eq!(*count.lock().map_err(|_| "poisoned")?, 2);

    mock.stop()?;
    Ok(())
}

/// Minimal custom `DepthSource` to exercise the default `DepthSource::clear_*_callback` methods.
struct DummySource {
    meta: SensorMetadata,
    depth_cb: Option<DepthCallback>,
    color_cb: Option<ColorCallback>,
}

impl DepthSource for DummySource {
    fn generation(&self) -> SensorGeneration {
        self.meta.generation
    }

    fn metadata(&self) -> &SensorMetadata {
        &self.meta
    }

    fn is_streaming(&self) -> bool {
        false
    }

    fn start(&mut self) -> Result<(), OpenKinectError> {
        Ok(())
    }

    fn stop(&mut self) -> Result<(), OpenKinectError> {
        Ok(())
    }

    fn poll_events(&mut self, _timeout: Option<Duration>) -> Result<(), OpenKinectError> {
        Ok(())
    }

    fn set_depth_callback(&mut self, cb: DepthCallback) {
        self.depth_cb = Some(cb);
    }

    fn set_color_callback(&mut self, cb: ColorCallback) {
        self.color_cb = Some(cb);
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn mock_source_callback_replacement_clearing_and_color_formats() -> TestResult {
    let dims = FrameDimensions::new(2, 2);
    let mut mock = MockDepthSource::new(SensorGeneration::V2, "CB-SWAP", None, Some(dims));
    mock.set_depth_dimensions(dims);
    mock.start()?;

    let log = Arc::new(Mutex::new(Vec::<String>::new()));

    // Register initial callbacks ("d1", "c1").
    let l1 = Arc::clone(&log);
    mock.set_depth_callback(Box::new(move |f| {
        if let Ok(mut g) = l1.lock() {
            g.push(format!("d1:{}", f.timestamp.device_ticks));
        }
    }));
    let c1 = Arc::clone(&log);
    mock.set_color_callback(Box::new(move |f| {
        if let Ok(mut g) = c1.lock() {
            let tag = if f.pixels.as_bgrx32().is_some() {
                "bgrx"
            } else if f.pixels.as_rgba8().is_some() {
                "rgba"
            } else {
                "other"
            };
            g.push(format!("c1:{tag}"));
        }
    }));

    mock.push_frame(MockFrame {
        depth_dimensions: dims,
        depth: MockDepthBuffer::U16(vec![500; 4]),
        ir: Some(MockIrBuffer::U16(vec![10; 4])),
        color: Some((dims, MockColorBuffer::Bgrx32([1_u8, 2, 3, 0].repeat(4)))),
        timestamp: FrameTimestamp {
            device_ticks: 1,
            monotonic_ns: None,
            sequence: Some(1),
        },
    });
    mock.poll_events(Some(Duration::ZERO))?;

    // Replace both callbacks mid-stream ("d2", "c2") and push `MockColorBuffer::Rgba8`.
    let l2 = Arc::clone(&log);
    mock.set_depth_callback(Box::new(move |f| {
        if let Ok(mut g) = l2.lock() {
            g.push(format!("d2:{}", f.timestamp.device_ticks));
        }
    }));
    let c2 = Arc::clone(&log);
    mock.set_color_callback(Box::new(move |f| {
        if let Ok(mut g) = c2.lock() {
            let alpha0 = f.pixels.as_rgba8().and_then(|s| s.get(3).copied());
            g.push(format!("c2:rgba:{alpha0:?}"));
        }
    }));

    mock.push_frame(MockFrame {
        depth_dimensions: dims,
        depth: MockDepthBuffer::F32(vec![750.0; 4]),
        ir: None,
        color: Some((dims, MockColorBuffer::Rgba8([10_u8, 20, 30, 0].repeat(4)))),
        timestamp: FrameTimestamp {
            device_ticks: 2,
            monotonic_ns: None,
            sequence: Some(2),
        },
    });
    mock.poll_events(Some(Duration::ZERO))?;

    // Clear callbacks mid-stream -> frame 3 is consumed without invoking callbacks.
    mock.clear_depth_callback();
    mock.clear_color_callback();
    mock.push_frame(MockFrame {
        depth_dimensions: dims,
        depth: MockDepthBuffer::U16(vec![900; 4]),
        ir: None,
        color: Some((dims, MockColorBuffer::Rgb24([1_u8, 2, 3].repeat(4)))),
        timestamp: FrameTimestamp {
            device_ticks: 3,
            monotonic_ns: None,
            sequence: Some(3),
        },
    });
    mock.poll_events(Some(Duration::ZERO))?;
    assert_eq!(mock.queued_frames(), 0);

    let entries = log.lock().map_err(|_| "poisoned")?.clone();
    assert_eq!(
        entries,
        vec![
            "d1:1".to_owned(),
            "c1:bgrx".to_owned(),
            "d2:2".to_owned(),
            "c2:rgba:Some(0)".to_owned(),
        ]
    );

    // Unsupported variants in `push_frame_from_slices` return `UnsupportedBackend`.
    let depth_u16 = [500_u16; 4];
    assert!(matches!(
        mock.push_frame_from_slices(
            dims,
            DepthPixels::PackedU8(&[0; 8]),
            None,
            None,
            FrameTimestamp::default(),
        ),
        Err(OpenKinectError::UnsupportedBackend(_))
    ));
    assert!(matches!(
        mock.push_frame_from_slices(
            dims,
            DepthPixels::MillimetersU16(&depth_u16),
            Some(IrPixels::U8(&[1, 2, 3, 4])),
            None,
            FrameTimestamp::default(),
        ),
        Err(OpenKinectError::UnsupportedBackend(_))
    ));
    assert!(matches!(
        mock.push_frame_from_slices(
            dims,
            DepthPixels::MillimetersU16(&depth_u16),
            None,
            Some((dims, ColorPixels::Raw(&[1, 2, 3, 4]))),
            FrameTimestamp::default(),
        ),
        Err(OpenKinectError::UnsupportedBackend(_))
    ));

    // Valid `push_frame_from_slices` with `U16` depth + `U16` IR + `Rgb24` color.
    mock.push_frame_from_slices(
        dims,
        DepthPixels::MillimetersU16(&depth_u16),
        Some(IrPixels::U16(&[10, 20, 30, 40])),
        Some((dims, ColorPixels::Rgb24(&[9; 12]))),
        FrameTimestamp::default(),
    )?;
    mock.poll_events(Some(Duration::ZERO))?;
    mock.stop()?;

    // Exercise default trait `clear_depth_callback` and `clear_color_callback`.
    let mut dummy = DummySource {
        meta: mock.metadata().clone(),
        depth_cb: None,
        color_cb: None,
    };
    dummy.clear_depth_callback();
    dummy.clear_color_callback();
    assert!(dummy.depth_cb.is_some());
    assert!(dummy.color_cb.is_some());
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn pixel_conversions_extreme_values_and_mismatched_lengths() -> TestResult {
    // 1. DepthPixels: extreme u16 and f32 values + zero-copy accessors + error paths.
    let extreme_f32 = [
        0.0_f32,
        -0.0,
        -1.0,
        0.49,
        0.5,
        1.5,
        2.5,
        65_534.5,
        65_535.0,
        1.0e9,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let dp_f32 = DepthPixels::MillimetersF32(&extreme_f32);
    assert!(dp_f32.as_mm_u16().is_none());
    assert_eq!(
        dp_f32.as_mm_f32().map(<[f32]>::len),
        Some(extreme_f32.len())
    );
    assert!(dp_f32.as_packed_u8().is_none());
    assert!(!dp_f32.is_empty());

    let mut dst_u16 = vec![0_u16; extreme_f32.len()];
    dp_f32.write_mm_u16_into(&mut dst_u16)?;
    assert_eq!(
        dst_u16,
        vec![0, 0, 0, 0, 1, 2, 3, 65_535, 65_535, 65_535, 0, 0, 0]
    );
    assert!(matches!(
        dp_f32.write_mm_u16_into(&mut dst_u16[..4]),
        Err(OpenKinectError::InvalidBufferLength { .. })
    ));

    let extreme_u16 = [0_u16, 1, 500, 4500, u16::MAX];
    let dp_u16 = DepthPixels::MillimetersU16(&extreme_u16);
    assert!(dp_u16.as_mm_f32().is_none());
    assert!(dp_u16.as_packed_u8().is_none());
    let mut dst_f32 = vec![0.0_f32; extreme_u16.len()];
    dp_u16.write_mm_f32_into(&mut dst_f32)?;
    assert_eq!(dst_f32, vec![0.0, 1.0, 500.0, 4500.0, 65_535.0]);
    assert!(matches!(
        dp_u16.write_mm_f32_into(&mut dst_f32[..2]),
        Err(OpenKinectError::InvalidBufferLength { .. })
    ));

    let dp_packed = DepthPixels::PackedU8(&[1, 2, 3]);
    assert_eq!(dp_packed.as_packed_u8(), Some([1_u8, 2, 3].as_slice()));
    assert!(dp_packed.as_mm_u16().is_none());
    assert!(dp_packed.as_mm_f32().is_none());
    assert!(matches!(
        dp_packed.write_mm_u16_into(&mut dst_u16[..3]),
        Err(OpenKinectError::UnsupportedBackend(_))
    ));
    assert!(matches!(
        dp_packed.write_mm_f32_into(&mut dst_f32[..3]),
        Err(OpenKinectError::UnsupportedBackend(_))
    ));
    assert!(DepthPixels::MillimetersU16(&[]).is_empty());

    // 2. IrPixels: U16, F32, U8 conversions + mismatched lengths.
    let ir_u8 = IrPixels::U8(&[0, 127, 255]);
    assert_eq!(ir_u8.as_u8(), Some([0_u8, 127, 255].as_slice()));
    assert!(ir_u8.as_u16().is_none());
    assert!(ir_u8.as_f32().is_none());
    assert!(!ir_u8.is_empty());
    let mut ir_f32_out = [0.0_f32; 3];
    let mut ir_u16_out = [0_u16; 3];
    ir_u8.write_f32_into(&mut ir_f32_out)?;
    ir_u8.write_u16_into(&mut ir_u16_out)?;
    assert_eq!(
        ir_f32_out.map(f32::to_bits),
        [0.0_f32, 127.0, 255.0].map(f32::to_bits)
    );
    assert_eq!(ir_u16_out, [0, 127, 255]);
    assert!(matches!(
        ir_u8.write_f32_into(&mut ir_f32_out[..2]),
        Err(OpenKinectError::InvalidBufferLength { .. })
    ));
    assert!(matches!(
        ir_u8.write_u16_into(&mut ir_u16_out[..2]),
        Err(OpenKinectError::InvalidBufferLength { .. })
    ));

    let ir_f32_weird = IrPixels::F32(&[f32::NAN, -5.0, f32::INFINITY, 123.6, 70_000.0]);
    let mut ir_u16_5 = [0_u16; 5];
    ir_f32_weird.write_u16_into(&mut ir_u16_5)?;
    assert_eq!(ir_u16_5, [0, 0, 0, 124, 65_535]);
    assert!(IrPixels::U16(&[]).is_empty());

    // 3. ColorPixels: Rgb24, Bgrx32, Rgba8, Raw across SIMD + tail pixel counts + errors.
    let rgba_5: Vec<u8> = (0_u8..20).collect(); // 5 pixels (hits 4-px block + 1-px tail)
    let mut rgb_out = vec![0_u8; 15];
    let mut rgba_out = vec![0_u8; 20];
    ColorPixels::Rgba8(&rgba_5).write_rgb_into(&mut rgb_out)?;
    assert_eq!(
        rgb_out,
        vec![0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18]
    );
    ColorPixels::Rgba8(&rgba_5).write_rgba_into(&mut rgba_out)?;
    assert_eq!(rgba_out, rgba_5);

    ColorPixels::Rgb24(&rgb_out).write_rgba_into(&mut rgba_out)?;
    assert_eq!(rgba_out[0..4], [0, 1, 2, 255]);
    assert_eq!(rgba_out[16..20], [16, 17, 18, 255]);

    let bgrx_5: Vec<u8> = rgb_out
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|px| [px[2], px[1], px[0], 0])
        .collect();
    let mut rgb_from_bgrx = vec![0_u8; 15];
    ColorPixels::Bgrx32(&bgrx_5).write_rgb_into(&mut rgb_from_bgrx)?;
    assert_eq!(rgb_from_bgrx, rgb_out);
    ColorPixels::Bgrx32(&bgrx_5).write_rgba_into(&mut rgba_out)?;
    assert_eq!(rgba_out[0..4], [0, 1, 2, 255]);

    // Non-multiple-of-stride source & mismatched dst lengths return `InvalidBufferLength`.
    assert!(matches!(
        ColorPixels::Rgb24(&[1, 2, 3, 4, 5]).write_rgba_into(&mut [0; 8]),
        Err(OpenKinectError::InvalidBufferLength { .. })
    ));
    assert!(matches!(
        ColorPixels::Bgrx32(&[1, 2, 3, 4, 5, 6]).write_rgb_into(&mut [0; 6]),
        Err(OpenKinectError::InvalidBufferLength { .. })
    ));
    assert!(matches!(
        ColorPixels::Rgba8(&rgba_5).write_rgb_into(&mut [0; 3]),
        Err(OpenKinectError::InvalidBufferLength { .. })
    ));
    let raw = ColorPixels::Raw(&[1, 2, 3]);
    assert_eq!(raw.as_raw(), Some([1_u8, 2, 3].as_slice()));
    assert_eq!(raw.pixel_count(), 3);
    assert!(matches!(
        raw.write_rgba_into(&mut [0; 12]),
        Err(OpenKinectError::UnsupportedBackend(_))
    ));
    assert!(matches!(
        raw.write_rgb_into(&mut [0; 9]),
        Err(OpenKinectError::UnsupportedBackend(_))
    ));
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn xyz_projection_intrinsics_options_and_usb_backend_validation() -> TestResult {
    // SensorGeneration helpers.
    assert_eq!(SensorGeneration::V1.as_str(), "kinectv1");
    assert_eq!(SensorGeneration::V2.as_str(), "kinectv2");
    assert_eq!(format!("{}", SensorGeneration::V1), "kinectv1");
    assert_eq!(format!("{}", SensorGeneration::V2), "kinectv2");
    assert_eq!(
        SensorGeneration::V1.default_depth_dimensions(),
        FrameDimensions::new(640, 480)
    );
    assert_eq!(
        SensorGeneration::V2.default_depth_dimensions(),
        FrameDimensions::new(512, 424)
    );
    assert_eq!(
        SensorGeneration::V1.default_color_dimensions(),
        FrameDimensions::new(640, 480)
    );
    assert_eq!(
        SensorGeneration::V2.default_color_dimensions(),
        FrameDimensions::new(1920, 1080)
    );

    // `DepthIntrinsics` validation & extreme depth projection (u16 & f32, width >= 10 for SIMD + tail).
    let intr = sample_intrinsics();
    intr.validate()?;
    assert!(matches!(
        DepthIntrinsics {
            fx: f32::NAN,
            ..intr
        }
        .validate(),
        Err(OpenKinectError::InvalidIntrinsics { .. })
    ));
    assert!(matches!(
        DepthIntrinsics {
            k1: f32::INFINITY,
            ..intr
        }
        .validate(),
        Err(OpenKinectError::InvalidIntrinsics { .. })
    ));
    assert!(matches!(
        DepthIntrinsics { fx: 0.0, ..intr }.validate(),
        Err(OpenKinectError::InvalidIntrinsics { .. })
    ));
    assert!(matches!(
        DepthIntrinsics { fy: -1.0, ..intr }.validate(),
        Err(OpenKinectError::InvalidIntrinsics { .. })
    ));

    let zero_bits = [0.0_f32; 3].map(f32::to_bits);
    assert_eq!(
        intr.project_pixel_to_3d(10.0, 20.0, 0.0).map(f32::to_bits),
        zero_bits
    );
    assert_eq!(
        intr.project_pixel_to_3d(10.0, 20.0, -5.0).map(f32::to_bits),
        zero_bits
    );
    assert_eq!(
        intr.project_pixel_to_3d(10.0, 20.0, f32::NAN)
            .map(f32::to_bits),
        zero_bits
    );
    assert_eq!(
        intr.project_pixel_to_3d(10.0, 20.0, f32::INFINITY)
            .map(f32::to_bits),
        zero_bits
    );

    let dims = FrameDimensions::new(10, 2);
    let u16_depth = [
        0_u16,
        1,
        500,
        1000,
        2000,
        4500,
        10_000,
        u16::MAX,
        0,
        750,
        1200,
        0,
        u16::MAX,
        500,
        0,
        1000,
        2500,
        3000,
        0,
        900,
    ];
    let f32_depth = [
        0.0_f32,
        -0.0,
        -1.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1000.0,
        2500.0,
        65_535.0,
        500.0,
        1.0,
        0.0,
        f32::NAN,
        -100.0,
        f32::INFINITY,
        1500.0,
        2000.0,
        3500.0,
        4500.0,
        10_000.0,
    ];
    let mut xyz_u16 = vec![0.0_f32; 60];
    let mut xyz_f32 = vec![0.0_f32; 60];
    intr.project_depth_to_xyz_into(dims, DepthPixels::MillimetersU16(&u16_depth), &mut xyz_u16)?;
    intr.project_depth_to_xyz_into(dims, DepthPixels::MillimetersF32(&f32_depth), &mut xyz_f32)?;
    assert!(xyz_u16.iter().all(|v| v.is_finite()));
    assert!(xyz_f32.iter().all(|v| v.is_finite()));
    // Invalid f32 samples (indices 0..=5) must map to [0, 0, 0].
    for idx in 0..6 {
        assert_eq!(&xyz_f32[idx * 3..idx * 3 + 3], &[0.0, 0.0, 0.0]);
    }
    // Index 7 (u16::MAX = 65535) has Z == 65535.0.
    assert!((xyz_u16[7 * 3 + 2] - 65_535.0).abs() < 1e-3);

    // Projection error paths: overflow dims, width > 2^24, mismatched buffers, PackedU8.
    assert!(matches!(
        intr.project_depth_to_xyz_into(
            FrameDimensions::new(usize::MAX, 2),
            DepthPixels::MillimetersU16(&u16_depth),
            &mut xyz_u16,
        ),
        Err(OpenKinectError::InvalidOption(_))
    ));
    assert!(matches!(
        intr.project_depth_to_xyz_into(
            FrameDimensions::new((1 << 24) + 1, 1),
            DepthPixels::MillimetersU16(&u16_depth),
            &mut xyz_u16,
        ),
        Err(OpenKinectError::InvalidOption(_))
    ));
    assert!(matches!(
        intr.project_depth_to_xyz_into(
            dims,
            DepthPixels::MillimetersU16(&u16_depth[..4]),
            &mut xyz_u16,
        ),
        Err(OpenKinectError::InvalidBufferLength { .. })
    ));
    assert!(matches!(
        intr.project_depth_to_xyz_into(
            dims,
            DepthPixels::MillimetersF32(&f32_depth),
            &mut xyz_f32[..9],
        ),
        Err(OpenKinectError::InvalidBufferLength { .. })
    ));
    assert!(matches!(
        intr.project_depth_to_xyz_into(dims, DepthPixels::PackedU8(&[0; 20]), &mut xyz_u16),
        Err(OpenKinectError::UnsupportedBackend(_))
    ));

    #[cfg(feature = "v1")]
    {
        let good_zpi = openkinect::freenect::ZeroPlaneInfo {
            dcmos_emitter_dist: 7.5,
            dcmos_rcmos_dist: 2.4,
            reference_distance: 120.0,
            reference_pixel_size: 0.1042,
        };
        assert!(DepthIntrinsics::from_v1_zero_plane(&good_zpi).is_ok());
        let bad_zpi = openkinect::freenect::ZeroPlaneInfo {
            reference_pixel_size: 0.0,
            ..good_zpi
        };
        assert!(matches!(
            DepthIntrinsics::from_v1_zero_plane(&bad_zpi),
            Err(OpenKinectError::InvalidIntrinsics { .. })
        ));
    }

    #[cfg(feature = "v2")]
    {
        let good_ir = openkinect::freenect2::IrCameraParams {
            fx: 365.0,
            fy: 365.0,
            cx: 255.5,
            cy: 211.5,
            ..Default::default()
        };
        assert!(DepthIntrinsics::from_v2_ir(&good_ir).is_ok());
        let bad_ir = openkinect::freenect2::IrCameraParams {
            fx: f32::NAN,
            ..good_ir
        };
        assert!(matches!(
            DepthIntrinsics::from_v2_ir(&bad_ir),
            Err(OpenKinectError::InvalidIntrinsics { .. })
        ));
    }

    // `DepthSourceOptions::validate` edge cases.
    let base = DepthSourceOptions::default();
    base.validate()?;
    let rgba_opts = DepthSourceOptions {
        v2_color_format: ColorFormat::Rgba8,
        depth_compute: DepthComputeMode::Auto,
        ..base
    };
    rgba_opts.validate()?;

    for bad_opts in [
        DepthSourceOptions {
            min_depth_mm: f32::NAN,
            ..base
        },
        DepthSourceOptions {
            min_depth_mm: f32::INFINITY,
            ..base
        },
        DepthSourceOptions {
            min_depth_mm: 0.0,
            ..base
        },
        DepthSourceOptions {
            min_depth_mm: -10.0,
            ..base
        },
        DepthSourceOptions {
            max_depth_mm: f32::NAN,
            ..base
        },
        DepthSourceOptions {
            max_depth_mm: f32::INFINITY,
            ..base
        },
        DepthSourceOptions {
            max_depth_mm: 0.0,
            ..base
        },
        DepthSourceOptions {
            max_depth_mm: -5.0,
            ..base
        },
        DepthSourceOptions {
            min_depth_mm: 2000.0,
            max_depth_mm: 2000.0,
            ..base
        },
        DepthSourceOptions {
            min_depth_mm: 3000.0,
            max_depth_mm: 1000.0,
            ..base
        },
        DepthSourceOptions {
            enable_color: false,
            v2_register_color_to_depth: true,
            ..base
        },
    ] {
        assert!(matches!(
            bad_opts.validate(),
            Err(OpenKinectError::InvalidOption(_))
        ));
    }

    // `UsbDriverBackend::validate_available` matches compile-time features.
    assert_eq!(
        UsbDriverBackend::Default.validate_available().is_ok(),
        cfg!(any(feature = "rusb", feature = "nusb"))
    );
    assert_eq!(
        UsbDriverBackend::Rusb.validate_available().is_ok(),
        cfg!(feature = "rusb")
    );
    assert_eq!(
        UsbDriverBackend::Nusb.validate_available().is_ok(),
        cfg!(feature = "nusb")
    );

    // Top-level open/discover helpers reject invalid options cleanly and never panic without hardware.
    let invalid_opt = DepthSourceOptions {
        min_depth_mm: -1.0,
        ..base
    };
    let res_by_idx = open_source_by_index(SensorGeneration::V2, 999, invalid_opt);
    assert!(res_by_idx.is_err());
    let res_by_ser = open_source_by_serial(SensorGeneration::V1, "NONEXISTENT", invalid_opt);
    assert!(res_by_ser.is_err());
    let res_default = open_default_source(invalid_opt);
    assert!(res_default.is_err());

    // Empty-serial `DiscoveredDevice` exercises the `open_source` -> `open_source_by_index` fallback.
    let fake_dev = DiscoveredDevice {
        generation: SensorGeneration::V1,
        index: 999,
        serial: String::new(),
        vendor_id: None,
        product_id: None,
    };
    assert!(open_source(&fake_dev, base).is_err());
    let _ = discover_devices(UsbDriverBackend::Default);
    let _ = open_source_by_index(SensorGeneration::V2, 999, base);
    let _ = open_default_source(base);
    Ok(())
}
