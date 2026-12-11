use std::sync::{Arc, Mutex};
use std::time::Duration;

use openkinect::{
    DepthComputeMode, DepthIntrinsics, DepthSource, DepthSourceOptions, FrameDimensions,
    FrameTimestamp, MockColorBuffer, MockDepthBuffer, MockDepthSource, MockFrame, MockIrBuffer,
    OpenKinectError, SensorGeneration, UsbDriverBackend, discover_devices, host_monotonic_ns,
    open_default_source, open_source_by_index, open_source_by_serial,
};
#[cfg(any(feature = "rusb", feature = "nusb"))]
use openkinect::{DiscoveredDevice, open_source};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn verify_polymorphic_replay(mut src: Box<dyn DepthSource>, frame_count: usize) -> TestResult {
    struct ReplayScratch {
        depth_f32: Vec<f32>,
        xyz: Vec<f32>,
        rgba: Vec<u8>,
        depth_count: usize,
        color_count: usize,
        valid_samples: usize,
    }

    let expected_dims = src.metadata().depth_dimensions;
    let pixel_count = expected_dims.pixel_count().ok_or("overflow")?;
    let intr = src.metadata().depth_intrinsics;

    let scratch = Arc::new(Mutex::new(ReplayScratch {
        depth_f32: vec![0.0_f32; pixel_count],
        xyz: vec![0.0_f32; pixel_count * 3],
        rgba: vec![0_u8; pixel_count * 4],
        depth_count: 0,
        color_count: 0,
        valid_samples: 0,
    }));

    let (d_ptr, xyz_ptr, rgba_ptr) = {
        let s = scratch.lock().map_err(|_| "poisoned")?;
        (s.depth_f32.as_ptr(), s.xyz.as_ptr(), s.rgba.as_ptr())
    };

    let d_scratch = Arc::clone(&scratch);
    src.set_depth_callback(Box::new(move |frame| {
        assert_eq!(frame.dimensions, expected_dims);
        assert!(frame.timestamp.monotonic_ns.is_some());
        if let Ok(mut st) = d_scratch.lock() {
            assert!(frame.pixels.write_mm_f32_into(&mut st.depth_f32).is_ok());
            if let Some(i) = intr {
                assert!(
                    i.project_depth_to_xyz_into(frame.dimensions, frame.pixels, &mut st.xyz)
                        .is_ok()
                );
                st.valid_samples += st
                    .xyz
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .filter(|p| p[2] > 0.0)
                    .count();
            }
            st.depth_count += 1;
        }
    }));

    let c_scratch = Arc::clone(&scratch);
    src.set_color_callback(Box::new(move |frame| {
        if let Ok(mut st) = c_scratch.lock() {
            assert!(frame.pixels.write_rgba_into(&mut st.rgba).is_ok());
            let (rgba_px, _) = st.rgba.as_chunks::<4>();
            assert!(rgba_px.iter().all(|px| px[3] == 0xFF));
            st.color_count += 1;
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

    let st = scratch.lock().map_err(|_| "poisoned")?;
    assert_eq!(st.depth_count, frame_count);
    assert_eq!(st.color_count, frame_count);
    assert_eq!(st.depth_f32.as_ptr(), d_ptr);
    assert_eq!(st.xyz.as_ptr(), xyz_ptr);
    assert_eq!(st.rgba.as_ptr(), rgba_ptr);
    if intr.is_some() {
        assert!(st.valid_samples > 0);
    }
    Ok(())
}

#[test]
fn dyn_depth_source_replays_synthetic_v1_and_v2_frames_zero_alloc() -> TestResult {
    let dims = FrameDimensions::new(16, 12);
    let px = dims.pixel_count().ok_or("overflow")?;
    let v1_intr = DepthIntrinsics {
        fx: 580.0,
        fy: 580.0,
        cx: 8.0,
        cy: 6.0,
        k1: 0.0,
        k2: 0.0,
        k3: 0.0,
        p1: 0.0,
        p2: 0.0,
    };
    let v2_intr = DepthIntrinsics {
        fx: 365.729_3,
        fy: 365.729_3,
        cx: 8.0,
        cy: 6.0,
        k1: 0.086_768_14,
        k2: -0.267_656_4,
        k3: 0.101_132_5,
        p1: 0.0,
        p2: 0.0,
    };

    let mut v1_mock =
        MockDepthSource::new(SensorGeneration::V1, "SYNTH-V1", Some(v1_intr), Some(dims));
    v1_mock.set_depth_dimensions(dims);

    let mut v2_mock =
        MockDepthSource::new(SensorGeneration::V2, "SYNTH-V2", Some(v2_intr), Some(dims));
    v2_mock.set_depth_dimensions(dims);

    for seq in 0..4_u32 {
        let ts_ns = host_monotonic_ns();
        v1_mock.push_frame(MockFrame {
            depth_dimensions: dims,
            depth: MockDepthBuffer::U16(vec![900 + u16::try_from(seq)?; px]),
            ir: None,
            color: Some((dims, MockColorBuffer::Rgb24(vec![128_u8; px * 3]))),
            timestamp: FrameTimestamp {
                device_ticks: u64::from(seq * 33),
                monotonic_ns: Some(ts_ns),
                sequence: Some(seq),
            },
        });
        v2_mock.push_frame(MockFrame {
            depth_dimensions: dims,
            depth: MockDepthBuffer::F32(vec![1100.0 + f32::from(u16::try_from(seq)?); px]),
            ir: Some(MockIrBuffer::F32(vec![500.0; px])),
            color: Some((dims, MockColorBuffer::Bgrx32(vec![64_u8; px * 4]))),
            timestamp: FrameTimestamp {
                device_ticks: u64::from(seq * 33),
                monotonic_ns: Some(ts_ns),
                sequence: Some(seq),
            },
        });
    }

    let sources: Vec<Box<dyn DepthSource>> = vec![Box::new(v1_mock), Box::new(v2_mock)];
    for src in sources {
        verify_polymorphic_replay(src, 4)?;
    }
    Ok(())
}

#[cfg(feature = "v1")]
#[test]
fn v1_intrinsics_conversion_and_validation() -> TestResult {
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
fn v2_intrinsics_conversion_and_validation() -> TestResult {
    let ir = freenect2::IrCameraParams {
        fx: 365.729_3,
        fy: 365.729_3,
        cx: 257.603_8,
        cy: 206.867,
        k1: 0.086_768_14,
        k2: -0.267_656_4,
        k3: 0.101_132_5,
        p1: 0.0,
        p2: 0.0,
    };
    let intr = DepthIntrinsics::from_v2_ir(&ir)?;
    assert_eq!(intr.fx.to_bits(), ir.fx.to_bits());
    assert_eq!(intr.k3.to_bits(), ir.k3.to_bits());

    let bad = freenect2::IrCameraParams { fx: 0.0, ..ir };
    assert!(matches!(
        DepthIntrinsics::from_v2_ir(&bad),
        Err(OpenKinectError::InvalidIntrinsics { .. })
    ));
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
