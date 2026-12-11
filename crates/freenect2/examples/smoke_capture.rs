//! Smoke capture example for a live Kinect v2 connected over USB 3.0.
//!
//! Opens the first Kinect v2 device, reads calibration tables, captures 30 depth + RGB frames,
//! runs [`freenect2::Registration::apply`], and prints FPS, packet-loss stats, and min/max depth.
//!
//! Run with: `cargo run -p freenect2 --example smoke_capture`

#[cfg(not(any(feature = "rusb", feature = "nusb")))]
use freenect2::{Freenect2Error, UsbError};

#[cfg(not(any(feature = "rusb", feature = "nusb")))]
fn main() -> Result<(), Freenect2Error> {
    Err(Freenect2Error::Usb(UsbError::NotSupported))
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
mod live {
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::{Duration, Instant};

    use freenect2::{
        COLOR_FRAME_BYTES, DEPTH_PIXELS, DepthProcessorConfig, Freenect2Context, Freenect2Error,
        REGISTERED_FRAME_BYTES, Registration, UsbBackend,
    };

    const DEFAULT_TARGET_FRAMES: usize = 30;
    const CAPTURE_TIMEOUT: Duration = Duration::from_secs(20);

    fn parse_target_frames() -> usize {
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            if arg == "--frames"
                && let Some(val) = args.next()
                && let Ok(parsed) = val.parse::<usize>()
                && parsed > 0
            {
                return parsed;
            }
        }
        DEFAULT_TARGET_FRAMES
    }

    struct SharedFrames {
        depth_count: usize,
        rgb_count: usize,
        depth_buf: Vec<f32>,
        rgb_buf: Vec<u8>,
    }

    impl SharedFrames {
        fn new() -> Self {
            Self {
                depth_count: 0,
                rgb_count: 0,
                depth_buf: vec![0.0_f32; DEPTH_PIXELS],
                rgb_buf: vec![0_u8; COLOR_FRAME_BYTES],
            }
        }
    }

    struct CaptureSummary {
        depth_frames: usize,
        rgb_frames: usize,
        registered_pairs: usize,
        elapsed: Duration,
        min_depth_mm: f32,
        max_depth_mm: f32,
    }

    fn wait_for_pair(
        shared: &(Mutex<SharedFrames>, Condvar),
        seen_depth: usize,
        seen_rgb: usize,
        local_depth: &mut [f32],
        local_rgb: &mut [u8],
    ) -> (usize, usize, bool) {
        let Ok(guard) = shared.0.lock() else {
            return (seen_depth, seen_rgb, false);
        };
        let guard = if guard.depth_count == seen_depth && guard.rgb_count == seen_rgb {
            shared
                .1
                .wait_timeout(guard, Duration::from_millis(100))
                .map_or_else(|e| e.into_inner().0, |(g, _)| g)
        } else {
            guard
        };
        let new_pair = guard.depth_count > 0
            && guard.rgb_count > 0
            && (guard.depth_count != seen_depth || guard.rgb_count != seen_rgb);
        if new_pair {
            local_depth.copy_from_slice(&guard.depth_buf);
            local_rgb.copy_from_slice(&guard.rgb_buf);
        }
        (guard.depth_count, guard.rgb_count, new_pair)
    }

    fn capture_and_register(
        dev: &mut freenect2::Freenect2Device,
        shared: &(Mutex<SharedFrames>, Condvar),
        registration: &mut Registration,
        target_frames: usize,
    ) -> Result<CaptureSummary, Freenect2Error> {
        let mut local_depth = vec![0.0_f32; DEPTH_PIXELS];
        let mut local_rgb = vec![0_u8; COLOR_FRAME_BYTES];
        let mut undistorted = vec![0.0_f32; DEPTH_PIXELS];
        let mut registered_bgrx = vec![0_u8; REGISTERED_FRAME_BYTES];

        let mut seen_depth = 0_usize;
        let mut seen_rgb = 0_usize;
        let mut registered_pairs = 0_usize;
        let mut min_depth_mm = f32::INFINITY;
        let mut max_depth_mm = 0.0_f32;

        let start = Instant::now();
        loop {
            if dev.is_device_disconnected() {
                let _ = dev.stop();
                return Err(Freenect2Error::DeviceDisconnected);
            }

            let (depth_now, rgb_now, have_new_pair) = wait_for_pair(
                shared,
                seen_depth,
                seen_rgb,
                &mut local_depth,
                &mut local_rgb,
            );
            seen_depth = depth_now;
            seen_rgb = rgb_now;

            if have_new_pair {
                registration.apply(
                    &local_rgb,
                    &local_depth,
                    &mut undistorted,
                    &mut registered_bgrx,
                    true,
                    None,
                    None,
                )?;
                registered_pairs += 1;
                for &d in &undistorted {
                    if d.is_finite() && d > 0.0 {
                        min_depth_mm = min_depth_mm.min(d);
                        max_depth_mm = max_depth_mm.max(d);
                    }
                }
            }

            if depth_now >= target_frames && rgb_now >= target_frames {
                break;
            }
            if start.elapsed() >= CAPTURE_TIMEOUT {
                println!(
                    "Capture timed out after {:.1}s",
                    start.elapsed().as_secs_f64()
                );
                break;
            }
        }

        Ok(CaptureSummary {
            depth_frames: seen_depth,
            rgb_frames: seen_rgb,
            registered_pairs,
            elapsed: start.elapsed(),
            min_depth_mm,
            max_depth_mm,
        })
    }

    fn print_summary(summary: &CaptureSummary, stats: &freenect2::StreamStats) {
        let elapsed = summary.elapsed.as_secs_f64().max(1e-6);
        #[allow(clippy::cast_precision_loss)]
        let depth_fps = (summary.depth_frames as f64) / elapsed;
        #[allow(clippy::cast_precision_loss)]
        let rgb_fps = (summary.rgb_frames as f64) / elapsed;

        println!(
            "Captured depth={} ({depth_fps:.2} fps), rgb={} ({rgb_fps:.2} fps), registered_pairs={} in {elapsed:.2}s",
            summary.depth_frames, summary.rgb_frames, summary.registered_pairs
        );
        println!(
            "Depth stats: completed={}, skipped_busy={}, lost_seq_gaps={}, incomplete_dropped={}, overflow={}, len_mismatch={}, invalid_sub={}, proc_errors={}",
            stats.depth.completed_frames,
            stats.depth.skipped_not_ready,
            stats.depth.lost_packets,
            stats.depth.incomplete_frames_dropped,
            stats.depth.overflow_subpackets,
            stats.depth.length_mismatch_subpackets,
            stats.depth.invalid_subsequences,
            stats.depth_process_errors
        );
        println!(
            "RGB stats: completed={}, skipped_busy={}, lost_seq_gaps={}, overflow={}, hdr_mismatch={}, filler_err={}, missing_eoi={}, jpeg_errors={}",
            stats.rgb.completed_frames,
            stats.rgb.skipped_not_ready,
            stats.rgb.lost_packets,
            stats.rgb.overflow_resets,
            stats.rgb.header_mismatch_resets,
            stats.rgb.filler_error_resets,
            stats.rgb.missing_eoi_resets,
            stats.rgb_decode_errors
        );
        if summary.min_depth_mm <= summary.max_depth_mm {
            println!(
                "Valid undistorted depth range: {:.1}..={:.1} mm",
                summary.min_depth_mm, summary.max_depth_mm
            );
        } else {
            println!("No valid positive depth pixels observed");
        }
    }

    pub(super) fn run() -> Result<(), Freenect2Error> {
        let use_wgpu = std::env::args().any(|arg| arg == "--wgpu");
        let use_kde = std::env::args().any(|arg| arg == "--kde");
        let use_nusb = std::env::args().any(|arg| arg == "--nusb");
        let backend = if use_nusb {
            #[cfg(feature = "nusb")]
            {
                UsbBackend::Nusb
            }
            #[cfg(not(feature = "nusb"))]
            {
                return Err(Freenect2Error::Usb(freenect2::UsbError::NotSupported));
            }
        } else {
            UsbBackend::default()
        };
        let ctx = Freenect2Context::with_backend(backend)?;
        let devices = ctx.enumerate_devices()?;
        println!("Found {} Kinect v2 device(s)", devices.len());
        for (idx, info) in devices.iter().enumerate() {
            println!(
                "  [{idx}] @{}:{} VID=0x{:04x} PID=0x{:04x} serial={}",
                info.bus_number, info.device_address, info.vendor_id, info.product_id, info.serial
            );
        }
        if devices.is_empty() {
            return Err(Freenect2Error::DeviceNotFound(
                "connect a Kinect v2 over USB 3.0 before running smoke_capture".into(),
            ));
        }

        let mut dev = ctx.open_default_device()?;
        let mut depth_cfg = DepthProcessorConfig::default();
        if use_wgpu {
            #[cfg(feature = "wgpu")]
            {
                dev.set_depth_backend(freenect2::DepthProcessorBackend::Wgpu(
                    freenect2::WgpuBackendOptions::default(),
                ))?;
                println!("Enabled wgpu GPU ToF depth backend");
            }
            #[cfg(not(feature = "wgpu"))]
            {
                return Err(Freenect2Error::GpuAdapterUnavailable(
                    "rebuild with `--features wgpu` to use `--wgpu`".into(),
                ));
            }
        } else if use_kde {
            dev.set_depth_backend(freenect2::DepthProcessorBackend::Kde)?;
            depth_cfg.max_depth = 8.5;
            println!("Enabled KDE extended-range (>4.5 m) ToF depth backend");
        }
        dev.set_depth_configuration(depth_cfg);

        let shared = Arc::new((Mutex::new(SharedFrames::new()), Condvar::new()));

        let d_shared = Arc::clone(&shared);
        dev.set_depth_callback(move |frame| {
            if let Ok(mut guard) = d_shared.0.lock() {
                if frame.depth.len() == DEPTH_PIXELS {
                    guard.depth_buf.copy_from_slice(frame.depth);
                }
                guard.depth_count += 1;
                d_shared.1.notify_all();
            }
        });

        let c_shared = Arc::clone(&shared);
        dev.set_color_callback(move |frame| {
            if let Ok(mut guard) = c_shared.0.lock() {
                if frame.bgrx.len() == COLOR_FRAME_BYTES {
                    guard.rgb_buf.copy_from_slice(frame.bgrx);
                }
                guard.rgb_count += 1;
                c_shared.1.notify_all();
            }
        });

        dev.start()?;
        println!(
            "Opened Kinect v2 serial={} firmware={}",
            dev.serial_number(),
            dev.firmware_version()
        );

        let ir_params = dev
            .ir_camera_params()
            .ok_or(Freenect2Error::InvalidIrCameraParams {
                reason: "IR camera calibration missing after start",
            })?;
        let color_params =
            dev.color_camera_params()
                .ok_or(Freenect2Error::InvalidColorCameraParams {
                    reason: "color camera calibration missing after start",
                })?;
        let mut registration = Registration::new(ir_params, color_params)?;

        let target_frames = parse_target_frames();
        let summary = capture_and_register(&mut dev, &shared, &mut registration, target_frames)?;
        dev.stop()?;
        let stats = dev.stats();
        dev.close()?;

        print_summary(&summary, &stats);
        Ok(())
    }
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
fn main() -> Result<(), freenect2::Freenect2Error> {
    live::run()
}
