//! Smoke test example for a live Kinect v1 connected over USB.
//!
//! Run with: `cargo run -p freenect --example smoke_v1`

#[cfg(any(feature = "rusb", feature = "nusb"))]
use std::sync::Arc;
#[cfg(any(feature = "rusb", feature = "nusb"))]
use std::sync::atomic::{AtomicU16, AtomicU32, AtomicUsize, Ordering};
#[cfg(any(feature = "rusb", feature = "nusb"))]
use std::time::{Duration, Instant};

#[cfg(any(feature = "rusb", feature = "nusb"))]
use freenect::{
    DEPTH_MM_MAX_VALUE, DEPTH_MM_NO_VALUE, DepthFormat, DeviceFlags, FreenectContext,
    FreenectError, LedOption, Resolution, UsbBackend, VideoFormat, find_depth_mode,
    find_video_mode,
};
#[cfg(not(any(feature = "rusb", feature = "nusb")))]
use freenect::{FreenectError, UsbError};

#[cfg(not(any(feature = "rusb", feature = "nusb")))]
fn main() -> Result<(), FreenectError> {
    Err(FreenectError::Usb(UsbError::NotSupported))
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
#[allow(clippy::unnecessary_wraps)]
fn select_backend_from_args() -> Result<UsbBackend, FreenectError> {
    if std::env::args().any(|arg| arg == "--nusb") {
        #[cfg(feature = "nusb")]
        {
            Ok(UsbBackend::Nusb)
        }
        #[cfg(not(feature = "nusb"))]
        {
            Err(FreenectError::Usb(freenect::UsbError::NotSupported))
        }
    } else {
        Ok(UsbBackend::default())
    }
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
fn main() -> Result<(), FreenectError> {
    let mut ctx = FreenectContext::with_backend(select_backend_from_args()?)?;
    ctx.select_subdevices(DeviceFlags::CAMERA | DeviceFlags::MOTOR);

    let count = ctx.num_devices()?;
    println!("Found {count} Kinect v1 device(s)");
    if count == 0 {
        return Err(FreenectError::DeviceNotFound(
            "connect a Kinect v1 over USB before running smoke_v1".into(),
        ));
    }

    let mut dev = ctx.open_device(0)?;
    dev.set_led(LedOption::BlinkGreen)?;
    std::thread::sleep(Duration::from_millis(200));
    dev.set_led(LedOption::Red)?;
    std::thread::sleep(Duration::from_millis(200));
    dev.set_led(LedOption::Green)?;

    let tilt = dev.update_tilt_state()?;
    let [ax, ay, az] = tilt.mks_accel();
    println!(
        "Tilt: {:.1} deg (status {:?}), accel m/s^2 = [{ax:.2}, {ay:.2}, {az:.2}]",
        tilt.tilt_degs(),
        tilt.tilt_status
    );

    let depth_mode = find_depth_mode(Resolution::Medium, DepthFormat::Mm).ok_or_else(|| {
        FreenectError::InvalidMode {
            kind: "depth",
            message: "Medium/Mm mode missing".into(),
        }
    })?;
    let video_mode = find_video_mode(Resolution::Medium, VideoFormat::Rgb).ok_or_else(|| {
        FreenectError::InvalidMode {
            kind: "video",
            message: "Medium/Rgb mode missing".into(),
        }
    })?;
    dev.set_depth_mode(depth_mode)?;
    dev.set_video_mode(video_mode)?;

    let depth_frames = Arc::new(AtomicUsize::new(0));
    let video_frames = Arc::new(AtomicUsize::new(0));
    let min_depth = Arc::new(AtomicU16::new(u16::MAX));
    let max_depth = Arc::new(AtomicU16::new(0));
    let last_depth_ts = Arc::new(AtomicU32::new(0));

    let d_cnt = Arc::clone(&depth_frames);
    let d_min = Arc::clone(&min_depth);
    let d_max = Arc::clone(&max_depth);
    let d_ts = Arc::clone(&last_depth_ts);
    dev.set_depth_callback(move |frame, ts| {
        if let Some(mm) = frame.as_u16() {
            for &px in mm {
                if px != DEPTH_MM_NO_VALUE && px < DEPTH_MM_MAX_VALUE {
                    d_min.fetch_min(px, Ordering::Relaxed);
                    d_max.fetch_max(px, Ordering::Relaxed);
                }
            }
        }
        d_ts.store(ts, Ordering::Relaxed);
        d_cnt.fetch_add(1, Ordering::Relaxed);
    });

    let v_cnt = Arc::clone(&video_frames);
    dev.set_video_callback(move |rgb, _ts| {
        if !rgb.is_empty() {
            v_cnt.fetch_add(1, Ordering::Relaxed);
        }
    });

    dev.start_depth()?;
    dev.start_video()?;

    let start = Instant::now();
    let timeout = Duration::from_secs(10);
    while start.elapsed() < timeout {
        dev.process_events(Some(Duration::from_millis(50)))?;
        if depth_frames.load(Ordering::Relaxed) >= 10 && video_frames.load(Ordering::Relaxed) >= 10
        {
            break;
        }
    }

    let elapsed = start.elapsed().as_secs_f64();
    let d_count = depth_frames.load(Ordering::Relaxed);
    let v_count = video_frames.load(Ordering::Relaxed);
    #[allow(clippy::cast_precision_loss)]
    let depth_fps = (d_count as f64) / elapsed;
    #[allow(clippy::cast_precision_loss)]
    let video_fps = (v_count as f64) / elapsed;

    println!(
        "Captured depth={d_count} ({depth_fps:.2} fps, last_ts={}), rgb={v_count} ({video_fps:.2} fps)",
        last_depth_ts.load(Ordering::Relaxed)
    );
    let min_mm = min_depth.load(Ordering::Relaxed);
    let max_mm = max_depth.load(Ordering::Relaxed);
    if min_mm <= max_mm {
        println!("Valid depth range: {min_mm}..={max_mm} mm");
    } else {
        println!("No valid non-zero depth pixels observed");
    }

    dev.stop_video()?;
    dev.stop_depth()?;
    dev.set_led(LedOption::Off)?;
    dev.close();
    Ok(())
}
