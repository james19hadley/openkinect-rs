//! Live dual-sensor smoke & stress test running Kinect v1 and Kinect v2 simultaneously
//! through the unified [`openkinect::DepthSource`] facade.
//!
//! Run with:
//! `cargo run --release -p openkinect --all-features --example smoke_dual -- --auto --seconds 10`
//! or pure-Rust USB with depth-registered Kinect v2 color:
//! `cargo run --release -p openkinect --no-default-features --features v1,v2,nusb,wgpu --example smoke_dual -- --nusb --auto --registered-v2 --seconds 10`

#[cfg(not(all(
    feature = "v1",
    feature = "v2",
    any(feature = "rusb", feature = "nusb")
)))]
fn main() -> Result<(), openkinect::OpenKinectError> {
    Err(openkinect::OpenKinectError::UnsupportedBackend(
        "smoke_dual requires features `v1`, `v2`, and (`rusb` or `nusb`)".into(),
    ))
}

#[cfg(all(
    feature = "v1",
    feature = "v2",
    any(feature = "rusb", feature = "nusb")
))]
mod live {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use openkinect::{
        ColorFormat, DepthComputeMode, DepthPixels, DepthSource, DepthSourceOptions,
        OpenKinectError, SensorGeneration, UsbDriverBackend, discover_devices, open_source,
    };

    #[allow(clippy::struct_excessive_bools)]
    struct CliArgs {
        usb: UsbDriverBackend,
        compute: DepthComputeMode,
        registered_v1: bool,
        undistort_v2: bool,
        registered_v2: bool,
        v2_color_format: ColorFormat,
        duration: Duration,
    }

    fn parse_args() -> CliArgs {
        let mut usb = UsbDriverBackend::Default;
        let mut compute = DepthComputeMode::Cpu;
        let mut registered_v1 = false;
        let mut undistort_v2 = false;
        let mut registered_v2 = false;
        let mut v2_color_format = ColorFormat::Bgrx32;
        let mut seconds = 5_u64;

        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--nusb" => usb = UsbDriverBackend::Nusb,
                "--rusb" => usb = UsbDriverBackend::Rusb,
                "--wgpu" => compute = DepthComputeMode::Wgpu,
                "--kde" => compute = DepthComputeMode::Kde,
                "--auto" => compute = DepthComputeMode::Auto,
                "--registered-v1" => registered_v1 = true,
                "--undistort-v2" => undistort_v2 = true,
                "--registered-v2" => registered_v2 = true,
                "--rgba8" => v2_color_format = ColorFormat::Rgba8,
                "--seconds" => {
                    if let Some(val) = args.next()
                        && let Ok(parsed) = val.parse::<u64>()
                        && parsed > 0
                    {
                        seconds = parsed;
                    }
                }
                _ => {}
            }
        }

        CliArgs {
            usb,
            compute,
            registered_v1,
            undistort_v2,
            registered_v2,
            v2_color_format,
            duration: Duration::from_secs(seconds),
        }
    }

    struct SyncTracker {
        v1_last_ns: AtomicU64,
        v2_last_ns: AtomicU64,
        pairs: AtomicUsize,
        min_delta_ns: AtomicU64,
        max_delta_ns: AtomicU64,
        last_delta_ns: AtomicU64,
    }

    impl SyncTracker {
        fn new() -> Self {
            Self {
                v1_last_ns: AtomicU64::new(0),
                v2_last_ns: AtomicU64::new(0),
                pairs: AtomicUsize::new(0),
                min_delta_ns: AtomicU64::new(u64::MAX),
                max_delta_ns: AtomicU64::new(0),
                last_delta_ns: AtomicU64::new(0),
            }
        }

        fn record(&self, is_v2: bool, monotonic_ns: Option<u64>) {
            let Some(ts_ns) = monotonic_ns else {
                return;
            };
            let other = if is_v2 {
                self.v2_last_ns.store(ts_ns, Ordering::Release);
                self.v1_last_ns.load(Ordering::Acquire)
            } else {
                self.v1_last_ns.store(ts_ns, Ordering::Release);
                self.v2_last_ns.load(Ordering::Acquire)
            };
            if other > 0 {
                let delta = ts_ns.abs_diff(other);
                self.last_delta_ns.store(delta, Ordering::Relaxed);
                self.min_delta_ns.fetch_min(delta, Ordering::Relaxed);
                self.max_delta_ns.fetch_max(delta, Ordering::Relaxed);
                self.pairs.fetch_add(1, Ordering::Relaxed);
            }
        }

        fn summary(&self) {
            let pairs = self.pairs.load(Ordering::Relaxed);
            if pairs == 0 {
                println!("  Monotonic sync: no overlapping v1/v2 frames observed");
                return;
            }
            #[allow(clippy::cast_precision_loss)]
            let min_ms = (self.min_delta_ns.load(Ordering::Relaxed) as f64) / 1e6;
            #[allow(clippy::cast_precision_loss)]
            let max_ms = (self.max_delta_ns.load(Ordering::Relaxed) as f64) / 1e6;
            #[allow(clippy::cast_precision_loss)]
            let last_ms = (self.last_delta_ns.load(Ordering::Relaxed) as f64) / 1e6;
            println!(
                "  Monotonic sync |t_v2 - t_v1| ({pairs} samples): min={min_ms:.2} ms, max={max_ms:.2} ms, last={last_ms:.2} ms"
            );
        }
    }

    struct SensorCounters {
        depth_frames: AtomicUsize,
        color_frames: AtomicUsize,
        color_width: AtomicUsize,
        color_height: AtomicUsize,
        min_mm: AtomicU32,
        max_mm: AtomicU32,
    }

    impl SensorCounters {
        fn new() -> Self {
            Self {
                depth_frames: AtomicUsize::new(0),
                color_frames: AtomicUsize::new(0),
                color_width: AtomicUsize::new(0),
                color_height: AtomicUsize::new(0),
                min_mm: AtomicU32::new(u32::MAX),
                max_mm: AtomicU32::new(0),
            }
        }

        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        fn record_depth(&self, pixels: DepthPixels<'_>) {
            let mut local_min = u32::MAX;
            let mut local_max = 0_u32;
            match pixels {
                DepthPixels::MillimetersU16(slice) => {
                    for &d in slice {
                        if d > 0 && d < 10_000 {
                            let v = u32::from(d);
                            local_min = local_min.min(v);
                            local_max = local_max.max(v);
                        }
                    }
                }
                DepthPixels::MillimetersF32(slice) => {
                    for &d in slice {
                        if d.is_finite() && d > 0.0 && d < 10_000.0 {
                            let v = d.round() as u32;
                            local_min = local_min.min(v);
                            local_max = local_max.max(v);
                        }
                    }
                }
                DepthPixels::PackedU8(_) => {}
            }
            if local_min != u32::MAX {
                self.min_mm.fetch_min(local_min, Ordering::Relaxed);
                self.max_mm.fetch_max(local_max, Ordering::Relaxed);
            }
            self.depth_frames.fetch_add(1, Ordering::Relaxed);
        }

        fn record_color(&self, width: usize, height: usize, len: usize) {
            if len > 0 {
                self.color_width.store(width, Ordering::Relaxed);
                self.color_height.store(height, Ordering::Relaxed);
                self.color_frames.fetch_add(1, Ordering::Relaxed);
            }
        }

        fn summary(&self, label: &str, elapsed_s: f64) {
            let d = self.depth_frames.load(Ordering::Relaxed);
            let c = self.color_frames.load(Ordering::Relaxed);
            let cw = self.color_width.load(Ordering::Relaxed);
            let ch = self.color_height.load(Ordering::Relaxed);
            #[allow(clippy::cast_precision_loss)]
            let d_fps = (d as f64) / elapsed_s;
            #[allow(clippy::cast_precision_loss)]
            let c_fps = (c as f64) / elapsed_s;
            let min_mm = self.min_mm.load(Ordering::Relaxed);
            let max_mm = self.max_mm.load(Ordering::Relaxed);
            println!(
                "  {label}: depth={d} ({d_fps:.2} fps), color={c} ({c_fps:.2} fps, {cw}x{ch}), range={min_mm}..={max_mm} mm"
            );
        }
    }

    fn attach_callbacks(
        src: &mut dyn DepthSource,
        is_v2: bool,
        counters: &Arc<SensorCounters>,
        sync: &Arc<SyncTracker>,
    ) {
        let d_cnt = Arc::clone(counters);
        let d_sync = Arc::clone(sync);
        src.set_depth_callback(Box::new(move |frame| {
            d_sync.record(is_v2, frame.timestamp.monotonic_ns);
            d_cnt.record_depth(frame.pixels);
        }));
        let c_cnt = Arc::clone(counters);
        src.set_color_callback(Box::new(move |frame| {
            c_cnt.record_color(
                frame.dimensions.width,
                frame.dimensions.height,
                frame.pixels.pixel_count(),
            );
        }));
    }

    pub(super) fn run() -> Result<(), OpenKinectError> {
        let cli = parse_args();
        let discovered = discover_devices(cli.usb)?;
        println!(
            "Discovered {} Kinect device(s) (usb={:?}, v2_compute={:?}, v1_reg={}, v2_undistort={}, v2_reg={}, v2_color={:?}):",
            discovered.len(),
            cli.usb,
            cli.compute,
            cli.registered_v1,
            cli.undistort_v2,
            cli.registered_v2,
            cli.v2_color_format,
        );
        for d in &discovered {
            println!("  {:?}[{}] serial={}", d.generation, d.index, d.serial);
        }

        let v1_opts = DepthSourceOptions {
            usb_backend: cli.usb,
            enable_color: true,
            v1_registered_depth: cli.registered_v1,
            ..DepthSourceOptions::default()
        };
        let v2_opts = DepthSourceOptions {
            usb_backend: cli.usb,
            depth_compute: cli.compute,
            enable_color: true,
            enable_ir: true,
            v2_undistort_depth: cli.undistort_v2,
            v2_register_color_to_depth: cli.registered_v2,
            v2_color_format: cli.v2_color_format,
            ..DepthSourceOptions::default()
        };

        let v1_dev = discovered
            .iter()
            .find(|d| d.generation == SensorGeneration::V1)
            .ok_or_else(|| OpenKinectError::DeviceNotFound("no Kinect v1 found".into()))?;
        let v2_dev = discovered
            .iter()
            .find(|d| d.generation == SensorGeneration::V2)
            .ok_or_else(|| OpenKinectError::DeviceNotFound("no Kinect v2 found".into()))?;

        let mut v1 = open_source(v1_dev, v1_opts)?;
        let mut v2 = open_source(v2_dev, v2_opts)?;

        let sync = Arc::new(SyncTracker::new());
        let c1 = Arc::new(SensorCounters::new());
        let c2 = Arc::new(SensorCounters::new());
        attach_callbacks(v1.as_mut(), false, &c1, &sync);
        attach_callbacks(v2.as_mut(), true, &c2, &sync);

        v1.start()?;
        v2.start()?;

        println!(
            "Streaming dual sensors for {:.1}s:\n  v1: depth={:?} color={:?} serial={} intrinsics={:?}\n  v2: depth={:?} color={:?} serial={} fw={:?} intrinsics={:?}",
            cli.duration.as_secs_f64(),
            v1.metadata().depth_dimensions,
            v1.metadata().color_dimensions,
            v1.metadata().serial,
            v1.metadata()
                .depth_intrinsics
                .map(|i| (i.fx, i.fy, i.cx, i.cy)),
            v2.metadata().depth_dimensions,
            v2.metadata().color_dimensions,
            v2.metadata().serial,
            v2.metadata().firmware_version,
            v2.metadata()
                .depth_intrinsics
                .map(|i| (i.fx, i.fy, i.cx, i.cy)),
        );

        let start = Instant::now();
        while start.elapsed() < cli.duration {
            v1.poll_events(Some(Duration::from_millis(20)))?;
            v2.poll_events(Some(Duration::from_millis(0)))?;
        }
        let elapsed = start.elapsed().as_secs_f64().max(1e-6);

        v2.stop()?;
        v1.stop()?;

        println!("Dual capture summary ({elapsed:.2}s):");
        c1.summary("Kinect v1", elapsed);
        c2.summary("Kinect v2", elapsed);
        sync.summary();
        Ok(())
    }
}

#[cfg(all(
    feature = "v1",
    feature = "v2",
    any(feature = "rusb", feature = "nusb")
))]
fn main() -> Result<(), openkinect::OpenKinectError> {
    live::run()
}
