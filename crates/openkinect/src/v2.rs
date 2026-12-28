#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError, Weak};
use std::thread::JoinHandle;
use std::time::Duration;

#[cfg(feature = "wgpu")]
use freenect2::WgpuDepthOutputMode;
use freenect2::{
    COLOR_FRAME_BYTES, DEPTH_PIXELS, DepthProcessorBackend, DepthProcessorConfig, Freenect2Context,
    Freenect2Device, Freenect2Error, REGISTERED_FRAME_BYTES, Registration, RgbOutputFormat,
    UsbBackend,
};

use crate::error::OpenKinectError;
use crate::source::{ColorCallback, DepthCallback, DepthSource, DiscoveredDevice};
use crate::types::{
    ColorFormat, ColorFrame, ColorPixels, DepthComputeMode, DepthFrame, DepthIntrinsics,
    DepthPixels, DepthSourceOptions, FrameDimensions, FrameTimestamp, IrPixels, ResolvedUsbDriver,
    SensorGeneration, SensorMetadata, UsbDriverBackend, host_monotonic_ns,
};

/// Upper bound on a single [`V2KinectSource::poll_events`] sleep so disconnect detection stays
/// responsive while preventing 100% CPU busy-spinning in v2-only event loops.
const MAX_POLL_WAIT: Duration = Duration::from_millis(50);

/// Default wait duration when [`V2KinectSource::poll_events`] is called with `timeout: None`.
const DEFAULT_POLL_WAIT: Duration = Duration::from_millis(10);

#[inline]
fn poll_wait_duration(timeout: Option<Duration>, streaming: bool) -> Duration {
    match timeout {
        Some(dur) if dur > Duration::ZERO => dur.min(MAX_POLL_WAIT),
        None if streaming => DEFAULT_POLL_WAIT,
        Some(_) | None => Duration::ZERO,
    }
}

#[cfg(feature = "rusb")]
static SHARED_RUSB_CTX: OnceLock<Mutex<Weak<Freenect2Context>>> = OnceLock::new();
#[cfg(feature = "nusb")]
static SHARED_NUSB_CTX: OnceLock<Mutex<Weak<Freenect2Context>>> = OnceLock::new();

fn shared_v2_context(backend: UsbBackend) -> Result<Arc<Freenect2Context>, OpenKinectError> {
    let cell = match backend {
        #[cfg(feature = "rusb")]
        UsbBackend::Rusb => SHARED_RUSB_CTX.get_or_init(|| Mutex::new(Weak::new())),
        #[cfg(feature = "nusb")]
        UsbBackend::Nusb => SHARED_NUSB_CTX.get_or_init(|| Mutex::new(Weak::new())),
    };
    let mut guard = cell.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(existing) = guard.upgrade() {
        return Ok(existing);
    }
    let created = Arc::new(Freenect2Context::with_backend(backend)?);
    *guard = Arc::downgrade(&created);
    Ok(created)
}

pub(crate) fn map_v2_usb_backend(backend: UsbDriverBackend) -> Result<UsbBackend, OpenKinectError> {
    Ok(match backend.resolve()? {
        ResolvedUsbDriver::Default => UsbBackend::default(),
        #[cfg(feature = "rusb")]
        ResolvedUsbDriver::Rusb => UsbBackend::Rusb,
        #[cfg(feature = "nusb")]
        ResolvedUsbDriver::Nusb => UsbBackend::Nusb,
    })
}

fn configure_v2_depth_backend(
    dev: &mut Freenect2Device,
    mode: DepthComputeMode,
) -> Result<DepthComputeMode, OpenKinectError> {
    match mode {
        DepthComputeMode::Cpu => {
            dev.set_depth_backend(DepthProcessorBackend::Cpu)?;
            Ok(DepthComputeMode::Cpu)
        }
        DepthComputeMode::Kde => {
            dev.set_depth_backend(DepthProcessorBackend::Kde)?;
            Ok(DepthComputeMode::Kde)
        }
        DepthComputeMode::Wgpu => {
            #[cfg(feature = "wgpu")]
            {
                dev.set_depth_backend(DepthProcessorBackend::Wgpu(
                    freenect2::WgpuBackendOptions::default(),
                ))?;
                Ok(DepthComputeMode::Wgpu)
            }
            #[cfg(not(feature = "wgpu"))]
            {
                let _ = dev;
                Err(OpenKinectError::UnsupportedBackend(
                    "DepthComputeMode::Wgpu requires `wgpu` feature".into(),
                ))
            }
        }
        DepthComputeMode::Auto => {
            #[cfg(feature = "wgpu")]
            {
                if dev
                    .set_depth_backend(DepthProcessorBackend::Wgpu(
                        freenect2::WgpuBackendOptions::default(),
                    ))
                    .is_ok()
                {
                    return Ok(DepthComputeMode::Wgpu);
                }
            }
            dev.set_depth_backend(DepthProcessorBackend::Cpu)?;
            Ok(DepthComputeMode::Cpu)
        }
    }
}

pub(crate) fn discover_v2_devices(
    backend: UsbDriverBackend,
) -> Result<Vec<DiscoveredDevice>, OpenKinectError> {
    let ctx = shared_v2_context(map_v2_usb_backend(backend)?)?;
    let list = ctx.enumerate_devices()?;
    Ok(list
        .into_iter()
        .enumerate()
        .map(|(index, info)| DiscoveredDevice {
            generation: SensorGeneration::V2,
            index,
            serial: info.serial,
            vendor_id: Some(info.vendor_id),
            product_id: Some(info.product_id),
        })
        .collect())
}

#[inline]
const fn map_v2_color_format(format: ColorFormat) -> RgbOutputFormat {
    match format {
        ColorFormat::Bgrx32 => RgbOutputFormat::Bgrx,
        ColorFormat::Rgba8 => RgbOutputFormat::Rgba,
    }
}

#[inline]
const fn color_pixels_from_v2(format: RgbOutputFormat, bytes: &[u8]) -> ColorPixels<'_> {
    match format {
        RgbOutputFormat::Bgrx => ColorPixels::Bgrx32(bytes),
        RgbOutputFormat::Rgba => ColorPixels::Rgba8(bytes),
    }
}

/// Zero-copy latest `1920x1080` 4-byte-per-pixel (`BGRX32` or `RGBA8`) color frame slot shared
/// non-blockingly between the RGB worker thread (`set_color_swap_callback`) and the depth
/// registration worker thread.
///
/// Both sides exchange pre-allocated `Vec<u8>` buffers via `O(1)` pointer swaps under a single
/// ~15 ns mutex critical section, eliminating the `8.29 MiB/frame` color `memcpy` and staging copy.
struct LatestColorSlot {
    published: Vec<u8>,
    format: RgbOutputFormat,
    generation: u64,
}

impl LatestColorSlot {
    const fn new_empty() -> Self {
        Self {
            published: Vec::new(),
            format: RgbOutputFormat::Bgrx,
            generation: 0,
        }
    }

    fn ensure_allocated(&mut self) {
        if self.published.len() != COLOR_FRAME_BYTES {
            self.published = vec![0_u8; COLOR_FRAME_BYTES];
        }
        self.generation = 0;
    }

    #[cfg(test)]
    fn update_from_color(&mut self, pixels: &[u8], format: RgbOutputFormat) {
        if pixels.len() == self.published.len() {
            self.published.copy_from_slice(pixels);
            self.format = format;
            self.generation = self.generation.wrapping_add(1).max(1);
        }
    }

    fn swap_from_color(slot_mutex: &Mutex<Self>, pixels: &mut Vec<u8>, format: RgbOutputFormat) {
        let mut guard = slot_mutex.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.published.len() == pixels.len() {
            std::mem::swap(&mut guard.published, pixels);
            guard.format = format;
            guard.generation = guard.generation.wrapping_add(1).max(1);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum V2RegistrationMode {
    Disabled,
    UndistortOnly,
    RegisterColorToDepth,
}

impl V2RegistrationMode {
    const fn from_options(options: DepthSourceOptions) -> Self {
        if options.v2_register_color_to_depth {
            Self::RegisterColorToDepth
        } else if options.v2_undistort_depth {
            Self::UndistortOnly
        } else {
            Self::Disabled
        }
    }

    const fn is_enabled(self) -> bool {
        !matches!(self, Self::Disabled)
    }

    const fn registers_color(self) -> bool {
        matches!(self, Self::RegisterColorToDepth)
    }
}

struct V2RegSlot {
    stop: bool,
    has_frame: bool,
    has_gpu_cdm: bool,
    timestamp: FrameTimestamp,
    depth: Vec<f32>,
    ir: Vec<f32>,
    cdm: Vec<i32>,
}

/// Zero-copy latest-frame handoff mailbox between `freenect2-depth` (`set_depth_swap_callback`)
/// and `openkinect-v2-reg`.
///
/// Exchanges pre-allocated `Vec` buffers via `O(1)` pointer swaps under a single mutex critical
/// section (eliminating the `1.74 MiB/frame` depth+IR `memcpy` and optional `868 KiB` `cdm` copy)
/// so minor consumer jitter never halves 30 FPS to 15 FPS and heavy load always delivers the
/// freshest depth frame without stalling the USB/ToF worker.
struct V2RegHandoff {
    accepting: AtomicBool,
    slot: Mutex<V2RegSlot>,
    cv: Condvar,
}

impl V2RegHandoff {
    fn new() -> Self {
        Self {
            accepting: AtomicBool::new(false),
            slot: Mutex::new(V2RegSlot {
                stop: false,
                has_frame: false,
                has_gpu_cdm: false,
                timestamp: FrameTimestamp {
                    device_ticks: 0,
                    monotonic_ns: None,
                    sequence: None,
                },
                depth: Vec::new(),
                ir: Vec::new(),
                cdm: Vec::new(),
            }),
            cv: Condvar::new(),
        }
    }

    fn set_accepting(&self, accepting: bool) {
        self.accepting.store(accepting, Ordering::Release);
    }

    fn ensure_allocated(&self, enable_ir: bool, enable_cdm: bool) {
        let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        guard.stop = false;
        guard.has_frame = false;
        guard.has_gpu_cdm = false;
        if guard.depth.len() != DEPTH_PIXELS {
            guard.depth = vec![0.0_f32; DEPTH_PIXELS];
        }
        let ir_len = if enable_ir { DEPTH_PIXELS } else { 0 };
        if guard.ir.len() != ir_len {
            guard.ir = vec![0.0_f32; ir_len];
        }
        let cdm_len = if enable_cdm { DEPTH_PIXELS } else { 0 };
        if guard.cdm.len() != cdm_len {
            guard.cdm = vec![-1_i32; cdm_len];
        }
    }

    fn submit_swap(
        &self,
        timestamp: FrameTimestamp,
        depth: &mut Vec<f32>,
        ir: &mut Vec<f32>,
        cdm: Option<&mut Vec<i32>>,
        enable_ir: bool,
    ) {
        if !self.accepting.load(Ordering::Acquire) {
            return;
        }
        let notify = {
            let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            if guard.stop
                || guard.depth.len() != depth.len()
                || (enable_ir && guard.ir.len() != ir.len())
            {
                return;
            }
            std::mem::swap(&mut guard.depth, depth);
            if enable_ir {
                std::mem::swap(&mut guard.ir, ir);
            }
            if let Some(cdm_vec) = cdm
                && guard.cdm.len() == cdm_vec.len()
            {
                std::mem::swap(&mut guard.cdm, cdm_vec);
                guard.has_gpu_cdm = true;
            } else {
                guard.has_gpu_cdm = false;
            }
            guard.timestamp = timestamp;
            let was_empty = !guard.has_frame;
            guard.has_frame = true;
            was_empty
        };
        if notify {
            self.cv.notify_one();
        }
    }

    fn request_stop(&self) {
        self.accepting.store(false, Ordering::Release);
        {
            let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            guard.stop = true;
            guard.has_frame = false;
            guard.has_gpu_cdm = false;
        }
        self.cv.notify_all();
    }

    fn take_into(
        &self,
        work: &mut V2RegWorkBufs,
        enable_ir: bool,
    ) -> Option<(FrameTimestamp, bool)> {
        let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        while !guard.has_frame && !guard.stop {
            guard = self.cv.wait(guard).unwrap_or_else(PoisonError::into_inner);
        }
        if guard.stop {
            return None;
        }
        std::mem::swap(&mut guard.depth, &mut work.depth);
        if enable_ir && work.ir.len() == guard.ir.len() {
            std::mem::swap(&mut guard.ir, &mut work.ir);
        }
        let has_gpu_cdm = if guard.has_gpu_cdm && work.cdm.len() == guard.cdm.len() {
            std::mem::swap(&mut guard.cdm, &mut work.cdm);
            true
        } else {
            false
        };
        guard.has_frame = false;
        guard.has_gpu_cdm = false;
        Some((guard.timestamp, has_gpu_cdm))
    }
}

struct V2RegWorkBufs {
    depth: Vec<f32>,
    ir: Vec<f32>,
    cdm: Vec<i32>,
}

impl V2RegWorkBufs {
    const fn new_empty() -> Self {
        Self {
            depth: Vec::new(),
            ir: Vec::new(),
            cdm: Vec::new(),
        }
    }

    fn ensure_allocated(&mut self, enable_ir: bool, enable_cdm: bool) {
        if self.depth.len() != DEPTH_PIXELS {
            self.depth = vec![0.0_f32; DEPTH_PIXELS];
        }
        let ir_len = if enable_ir { DEPTH_PIXELS } else { 0 };
        if self.ir.len() != ir_len {
            self.ir = vec![0.0_f32; ir_len];
        }
        let cdm_len = if enable_cdm { DEPTH_PIXELS } else { 0 };
        if self.cdm.len() != cdm_len {
            self.cdm = vec![-1_i32; cdm_len];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_v2_reg_worker(
    handoff: &V2RegHandoff,
    pipeline: &mut V2RegistrationPipeline,
    latest_color: &Mutex<LatestColorSlot>,
    user_depth_cb: &Mutex<Option<DepthCallback>>,
    user_color_cb: &Mutex<Option<ColorCallback>>,
    user_registered_color_cb: &Mutex<Option<ColorCallback>>,
    dims: FrameDimensions,
    enable_ir: bool,
    register_color_active: &AtomicBool,
    gpu_fused_reg: bool,
    work: &mut V2RegWorkBufs,
) {
    while let Some((timestamp, has_gpu_cdm)) = handoff.take_into(work, enable_ir) {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let want_color = register_color_active.load(Ordering::Acquire);
            let (depth_slice, has_registered_color) = if gpu_fused_reg {
                // Fused WGPU already produced undistorted `work.depth` (+ optional occluded
                // `work.cdm`); only gather registered BGRX when a color callback is active.
                let has_color = if want_color && has_gpu_cdm {
                    pipeline.gather_gpu_registered_color(&work.cdm, latest_color)
                } else {
                    false
                };
                (work.depth.as_slice(), has_color)
            } else {
                let Some(has_color) = pipeline.process_depth(&work.depth, want_color, latest_color)
                else {
                    return;
                };
                (pipeline.undistorted.as_ref(), has_color)
            };
            if let Some(cb) = user_depth_cb
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .as_mut()
            {
                cb(DepthFrame {
                    dimensions: dims,
                    pixels: DepthPixels::MillimetersF32(depth_slice),
                    ir: enable_ir.then_some(IrPixels::F32(&work.ir)),
                    timestamp,
                });
            }
            if has_registered_color {
                let reg_frame = ColorFrame {
                    dimensions: dims,
                    pixels: color_pixels_from_v2(
                        pipeline.local_color_format,
                        &pipeline.registered_color,
                    ),
                    timestamp,
                };
                if let Some(cb) = user_color_cb
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .as_mut()
                {
                    cb(reg_frame);
                }
                if let Some(cb) = user_registered_color_cb
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .as_mut()
                {
                    cb(reg_frame);
                }
            }
        }));
    }
}

#[derive(Default)]
struct WiredCallbacks {
    depth: bool,
    color: bool,
}

/// Pre-allocated Kinect v2 undistortion and decoupled depth-to-color registration state.
///
/// All buffers (`undistorted`, `registered_color`, `local_color_buf`) and `Registration` lookup
/// tables are allocated once during [`V2KinectSource::start`] and reused across every frame and
/// across `start() -> stop() -> start()` restarts with zero per-frame heap allocations.
struct V2RegistrationPipeline {
    registration: Option<Registration>,
    undistorted: Box<[f32]>,
    registered_color: Box<[u8]>,
    local_color_buf: Vec<u8>,
    local_color_format: RgbOutputFormat,
    local_color_gen: u64,
}

impl V2RegistrationPipeline {
    fn new_empty() -> Self {
        Self {
            registration: None,
            undistorted: Box::new([]),
            registered_color: Box::new([]),
            local_color_buf: Vec::new(),
            local_color_format: RgbOutputFormat::Bgrx,
            local_color_gen: 0,
        }
    }

    fn ensure_allocated(&mut self, register_color: bool, gpu_fused_reg: bool) {
        if !gpu_fused_reg && self.undistorted.len() != DEPTH_PIXELS {
            self.undistorted = vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice();
        }
        if register_color {
            if self.registered_color.len() != REGISTERED_FRAME_BYTES {
                self.registered_color = vec![0_u8; REGISTERED_FRAME_BYTES].into_boxed_slice();
            }
            if self.local_color_buf.len() != COLOR_FRAME_BYTES {
                self.local_color_buf = vec![0_u8; COLOR_FRAME_BYTES];
            }
        }
        self.local_color_gen = 0;
    }

    fn clear_registration(&mut self) {
        self.registration = None;
        self.local_color_gen = 0;
    }

    fn install_registration(&mut self, registration: Registration) {
        self.registration = Some(registration);
    }

    fn refresh_local_color(&mut self, latest_color: &Mutex<LatestColorSlot>) -> bool {
        // Non-blocking latest-color handoff so 15 FPS dim-room RGB never stalls 30 FPS depth.
        if let Ok(mut slot) = latest_color.try_lock()
            && slot.generation > 0
            && slot.generation != self.local_color_gen
            && slot.published.len() == self.local_color_buf.len()
        {
            std::mem::swap(&mut slot.published, &mut self.local_color_buf);
            self.local_color_format = slot.format;
            self.local_color_gen = slot.generation;
        }
        self.local_color_gen > 0
    }

    /// Gather `512x424` registered 4-byte-per-pixel color (`BGRX32` or `RGBA8`) from an
    /// occlusion-filtered GPU `color_depth_map` without uploading the `8.29 MiB` RGB frame to the
    /// GPU.
    fn gather_gpu_registered_color(
        &mut self,
        color_depth_map: &[i32],
        latest_color: &Mutex<LatestColorSlot>,
    ) -> bool {
        if !self.refresh_local_color(latest_color) {
            return false;
        }
        Registration::gather_registered_rgb_from_cdm(
            color_depth_map,
            &self.local_color_buf,
            &mut self.registered_color,
        )
        .is_ok()
    }

    /// Process a raw `512x424` depth frame into pre-allocated buffers.
    ///
    /// Returns:
    /// - `None` if calibration/registration has not been installed yet or input length mismatches.
    /// - `Some(true)` when `Registration::apply` ran and populated both `self.undistorted` and
    ///   `self.registered_color`.
    /// - `Some(false)` when only `Registration::undistort_depth` ran (`register_color == false`
    ///   or before the first color frame has arrived).
    fn process_depth(
        &mut self,
        raw_depth: &[f32],
        register_color: bool,
        latest_color: &Mutex<LatestColorSlot>,
    ) -> Option<bool> {
        self.registration.as_ref()?;

        if register_color && self.refresh_local_color(latest_color) {
            let reg = self.registration.as_mut()?;
            reg.apply(
                &self.local_color_buf,
                raw_depth,
                &mut self.undistorted,
                &mut self.registered_color,
                true,
                None,
                None,
            )
            .ok()?;
            return Some(true);
        }

        let reg = self.registration.as_mut()?;
        reg.undistort_depth(raw_depth, &mut self.undistorted).ok()?;
        Some(false)
    }
}

#[derive(Default)]
struct RegisteredCallbacks {
    depth: bool,
    color: bool,
    registered_color: bool,
}

impl RegisteredCallbacks {
    const fn any_for_registration(&self, registers_color: bool) -> bool {
        self.depth || (registers_color && (self.color || self.registered_color))
    }
}

/// Unified [`DepthSource`] wrapper over a live Kinect v2 (`freenect2::Freenect2Device`).
///
/// Multiple `V2KinectSource` instances share a process-wide lazy [`Freenect2Context`] per USB
/// backend so `open_registry` duplicate-open protection and the `rusb` event loop are shared
/// across cameras without leaking threads once all devices close.
///
/// # Undistortion & Decoupled Depth/Color Registration
///
/// - By default (`v2_undistort_depth = false`, `v2_register_color_to_depth = false`), raw
///   `512x424` depth frames arrive on `set_depth_callback` and raw `1920x1080` `BGRX32` color
///   frames arrive on `set_color_callback`.
/// - With `v2_undistort_depth = true`, depth frames are undistorted via
///   [`Registration::undistort_depth`] into a pre-allocated buffer before invoking
///   `set_depth_callback`, while color stays `1920x1080` `BGRX32`.
/// - With `v2_register_color_to_depth = true`, incoming `1920x1080` color frames are copied
///   non-blockingly into a pre-allocated triple-buffered slot; on every 30 FPS depth frame,
///   `V2KinectSource` runs [`Registration::apply`] (falling back to
///   [`Registration::undistort_depth`] until the first color frame arrives), delivering undistorted
///   `512x424` depth to `set_depth_callback` and `512x424` depth-aligned `BGRX32` color (with the
///   exact same [`FrameTimestamp`]) to both `set_color_callback` and
///   [`Self::set_registered_color_callback`]. [`SensorMetadata::color_dimensions`] reflects
///   `512x424` in this mode.
pub struct V2KinectSource {
    // Drop `dev` before `ctx` so active USB transfers cancel and drain while the shared
    // `Freenect2Context`'s background `libusb` event loop is still running.
    dev: Freenect2Device,
    ctx: Arc<Freenect2Context>,
    metadata: SensorMetadata,
    active_depth_compute: DepthComputeMode,
    enable_color: bool,
    enable_ir: bool,
    registration_mode: V2RegistrationMode,
    streaming: bool,
    wired: WiredCallbacks,
    registered: RegisteredCallbacks,
    user_depth_cb: Arc<Mutex<Option<DepthCallback>>>,
    user_color_cb: Arc<Mutex<Option<ColorCallback>>>,
    user_registered_color_cb: Arc<Mutex<Option<ColorCallback>>>,
    latest_color: Arc<Mutex<LatestColorSlot>>,
    register_color_active: Arc<AtomicBool>,
    reg_pipeline: Option<V2RegistrationPipeline>,
    reg_handoff: Arc<V2RegHandoff>,
    reg_work: Option<V2RegWorkBufs>,
    reg_worker: Option<JoinHandle<(V2RegWorkBufs, V2RegistrationPipeline)>>,
}

impl V2KinectSource {
    /// Open Kinect v2 device `index` with unified [`DepthSourceOptions`].
    ///
    /// Note that Kinect v2 reads calibration tables (`IR`, `P0`, `Color`) from firmware during
    /// [`DepthSource::start`], after which [`SensorMetadata::depth_intrinsics`],
    /// [`SensorMetadata::v2_ir_params`], and [`SensorMetadata::v2_color_params`] are populated.
    ///
    /// # Errors
    ///
    /// Returns [`OpenKinectError`] on invalid options, unsupported backend features, missing
    /// device, or USB error.
    pub fn open(index: usize, options: DepthSourceOptions) -> Result<Self, OpenKinectError> {
        options.validate()?;
        let usb_backend = map_v2_usb_backend(options.usb_backend)?;
        let ctx = shared_v2_context(usb_backend)?;
        let dev = ctx.open_device(index)?;
        Self::from_opened_device(ctx, dev, options)
    }

    /// Open a Kinect v2 device matching USB serial `serial` with unified [`DepthSourceOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`OpenKinectError::DeviceNotFound`] if `serial` is empty or no matching device is
    /// connected, or an option/backend/USB error.
    pub fn open_by_serial(
        serial: &str,
        options: DepthSourceOptions,
    ) -> Result<Self, OpenKinectError> {
        if serial.is_empty() {
            return Err(OpenKinectError::DeviceNotFound(
                "Kinect v2 serial number must not be empty".into(),
            ));
        }
        options.validate()?;
        let usb_backend = map_v2_usb_backend(options.usb_backend)?;
        let ctx = shared_v2_context(usb_backend)?;
        let dev = ctx.open_device_by_serial(serial)?;
        Self::from_opened_device(ctx, dev, options)
    }

    fn from_opened_device(
        ctx: Arc<Freenect2Context>,
        mut dev: Freenect2Device,
        options: DepthSourceOptions,
    ) -> Result<Self, OpenKinectError> {
        let active_depth_compute = configure_v2_depth_backend(&mut dev, options.depth_compute)?;

        let cfg = DepthProcessorConfig {
            min_depth: options.min_depth_mm * 0.001,
            max_depth: options.max_depth_mm * 0.001,
            enable_bilateral_filter: options.enable_bilateral_filter,
            enable_edge_aware_filter: options.enable_edge_aware_filter,
        };
        dev.set_depth_configuration(cfg);
        dev.set_depth_ir_enabled(options.enable_ir);
        dev.set_rgb_output_format(map_v2_color_format(options.v2_color_format));

        let registration_mode = V2RegistrationMode::from_options(options);
        #[cfg(feature = "wgpu")]
        if matches!(active_depth_compute, DepthComputeMode::Wgpu) && registration_mode.is_enabled()
        {
            dev.set_wgpu_depth_output_mode(WgpuDepthOutputMode::Undistort)?;
        }
        let depth_dimensions = SensorGeneration::V2.default_depth_dimensions();
        let color_dimensions = if !options.enable_color {
            None
        } else if registration_mode.registers_color() {
            Some(depth_dimensions)
        } else {
            Some(SensorGeneration::V2.default_color_dimensions())
        };

        let serial = dev.serial_number().to_owned();
        let metadata = SensorMetadata {
            generation: SensorGeneration::V2,
            serial,
            firmware_version: None,
            depth_dimensions,
            color_dimensions,
            depth_intrinsics: None,
            #[cfg(feature = "v1")]
            v1_zero_plane: None,
            #[cfg(feature = "v1")]
            v1_reg_info: None,
            #[cfg(feature = "v1")]
            v1_reg_pad_info: None,
            v2_ir_params: None,
            v2_color_params: None,
        };

        Ok(Self {
            dev,
            ctx,
            metadata,
            active_depth_compute,
            enable_color: options.enable_color,
            enable_ir: options.enable_ir,
            registration_mode,
            streaming: false,
            wired: WiredCallbacks::default(),
            registered: RegisteredCallbacks::default(),
            user_depth_cb: Arc::new(Mutex::new(None)),
            user_color_cb: Arc::new(Mutex::new(None)),
            user_registered_color_cb: Arc::new(Mutex::new(None)),
            latest_color: Arc::new(Mutex::new(LatestColorSlot::new_empty())),
            register_color_active: Arc::new(AtomicBool::new(false)),
            reg_pipeline: Some(V2RegistrationPipeline::new_empty()),
            reg_handoff: Arc::new(V2RegHandoff::new()),
            reg_work: None,
            reg_worker: None,
        })
    }

    /// Active Kinect v2 `ToF` compute backend resolved for this source (`Cpu` or `Wgpu`, even when
    /// opened with [`DepthComputeMode::Auto`]).
    #[must_use]
    pub const fn active_depth_compute(&self) -> DepthComputeMode {
        self.active_depth_compute
    }

    /// Borrow the underlying [`freenect2::Freenect2Device`].
    #[must_use]
    pub const fn device(&self) -> &Freenect2Device {
        &self.dev
    }

    /// Mutably borrow the underlying [`freenect2::Freenect2Device`].
    pub const fn device_mut(&mut self) -> &mut Freenect2Device {
        &mut self.dev
    }

    /// Register a dedicated callback for `512x424` depth-registered `BGRX32` color frames emitted
    /// when `DepthSourceOptions::v2_register_color_to_depth` is enabled.
    ///
    /// Each frame shares the exact [`FrameTimestamp`] of the undistorted depth frame it was
    /// registered against and runs on a dedicated registration worker with zero per-frame allocations.
    pub fn set_registered_color_callback(&mut self, cb: ColorCallback) {
        if !self.registration_mode.registers_color() {
            return;
        }
        *self
            .user_registered_color_cb
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(cb);
        self.registered.registered_color = true;
        self.sync_callback_wiring();
    }

    /// Clear the dedicated registered color callback installed via
    /// [`Self::set_registered_color_callback`].
    pub fn clear_registered_color_callback(&mut self) {
        if !self.registration_mode.registers_color() {
            return;
        }
        *self
            .user_registered_color_cb
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
        self.registered.registered_color = false;
        self.sync_callback_wiring();
    }

    const fn uses_gpu_fused_reg(&self) -> bool {
        cfg!(feature = "wgpu")
            && matches!(self.active_depth_compute, DepthComputeMode::Wgpu)
            && self.registration_mode.is_enabled()
    }

    const fn uses_reg_worker(&self) -> bool {
        match self.registration_mode {
            V2RegistrationMode::Disabled => false,
            V2RegistrationMode::UndistortOnly => !self.uses_gpu_fused_reg(),
            V2RegistrationMode::RegisterColorToDepth => true,
        }
    }

    const fn wants_registered_color(&self) -> bool {
        self.enable_color
            && self.registration_mode.registers_color()
            && (self.registered.color || self.registered.registered_color)
    }

    #[cfg(feature = "wgpu")]
    fn sync_wgpu_output_mode(&mut self) -> Result<(), OpenKinectError> {
        if !self.uses_gpu_fused_reg() {
            return Ok(());
        }
        let mode = if self.wants_registered_color() {
            WgpuDepthOutputMode::UndistortAndColorDepthMap
        } else {
            WgpuDepthOutputMode::Undistort
        };
        self.dev.set_wgpu_depth_output_mode(mode)?;
        Ok(())
    }

    fn sync_callback_wiring(&mut self) {
        let reg_color = self.registration_mode.registers_color();
        let needs_depth = self.registered.any_for_registration(reg_color);
        let wants_reg_color = self.wants_registered_color();
        let needs_color = self.enable_color
            && if reg_color {
                wants_reg_color
            } else {
                self.registered.color
            };

        self.register_color_active
            .store(wants_reg_color, Ordering::Release);
        #[cfg(feature = "wgpu")]
        if self.uses_gpu_fused_reg() {
            let _ = self.sync_wgpu_output_mode();
        }

        if needs_depth {
            self.wire_depth_callback();
        } else if self.wired.depth {
            self.dev.clear_depth_callback();
            self.wired.depth = false;
        }

        if needs_color {
            self.wire_color_callback();
        } else if self.wired.color {
            self.dev.clear_color_callback();
            self.wired.color = false;
        }

        if self.uses_reg_worker() {
            self.reg_handoff
                .set_accepting(self.streaming && needs_depth);
        }
    }

    fn spawn_reg_worker(&mut self) -> Result<(), OpenKinectError> {
        if !self.uses_reg_worker() || self.reg_worker.is_some() {
            return Ok(());
        }
        let enable_ir = self.enable_ir;
        let gpu_fused_reg = self.uses_gpu_fused_reg();
        let enable_cdm = gpu_fused_reg && self.registration_mode.registers_color();
        self.reg_handoff.ensure_allocated(enable_ir, enable_cdm);
        let mut work = self
            .reg_work
            .take()
            .unwrap_or_else(V2RegWorkBufs::new_empty);
        work.ensure_allocated(enable_ir, enable_cdm);
        let mut pipeline = self
            .reg_pipeline
            .take()
            .unwrap_or_else(V2RegistrationPipeline::new_empty);

        let handoff = Arc::clone(&self.reg_handoff);
        let latest_color = Arc::clone(&self.latest_color);
        let register_color_active = Arc::clone(&self.register_color_active);
        let user_depth_cb = Arc::clone(&self.user_depth_cb);
        let user_color_cb = Arc::clone(&self.user_color_cb);
        let user_registered_color_cb = Arc::clone(&self.user_registered_color_cb);
        let dims = self.metadata.depth_dimensions;
        let handle = std::thread::Builder::new()
            .name("openkinect-v2-reg".to_owned())
            .spawn(move || {
                run_v2_reg_worker(
                    &handoff,
                    &mut pipeline,
                    &latest_color,
                    &user_depth_cb,
                    &user_color_cb,
                    &user_registered_color_cb,
                    dims,
                    enable_ir,
                    &register_color_active,
                    gpu_fused_reg,
                    &mut work,
                );
                (work, pipeline)
            })
            .map_err(|err| {
                OpenKinectError::V2(Freenect2Error::Usb(freenect2::UsbError::from_io_error(
                    &err,
                )))
            })?;
        self.reg_worker = Some(handle);
        Ok(())
    }

    fn stop_reg_worker(&mut self) {
        self.reg_handoff.request_stop();
        if let Some(handle) = self.reg_worker.take()
            && let Ok((work, pipeline)) = handle.join()
        {
            self.reg_work = Some(work);
            self.reg_pipeline = Some(pipeline);
        }
    }

    fn wire_depth_callback(&mut self) {
        if self.wired.depth {
            return;
        }
        self.wired.depth = true;

        let dims = self.metadata.depth_dimensions;
        let enable_ir = self.enable_ir;
        if !self.uses_reg_worker() {
            let user_depth_cb = Arc::clone(&self.user_depth_cb);
            self.dev.set_depth_callback(move |frame| {
                let timestamp = FrameTimestamp {
                    device_ticks: u64::from(frame.timestamp),
                    monotonic_ns: Some(host_monotonic_ns()),
                    sequence: Some(frame.sequence),
                };
                if let Some(cb) = user_depth_cb
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .as_mut()
                {
                    cb(DepthFrame {
                        dimensions: dims,
                        pixels: DepthPixels::MillimetersF32(frame.depth),
                        ir: enable_ir.then_some(IrPixels::F32(frame.ir)),
                        timestamp,
                    });
                }
            });
            return;
        }

        let reg_handoff = Arc::clone(&self.reg_handoff);
        self.dev.set_depth_swap_callback(move |frame| {
            let timestamp = FrameTimestamp {
                device_ticks: u64::from(frame.timestamp),
                monotonic_ns: Some(host_monotonic_ns()),
                sequence: Some(frame.sequence),
            };
            reg_handoff.submit_swap(
                timestamp,
                frame.depth,
                frame.ir,
                frame.color_depth_map,
                enable_ir,
            );
        });
    }

    fn wire_color_callback(&mut self) {
        if !self.enable_color || self.wired.color {
            return;
        }
        self.wired.color = true;

        if self.registration_mode.registers_color() {
            let latest_color = Arc::clone(&self.latest_color);
            self.dev.set_color_swap_callback(move |frame| {
                LatestColorSlot::swap_from_color(&latest_color, frame.pixels, frame.format);
            });
        } else {
            let Some(dims) = self.metadata.color_dimensions else {
                return;
            };
            let user_color_cb = Arc::clone(&self.user_color_cb);
            // Use `set_color_swap_callback` (without swapping) so we observe `frame.format`
            // directly and emit zero-copy `ColorPixels::Bgrx32` or `ColorPixels::Rgba8` matching
            // the live `Freenect2Device` decoder format.
            self.dev.set_color_swap_callback(move |frame| {
                let timestamp = FrameTimestamp {
                    device_ticks: u64::from(frame.timestamp),
                    monotonic_ns: Some(host_monotonic_ns()),
                    sequence: Some(frame.sequence),
                };
                if let Some(cb) = user_color_cb
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .as_mut()
                {
                    cb(ColorFrame {
                        dimensions: dims,
                        pixels: color_pixels_from_v2(frame.format, frame.pixels.as_slice()),
                        timestamp,
                    });
                }
            });
        }
    }
}

impl DepthSource for V2KinectSource {
    fn generation(&self) -> SensorGeneration {
        SensorGeneration::V2
    }

    fn metadata(&self) -> &SensorMetadata {
        &self.metadata
    }

    fn is_streaming(&self) -> bool {
        self.streaming
    }

    fn start(&mut self) -> Result<(), OpenKinectError> {
        if self.streaming {
            return Err(OpenKinectError::InvalidState("v2 source already started"));
        }

        let gpu_fused_reg = self.uses_gpu_fused_reg();
        let use_worker = self.uses_reg_worker();
        let register_color = self.registration_mode.registers_color();

        #[cfg(feature = "wgpu")]
        if gpu_fused_reg {
            self.sync_wgpu_output_mode()?;
        }

        if use_worker {
            if register_color {
                self.latest_color
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .ensure_allocated();
                if self.wants_registered_color() {
                    self.wire_color_callback();
                }
            }
            self.reg_handoff.set_accepting(false);
            self.reg_handoff
                .ensure_allocated(self.enable_ir, gpu_fused_reg && register_color);
            let pipeline = self
                .reg_pipeline
                .get_or_insert_with(V2RegistrationPipeline::new_empty);
            pipeline.ensure_allocated(register_color, gpu_fused_reg);
            pipeline.clear_registration();
        }

        self.dev.start_streams(self.enable_color, true)?;

        let ir_params = self.dev.ir_camera_params();
        let color_params = self.dev.color_camera_params();
        self.metadata.firmware_version = Some(self.dev.firmware_version().to_owned());
        self.metadata.depth_intrinsics = ir_params
            .as_ref()
            .and_then(|p| DepthIntrinsics::from_v2_ir(p).ok());
        self.metadata.v2_ir_params = ir_params;
        self.metadata.v2_color_params = color_params;

        if self.registration_mode.is_enabled() {
            let Some((ir, color)) = ir_params.zip(color_params) else {
                let _ = self.dev.stop();
                self.reg_handoff.request_stop();
                return Err(OpenKinectError::InvalidState(
                    "missing Kinect v2 IR/color calibration parameters for registration",
                ));
            };
            if !gpu_fused_reg {
                let registration = match Registration::new(ir, color) {
                    Ok(reg) => reg,
                    Err(err) => {
                        let _ = self.dev.stop();
                        self.reg_handoff.request_stop();
                        return Err(err.into());
                    }
                };
                self.reg_pipeline
                    .get_or_insert_with(V2RegistrationPipeline::new_empty)
                    .install_registration(registration);
            }
            if use_worker && let Err(err) = self.spawn_reg_worker() {
                let _ = self.dev.stop();
                self.reg_handoff.request_stop();
                return Err(err);
            }
        }

        self.streaming = true;
        self.sync_callback_wiring();
        Ok(())
    }

    fn stop(&mut self) -> Result<(), OpenKinectError> {
        if !self.streaming {
            return Ok(());
        }
        self.streaming = false;
        self.reg_handoff.set_accepting(false);
        let res = self.dev.stop().map_err(OpenKinectError::from);
        self.stop_reg_worker();
        res
    }

    fn poll_events(&mut self, timeout: Option<Duration>) -> Result<(), OpenKinectError> {
        if self.dev.is_device_disconnected() {
            let _ = self.stop();
            return Err(OpenKinectError::V2(Freenect2Error::DeviceDisconnected));
        }

        let wait = poll_wait_duration(timeout, self.streaming);
        if wait > Duration::ZERO {
            std::thread::sleep(wait);
            if self.dev.is_device_disconnected() {
                let _ = self.stop();
                return Err(OpenKinectError::V2(Freenect2Error::DeviceDisconnected));
            }
        }

        let _ = self.ctx.backend();
        Ok(())
    }

    fn set_depth_callback(&mut self, cb: DepthCallback) {
        *self
            .user_depth_cb
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(cb);
        self.registered.depth = true;
        self.sync_callback_wiring();
    }

    fn set_color_callback(&mut self, cb: ColorCallback) {
        if !self.enable_color {
            return;
        }
        *self
            .user_color_cb
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(cb);
        self.registered.color = true;
        self.sync_callback_wiring();
    }

    fn clear_depth_callback(&mut self) {
        *self
            .user_depth_cb
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
        self.registered.depth = false;
        self.sync_callback_wiring();
    }

    fn clear_color_callback(&mut self) {
        if !self.enable_color {
            return;
        }
        *self
            .user_color_cb
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
        self.registered.color = false;
        self.sync_callback_wiring();
    }
}

impl Drop for V2KinectSource {
    fn drop(&mut self) {
        let _ = self.stop();
        self.stop_reg_worker();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use freenect2::{ColorCameraParams, IrCameraParams};

    const fn assert_send<T: Send>() {}
    const fn assert_send_sync<T: Send + Sync>() {}

    fn sample_calibration() -> (IrCameraParams, ColorCameraParams) {
        let ir = IrCameraParams {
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
        let color = ColorCameraParams {
            fx: 1081.372,
            fy: 1081.372,
            cx: 959.5,
            cy: 539.5,
            shift_d: 863.0,
            shift_m: 52.0,
            mx_x1y0: 0.650,
            my_x0y1: 0.650,
            ..ColorCameraParams::default()
        };
        (ir, color)
    }

    #[test]
    fn v2_types_are_thread_safe_and_validate_options() {
        assert_send::<V2KinectSource>();
        assert_send_sync::<Freenect2Context>();

        assert!(matches!(
            V2KinectSource::open_by_serial("", DepthSourceOptions::default()),
            Err(OpenKinectError::DeviceNotFound(_))
        ));

        let bad_range = DepthSourceOptions {
            min_depth_mm: 5000.0,
            max_depth_mm: 4500.0,
            ..Default::default()
        };
        assert!(matches!(
            V2KinectSource::open(0, bad_range),
            Err(OpenKinectError::InvalidOption(_))
        ));

        let bad_reg = DepthSourceOptions {
            enable_color: false,
            v2_register_color_to_depth: true,
            ..Default::default()
        };
        assert!(matches!(
            V2KinectSource::open(0, bad_reg),
            Err(OpenKinectError::InvalidOption(_))
        ));
    }

    #[test]
    fn decoupled_registration_pipeline_handles_fallback_reuse_and_zero_reallocation()
    -> Result<(), Box<dyn std::error::Error>> {
        let (ir, color) = sample_calibration();
        let registration = Registration::new(ir, color)?;

        let latest_color = Mutex::new(LatestColorSlot::new_empty());
        latest_color
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .ensure_allocated();

        let mut pipeline = V2RegistrationPipeline::new_empty();
        pipeline.ensure_allocated(true, false);

        // Before calibration is installed, depth frames are safely skipped.
        let raw_depth = vec![1200.0_f32; DEPTH_PIXELS];
        assert_eq!(
            pipeline.process_depth(&raw_depth, true, &latest_color),
            None
        );

        pipeline.install_registration(registration);
        let undist_ptr = pipeline.undistorted.as_ptr();
        let reg_ptr = pipeline.registered_color.as_ptr();

        // Before first color frame arrives, falls back cleanly to `undistort_depth`.
        assert_eq!(
            pipeline.process_depth(&raw_depth, true, &latest_color),
            Some(false)
        );
        assert!(
            pipeline.undistorted[DEPTH_PIXELS / 2] > 1000.0
                && pipeline.undistorted[DEPTH_PIXELS / 2].is_finite()
        );

        // Deliver 1 color frame (simulating 15 FPS dim-room RGB).
        let mut color_bgrx = vec![0_u8; COLOR_FRAME_BYTES];
        for px in color_bgrx.as_chunks_mut::<4>().0 {
            *px = [10, 20, 30, 0xFF];
        }
        latest_color
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .update_from_color(&color_bgrx, RgbOutputFormat::Bgrx);

        // Multiple consecutive 30 FPS depth frames succeed using the same latest color frame
        // without blocking or reallocating output buffers.
        for _ in 0..3 {
            assert_eq!(
                pipeline.process_depth(&raw_depth, true, &latest_color),
                Some(true)
            );
            assert_eq!(pipeline.undistorted.as_ptr(), undist_ptr);
            assert_eq!(pipeline.registered_color.as_ptr(), reg_ptr);
            assert_eq!(pipeline.local_color_format, RgbOutputFormat::Bgrx);
            let center_base = (DEPTH_PIXELS / 2) * 4;
            assert_eq!(
                &pipeline.registered_color[center_base..center_base + 4],
                &[10, 20, 30, 0xFF]
            );
        }

        // Non-blocking behavior: even if the color mutex is currently held by the RGB thread,
        // depth registration proceeds immediately using `local_color_buf`.
        {
            let _held_lock = latest_color.lock().unwrap_or_else(PoisonError::into_inner);
            assert_eq!(
                pipeline.process_depth(&raw_depth, true, &latest_color),
                Some(true)
            );
        }

        // Undistort-only mode ignores color registration and keeps output buffer address stable.
        assert_eq!(
            pipeline.process_depth(&raw_depth, false, &latest_color),
            Some(false)
        );
        assert_eq!(pipeline.undistorted.as_ptr(), undist_ptr);

        // Restart cycle reuses pre-allocated buffers without heap reallocation.
        pipeline.ensure_allocated(true, false);
        assert_eq!(pipeline.undistorted.as_ptr(), undist_ptr);
        assert_eq!(pipeline.registered_color.as_ptr(), reg_ptr);
        assert_eq!(pipeline.local_color_gen, 0);
        Ok(())
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn zero_copy_swap_handoff_delivers_latest_frames_and_recovers_from_callback_panic()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::sync::atomic::AtomicUsize;

        let (ir, color) = sample_calibration();
        let registration = Registration::new(ir, color)?;

        let latest_color = Arc::new(Mutex::new(LatestColorSlot::new_empty()));
        latest_color
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .ensure_allocated();
        let mut color_bgrx = vec![0_u8; COLOR_FRAME_BYTES];
        for px in color_bgrx.as_chunks_mut::<4>().0 {
            *px = [11, 22, 33, 0xFF];
        }
        let orig_color_ptr = color_bgrx.as_ptr();
        LatestColorSlot::swap_from_color(&latest_color, &mut color_bgrx, RgbOutputFormat::Bgrx);
        {
            let guard = latest_color.lock().unwrap_or_else(PoisonError::into_inner);
            assert_eq!(guard.generation, 1);
            // O(1) swap moved the original allocation straight into `published`.
            assert_eq!(guard.published.as_ptr(), orig_color_ptr);
            assert_eq!(color_bgrx.len(), COLOR_FRAME_BYTES);
            assert_ne!(color_bgrx.as_ptr(), orig_color_ptr);
        }

        let mut pipeline = V2RegistrationPipeline::new_empty();
        pipeline.ensure_allocated(true, false);
        pipeline.install_registration(registration);

        let handoff = Arc::new(V2RegHandoff::new());
        handoff.ensure_allocated(true, false);
        handoff.set_accepting(true);

        let register_color_active = Arc::new(AtomicBool::new(true));
        let delivered_depth = Arc::new(AtomicUsize::new(0));
        let delivered_reg_color = Arc::new(AtomicUsize::new(0));
        let last_seq = Arc::new(AtomicUsize::new(0));

        let d_cnt = Arc::clone(&delivered_depth);
        let d_seq = Arc::clone(&last_seq);
        let user_depth_cb: Arc<Mutex<Option<DepthCallback>>> =
            Arc::new(Mutex::new(Some(Box::new(move |frame| {
                let n = d_cnt.fetch_add(1, Ordering::AcqRel);
                if let Some(seq) = frame.timestamp.sequence {
                    d_seq.store(seq as usize, Ordering::Release);
                }
                assert!(frame.ir.is_some());
                // Simulate a user callback panic on the first frame to prove worker resilience.
                assert!(n != 0, "simulated user callback panic");
            }))));
        let user_color_cb: Arc<Mutex<Option<ColorCallback>>> = Arc::new(Mutex::new(None));
        let rc_cnt = Arc::clone(&delivered_reg_color);
        let user_registered_color_cb: Arc<Mutex<Option<ColorCallback>>> =
            Arc::new(Mutex::new(Some(Box::new(move |frame| {
                assert_eq!(frame.dimensions, FrameDimensions::new(512, 424));
                rc_cnt.fetch_add(1, Ordering::AcqRel);
            }))));

        let mut work = V2RegWorkBufs::new_empty();
        work.ensure_allocated(true, false);

        let w_handoff = Arc::clone(&handoff);
        let w_color = Arc::clone(&latest_color);
        let w_reg_active = Arc::clone(&register_color_active);
        let w_depth_cb = Arc::clone(&user_depth_cb);
        let w_color_cb = Arc::clone(&user_color_cb);
        let w_reg_cb = Arc::clone(&user_registered_color_cb);
        let dims = FrameDimensions::new(512, 424);
        let worker = std::thread::spawn(move || {
            run_v2_reg_worker(
                &w_handoff,
                &mut pipeline,
                &w_color,
                &w_depth_cb,
                &w_color_cb,
                &w_reg_cb,
                dims,
                true,
                &w_reg_active,
                false,
                &mut work,
            );
            (work, pipeline)
        });

        let mut raw_depth = vec![1200.0_f32; DEPTH_PIXELS];
        let mut raw_ir = vec![500.0_f32; DEPTH_PIXELS];

        // Frame 1 triggers simulated panic in user_depth_cb; subsequent frames must still deliver.
        for seq in 1..=5_u32 {
            raw_depth.fill(1200.0_f32);
            raw_ir.fill(500.0_f32);
            handoff.submit_swap(
                FrameTimestamp {
                    device_ticks: u64::from(seq),
                    monotonic_ns: Some(u64::from(seq) * 33_000_000),
                    sequence: Some(seq),
                },
                &mut raw_depth,
                &mut raw_ir,
                None,
                true,
            );
            assert_eq!(raw_depth.len(), DEPTH_PIXELS);
            assert_eq!(raw_ir.len(), DEPTH_PIXELS);
            std::thread::sleep(Duration::from_millis(25));
        }

        // Wait up to 2s for the final sequence to be processed.
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while last_seq.load(Ordering::Acquire) < 5 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }

        handoff.request_stop();
        let (returned_work, returned_pipeline) = worker.join().map_err(|_| "worker panicked")?;
        assert_eq!(returned_work.depth.len(), DEPTH_PIXELS);
        assert_eq!(returned_pipeline.undistorted.len(), DEPTH_PIXELS);
        assert!(delivered_depth.load(Ordering::Acquire) >= 2);
        assert!(delivered_reg_color.load(Ordering::Acquire) >= 1);
        assert_eq!(last_seq.load(Ordering::Acquire), 5);
        Ok(())
    }

    #[test]
    fn poll_wait_duration_aligns_non_blocking_and_default_waits() {
        // Some(ZERO) is ALWAYS non-blocking, even when streaming.
        assert_eq!(
            poll_wait_duration(Some(Duration::ZERO), true),
            Duration::ZERO
        );
        assert_eq!(
            poll_wait_duration(Some(Duration::ZERO), false),
            Duration::ZERO
        );
        assert_eq!(poll_wait_duration(None, true), DEFAULT_POLL_WAIT);
        assert_eq!(poll_wait_duration(None, false), Duration::ZERO);
        assert_eq!(
            poll_wait_duration(Some(Duration::from_millis(7)), true),
            Duration::from_millis(7)
        );
        assert_eq!(
            poll_wait_duration(Some(Duration::from_millis(500)), true),
            MAX_POLL_WAIT
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn gpu_fused_cdm_gather_and_dynamic_mute_skip_cpu_registration()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::sync::atomic::AtomicUsize;

        // Verify fused GPU CDM gather path runs without installing any CPU `Registration` and
        // respects dynamic muting (`register_color_active = false`).
        let latest_color = Arc::new(Mutex::new(LatestColorSlot::new_empty()));
        latest_color
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .ensure_allocated();
        let mut color_bgrx = vec![0_u8; COLOR_FRAME_BYTES];
        // Pixel index 42 holds a distinctive RGBA8 value.
        color_bgrx[42 * 4..42 * 4 + 4].copy_from_slice(&[7, 8, 9, 0xFF]);
        LatestColorSlot::swap_from_color(&latest_color, &mut color_bgrx, RgbOutputFormat::Rgba);

        let mut pipeline = V2RegistrationPipeline::new_empty();
        pipeline.ensure_allocated(true, true);
        // GPU fused path skips allocating the redundant CPU undistorted buffer.
        assert!(pipeline.undistorted.is_empty());

        let handoff = Arc::new(V2RegHandoff::new());
        handoff.ensure_allocated(false, true);
        handoff.set_accepting(true);

        let register_color_active = Arc::new(AtomicBool::new(true));
        let depth_seen = Arc::new(AtomicUsize::new(0));
        let color_seen = Arc::new(AtomicUsize::new(0));
        let gathered_px_ok = Arc::new(AtomicBool::new(false));

        let d_cnt = Arc::clone(&depth_seen);
        let user_depth_cb: Arc<Mutex<Option<DepthCallback>>> =
            Arc::new(Mutex::new(Some(Box::new(move |frame| {
                assert!(frame.ir.is_none());
                assert_eq!(
                    frame.pixels.as_mm_f32().and_then(|s| s.first().copied()),
                    Some(1234.5_f32)
                );
                d_cnt.fetch_add(1, Ordering::AcqRel);
            }))));
        let user_color_cb: Arc<Mutex<Option<ColorCallback>>> = Arc::new(Mutex::new(None));
        let c_cnt = Arc::clone(&color_seen);
        let c_ok = Arc::clone(&gathered_px_ok);
        let user_registered_color_cb: Arc<Mutex<Option<ColorCallback>>> =
            Arc::new(Mutex::new(Some(Box::new(move |frame| {
                let bytes = frame.pixels.as_rgba8().unwrap_or(&[]);
                if bytes.len() >= 8 && bytes[0..4] == [7, 8, 9, 0xFF] && bytes[4..8] == [0, 0, 0, 0]
                {
                    c_ok.store(true, Ordering::Release);
                }
                c_cnt.fetch_add(1, Ordering::AcqRel);
            }))));

        let mut work = V2RegWorkBufs::new_empty();
        work.ensure_allocated(false, true);

        let w_handoff = Arc::clone(&handoff);
        let w_color = Arc::clone(&latest_color);
        let w_reg_active = Arc::clone(&register_color_active);
        let w_depth_cb = Arc::clone(&user_depth_cb);
        let w_color_cb = Arc::clone(&user_color_cb);
        let w_reg_cb = Arc::clone(&user_registered_color_cb);
        let dims = FrameDimensions::new(512, 424);
        let worker = std::thread::spawn(move || {
            run_v2_reg_worker(
                &w_handoff,
                &mut pipeline,
                &w_color,
                &w_depth_cb,
                &w_color_cb,
                &w_reg_cb,
                dims,
                false,
                &w_reg_active,
                true,
                &mut work,
            );
            (work, pipeline)
        });

        let mut depth_buf = vec![1234.5_f32; DEPTH_PIXELS];
        let mut ir_buf = Vec::new();
        let mut cdm_buf = vec![-1_i32; DEPTH_PIXELS];
        cdm_buf[0] = 42;
        handoff.submit_swap(
            FrameTimestamp {
                device_ticks: 1,
                monotonic_ns: Some(1_000),
                sequence: Some(1),
            },
            &mut depth_buf,
            &mut ir_buf,
            Some(&mut cdm_buf),
            false,
        );

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while color_seen.load(Ordering::Acquire) < 1 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(depth_seen.load(Ordering::Acquire), 1);
        assert_eq!(color_seen.load(Ordering::Acquire), 1);
        assert!(gathered_px_ok.load(Ordering::Acquire));

        // Now mute color registration: depth still arrives, registered color is skipped.
        register_color_active.store(false, Ordering::Release);
        depth_buf.fill(1234.5_f32);
        handoff.submit_swap(
            FrameTimestamp {
                device_ticks: 2,
                monotonic_ns: Some(2_000),
                sequence: Some(2),
            },
            &mut depth_buf,
            &mut ir_buf,
            None,
            false,
        );
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while depth_seen.load(Ordering::Acquire) < 2 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(depth_seen.load(Ordering::Acquire), 2);
        assert_eq!(color_seen.load(Ordering::Acquire), 1);

        handoff.request_stop();
        let _ = worker.join().map_err(|_| "worker panicked")?;
        Ok(())
    }
}
