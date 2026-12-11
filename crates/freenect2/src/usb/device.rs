#![forbid(unsafe_code)]

#[cfg(any(feature = "rusb", feature = "nusb"))]
use std::ops::Range;
#[cfg(any(feature = "rusb", feature = "nusb"))]
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
#[cfg(any(feature = "rusb", feature = "nusb"))]
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

use crate::calibration::{P0Tables, parse_color_camera_params, parse_ir_camera_params};
use crate::depth_packet_stream_parser::DepthPacketStats;
#[cfg(any(feature = "rusb", feature = "nusb"))]
use crate::depth_packet_stream_parser::DepthPacketStreamParser;
use crate::error::Freenect2Error;
#[cfg(test)]
use crate::error::UsbError;
use crate::protocol::{
    ColorSettingResponse, FirmwareCommand, FirmwareVersionResponse, parse_serial_number,
    parse_status_0x090000,
};
#[cfg(any(feature = "rusb", feature = "nusb"))]
use crate::rgb::RgbPacketProcessor;
use crate::rgb_packet_stream_parser::RgbPacketStats;
#[cfg(any(feature = "rusb", feature = "nusb"))]
use crate::rgb_packet_stream_parser::{RGB_STREAM_BUFFER_CAPACITY, RgbPacketStreamParser};
#[cfg(any(feature = "rusb", feature = "nusb"))]
use crate::tof_cpu::{
    CpuDepthPacketProcessor, DEPTH_PACKET_BYTES, DepthProcessorConfig, DepthProcessorParams,
};
#[cfg(any(feature = "rusb", feature = "nusb"))]
use crate::tof_kde::KdeDepthPacketProcessor;
#[cfg(feature = "wgpu")]
use crate::tof_wgpu::WgpuBackendOptions;
#[cfg(all(feature = "wgpu", any(feature = "rusb", feature = "nusb")))]
use crate::tof_wgpu::WgpuDepthPacketProcessor;
#[cfg(any(feature = "rusb", feature = "nusb"))]
use crate::types::DEPTH_PIXELS;
use crate::types::{ColorCameraParams, ColorSettingCommandType, IrCameraParams, LedSettings};
use crate::usb::command_transaction::{
    BulkTransport, DEFAULT_COMMAND_TIMEOUT, execute_command_transaction,
};
use crate::usb::control::{
    ControlTransport, EP_CMD_IN, EP_CMD_OUT, InterfaceState, MIN_IR_MAX_ISO_PACKET_SIZE, UsbControl,
};

#[cfg(any(feature = "rusb", feature = "nusb"))]
const OPEN_RETRY_ATTEMPTS: usize = 10;
#[cfg(any(feature = "rusb", feature = "nusb"))]
const OPEN_RETRY_DELAY: Duration = Duration::from_millis(100);
#[cfg(any(feature = "rusb", feature = "nusb"))]
const RESET_REENUMERATE_DELAY: Duration = Duration::from_secs(1);
const STATUS_POLL_ATTEMPTS: usize = 50;
const STATUS_POLL_DELAY: Duration = Duration::from_millis(100);

/// Lifecycle state of a Kinect v2 device (`Freenect2DeviceImpl::State`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceState {
    /// USB handle opened, interfaces not yet claimed/configured.
    Created,
    /// Interfaces claimed, power/delay configured, transfer pools ready (`Open`).
    Open,
    /// Calibration read and USB transfer pools active (`Streaming`).
    Streaming,
    /// Interfaces released and handle closed (`Closed`).
    Closed,
}

impl DeviceState {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Created => "Created",
            Self::Open => "Open",
            Self::Streaming => "Streaming",
            Self::Closed => "Closed",
        }
    }
}

/// Decoded `512x424` IR + depth frame delivered to the user callback.
#[derive(Debug, Clone, Copy)]
pub struct DepthFrame<'a> {
    /// Hardware frame sequence number.
    pub sequence: u32,
    /// Hardware frame timestamp (from the triggering sub-packet footer).
    pub timestamp: u32,
    /// Decoded `512x424` IR amplitude image (`f32`).
    pub ir: &'a [f32],
    /// Decoded `512x424` depth image in millimeters (`f32`, `0.0` / `NaN` when invalid).
    pub depth: &'a [f32],
}

/// Decoded `1920x1080` `BGRX` color frame delivered to the user callback.
#[derive(Debug, Clone, Copy)]
pub struct ColorFrame<'a> {
    /// Hardware frame sequence number.
    pub sequence: u32,
    /// Hardware frame timestamp.
    pub timestamp: u32,
    /// Reported color camera exposure.
    pub exposure: f32,
    /// Reported color camera gain.
    pub gain: f32,
    /// Reported color camera gamma.
    pub gamma: f32,
    /// Decoded `1920x1080` `BGRX` pixels (`8_294_400` bytes).
    pub bgrx: &'a [u8],
}

/// Aggregate USB stream assembly and decode telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StreamStats {
    /// Depth packet stream parser loss/error telemetry.
    pub depth: DepthPacketStats,
    /// RGB packet stream parser loss/error telemetry.
    pub rgb: RgbPacketStats,
    /// Depth `ToF` processing failures (`CpuDepthPacketProcessor::process`).
    pub depth_process_errors: u64,
    /// RGB JPEG decoding failures (`RgbPacketProcessor::process`).
    pub rgb_decode_errors: u64,
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
type DepthCallback = Box<dyn FnMut(DepthFrame<'_>) + Send>;
#[cfg(any(feature = "rusb", feature = "nusb"))]
type ColorCallback = Box<dyn FnMut(ColorFrame<'_>) + Send>;

/// Selection of the Kinect v2 `ToF` depth computation backend for `Freenect2Device`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DepthProcessorBackend {
    /// Reference scalar CPU `ToF` processor (`CpuDepthPacketProcessor`).
    #[default]
    Cpu,
    /// Extended-range (`> 4.5 m`) CPU Kernel Density Estimation phase unwrapping (`KdeDepthPacketProcessor`).
    Kde,
    /// GPU `wgpu` WGSL compute `ToF` processor (`WgpuDepthPacketProcessor`, requires `--features wgpu`).
    #[cfg(feature = "wgpu")]
    Wgpu(WgpuBackendOptions),
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
enum ActiveDepthProcessor {
    Cpu(Box<CpuDepthPacketProcessor>),
    Kde(Box<KdeDepthPacketProcessor>),
    #[cfg(feature = "wgpu")]
    Wgpu(Box<WgpuDepthPacketProcessor>),
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
impl ActiveDepthProcessor {
    fn configuration(&self) -> DepthProcessorConfig {
        match self {
            Self::Cpu(p) => p.configuration(),
            Self::Kde(p) => p.configuration(),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(p) => p.configuration(),
        }
    }

    fn set_configuration(&mut self, config: DepthProcessorConfig) {
        match self {
            Self::Cpu(p) => p.set_configuration(config),
            Self::Kde(p) => p.set_configuration(config),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(p) => p.set_configuration(config),
        }
    }

    fn parameters(&self) -> DepthProcessorParams {
        match self {
            Self::Cpu(p) => *p.parameters(),
            Self::Kde(p) => *p.parameters(),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(p) => *p.parameters(),
        }
    }

    fn set_parameters(&mut self, params: DepthProcessorParams) {
        match self {
            Self::Cpu(p) => p.set_parameters(params),
            Self::Kde(p) => p.set_parameters(params),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(p) => p.set_parameters(params),
        }
    }

    fn load_ir_camera_params(&mut self, params: IrCameraParams) -> Result<usize, Freenect2Error> {
        match self {
            Self::Cpu(p) => p.load_ir_camera_params(params),
            Self::Kde(p) => p.load_ir_camera_params(params),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(p) => p.load_ir_camera_params(params),
        }
    }

    fn load_p0_tables(&mut self, tables: &P0Tables) {
        match self {
            Self::Cpu(p) => p.load_p0_tables(tables),
            Self::Kde(p) => p.load_p0_tables(tables),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(p) => p.load_p0_tables(tables),
        }
    }

    fn process(
        &mut self,
        packet: &[u8],
        ir_out: &mut [f32],
        depth_out: &mut [f32],
    ) -> Result<(), Freenect2Error> {
        match self {
            Self::Cpu(p) => p.process(packet, ir_out, depth_out),
            Self::Kde(p) => p.process(packet, ir_out, depth_out),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(p) => p.process(packet, ir_out, depth_out),
        }
    }
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
trait HandoffBuffer: AsRef<[u8]> {
    fn alloc() -> Self;
    fn reset(&mut self);
    #[cfg(test)]
    fn write_from_slice(&mut self, src: &[u8]) -> bool;
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
impl HandoffBuffer for Box<[u8]> {
    fn alloc() -> Self {
        vec![0_u8; DEPTH_PACKET_BYTES].into_boxed_slice()
    }
    fn reset(&mut self) {}
    #[cfg(test)]
    fn write_from_slice(&mut self, src: &[u8]) -> bool {
        if src.len() != self.len() {
            return false;
        }
        self.copy_from_slice(src);
        true
    }
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
struct RgbHandoffBuf {
    buf: Box<[u8]>,
    range: Range<usize>,
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
impl AsRef<[u8]> for RgbHandoffBuf {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        &self.buf[self.range.clone()]
    }
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
impl HandoffBuffer for RgbHandoffBuf {
    fn alloc() -> Self {
        Self {
            buf: vec![0_u8; RGB_STREAM_BUFFER_CAPACITY].into_boxed_slice(),
            range: 0..0,
        }
    }
    fn reset(&mut self) {
        self.range = 0..0;
    }
    #[cfg(test)]
    fn write_from_slice(&mut self, src: &[u8]) -> bool {
        if src.len() > self.buf.len() {
            return false;
        }
        self.buf[..src.len()].copy_from_slice(src);
        self.range = 0..src.len();
        true
    }
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
struct PacketSlot<M, B> {
    stop: bool,
    has_packet: bool,
    meta: M,
    payload: B,
}

/// Zero-allocation 1-slot handoff from a USB callback thread to an async worker thread.
#[cfg(any(feature = "rusb", feature = "nusb"))]
struct PacketHandoff<M, B> {
    has_callback: AtomicBool,
    worker_busy: AtomicBool,
    slot: Mutex<PacketSlot<M, B>>,
    cv: Condvar,
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
impl<M: Copy + Default, B: HandoffBuffer> PacketHandoff<M, B> {
    fn new() -> Self {
        Self {
            has_callback: AtomicBool::new(false),
            worker_busy: AtomicBool::new(false),
            slot: Mutex::new(PacketSlot {
                stop: false,
                has_packet: false,
                meta: M::default(),
                payload: B::alloc(),
            }),
            cv: Condvar::new(),
        }
    }

    fn is_ready(&self) -> bool {
        self.has_callback.load(Ordering::Acquire) && !self.worker_busy.load(Ordering::Acquire)
    }

    fn set_has_callback(&self, has: bool) {
        self.has_callback.store(has, Ordering::Release);
    }

    fn reset_for_start(&self) {
        let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        guard.stop = false;
        guard.has_packet = false;
        guard.payload.reset();
        self.worker_busy.store(false, Ordering::Release);
    }

    #[cfg(test)]
    fn submit(&self, meta: M, data: &[u8]) {
        {
            let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            if guard.stop || !guard.payload.write_from_slice(data) {
                return;
            }
            guard.meta = meta;
            guard.has_packet = true;
            self.worker_busy.store(true, Ordering::Release);
        }
        self.cv.notify_one();
    }

    fn request_stop(&self) {
        {
            let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            guard.stop = true;
            guard.has_packet = false;
        }
        self.cv.notify_all();
    }

    fn take_into(&self, work_buf: &mut B) -> Option<M> {
        let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        while !guard.has_packet && !guard.stop {
            guard = self.cv.wait(guard).unwrap_or_else(PoisonError::into_inner);
        }
        if guard.stop {
            return None;
        }
        std::mem::swap(&mut guard.payload, work_buf);
        guard.has_packet = false;
        Some(guard.meta)
    }

    fn mark_idle(&self) {
        self.worker_busy.store(false, Ordering::Release);
    }
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
type DepthHandoff = PacketHandoff<(u32, u32), Box<[u8]>>;

#[cfg(any(feature = "rusb", feature = "nusb"))]
impl DepthHandoff {
    /// Zero-copy `O(1)` buffer-swap handoff from `DepthPacketStreamParser` to the depth worker.
    ///
    /// Eliminates the `2.98 MiB` memcpy under `self.slot`'s mutex on every 30 FPS depth frame.
    fn submit_swap(&self, meta: (u32, u32), parser_buf: &mut Box<[u8]>) {
        if parser_buf.len() != DEPTH_PACKET_BYTES {
            return;
        }
        {
            let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            if guard.stop || guard.payload.len() != DEPTH_PACKET_BYTES {
                return;
            }
            std::mem::swap(&mut guard.payload, parser_buf);
            guard.meta = meta;
            guard.has_packet = true;
            self.worker_busy.store(true, Ordering::Release);
        }
        self.cv.notify_one();
    }
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
struct IdleGuard<'a, M: Copy + Default, B: HandoffBuffer>(&'a PacketHandoff<M, B>);

#[cfg(any(feature = "rusb", feature = "nusb"))]
impl<M: Copy + Default, B: HandoffBuffer> Drop for IdleGuard<'_, M, B> {
    fn drop(&mut self) {
        self.0.mark_idle();
    }
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
struct DepthProcessorState {
    processor: ActiveDepthProcessor,
    ir_buf: Box<[f32]>,
    depth_buf: Box<[f32]>,
    callback: Option<DepthCallback>,
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
impl DepthProcessorState {
    fn new(config: DepthProcessorConfig) -> Self {
        let mut processor = CpuDepthPacketProcessor::uninitialized();
        processor.set_configuration(config);
        Self {
            processor: ActiveDepthProcessor::Cpu(Box::new(processor)),
            ir_buf: vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
            depth_buf: vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
            callback: None,
        }
    }

    fn process_packet(&mut self, sequence: u32, timestamp: u32, data: &[u8]) -> bool {
        if self
            .processor
            .process(data, &mut self.ir_buf, &mut self.depth_buf)
            .is_ok()
        {
            if let Some(cb) = self.callback.as_mut() {
                let frame = DepthFrame {
                    sequence,
                    timestamp,
                    ir: &self.ir_buf,
                    depth: &self.depth_buf,
                };
                return std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cb(frame)))
                    .is_ok();
            }
            true
        } else {
            false
        }
    }
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
struct DepthStreamState {
    parser: DepthPacketStreamParser,
    handoff: Arc<DepthHandoff>,
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
impl DepthStreamState {
    fn new(handoff: Arc<DepthHandoff>) -> Self {
        Self {
            parser: DepthPacketStreamParser::new(),
            handoff,
        }
    }

    fn on_data(&mut self, chunk: &[u8]) {
        let handoff = &self.handoff;
        self.parser.feed_with_ready_swap(
            chunk,
            || handoff.is_ready(),
            |sequence, timestamp, buf| {
                handoff.submit_swap((sequence, timestamp), buf);
            },
        );
    }
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
#[derive(Clone, Copy, Default)]
struct RgbPacketMeta {
    sequence: u32,
    timestamp: u32,
    exposure: f32,
    gain: f32,
    gamma: f32,
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
type RgbHandoff = PacketHandoff<RgbPacketMeta, RgbHandoffBuf>;

#[cfg(any(feature = "rusb", feature = "nusb"))]
impl RgbHandoff {
    /// Zero-copy `O(1)` buffer-swap handoff from `RgbPacketStreamParser` to the RGB worker.
    ///
    /// Swaps the `2 MiB` backing allocation in `O(1)` and transfers only `jpeg_range`, avoiding
    /// copying the JPEG payload under `self.slot`'s mutex.
    fn submit_swap(
        &self,
        meta: RgbPacketMeta,
        parser_buf: &mut Box<[u8]>,
        jpeg_range: Range<usize>,
    ) {
        if parser_buf.len() != RGB_STREAM_BUFFER_CAPACITY
            || jpeg_range.start > jpeg_range.end
            || jpeg_range.end > parser_buf.len()
        {
            return;
        }
        {
            let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            if guard.stop || guard.payload.buf.len() != RGB_STREAM_BUFFER_CAPACITY {
                return;
            }
            std::mem::swap(&mut guard.payload.buf, parser_buf);
            guard.payload.range = jpeg_range;
            guard.meta = meta;
            guard.has_packet = true;
            self.worker_busy.store(true, Ordering::Release);
        }
        self.cv.notify_one();
    }
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
struct RgbProcessorState {
    processor: RgbPacketProcessor,
    callback: Option<ColorCallback>,
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
impl RgbProcessorState {
    fn new() -> Self {
        Self {
            processor: RgbPacketProcessor::new(),
            callback: None,
        }
    }

    fn process_packet(&mut self, meta: RgbPacketMeta, jpeg: &[u8]) -> bool {
        if let Ok(bgrx) = self.processor.process(jpeg) {
            if let Some(cb) = self.callback.as_mut() {
                let frame = ColorFrame {
                    sequence: meta.sequence,
                    timestamp: meta.timestamp,
                    exposure: meta.exposure,
                    gain: meta.gain,
                    gamma: meta.gamma,
                    bgrx,
                };
                return std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cb(frame)))
                    .is_ok();
            }
            true
        } else {
            false
        }
    }
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
struct RgbStreamState {
    parser: RgbPacketStreamParser,
    handoff: Arc<RgbHandoff>,
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
impl RgbStreamState {
    fn new(handoff: Arc<RgbHandoff>) -> Self {
        Self {
            parser: RgbPacketStreamParser::new(),
            handoff,
        }
    }

    fn on_data(&mut self, chunk: &[u8]) {
        let handoff = &self.handoff;
        self.parser.feed_with_ready_swap(
            chunk,
            || handoff.is_ready(),
            |pkt| {
                handoff.submit_swap(
                    RgbPacketMeta {
                        sequence: pkt.sequence,
                        timestamp: pkt.timestamp,
                        exposure: pkt.exposure,
                        gain: pkt.gain,
                        gamma: pkt.gamma,
                    },
                    pkt.buf,
                    pkt.jpeg_range,
                );
            },
        );
    }
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
fn run_packet_worker<M: Copy + Default, B: HandoffBuffer, P>(
    handoff: &PacketHandoff<M, B>,
    proc_state: &Mutex<P>,
    errors: &AtomicU64,
    work_buf: &mut B,
    mut process: impl FnMut(&mut P, M, &[u8]) -> bool,
) {
    while let Some(meta) = handoff.take_into(work_buf) {
        let _idle = IdleGuard(handoff);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut guard = proc_state.lock().unwrap_or_else(PoisonError::into_inner);
            process(&mut guard, meta, work_buf.as_ref())
        }));
        if !matches!(res, Ok(true)) {
            errors.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
fn run_depth_worker(
    handoff: &DepthHandoff,
    proc_state: &Mutex<DepthProcessorState>,
    errors: &AtomicU64,
    work_buf: &mut Box<[u8]>,
) {
    run_packet_worker(
        handoff,
        proc_state,
        errors,
        work_buf,
        |s, (seq, ts), buf| s.process_packet(seq, ts, buf),
    );
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
fn run_rgb_worker(
    handoff: &RgbHandoff,
    proc_state: &Mutex<RgbProcessorState>,
    errors: &AtomicU64,
    work_buf: &mut RgbHandoffBuf,
) {
    run_packet_worker(handoff, proc_state, errors, work_buf, |s, meta, buf| {
        s.process_packet(meta, buf)
    });
}

/// Calibration and firmware metadata retrieved from the device during `start_streams`.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceCalibration {
    /// Device firmware version string (`FirmwareVersionResponse`).
    pub firmware_version: String,
    /// Serial number reported by firmware command `0x22 / 0x01`.
    pub protocol_serial: String,
    /// IR camera intrinsic & distortion parameters.
    pub ir_params: IrCameraParams,
    /// Color camera intrinsic & depth-to-color mapping parameters.
    pub color_params: ColorCameraParams,
    /// Vertically-flipped `P0` phase-offset tables.
    pub p0_tables: P0Tables,
}

/// Hardware-independent Kinect v2 USB protocol and lifecycle state machine (`Freenect2DeviceImpl`).
///
/// Encapsulates all USB 3.0 control sequences, command transactions, status polling, color/LED
/// settings, and Open/Streaming/Closed state transitions over [`ControlTransport`] +
/// [`BulkTransport`] so the entire state machine can be verified offline with mock transports.
pub struct DeviceController<T> {
    state: DeviceState,
    has_usb_interfaces: bool,
    usb_control: UsbControl<T>,
    command_seq: u32,
    cmd_scratch: Vec<u8>,
    cmd_timeout: Duration,
    status_poll_delay: Duration,
    serial: String,
    firmware_version: String,
    ir_params: Option<IrCameraParams>,
    color_params: Option<ColorCameraParams>,
}

impl<T: ControlTransport + BulkTransport> DeviceController<T> {
    /// Construct a new controller in [`DeviceState::Created`].
    #[must_use]
    pub fn new(transport: T, serial: String) -> Self {
        Self {
            state: DeviceState::Created,
            has_usb_interfaces: false,
            usb_control: UsbControl::new(transport),
            command_seq: 0,
            cmd_scratch: Vec::new(),
            cmd_timeout: DEFAULT_COMMAND_TIMEOUT,
            status_poll_delay: STATUS_POLL_DELAY,
            serial,
            firmware_version: "<unknown>".to_owned(),
            ir_params: None,
            color_params: None,
        }
    }

    /// Override status polling delay (for deterministic fast offline tests).
    pub const fn set_status_poll_delay(&mut self, delay: Duration) {
        self.status_poll_delay = delay;
    }

    /// Current lifecycle state.
    #[must_use]
    pub const fn state(&self) -> DeviceState {
        self.state
    }

    /// Device serial string.
    #[must_use]
    pub fn serial_number(&self) -> &str {
        &self.serial
    }

    /// Firmware version string (`"<unknown>"` before `start_streams`).
    #[must_use]
    pub fn firmware_version(&self) -> &str {
        &self.firmware_version
    }

    /// Cached IR camera calibration parameters, if loaded or overridden.
    #[must_use]
    pub const fn ir_camera_params(&self) -> Option<IrCameraParams> {
        self.ir_params
    }

    /// Cached color camera calibration parameters, if loaded or overridden.
    #[must_use]
    pub const fn color_camera_params(&self) -> Option<ColorCameraParams> {
        self.color_params
    }

    /// Override IR camera calibration parameters (`setIrCameraParams`).
    pub const fn set_ir_camera_params(&mut self, params: IrCameraParams) {
        self.ir_params = Some(params);
    }

    /// Override color camera calibration parameters (`setColorCameraParams`).
    pub const fn set_color_camera_params(&mut self, params: ColorCameraParams) {
        self.color_params = Some(params);
    }

    /// Borrow underlying USB transport.
    #[must_use]
    pub const fn transport(&self) -> &T {
        self.usb_control.transport()
    }

    /// Mutably borrow underlying USB transport.
    pub const fn transport_mut(&mut self) -> &mut T {
        self.usb_control.transport_mut()
    }

    const fn next_command_seq(&mut self) -> u32 {
        let seq = self.command_seq;
        self.command_seq = self.command_seq.wrapping_add(1);
        seq
    }

    fn execute(&mut self, cmd: FirmwareCommand) -> Result<&[u8], Freenect2Error> {
        execute_command_transaction(
            self.usb_control.transport_mut(),
            EP_CMD_IN,
            EP_CMD_OUT,
            self.cmd_timeout,
            cmd,
            &mut self.cmd_scratch,
        )?;
        Ok(&self.cmd_scratch)
    }

    /// Execute the `Freenect2DeviceImpl::open()` USB configuration and capability check sequence.
    ///
    /// Returns the `SuperSpeed` endpoint `0x84` `wBytesPerInterval` packet size (`>= 0x8400`).
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidDeviceState`] if not in [`DeviceState::Created`],
    /// [`Freenect2Error::IsoPacketSizeTooSmall`] if `wBytesPerInterval < 0x8400`, or
    /// [`Freenect2Error::Usb`] on USB failure.
    pub fn open(&mut self) -> Result<usize, Freenect2Error> {
        if self.state != DeviceState::Created {
            return Err(Freenect2Error::InvalidDeviceState {
                expected: DeviceState::Created.as_str(),
                actual: self.state.as_str(),
            });
        }

        self.usb_control.set_configuration()?;
        let claimed_now = if self.has_usb_interfaces {
            false
        } else {
            self.usb_control.claim_interfaces()?;
            self.has_usb_interfaces = true;
            true
        };

        let init_res = (|| -> Result<usize, Freenect2Error> {
            self.usb_control.set_isochronous_delay()?;
            self.usb_control
                .set_ir_interface_state(InterfaceState::Disabled)?;
            self.usb_control.enable_power_states()?;
            self.usb_control
                .set_video_transfer_function_state(InterfaceState::Disabled)?;

            let max_iso = self.usb_control.get_ir_max_iso_packet_size()?;
            if max_iso < MIN_IR_MAX_ISO_PACKET_SIZE {
                return Err(Freenect2Error::IsoPacketSizeTooSmall {
                    expected: MIN_IR_MAX_ISO_PACKET_SIZE,
                    actual: max_iso,
                });
            }
            Ok(max_iso)
        })();

        match init_res {
            Ok(max_iso) => {
                self.state = DeviceState::Open;
                Ok(max_iso)
            }
            Err(err) => {
                if claimed_now {
                    self.has_usb_interfaces = false;
                    let _ = self.usb_control.release_interfaces();
                }
                Err(err)
            }
        }
    }

    /// Execute the `Freenect2DeviceImpl::startStreams` firmware initialization & calibration
    /// sequence up to enabling streaming (`SetStreamEnabled`), returning parsed calibration data.
    ///
    /// Caller must submit USB transfer pools immediately afterwards and then call
    /// [`Self::mark_streaming`] (or [`Self::rollback_start_on_pool_error`] on submission failure).
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidDeviceState`] if not [`DeviceState::Open`], or any
    /// USB/protocol/calibration error encountered during initialization.
    pub fn start_streams_preamble(&mut self) -> Result<DeviceCalibration, Freenect2Error> {
        if self.state != DeviceState::Open {
            return Err(Freenect2Error::InvalidDeviceState {
                expected: DeviceState::Open.as_str(),
                actual: self.state.as_str(),
            });
        }

        self.usb_control
            .set_video_transfer_function_state(InterfaceState::Enabled)?;

        let seq = self.next_command_seq();
        let fw_resp = FirmwareVersionResponse::parse(
            self.execute(FirmwareCommand::ReadFirmwareVersions { sequence: seq })?,
        )?;
        self.firmware_version = fw_resp.to_version_string();

        let seq = self.next_command_seq();
        let _ = self.execute(FirmwareCommand::ReadHardwareInfo { sequence: seq })?;

        let seq = self.next_command_seq();
        let protocol_serial = parse_serial_number(
            self.execute(FirmwareCommand::ReadSerialNumber { sequence: seq })?,
        )?;

        let seq = self.next_command_seq();
        let ir_params = parse_ir_camera_params(
            self.execute(FirmwareCommand::ReadDepthCameraParameters { sequence: seq })?,
        )?;
        self.ir_params = Some(ir_params);

        let seq = self.next_command_seq();
        let p0_tables = P0Tables::from_command_response(
            self.execute(FirmwareCommand::ReadP0Tables { sequence: seq })?,
        )?;

        let seq = self.next_command_seq();
        let color_params = parse_color_camera_params(
            self.execute(FirmwareCommand::ReadRgbCameraParameters { sequence: seq })?,
        )?;
        self.color_params = Some(color_params);

        let seq = self.next_command_seq();
        let _ = self.execute(FirmwareCommand::SetModeEnabledWith0x00640064 { sequence: seq })?;
        let seq = self.next_command_seq();
        let _ = self.execute(FirmwareCommand::SetModeDisabled { sequence: seq })?;

        for _ in 0..STATUS_POLL_ATTEMPTS {
            let seq = self.next_command_seq();
            let status = parse_status_0x090000(
                self.execute(FirmwareCommand::ReadStatus0x090000 { sequence: seq })?,
            )?;
            if (status & 1) != 0 {
                break;
            }
            if !self.status_poll_delay.is_zero() {
                std::thread::sleep(self.status_poll_delay);
            }
        }

        let seq = self.next_command_seq();
        let _ = self.execute(FirmwareCommand::InitStreams { sequence: seq })?;

        self.usb_control
            .set_ir_interface_state(InterfaceState::Enabled)?;

        let seq = self.next_command_seq();
        let _ = parse_status_0x090000(
            self.execute(FirmwareCommand::ReadStatus0x090000 { sequence: seq })?,
        )?;

        let seq = self.next_command_seq();
        let _ = self.execute(FirmwareCommand::SetStreamEnabled { sequence: seq })?;

        Ok(DeviceCalibration {
            firmware_version: self.firmware_version.clone(),
            protocol_serial,
            ir_params,
            color_params,
            p0_tables,
        })
    }

    /// Transition state from [`DeviceState::Open`] to [`DeviceState::Streaming`].
    pub const fn mark_streaming(&mut self) {
        self.state = DeviceState::Streaming;
    }

    /// Best-effort rollback if transfer pool submission failed right after [`Self::start_streams_preamble`].
    pub fn rollback_start_on_pool_error(&mut self) {
        let _ = self
            .usb_control
            .set_ir_interface_state(InterfaceState::Disabled);
        let stop_seq = self.next_command_seq();
        let _ = self.execute(FirmwareCommand::Stop { sequence: stop_seq });
        let disable_seq = self.next_command_seq();
        let _ = self.execute(FirmwareCommand::SetStreamDisabled {
            sequence: disable_seq,
        });
        let _ = self
            .usb_control
            .set_video_transfer_function_state(InterfaceState::Disabled);
        self.state = DeviceState::Open;
    }

    /// Execute the `Freenect2DeviceImpl::stop()` USB and firmware teardown sequence (after pools
    /// have been cancelled).
    ///
    /// Transitions [`Self::state`] back to [`DeviceState::Open`] even if firmware teardown fails
    /// on a disconnected device so `Drop` does not re-attempt `stop()`.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidDeviceState`] if not in [`DeviceState::Streaming`], or
    /// any USB/protocol failure while stopping firmware streams.
    pub fn stop_streams_epilogue(&mut self) -> Result<(), Freenect2Error> {
        if self.state != DeviceState::Streaming {
            return Err(Freenect2Error::InvalidDeviceState {
                expected: DeviceState::Streaming.as_str(),
                actual: self.state.as_str(),
            });
        }

        // Transfer pools and worker threads are already stopped; transition state to `Open`
        // immediately so teardown errors on a disconnected device do not leave `Streaming`.
        self.state = DeviceState::Open;

        self.usb_control
            .set_ir_interface_state(InterfaceState::Disabled)?;

        let seqs = [
            FirmwareCommand::SetModeEnabledWith0x00640064 {
                sequence: self.next_command_seq(),
            },
            FirmwareCommand::SetModeDisabled {
                sequence: self.next_command_seq(),
            },
            FirmwareCommand::Stop {
                sequence: self.next_command_seq(),
            },
            FirmwareCommand::SetStreamDisabled {
                sequence: self.next_command_seq(),
            },
            FirmwareCommand::SetModeEnabled {
                sequence: self.next_command_seq(),
            },
            FirmwareCommand::SetModeDisabled {
                sequence: self.next_command_seq(),
            },
            FirmwareCommand::SetModeEnabled {
                sequence: self.next_command_seq(),
            },
            FirmwareCommand::SetModeDisabled {
                sequence: self.next_command_seq(),
            },
        ];
        for cmd in seqs {
            let _ = self.execute(cmd)?;
        }

        self.usb_control
            .set_video_transfer_function_state(InterfaceState::Disabled)?;
        Ok(())
    }

    /// Execute the `Freenect2DeviceImpl::close()` final commands and release claimed USB interfaces.
    ///
    /// Idempotent when already [`DeviceState::Closed`]. Note: caller must cancel any active
    /// transfer pools and call [`Self::stop_streams_epilogue`] before calling `close()` if
    /// streaming.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Usb`] if releasing claimed interfaces fails.
    pub fn close(&mut self) -> Result<(), Freenect2Error> {
        if self.state == DeviceState::Closed {
            return Ok(());
        }

        let seq = self.next_command_seq();
        let _ = self.execute(FirmwareCommand::SetModeEnabledWith0x00640064 { sequence: seq });
        let seq = self.next_command_seq();
        let _ = self.execute(FirmwareCommand::SetModeDisabled { sequence: seq });

        // Upstream `libfreenect2.cpp:1054-1063`: macOS requires sending `ShutdownCommand`
        // and waiting for device shutdown before releasing interfaces.
        #[cfg(target_os = "macos")]
        {
            let seq = self.next_command_seq();
            let _ = self.execute(FirmwareCommand::Shutdown { sequence: seq });
            if !self.status_poll_delay.is_zero() {
                std::thread::sleep(Duration::from_secs(4));
            }
        }

        let release_res = if self.has_usb_interfaces {
            self.has_usb_interfaces = false;
            self.usb_control.release_interfaces()
        } else {
            Ok(())
        };

        self.state = DeviceState::Closed;
        release_res
    }

    /// Configure fully-automatic color exposure (`setColorAutoExposure`).
    ///
    /// # Errors
    ///
    /// Propagates USB or protocol errors from [`crate::usb::CommandTransaction`].
    pub fn set_color_auto_exposure(
        &mut self,
        exposure_compensation: f32,
    ) -> Result<(), Freenect2Error> {
        self.set_color_setting_u32(ColorSettingCommandType::SetAcs, 0)?;
        self.set_color_setting_u32(ColorSettingCommandType::SetExposureMode, 0)?;
        self.set_color_setting_f32(
            ColorSettingCommandType::SetExposureCompensation,
            exposure_compensation,
        )
    }

    /// Configure flicker-free semi-auto color exposure (`setColorSemiAutoExposure`).
    ///
    /// # Errors
    ///
    /// Propagates USB or protocol errors from [`crate::usb::CommandTransaction`].
    pub fn set_color_semi_auto_exposure(
        &mut self,
        pseudo_exposure_time_ms: f32,
    ) -> Result<(), Freenect2Error> {
        self.set_color_setting_u32(ColorSettingCommandType::SetAcs, 0)?;
        self.set_color_setting_u32(ColorSettingCommandType::SetExposureMode, 3)?;
        self.set_color_setting_f32(
            ColorSettingCommandType::SetExposureTimeMs,
            pseudo_exposure_time_ms,
        )
    }

    /// Configure manual color exposure time and analog gain (`setColorManualExposure`).
    ///
    /// # Errors
    ///
    /// Propagates USB or protocol errors from [`crate::usb::CommandTransaction`].
    pub fn set_color_manual_exposure(
        &mut self,
        integration_time_ms: f32,
        analog_gain: f32,
    ) -> Result<(), Freenect2Error> {
        self.set_color_setting_u32(ColorSettingCommandType::SetAcs, 0)?;
        self.set_color_setting_u32(ColorSettingCommandType::SetExposureMode, 4)?;
        self.set_color_setting_f32(
            ColorSettingCommandType::SetIntegrationTime,
            integration_time_ms,
        )?;
        self.set_color_setting_f32(ColorSettingCommandType::SetAnalogGain, analog_gain)
    }

    /// Send an integer-valued color camera setting (`setColorSetting(cmd, uint32_t)`).
    ///
    /// # Errors
    ///
    /// Propagates USB or protocol errors from [`crate::usb::CommandTransaction`].
    pub fn set_color_setting_u32(
        &mut self,
        cmd: ColorSettingCommandType,
        value: u32,
    ) -> Result<(), Freenect2Error> {
        let _ = self.execute(FirmwareCommand::color_setting_u32(cmd, value))?;
        Ok(())
    }

    /// Send a floating-point color camera setting (`setColorSetting(cmd, float)`).
    ///
    /// # Errors
    ///
    /// Propagates USB or protocol errors from [`crate::usb::CommandTransaction`].
    pub fn set_color_setting_f32(
        &mut self,
        cmd: ColorSettingCommandType,
        value: f32,
    ) -> Result<(), Freenect2Error> {
        let _ = self.execute(FirmwareCommand::color_setting_f32(cmd, value))?;
        Ok(())
    }

    /// Query an integer-valued color camera setting (`getColorSetting`).
    ///
    /// # Errors
    ///
    /// Propagates USB or [`crate::error::ProtocolError`] if the response fails or is shorter than 16 bytes.
    pub fn get_color_setting(
        &mut self,
        cmd: ColorSettingCommandType,
    ) -> Result<u32, Freenect2Error> {
        let resp =
            ColorSettingResponse::parse(self.execute(FirmwareCommand::color_setting_u32(cmd, 0))?)?;
        Ok(resp.data)
    }

    /// Query a floating-point color camera setting (`getColorSettingFloat`).
    ///
    /// # Errors
    ///
    /// Propagates USB or [`crate::error::ProtocolError`] if the response fails or is shorter than 16 bytes.
    pub fn get_color_setting_float(
        &mut self,
        cmd: ColorSettingCommandType,
    ) -> Result<f32, Freenect2Error> {
        let resp =
            ColorSettingResponse::parse(self.execute(FirmwareCommand::color_setting_u32(cmd, 0))?)?;
        Ok(resp.data_f32())
    }

    /// Update a Kinect v2 indicator LED (`setLedStatus`).
    ///
    /// # Errors
    ///
    /// Propagates USB or protocol errors from [`crate::usb::CommandTransaction`].
    pub fn set_led_status(&mut self, led: LedSettings) -> Result<(), Freenect2Error> {
        let _ = self.execute(FirmwareCommand::LedSetting(led))?;
        Ok(())
    }
}

/// Shared `Arc<DeviceHandle<Context>>` wrapper implementing [`ControlTransport`] + [`BulkTransport`].
#[cfg(any(feature = "rusb", feature = "nusb"))]
mod live {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, PoisonError};
    use std::thread::{self, JoinHandle};
    use std::time::Duration;

    #[cfg(feature = "rusb")]
    use rusb::{Context, Device, DeviceHandle, UsbContext};

    use crate::calibration::P0Tables;
    use crate::error::{Freenect2Error, UsbError};
    use crate::tof_cpu::{
        CpuDepthPacketProcessor, DEPTH_PACKET_BYTES, DepthProcessorConfig, DepthProcessorParams,
    };
    use crate::tof_kde::{KdeDepthPacketProcessor, KdeParams};
    #[cfg(feature = "wgpu")]
    use crate::tof_wgpu::WgpuDepthPacketProcessor;
    use crate::types::{ColorCameraParams, ColorSettingCommandType, IrCameraParams, LedSettings};
    use crate::usb::command_transaction::BulkTransport;
    use crate::usb::control::{ControlTransport, EP_IR_IN, EP_RGB_IN};
    use crate::usb::discovery::Kinect2DeviceInfo;
    #[cfg(feature = "rusb")]
    use crate::usb::discovery::{check_libusb_version, enumerate_kinect2_devices, is_kinect2_ids};
    #[cfg(feature = "rusb")]
    use crate::usb::event_loop::EventLoop;
    #[cfg(feature = "nusb")]
    use crate::usb::nusb_backend::{
        NusbBulkPool, NusbHandleTransport, device_bus_number, enumerate_nusb_kinect2_devices,
        find_nusb_device_info, nusb_device_serial,
    };
    #[cfg(all(feature = "nusb", target_os = "linux"))]
    use crate::usb::nusb_iso::NusbIsoPool;
    use crate::usb::transfer_pool::TransferPoolConfig;
    #[cfg(feature = "rusb")]
    use crate::usb::transfer_pool::{TransferKind, TransferPool};

    use super::{
        ActiveDepthProcessor, ColorFrame, DepthFrame, DepthHandoff, DepthProcessorBackend,
        DepthProcessorState, DepthStreamState, DeviceController, DeviceState, HandoffBuffer,
        OPEN_RETRY_ATTEMPTS, OPEN_RETRY_DELAY, RESET_REENUMERATE_DELAY, RgbHandoff, RgbHandoffBuf,
        RgbProcessorState, RgbStreamState, StreamStats, run_depth_worker, run_rgb_worker,
    };

    /// USB transport backend used by [`Freenect2Context`].
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub enum UsbBackend {
        /// `libusb` via `rusb` (default backend supporting async bulk + cross-platform iso).
        #[cfg(feature = "rusb")]
        #[default]
        Rusb,
        /// Pure-Rust `nusb` backend (with pure-Rust Linux `usbdevfs` isochronous IR streaming).
        #[cfg(feature = "nusb")]
        #[cfg_attr(not(feature = "rusb"), default)]
        Nusb,
    }

    #[cfg(feature = "rusb")]
    struct RusbHandleTransport(Arc<DeviceHandle<Context>>);

    #[cfg(feature = "rusb")]
    impl ControlTransport for RusbHandleTransport {
        fn active_configuration(&self) -> Result<u8, Freenect2Error> {
            Ok(DeviceHandle::active_configuration(&self.0)?)
        }

        fn set_active_configuration(&mut self, config: u8) -> Result<(), Freenect2Error> {
            DeviceHandle::set_active_configuration(&self.0, config)?;
            Ok(())
        }

        fn claim_interface(&mut self, iface: u8) -> Result<(), Freenect2Error> {
            DeviceHandle::claim_interface(&self.0, iface)?;
            Ok(())
        }

        fn release_interface(&mut self, iface: u8) -> Result<(), Freenect2Error> {
            DeviceHandle::release_interface(&self.0, iface)?;
            Ok(())
        }

        fn set_alternate_setting(
            &mut self,
            iface: u8,
            alt_setting: u8,
        ) -> Result<(), Freenect2Error> {
            DeviceHandle::set_alternate_setting(&self.0, iface, alt_setting)?;
            Ok(())
        }

        fn write_control(
            &mut self,
            request_type: u8,
            request: u8,
            value: u16,
            index: u16,
            data: &[u8],
            timeout: Duration,
        ) -> Result<usize, Freenect2Error> {
            Ok(DeviceHandle::write_control(
                &self.0,
                request_type,
                request,
                value,
                index,
                data,
                timeout,
            )?)
        }

        fn ir_max_iso_packet_size(&self) -> Result<usize, Freenect2Error> {
            self.0.ir_max_iso_packet_size()
        }
    }

    #[cfg(feature = "rusb")]
    impl BulkTransport for RusbHandleTransport {
        fn write_bulk(
            &mut self,
            endpoint: u8,
            data: &[u8],
            timeout: Duration,
        ) -> Result<usize, Freenect2Error> {
            Ok(DeviceHandle::write_bulk(&self.0, endpoint, data, timeout)?)
        }

        fn read_bulk(
            &mut self,
            endpoint: u8,
            buf: &mut [u8],
            timeout: Duration,
        ) -> Result<usize, Freenect2Error> {
            Ok(DeviceHandle::read_bulk(&self.0, endpoint, buf, timeout)?)
        }
    }

    enum LiveTransport {
        #[cfg(feature = "rusb")]
        Rusb(RusbHandleTransport),
        #[cfg(feature = "nusb")]
        Nusb(NusbHandleTransport),
        #[cfg(test)]
        Mock(super::tests::MockUsbBackend),
    }

    impl LiveTransport {
        #[cfg(feature = "nusb")]
        #[allow(clippy::unnecessary_wraps)]
        fn as_nusb(&self) -> Option<&NusbHandleTransport> {
            match self {
                Self::Nusb(t) => Some(t),
                #[cfg(feature = "rusb")]
                Self::Rusb(_) => None,
                #[cfg(test)]
                Self::Mock(_) => None,
            }
        }
    }

    macro_rules! delegate_transport {
        ($self:expr, $t:ident => $body:expr) => {
            match $self {
                #[cfg(feature = "rusb")]
                Self::Rusb($t) => $body,
                #[cfg(feature = "nusb")]
                Self::Nusb($t) => $body,
                #[cfg(test)]
                Self::Mock($t) => $body,
            }
        };
    }

    impl ControlTransport for LiveTransport {
        fn active_configuration(&self) -> Result<u8, Freenect2Error> {
            delegate_transport!(self, t => t.active_configuration())
        }
        fn set_active_configuration(&mut self, config: u8) -> Result<(), Freenect2Error> {
            delegate_transport!(self, t => t.set_active_configuration(config))
        }
        fn claim_interface(&mut self, iface: u8) -> Result<(), Freenect2Error> {
            delegate_transport!(self, t => t.claim_interface(iface))
        }
        fn release_interface(&mut self, iface: u8) -> Result<(), Freenect2Error> {
            delegate_transport!(self, t => t.release_interface(iface))
        }
        fn set_alternate_setting(
            &mut self,
            iface: u8,
            alt_setting: u8,
        ) -> Result<(), Freenect2Error> {
            delegate_transport!(self, t => t.set_alternate_setting(iface, alt_setting))
        }
        fn write_control(
            &mut self,
            request_type: u8,
            request: u8,
            value: u16,
            index: u16,
            data: &[u8],
            timeout: Duration,
        ) -> Result<usize, Freenect2Error> {
            delegate_transport!(self, t => t.write_control(request_type, request, value, index, data, timeout))
        }
        fn ir_max_iso_packet_size(&self) -> Result<usize, Freenect2Error> {
            delegate_transport!(self, t => t.ir_max_iso_packet_size())
        }
    }

    impl BulkTransport for LiveTransport {
        fn write_bulk(
            &mut self,
            endpoint: u8,
            data: &[u8],
            timeout: Duration,
        ) -> Result<usize, Freenect2Error> {
            delegate_transport!(self, t => t.write_bulk(endpoint, data, timeout))
        }
        fn read_bulk(
            &mut self,
            endpoint: u8,
            buf: &mut [u8],
            timeout: Duration,
        ) -> Result<usize, Freenect2Error> {
            delegate_transport!(self, t => t.read_bulk(endpoint, buf, timeout))
        }
    }

    enum LiveTransferPool {
        #[cfg(feature = "rusb")]
        Rusb(TransferPool),
        #[cfg(feature = "nusb")]
        NusbBulk(NusbBulkPool),
        #[cfg(all(feature = "nusb", target_os = "linux"))]
        NusbIso(NusbIsoPool),
        #[cfg(all(feature = "nusb", not(target_os = "linux")))]
        Unsupported,
        #[cfg(test)]
        Mock { enabled: bool, fail_enable: bool },
    }

    macro_rules! delegate_pool {
        ($self:expr, $p:ident => $body:expr, unsupported => $unsup:expr, mock => |$en:pat_param, $fe:pat_param| $mbody:expr) => {
            match $self {
                #[cfg(feature = "rusb")]
                Self::Rusb($p) => $body,
                #[cfg(feature = "nusb")]
                Self::NusbBulk($p) => $body,
                #[cfg(all(feature = "nusb", target_os = "linux"))]
                Self::NusbIso($p) => $body,
                #[cfg(all(feature = "nusb", not(target_os = "linux")))]
                Self::Unsupported => $unsup,
                #[cfg(test)]
                Self::Mock {
                    enabled: $en,
                    fail_enable: $fe,
                } => $mbody,
            }
        };
    }

    impl LiveTransferPool {
        fn is_enabled(&self) -> bool {
            delegate_pool!(self, p => p.is_enabled(), unsupported => false, mock => |enabled, _| *enabled)
        }
        fn is_device_dead(&self) -> bool {
            delegate_pool!(self, p => p.is_device_dead(), unsupported => false, mock => |_, _| false)
        }
        fn enable_and_submit(&mut self) -> Result<(), Freenect2Error> {
            delegate_pool!(
                self,
                p => p.enable_and_submit(),
                unsupported => Err(Freenect2Error::Usb(UsbError::NotSupported)),
                mock => |enabled, fail_enable| {
                    if *fail_enable {
                        Err(Freenect2Error::TransferPoolSubmitFailed { endpoint: 0x84, count: 1 })
                    } else {
                        *enabled = true;
                        Ok(())
                    }
                }
            )
        }
        fn disable_and_cancel(&mut self) {
            delegate_pool!(self, p => p.disable_and_cancel(), unsupported => {}, mock => |enabled, _| *enabled = false);
        }
    }

    type OpenDeviceRegistry = Arc<Mutex<Vec<(u8, u8, String)>>>;

    pub(super) struct OpenRegistrationGuard {
        bus: u8,
        address: u8,
        registry: OpenDeviceRegistry,
    }

    impl OpenRegistrationGuard {
        fn update_serial(&self, serial: &str) {
            let mut list = self.registry.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(entry) = list
                .iter_mut()
                .find(|(b, a, _)| *b == self.bus && *a == self.address)
            {
                serial.clone_into(&mut entry.2);
            }
        }
    }

    impl Drop for OpenRegistrationGuard {
        fn drop(&mut self) {
            let mut list = self.registry.lock().unwrap_or_else(PoisonError::into_inner);
            list.retain(|(b, a, _)| !(*b == self.bus && *a == self.address));
        }
    }

    enum ContextBackend {
        #[cfg(feature = "rusb")]
        Rusb {
            usb: Context,
            event_loop: Arc<EventLoop>,
        },
        #[cfg(feature = "nusb")]
        Nusb,
    }

    /// Top-level Kinect v2 USB driver context (`libfreenect2::Freenect2`).
    ///
    /// Manages the active USB backend ([`UsbBackend::Rusb`] or [`UsbBackend::Nusb`]) and tracks
    /// currently opened devices to match `Freenect2Impl`. Under [`UsbBackend::Rusb`], the
    /// background USB event loop is reference-counted and kept alive by any open
    /// [`Freenect2Device`] even if the [`Freenect2Context`] is dropped first.
    pub struct Freenect2Context {
        backend: ContextBackend,
        open_registry: OpenDeviceRegistry,
    }

    impl Freenect2Context {
        /// Initialize a driver context with the crate's default [`UsbBackend`].
        ///
        /// # Errors
        ///
        /// Returns [`Freenect2Error::UnsupportedLibusbVersion`] or [`Freenect2Error::Usb`].
        pub fn new() -> Result<Self, Freenect2Error> {
            Self::with_backend(UsbBackend::default())
        }

        /// Initialize a driver context using a specific [`UsbBackend`].
        ///
        /// # Errors
        ///
        /// Returns [`Freenect2Error::UnsupportedLibusbVersion`] or [`Freenect2Error::Usb`].
        pub fn with_backend(backend: UsbBackend) -> Result<Self, Freenect2Error> {
            let inner = match backend {
                #[cfg(feature = "rusb")]
                UsbBackend::Rusb => {
                    check_libusb_version(&rusb::version())?;
                    let usb = Context::new()?;
                    let mut event_loop = EventLoop::new();
                    event_loop.start(&usb);
                    ContextBackend::Rusb {
                        usb,
                        event_loop: Arc::new(event_loop),
                    }
                }
                #[cfg(feature = "nusb")]
                UsbBackend::Nusb => ContextBackend::Nusb,
            };
            Ok(Self {
                backend: inner,
                open_registry: Arc::new(Mutex::new(Vec::new())),
            })
        }

        #[cfg(all(test, feature = "rusb"))]
        #[allow(clippy::unnecessary_wraps)]
        pub(super) fn event_loop_arc(&self) -> Option<Arc<EventLoop>> {
            match &self.backend {
                ContextBackend::Rusb { event_loop, .. } => Some(Arc::clone(event_loop)),
                #[cfg(feature = "nusb")]
                ContextBackend::Nusb => None,
            }
        }

        /// Return the active [`UsbBackend`] used by this context.
        #[must_use]
        pub const fn backend(&self) -> UsbBackend {
            match &self.backend {
                #[cfg(feature = "rusb")]
                ContextBackend::Rusb { .. } => UsbBackend::Rusb,
                #[cfg(feature = "nusb")]
                ContextBackend::Nusb => UsbBackend::Nusb,
            }
        }

        /// Enumerate connected Kinect v2 devices (`045e:02d8` / `045e:02c4`) with USB serial numbers.
        ///
        /// # Errors
        ///
        /// Returns [`Freenect2Error::Usb`] if USB device enumeration fails.
        pub fn enumerate_devices(&self) -> Result<Vec<Kinect2DeviceInfo>, Freenect2Error> {
            let open_snapshot = self
                .open_registry
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone();
            match &self.backend {
                #[cfg(feature = "rusb")]
                ContextBackend::Rusb { usb, .. } => enumerate_kinect2_devices(usb, &open_snapshot),
                #[cfg(feature = "nusb")]
                ContextBackend::Nusb => enumerate_nusb_kinect2_devices(&open_snapshot),
            }
        }

        /// Count connected Kinect v2 devices.
        ///
        /// # Errors
        ///
        /// Returns [`Freenect2Error::Usb`] if enumeration fails.
        pub fn num_devices(&self) -> Result<usize, Freenect2Error> {
            Ok(self.enumerate_devices()?.len())
        }

        /// Read the USB serial number string for device `index`.
        ///
        /// # Errors
        ///
        /// Returns [`Freenect2Error::DeviceNotFound`] if `index` is out of range, or [`Freenect2Error::Usb`].
        pub fn get_device_serial_number(&self, index: usize) -> Result<String, Freenect2Error> {
            let devs = self.enumerate_devices()?;
            devs.into_iter()
                .nth(index)
                .map(|d| d.serial)
                .ok_or_else(|| {
                    Freenect2Error::DeviceNotFound(format!("no Kinect v2 at index {index}"))
                })
        }

        /// Open the first connected Kinect v2 device (`Freenect2::openDefaultDevice`).
        ///
        /// # Errors
        ///
        /// Returns [`Freenect2Error::DeviceNotFound`] if none are connected, or a USB/open error.
        pub fn open_default_device(&self) -> Result<Freenect2Device, Freenect2Error> {
            self.open_device(0)
        }

        /// Open a connected Kinect v2 device by enumeration index (`Freenect2::openDevice(int)`).
        ///
        /// # Errors
        ///
        /// Returns [`Freenect2Error::DeviceNotFound`], [`Freenect2Error::DeviceAlreadyOpen`],
        /// [`Freenect2Error::IsoPacketSizeTooSmall`], or [`Freenect2Error::Usb`].
        pub fn open_device(&self, index: usize) -> Result<Freenect2Device, Freenect2Error> {
            let info_list = self.enumerate_devices()?;
            let info = info_list.get(index).ok_or_else(|| {
                Freenect2Error::DeviceNotFound(format!("no Kinect v2 at index {index}"))
            })?;
            self.open_by_bus_address(
                info.bus_number,
                info.device_address,
                Some(&info.serial),
                true,
            )
        }

        /// Open a connected Kinect v2 device matching `serial` (`Freenect2::openDevice(serial)`).
        ///
        /// # Errors
        ///
        /// Returns [`Freenect2Error::DeviceNotFound`] if no device matches `serial`, or a USB error.
        pub fn open_device_by_serial(
            &self,
            serial: &str,
        ) -> Result<Freenect2Device, Freenect2Error> {
            let info_list = self.enumerate_devices()?;
            let info = info_list
                .iter()
                .find(|info| info.serial == serial)
                .ok_or_else(|| {
                    Freenect2Error::DeviceNotFound(format!("no Kinect v2 with serial {serial}"))
                })?;
            self.open_by_bus_address(info.bus_number, info.device_address, Some(serial), true)
        }

        /// Pump pending USB events on the context manually if desired (`handle_events`).
        ///
        /// Under [`UsbBackend::Nusb`], each active transfer pool drives its own transfer thread,
        /// so `process_events` is a fast no-op.
        ///
        /// # Errors
        ///
        /// Returns [`Freenect2Error::Usb`] on `libusb` event error.
        pub fn process_events(&self, timeout: Option<Duration>) -> Result<(), Freenect2Error> {
            match &self.backend {
                #[cfg(feature = "rusb")]
                ContextBackend::Rusb { usb, .. } => {
                    usb.handle_events(timeout)?;
                    Ok(())
                }
                #[cfg(feature = "nusb")]
                ContextBackend::Nusb => {
                    let _ = timeout;
                    Ok(())
                }
            }
        }

        pub(super) fn reserve_open_guard(
            &self,
            bus: u8,
            address: u8,
            serial: String,
        ) -> Result<OpenRegistrationGuard, Freenect2Error> {
            let mut list = self
                .open_registry
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if list.iter().any(|(b, a, _)| *b == bus && *a == address) {
                return Err(Freenect2Error::DeviceAlreadyOpen { bus, address });
            }
            list.push((bus, address, serial));
            Ok(OpenRegistrationGuard {
                bus,
                address,
                registry: Arc::clone(&self.open_registry),
            })
        }

        fn open_by_bus_address(
            &self,
            bus: u8,
            address: u8,
            expected_serial: Option<&str>,
            attempting_reset: bool,
        ) -> Result<Freenect2Device, Freenect2Error> {
            // Atomically reserve `(bus, address)` before opening to eliminate the TOCTOU race
            // when `Freenect2Context` is accessed concurrently.
            let guard = self.reserve_open_guard(
                bus,
                address,
                expected_serial.unwrap_or_default().to_owned(),
            )?;

            match &self.backend {
                #[cfg(feature = "rusb")]
                ContextBackend::Rusb { usb, event_loop } => self.open_rusb_device(
                    usb,
                    event_loop,
                    bus,
                    address,
                    expected_serial,
                    attempting_reset,
                    guard,
                ),
                #[cfg(feature = "nusb")]
                ContextBackend::Nusb => {
                    self.open_nusb_device(bus, address, expected_serial, attempting_reset, guard)
                }
            }
        }

        #[cfg(feature = "rusb")]
        #[allow(clippy::too_many_arguments)]
        fn open_rusb_device(
            &self,
            usb: &Context,
            event_loop: &Arc<EventLoop>,
            bus: u8,
            address: u8,
            expected_serial: Option<&str>,
            attempting_reset: bool,
            guard: OpenRegistrationGuard,
        ) -> Result<Freenect2Device, Freenect2Error> {
            let dev = find_rusb_device(usb, bus, address)?;
            let desc = dev.device_descriptor()?;
            let handle = open_with_retries(|| dev.open())?;
            let serial = handle
                .read_serial_number_string_ascii(&desc)
                .unwrap_or_default();
            verify_device_serial(&serial, expected_serial, bus, address, &guard)?;

            if attempting_reset {
                match handle.reset() {
                    Ok(()) => {}
                    Err(rusb::Error::NotFound) => {
                        drop(handle);
                        drop(guard);
                        return self.reopen_after_reset(&serial, bus, address);
                    }
                    Err(err) => return Err(err.into()),
                }
            }

            let handle_arc = Arc::new(handle);
            let transport = LiveTransport::Rusb(RusbHandleTransport(Arc::clone(&handle_arc)));
            build_freenect2_device(
                transport,
                serial,
                guard,
                Some(Arc::clone(event_loop)),
                |_t, cfg, rgb_state, depth_state| {
                    let rgb_pool = LiveTransferPool::Rusb(TransferPool::allocate(
                        usb.clone(),
                        Arc::clone(&handle_arc),
                        EP_RGB_IN,
                        cfg.rgb_num_xfers,
                        TransferKind::Bulk {
                            transfer_size: cfg.rgb_xfer_size,
                        },
                        move |chunk| {
                            rgb_state
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .on_data(chunk);
                        },
                    )?);
                    let ir_pool = LiveTransferPool::Rusb(TransferPool::allocate_batched(
                        usb.clone(),
                        Arc::clone(&handle_arc),
                        EP_IR_IN,
                        cfg.ir_num_xfers,
                        TransferKind::Isochronous {
                            num_packets: cfg.ir_pkts_per_xfer,
                            packet_size: cfg.ir_pkt_size,
                        },
                        move |batch| {
                            let mut guard =
                                depth_state.lock().unwrap_or_else(PoisonError::into_inner);
                            for &chunk in batch {
                                guard.on_data(chunk);
                            }
                        },
                    )?);
                    Ok((rgb_pool, ir_pool))
                },
            )
        }

        #[cfg(feature = "nusb")]
        fn open_nusb_device(
            &self,
            bus: u8,
            address: u8,
            expected_serial: Option<&str>,
            attempting_reset: bool,
            guard: OpenRegistrationGuard,
        ) -> Result<Freenect2Device, Freenect2Error> {
            #[cfg(not(target_os = "windows"))]
            use nusb::MaybeFuture;

            let info = find_nusb_device_info(bus, address)?;
            let serial = nusb_device_serial(&info).unwrap_or_default();
            verify_device_serial(&serial, expected_serial, bus, address, &guard)?;
            let actual_bus = device_bus_number(&info);
            let actual_addr = info.device_address();
            let dev = open_with_retries(|| info.open().wait())?;

            #[cfg(target_os = "linux")]
            if attempting_reset {
                match dev.reset().wait() {
                    Ok(()) => {}
                    Err(err) => {
                        let mapped = UsbError::from(err);
                        if matches!(mapped, UsbError::NoDevice | UsbError::NotFound) {
                            drop(dev);
                            drop(guard);
                            return self.reopen_after_reset(&serial, actual_bus, actual_addr);
                        }
                        return Err(mapped.into());
                    }
                }
            }
            #[cfg(all(not(target_os = "linux"), not(target_os = "windows")))]
            if attempting_reset {
                let _ = dev.reset().wait();
                drop(dev);
                drop(guard);
                return self.reopen_after_reset(&serial, actual_bus, actual_addr);
            }
            #[cfg(target_os = "windows")]
            let _ = attempting_reset;

            let transport =
                LiveTransport::Nusb(NusbHandleTransport::new(dev, actual_bus, actual_addr));
            build_freenect2_device(
                transport,
                serial,
                guard,
                #[cfg(feature = "rusb")]
                None,
                |t, cfg, rgb_state, depth_state| {
                    let Some(nusb_transport) = t.as_nusb() else {
                        return Err(Freenect2Error::Usb(UsbError::InvalidParam));
                    };
                    let iface0 = nusb_transport.interface0_clone()?;
                    let rgb_pool = LiveTransferPool::NusbBulk(NusbBulkPool::allocate(
                        &iface0,
                        EP_RGB_IN,
                        cfg.rgb_num_xfers,
                        cfg.rgb_xfer_size,
                        move |chunk| {
                            rgb_state
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .on_data(chunk);
                        },
                    )?);
                    #[cfg(target_os = "linux")]
                    let ir_pool = LiveTransferPool::NusbIso(NusbIsoPool::allocate(
                        nusb_transport.ir_fd_clone()?,
                        EP_IR_IN,
                        cfg.ir_num_xfers,
                        cfg.ir_pkts_per_xfer,
                        cfg.ir_pkt_size,
                        move |batch| {
                            let mut guard =
                                depth_state.lock().unwrap_or_else(PoisonError::into_inner);
                            for &chunk in batch {
                                guard.on_data(chunk);
                            }
                        },
                    )?);
                    #[cfg(not(target_os = "linux"))]
                    let ir_pool = {
                        let _ = depth_state;
                        LiveTransferPool::Unsupported
                    };
                    Ok((rgb_pool, ir_pool))
                },
            )
        }

        fn reopen_after_reset(
            &self,
            serial: &str,
            expected_bus: u8,
            expected_addr: u8,
        ) -> Result<Freenect2Device, Freenect2Error> {
            std::thread::sleep(RESET_REENUMERATE_DELAY);
            let devs = self.enumerate_devices()?;
            let target = if serial.is_empty() {
                devs.iter()
                    .find(|d| d.bus_number == expected_bus && d.device_address == expected_addr)
            } else {
                devs.iter().find(|d| d.serial == serial)
            }
            .ok_or_else(|| {
                Freenect2Error::DeviceNotFound("Kinect v2 did not reappear after USB reset".into())
            })?;
            self.open_by_bus_address(
                target.bus_number,
                target.device_address,
                (!serial.is_empty()).then_some(serial),
                false,
            )
        }
    }

    fn verify_device_serial(
        serial: &str,
        expected_serial: Option<&str>,
        bus: u8,
        address: u8,
        guard: &OpenRegistrationGuard,
    ) -> Result<(), Freenect2Error> {
        if let Some(expected) = expected_serial
            && !expected.is_empty()
            && !serial.is_empty()
            && serial != expected
        {
            return Err(Freenect2Error::DeviceNotFound(format!(
                "Kinect v2 at @{bus}:{address} has serial {serial}, expected {expected}"
            )));
        }
        if !serial.is_empty() {
            guard.update_serial(serial);
        }
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    fn build_freenect2_device(
        transport: LiveTransport,
        serial: String,
        guard: OpenRegistrationGuard,
        #[cfg(feature = "rusb")] event_loop: Option<Arc<EventLoop>>,
        make_pools: impl FnOnce(
            &LiveTransport,
            TransferPoolConfig,
            Arc<Mutex<RgbStreamState>>,
            Arc<Mutex<DepthStreamState>>,
        ) -> Result<(LiveTransferPool, LiveTransferPool), Freenect2Error>,
    ) -> Result<Freenect2Device, Freenect2Error> {
        let mut controller = DeviceController::new(transport, serial);
        let max_iso_pkt = controller.open()?;
        let pool_cfg = TransferPoolConfig::from_env(max_iso_pkt);

        let depth_handoff = Arc::new(DepthHandoff::new());
        let rgb_handoff = Arc::new(RgbHandoff::new());
        let depth_state = Arc::new(Mutex::new(DepthStreamState::new(Arc::clone(
            &depth_handoff,
        ))));
        let rgb_state = Arc::new(Mutex::new(RgbStreamState::new(Arc::clone(&rgb_handoff))));
        let (rgb_pool, ir_pool) = make_pools(
            controller.transport(),
            pool_cfg,
            Arc::clone(&rgb_state),
            Arc::clone(&depth_state),
        )?;

        Ok(Freenect2Device::from_parts(
            controller,
            rgb_pool,
            ir_pool,
            depth_state,
            rgb_state,
            depth_handoff,
            rgb_handoff,
            guard,
            #[cfg(feature = "rusb")]
            event_loop,
        ))
    }

    #[cfg(feature = "rusb")]
    fn find_rusb_device(
        usb: &Context,
        bus: u8,
        address: u8,
    ) -> Result<Device<Context>, Freenect2Error> {
        let devices = usb.devices()?;
        for dev in devices.iter() {
            let Ok(desc) = dev.device_descriptor() else {
                continue;
            };
            if !is_kinect2_ids(desc.vendor_id(), desc.product_id()) {
                continue;
            }
            if dev.bus_number() == bus && dev.address() == address {
                return Ok(dev);
            }
        }
        Err(Freenect2Error::DeviceNotFound(format!(
            "no Kinect v2 at @{bus}:{address}"
        )))
    }

    fn open_with_retries<H, E>(mut op: impl FnMut() -> Result<H, E>) -> Result<H, Freenect2Error>
    where
        UsbError: From<E>,
    {
        let mut last_err = UsbError::Other("open failed".to_owned());
        for attempt in 0..OPEN_RETRY_ATTEMPTS {
            match op() {
                Ok(handle) => return Ok(handle),
                Err(err) => {
                    let mapped = UsbError::from(err);
                    if matches!(mapped, UsbError::Access | UsbError::NoDevice) {
                        return Err(mapped.into());
                    }
                    last_err = mapped;
                    if attempt + 1 < OPEN_RETRY_ATTEMPTS {
                        std::thread::sleep(OPEN_RETRY_DELAY);
                    }
                }
            }
        }
        Err(last_err.into())
    }

    /// An opened live Kinect v2 USB 3.0 device (`libfreenect2::Freenect2Device`).
    ///
    /// Field drop order ensures transfer pools and worker threads are always torn down before
    /// `controller` releases USB interfaces and before `_event_loop` stops.
    pub struct Freenect2Device {
        rgb_pool: Option<LiveTransferPool>,
        ir_pool: Option<LiveTransferPool>,
        depth_worker: Option<JoinHandle<Box<[u8]>>>,
        rgb_worker: Option<JoinHandle<RgbHandoffBuf>>,
        controller: DeviceController<LiveTransport>,
        depth_state: Arc<Mutex<DepthStreamState>>,
        rgb_state: Arc<Mutex<RgbStreamState>>,
        depth_handoff: Arc<DepthHandoff>,
        rgb_handoff: Arc<RgbHandoff>,
        depth_proc: Arc<Mutex<DepthProcessorState>>,
        rgb_proc: Arc<Mutex<RgbProcessorState>>,
        depth_process_errors: Arc<AtomicU64>,
        rgb_decode_errors: Arc<AtomicU64>,
        depth_work_buf: Option<Box<[u8]>>,
        rgb_work_buf: Option<RgbHandoffBuf>,
        p0_tables: Option<P0Tables>,
        _registry_guard: OpenRegistrationGuard,
        #[cfg(feature = "rusb")]
        _event_loop: Option<Arc<EventLoop>>,
    }

    impl Freenect2Device {
        #[allow(clippy::too_many_arguments)]
        fn from_parts(
            controller: DeviceController<LiveTransport>,
            rgb_pool: LiveTransferPool,
            ir_pool: LiveTransferPool,
            depth_state: Arc<Mutex<DepthStreamState>>,
            rgb_state: Arc<Mutex<RgbStreamState>>,
            depth_handoff: Arc<DepthHandoff>,
            rgb_handoff: Arc<RgbHandoff>,
            registry_guard: OpenRegistrationGuard,
            #[cfg(feature = "rusb")] event_loop: Option<Arc<EventLoop>>,
        ) -> Self {
            Self {
                rgb_pool: Some(rgb_pool),
                ir_pool: Some(ir_pool),
                depth_worker: None,
                rgb_worker: None,
                controller,
                depth_state,
                rgb_state,
                depth_handoff,
                rgb_handoff,
                depth_proc: Arc::new(Mutex::new(DepthProcessorState::new(
                    DepthProcessorConfig::default(),
                ))),
                rgb_proc: Arc::new(Mutex::new(RgbProcessorState::new())),
                depth_process_errors: Arc::new(AtomicU64::new(0)),
                rgb_decode_errors: Arc::new(AtomicU64::new(0)),
                depth_work_buf: Some(vec![0_u8; DEPTH_PACKET_BYTES].into_boxed_slice()),
                rgb_work_buf: Some(RgbHandoffBuf::alloc()),
                p0_tables: None,
                _registry_guard: registry_guard,
                #[cfg(feature = "rusb")]
                _event_loop: event_loop,
            }
        }

        /// Current lifecycle state (`Created`, `Open`, `Streaming`, `Closed`).
        #[must_use]
        pub const fn state(&self) -> DeviceState {
            self.controller.state()
        }

        /// Device serial number (read from USB descriptor and verified against firmware response on start).
        #[must_use]
        pub fn serial_number(&self) -> &str {
            self.controller.serial_number()
        }

        /// Firmware version string (`"<unknown>"` until [`Self::start`] / [`Self::start_streams`]).
        #[must_use]
        pub fn firmware_version(&self) -> &str {
            self.controller.firmware_version()
        }

        /// IR camera intrinsic & distortion parameters (populated after [`Self::start`]).
        #[must_use]
        pub const fn ir_camera_params(&self) -> Option<IrCameraParams> {
            self.controller.ir_camera_params()
        }

        /// Color camera intrinsic & depth-to-color mapping parameters (populated after [`Self::start`]).
        #[must_use]
        pub const fn color_camera_params(&self) -> Option<ColorCameraParams> {
            self.controller.color_camera_params()
        }

        /// Vertically-flipped `P0` phase-offset tables read from the device (populated after [`Self::start`]).
        #[must_use]
        pub const fn p0_tables(&self) -> Option<&P0Tables> {
            self.p0_tables.as_ref()
        }

        /// Override IR camera calibration parameters and update the depth processor `X`/`Z` tables.
        ///
        /// # Errors
        ///
        /// Returns [`Freenect2Error::InvalidIrCameraParams`] if parameters are non-finite or zero.
        pub fn set_ir_camera_params(
            &mut self,
            params: IrCameraParams,
        ) -> Result<(), Freenect2Error> {
            let mut guard = self
                .depth_proc
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let _ = guard.processor.load_ir_camera_params(params)?;
            drop(guard);
            self.controller.set_ir_camera_params(params);
            Ok(())
        }

        /// Override color camera calibration parameters.
        pub const fn set_color_camera_params(&mut self, params: ColorCameraParams) {
            self.controller.set_color_camera_params(params);
        }

        /// Current depth `ToF` clipping range and filter configuration.
        #[must_use]
        pub fn depth_configuration(&self) -> DepthProcessorConfig {
            let guard = self
                .depth_proc
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            guard.processor.configuration()
        }

        /// Update depth `ToF` clipping range and filter configuration (`setConfiguration`).
        pub fn set_depth_configuration(&mut self, config: DepthProcessorConfig) {
            let mut guard = self
                .depth_proc
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            guard.processor.set_configuration(config);
        }

        /// Update low-level depth `ToF` algorithm parameters (`DepthPacketProcessor::Parameters`).
        pub fn set_depth_parameters(&mut self, params: DepthProcessorParams) {
            let mut guard = self
                .depth_proc
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            guard.processor.set_parameters(params);
        }

        /// Enable or disable `zune-jpeg` strict conformance checks for RGB JPEG decoding.
        pub fn set_rgb_strict_mode(&mut self, strict_mode: bool) {
            let mut guard = self.rgb_proc.lock().unwrap_or_else(PoisonError::into_inner);
            guard.processor.set_strict_mode(strict_mode);
        }

        /// Select the `ToF` depth backend (`Cpu` or `--features wgpu` GPU compute) before calling
        /// [`Self::start`] / [`Self::start_streams`].
        ///
        /// Preserves current [`DepthProcessorConfig`], [`DepthProcessorParams`], and any loaded
        /// calibration tables.
        ///
        /// # Errors
        ///
        /// Returns [`Freenect2Error::InvalidDeviceState`] if already streaming, or GPU adapter/device
        /// errors when initializing `Wgpu`.
        pub fn set_depth_backend(
            &mut self,
            backend: DepthProcessorBackend,
        ) -> Result<(), Freenect2Error> {
            if self.controller.state() == DeviceState::Streaming {
                return Err(Freenect2Error::InvalidDeviceState {
                    expected: DeviceState::Open.as_str(),
                    actual: DeviceState::Streaming.as_str(),
                });
            }
            let ir_override = self.controller.ir_camera_params();
            let mut guard = self
                .depth_proc
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let cfg = guard.processor.configuration();
            let params = guard.processor.parameters();
            let mut next = match backend {
                DepthProcessorBackend::Cpu => {
                    let mut proc = CpuDepthPacketProcessor::uninitialized();
                    proc.set_configuration(cfg);
                    proc.set_parameters(params);
                    ActiveDepthProcessor::Cpu(Box::new(proc))
                }
                DepthProcessorBackend::Kde => {
                    let mut proc = KdeDepthPacketProcessor::uninitialized();
                    proc.set_configuration(cfg);
                    proc.set_parameters(params);
                    ActiveDepthProcessor::Kde(Box::new(proc))
                }
                #[cfg(feature = "wgpu")]
                DepthProcessorBackend::Wgpu(options) => {
                    let mut proc = WgpuDepthPacketProcessor::uninitialized_with_options(options)?;
                    proc.set_configuration(cfg);
                    proc.set_parameters(params);
                    ActiveDepthProcessor::Wgpu(Box::new(proc))
                }
            };
            if let Some(ir_params) = ir_override {
                let _ = next.load_ir_camera_params(ir_params)?;
            }
            if let Some(p0) = self.p0_tables.as_ref() {
                next.load_p0_tables(p0);
            }
            guard.processor = next;
            Ok(())
        }

        /// Update [`KdeParams`] when [`DepthProcessorBackend::Kde`] is active.
        pub fn set_depth_kde_parameters(&mut self, kde_params: KdeParams) {
            let mut guard = self
                .depth_proc
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let ActiveDepthProcessor::Kde(ref mut proc) = guard.processor {
                proc.set_kde_parameters(kde_params);
            }
        }

        /// Register callback invoked on the async depth worker thread for each decoded `512x424`
        /// IR/depth frame.
        ///
        /// Zero per-frame heap allocations occur inside the streaming pipeline before invoking `cb`.
        pub fn set_depth_callback(&mut self, cb: impl FnMut(DepthFrame<'_>) + Send + 'static) {
            {
                let mut guard = self
                    .depth_proc
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                guard.callback = Some(Box::new(cb));
            }
            self.depth_handoff.set_has_callback(true);
        }

        /// Remove any registered depth frame callback.
        pub fn clear_depth_callback(&mut self) {
            self.depth_handoff.set_has_callback(false);
            let mut guard = self
                .depth_proc
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            guard.callback = None;
        }

        /// Register callback invoked on the async RGB worker thread for each decoded `1920x1080`
        /// `BGRX` frame.
        ///
        /// Zero `8.29 MiB` frame-buffer allocations occur inside the streaming pipeline.
        pub fn set_color_callback(&mut self, cb: impl FnMut(ColorFrame<'_>) + Send + 'static) {
            {
                let mut guard = self.rgb_proc.lock().unwrap_or_else(PoisonError::into_inner);
                guard.callback = Some(Box::new(cb));
            }
            self.rgb_handoff.set_has_callback(true);
        }

        /// Remove any registered color frame callback.
        pub fn clear_color_callback(&mut self) {
            self.rgb_handoff.set_has_callback(false);
            let mut guard = self.rgb_proc.lock().unwrap_or_else(PoisonError::into_inner);
            guard.callback = None;
        }

        fn spawn_workers(
            &mut self,
            enable_rgb: bool,
            enable_depth: bool,
        ) -> Result<(), Freenect2Error> {
            self.depth_handoff.reset_for_start();
            self.rgb_handoff.reset_for_start();

            if enable_depth && self.depth_worker.is_none() {
                let mut work_buf = self
                    .depth_work_buf
                    .take()
                    .unwrap_or_else(|| vec![0_u8; DEPTH_PACKET_BYTES].into_boxed_slice());
                let handoff = Arc::clone(&self.depth_handoff);
                let proc_state = Arc::clone(&self.depth_proc);
                let errors = Arc::clone(&self.depth_process_errors);
                let handle = thread::Builder::new()
                    .name("freenect2-depth".to_owned())
                    .spawn(move || {
                        run_depth_worker(&handoff, &proc_state, &errors, &mut work_buf);
                        work_buf
                    })
                    .map_err(|err| Freenect2Error::Usb(UsbError::from_io_error(&err)))?;
                self.depth_worker = Some(handle);
            }

            if enable_rgb && self.rgb_worker.is_none() {
                let mut work_buf = self
                    .rgb_work_buf
                    .take()
                    .unwrap_or_else(RgbHandoffBuf::alloc);
                let handoff = Arc::clone(&self.rgb_handoff);
                let proc_state = Arc::clone(&self.rgb_proc);
                let errors = Arc::clone(&self.rgb_decode_errors);
                let handle = thread::Builder::new()
                    .name("freenect2-rgb".to_owned())
                    .spawn(move || {
                        run_rgb_worker(&handoff, &proc_state, &errors, &mut work_buf);
                        work_buf
                    })
                    .map_err(|err| Freenect2Error::Usb(UsbError::from_io_error(&err)))?;
                self.rgb_worker = Some(handle);
            }

            Ok(())
        }

        fn stop_workers(&mut self) {
            self.depth_handoff.request_stop();
            self.rgb_handoff.request_stop();
            if let Some(handle) = self.depth_worker.take()
                && let Ok(buf) = handle.join()
            {
                self.depth_work_buf = Some(buf);
            }
            if let Some(handle) = self.rgb_worker.take()
                && let Ok(buf) = handle.join()
            {
                self.rgb_work_buf = Some(buf);
            }
            self.depth_handoff.mark_idle();
            self.rgb_handoff.mark_idle();
        }

        /// Read firmware metadata & calibration (`IR`, `P0`, `RGB`) and start both RGB and depth streams.
        ///
        /// # Errors
        ///
        /// Returns [`Freenect2Error`] on invalid state, firmware command error, or USB failure.
        pub fn start(&mut self) -> Result<(), Freenect2Error> {
            self.start_streams(true, true)
        }

        /// Read firmware metadata & calibration (`IR`, `P0`, `RGB`) and start selected streams.
        ///
        /// # Errors
        ///
        /// Returns [`Freenect2Error`] on invalid state, firmware command error, or USB transfer failure.
        pub fn start_streams(
            &mut self,
            enable_rgb: bool,
            enable_depth: bool,
        ) -> Result<(), Freenect2Error> {
            let calib = self.controller.start_streams_preamble()?;

            {
                let mut guard = self
                    .depth_state
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                guard.parser.reset();
            }
            let calib_res = {
                let mut guard = self
                    .depth_proc
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                guard
                    .processor
                    .load_ir_camera_params(calib.ir_params)
                    .map(|_| {
                        guard.processor.load_p0_tables(&calib.p0_tables);
                    })
            };
            if let Err(err) = calib_res {
                self.controller.rollback_start_on_pool_error();
                return Err(err);
            }
            self.p0_tables = Some(calib.p0_tables);
            {
                let mut guard = self
                    .rgb_state
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                guard.parser.reset();
            }
            self.depth_process_errors.store(0, Ordering::Relaxed);
            self.rgb_decode_errors.store(0, Ordering::Relaxed);

            if let Err(err) = self.spawn_workers(enable_rgb, enable_depth) {
                self.stop_workers();
                self.controller.rollback_start_on_pool_error();
                return Err(err);
            }

            let rgb_res = match (enable_rgb, self.rgb_pool.as_mut()) {
                (true, Some(pool)) => pool.enable_and_submit(),
                _ => Ok(()),
            };
            if let Err(err) = rgb_res {
                self.stop_workers();
                self.controller.rollback_start_on_pool_error();
                return Err(err);
            }

            let ir_res = match (enable_depth, self.ir_pool.as_mut()) {
                (true, Some(pool)) => pool.enable_and_submit(),
                _ => Ok(()),
            };
            if let Err(err) = ir_res {
                if let Some(rgb_pool) = self.rgb_pool.as_mut().filter(|p| p.is_enabled()) {
                    rgb_pool.disable_and_cancel();
                }
                self.stop_workers();
                self.controller.rollback_start_on_pool_error();
                return Err(err);
            }

            self.controller.mark_streaming();
            Ok(())
        }

        /// Cancel active USB transfers and execute firmware stream-stop sequence (`Freenect2DeviceImpl::stop`).
        ///
        /// # Errors
        ///
        /// Returns [`Freenect2Error::InvalidDeviceState`] if not currently streaming, or a USB/protocol error.
        pub fn stop(&mut self) -> Result<(), Freenect2Error> {
            if self.controller.state() != DeviceState::Streaming {
                return Err(Freenect2Error::InvalidDeviceState {
                    expected: DeviceState::Streaming.as_str(),
                    actual: self.controller.state().as_str(),
                });
            }

            if let Some(pool) = self.rgb_pool.as_mut() {
                pool.disable_and_cancel();
            }
            if let Some(pool) = self.ir_pool.as_mut() {
                pool.disable_and_cancel();
            }
            self.stop_workers();

            self.controller.stop_streams_epilogue()
        }

        /// Stop active streams (if streaming), release USB interfaces, and deallocate transfer pools
        /// (`Freenect2DeviceImpl::close`).
        ///
        /// # Errors
        ///
        /// Returns [`Freenect2Error::Usb`] if releasing claimed interfaces fails.
        pub fn close(mut self) -> Result<(), Freenect2Error> {
            self.shutdown_internal()
        }

        fn shutdown_internal(&mut self) -> Result<(), Freenect2Error> {
            if self.controller.state() == DeviceState::Closed {
                return Ok(());
            }
            if self.controller.state() == DeviceState::Streaming {
                let _ = self.stop();
            }
            self.stop_workers();
            self.clear_depth_callback();
            self.clear_color_callback();
            drop(self.rgb_pool.take());
            drop(self.ir_pool.take());
            self.controller.close()
        }

        /// Returns `true` if either transfer pool observed hardware disconnection.
        #[must_use]
        pub fn is_device_disconnected(&self) -> bool {
            let rgb_dead = self
                .rgb_pool
                .as_ref()
                .is_some_and(LiveTransferPool::is_device_dead);
            let ir_dead = self
                .ir_pool
                .as_ref()
                .is_some_and(LiveTransferPool::is_device_dead);
            rgb_dead || ir_dead
        }

        /// Snapshot stream packet-loss and decode error counters.
        #[must_use]
        pub fn stats(&self) -> StreamStats {
            let depth = self
                .depth_state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .parser
                .stats();
            let rgb = self
                .rgb_state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .parser
                .stats();
            StreamStats {
                depth,
                rgb,
                depth_process_errors: self.depth_process_errors.load(Ordering::Relaxed),
                rgb_decode_errors: self.rgb_decode_errors.load(Ordering::Relaxed),
            }
        }

        /// Configure fully-automatic color exposure (`setColorAutoExposure`).
        ///
        /// # Errors
        ///
        /// Propagates USB or protocol errors.
        pub fn set_color_auto_exposure(
            &mut self,
            exposure_compensation: f32,
        ) -> Result<(), Freenect2Error> {
            self.controller
                .set_color_auto_exposure(exposure_compensation)
        }

        /// Configure flicker-free semi-auto color exposure (`setColorSemiAutoExposure`).
        ///
        /// # Errors
        ///
        /// Propagates USB or protocol errors.
        pub fn set_color_semi_auto_exposure(
            &mut self,
            pseudo_exposure_time_ms: f32,
        ) -> Result<(), Freenect2Error> {
            self.controller
                .set_color_semi_auto_exposure(pseudo_exposure_time_ms)
        }

        /// Configure manual color exposure time and analog gain (`setColorManualExposure`).
        ///
        /// # Errors
        ///
        /// Propagates USB or protocol errors.
        pub fn set_color_manual_exposure(
            &mut self,
            integration_time_ms: f32,
            analog_gain: f32,
        ) -> Result<(), Freenect2Error> {
            self.controller
                .set_color_manual_exposure(integration_time_ms, analog_gain)
        }

        /// Send an integer-valued color camera setting (`setColorSetting`).
        ///
        /// # Errors
        ///
        /// Propagates USB or protocol errors.
        pub fn set_color_setting_u32(
            &mut self,
            cmd: ColorSettingCommandType,
            value: u32,
        ) -> Result<(), Freenect2Error> {
            self.controller.set_color_setting_u32(cmd, value)
        }

        /// Send a floating-point color camera setting (`setColorSetting`).
        ///
        /// # Errors
        ///
        /// Propagates USB or protocol errors.
        pub fn set_color_setting_f32(
            &mut self,
            cmd: ColorSettingCommandType,
            value: f32,
        ) -> Result<(), Freenect2Error> {
            self.controller.set_color_setting_f32(cmd, value)
        }

        /// Query an integer-valued color camera setting (`getColorSetting`).
        ///
        /// # Errors
        ///
        /// Propagates USB or protocol errors.
        pub fn get_color_setting(
            &mut self,
            cmd: ColorSettingCommandType,
        ) -> Result<u32, Freenect2Error> {
            self.controller.get_color_setting(cmd)
        }

        /// Query a floating-point color camera setting (`getColorSettingFloat`).
        ///
        /// # Errors
        ///
        /// Propagates USB or protocol errors.
        pub fn get_color_setting_float(
            &mut self,
            cmd: ColorSettingCommandType,
        ) -> Result<f32, Freenect2Error> {
            self.controller.get_color_setting_float(cmd)
        }

        /// Set Kinect v2 indicator LED mode and levels (`setLedStatus`).
        ///
        /// # Errors
        ///
        /// Propagates USB or protocol errors.
        pub fn set_led_status(&mut self, led: LedSettings) -> Result<(), Freenect2Error> {
            self.controller.set_led_status(led)
        }

        #[cfg(test)]
        pub(super) fn new_mock_for_test(
            mock: super::tests::MockUsbBackend,
            fail_rgb_submit: bool,
            fail_ir_submit: bool,
        ) -> Self {
            let depth_handoff = Arc::new(DepthHandoff::new());
            let rgb_handoff = Arc::new(RgbHandoff::new());
            let depth_state = Arc::new(Mutex::new(DepthStreamState::new(Arc::clone(
                &depth_handoff,
            ))));
            let rgb_state = Arc::new(Mutex::new(RgbStreamState::new(Arc::clone(&rgb_handoff))));
            let registry = Arc::new(Mutex::new(Vec::new()));
            let guard = OpenRegistrationGuard {
                bus: 1,
                address: 1,
                registry,
            };
            let mut controller =
                DeviceController::new(LiveTransport::Mock(mock), "mock".to_owned());
            controller.set_status_poll_delay(Duration::ZERO);
            let _ = controller.open();
            Self::from_parts(
                controller,
                LiveTransferPool::Mock {
                    enabled: false,
                    fail_enable: fail_rgb_submit,
                },
                LiveTransferPool::Mock {
                    enabled: false,
                    fail_enable: fail_ir_submit,
                },
                depth_state,
                rgb_state,
                depth_handoff,
                rgb_handoff,
                guard,
                #[cfg(feature = "rusb")]
                None,
            )
        }
    }

    impl Drop for Freenect2Device {
        fn drop(&mut self) {
            let _ = self.shutdown_internal();
        }
    }
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
pub use live::{Freenect2Context, Freenect2Device, UsbBackend};

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Arc;
    #[cfg(any(feature = "rusb", feature = "nusb"))]
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;
    use crate::calibration::{
        DEPTH_CAMERA_PARAMS_RESPONSE_SIZE, P0_TABLES_RESPONSE_SIZE, RGB_CAMERA_PARAMS_RESPONSE_SIZE,
    };
    use crate::protocol::{RESPONSE_COMPLETE_LENGTH, RESPONSE_COMPLETE_MAGIC, RawCommand, opcode};
    use crate::usb::control::{
        CONTROL_AND_RGB_INTERFACE_ID, DEFAULT_USB_CONTROL_TIMEOUT, IR_ALT_SETTING_DISABLED,
        IR_ALT_SETTING_ENABLED, IR_INTERFACE_ID, KINECT2_CONFIG_ID,
    };

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    pub(super) struct MockUsbBackend {
        active_cfg: u8,
        max_iso_size: usize,
        claimed: Vec<u8>,
        released: Vec<u8>,
        alt_history: Vec<(u8, u8)>,
        control_history: Vec<(u8, u8, u16, u16)>,
        written_commands: Vec<RawCommand>,
        queued_replies: VecDeque<Vec<u8>>,
        status_polls_before_ready: usize,
        status_poll_count: usize,
        disconnected: Arc<AtomicBool>,
    }

    impl MockUsbBackend {
        fn new(max_iso_size: usize, status_polls_before_ready: usize) -> Self {
            Self {
                active_cfg: 0,
                max_iso_size,
                claimed: Vec::new(),
                released: Vec::new(),
                alt_history: Vec::new(),
                control_history: Vec::new(),
                written_commands: Vec::new(),
                queued_replies: VecDeque::new(),
                status_polls_before_ready,
                status_poll_count: 0,
                disconnected: Arc::new(AtomicBool::new(false)),
            }
        }

        fn push_completion(queue: &mut VecDeque<Vec<u8>>, seq: u32) {
            let mut comp = vec![0_u8; RESPONSE_COMPLETE_LENGTH];
            comp[0..4].copy_from_slice(&RESPONSE_COMPLETE_MAGIC.to_le_bytes());
            comp[4..8].copy_from_slice(&seq.to_le_bytes());
            queue.push_back(comp);
        }
    }

    impl ControlTransport for MockUsbBackend {
        fn active_configuration(&self) -> Result<u8, Freenect2Error> {
            Ok(self.active_cfg)
        }

        fn set_active_configuration(&mut self, config: u8) -> Result<(), Freenect2Error> {
            self.active_cfg = config;
            Ok(())
        }

        fn claim_interface(&mut self, iface: u8) -> Result<(), Freenect2Error> {
            self.claimed.push(iface);
            Ok(())
        }

        fn release_interface(&mut self, iface: u8) -> Result<(), Freenect2Error> {
            self.released.push(iface);
            if self.disconnected.load(Ordering::Acquire) {
                return Err(Freenect2Error::Usb(UsbError::NoDevice));
            }
            Ok(())
        }

        fn set_alternate_setting(
            &mut self,
            iface: u8,
            alt_setting: u8,
        ) -> Result<(), Freenect2Error> {
            self.alt_history.push((iface, alt_setting));
            if self.disconnected.load(Ordering::Acquire) {
                return Err(Freenect2Error::Usb(UsbError::NoDevice));
            }
            Ok(())
        }

        fn write_control(
            &mut self,
            request_type: u8,
            request: u8,
            value: u16,
            index: u16,
            data: &[u8],
            timeout: Duration,
        ) -> Result<usize, Freenect2Error> {
            assert_eq!(timeout, DEFAULT_USB_CONTROL_TIMEOUT);
            self.control_history
                .push((request_type, request, value, index));
            if self.disconnected.load(Ordering::Acquire) {
                return Err(Freenect2Error::Usb(UsbError::NoDevice));
            }
            Ok(data.len())
        }

        fn ir_max_iso_packet_size(&self) -> Result<usize, Freenect2Error> {
            Ok(self.max_iso_size)
        }
    }

    impl BulkTransport for MockUsbBackend {
        fn write_bulk(
            &mut self,
            endpoint: u8,
            data: &[u8],
            _timeout: Duration,
        ) -> Result<usize, Freenect2Error> {
            assert_eq!(endpoint, EP_CMD_OUT);
            if self.disconnected.load(Ordering::Acquire) {
                return Err(Freenect2Error::Usb(UsbError::NoDevice));
            }
            let cmd = RawCommand::parse(data)?;
            let seq = cmd.sequence;
            let op = cmd.command;
            let p0 = cmd.params[0];
            self.written_commands.push(cmd);

            if op == opcode::READ_FIRMWARE_VERSIONS {
                let mut fw = vec![0_u8; 0x200];
                fw[48..52].copy_from_slice(&((4_u32 << 16) | 3_u32).to_le_bytes());
                fw[52..56].copy_from_slice(&3912_u32.to_le_bytes());
                self.queued_replies.push_back(fw);
            } else if op == opcode::READ_HARDWARE_INFO {
                self.queued_replies.push_back(vec![0_u8; 0x5C]);
            } else if op == opcode::READ_DATA_PAGE && p0 == 0x01 {
                let mut serial = vec![0_u8; 0x80];
                for (i, ch) in b"0987654321\0".iter().enumerate() {
                    serial[i * 2] = *ch;
                }
                self.queued_replies.push_back(serial);
            } else if op == opcode::READ_DATA_PAGE && p0 == 0x02 {
                self.queued_replies
                    .push_back(vec![0_u8; P0_TABLES_RESPONSE_SIZE]);
            } else if op == opcode::READ_DATA_PAGE && p0 == 0x03 {
                let mut ir = vec![0_u8; DEPTH_CAMERA_PARAMS_RESPONSE_SIZE];
                ir[0..4].copy_from_slice(&365.0_f32.to_bits().to_le_bytes());
                ir[4..8].copy_from_slice(&365.0_f32.to_bits().to_le_bytes());
                self.queued_replies.push_back(ir);
            } else if op == opcode::READ_DATA_PAGE && p0 == 0x04 {
                let mut color = vec![0_u8; RGB_CAMERA_PARAMS_RESPONSE_SIZE];
                color[0] = 1;
                color[1..5].copy_from_slice(&1081.0_f32.to_bits().to_le_bytes());
                color[13..17].copy_from_slice(&863.0_f32.to_bits().to_le_bytes());
                self.queued_replies.push_back(color);
            } else if op == opcode::READ_STATUS {
                self.status_poll_count += 1;
                let ready_word = u32::from(self.status_poll_count > self.status_polls_before_ready);
                self.queued_replies
                    .push_back(ready_word.to_le_bytes().to_vec());
            } else if op == opcode::RGB_SETTING {
                let mut cs = vec![0_u8; 16];
                cs[12..16].copy_from_slice(&2.75_f32.to_bits().to_le_bytes());
                self.queued_replies.push_back(cs);
            }

            Self::push_completion(&mut self.queued_replies, seq);
            Ok(data.len())
        }

        fn read_bulk(
            &mut self,
            endpoint: u8,
            buf: &mut [u8],
            _timeout: Duration,
        ) -> Result<usize, Freenect2Error> {
            assert_eq!(endpoint, EP_CMD_IN);
            if self.disconnected.load(Ordering::Acquire) {
                return Err(Freenect2Error::Usb(UsbError::NoDevice));
            }
            let next = self
                .queued_replies
                .pop_front()
                .ok_or(Freenect2Error::Usb(UsbError::Timeout))?;
            let n = next.len().min(buf.len());
            buf[..n].copy_from_slice(&next[..n]);
            Ok(n)
        }
    }

    #[test]
    fn device_controller_full_lifecycle_matches_libfreenect2_sequences() -> TestResult {
        let mut ctrl =
            DeviceController::new(MockUsbBackend::new(0x8400, 2), "0987654321".to_owned());
        ctrl.set_status_poll_delay(Duration::ZERO);
        assert_eq!(ctrl.state(), DeviceState::Created);

        // Cannot start before open().
        assert!(matches!(
            ctrl.start_streams_preamble(),
            Err(Freenect2Error::InvalidDeviceState {
                expected: "Open",
                actual: "Created"
            })
        ));

        let max_iso = ctrl.open()?;
        assert_eq!(max_iso, 0x8400);
        assert_eq!(ctrl.state(), DeviceState::Open);
        assert_eq!(ctrl.transport().active_cfg, KINECT2_CONFIG_ID);
        assert_eq!(
            ctrl.transport().claimed,
            vec![CONTROL_AND_RGB_INTERFACE_ID, IR_INTERFACE_ID]
        );
        assert_eq!(
            ctrl.transport().alt_history,
            vec![(IR_INTERFACE_ID, IR_ALT_SETTING_DISABLED)]
        );

        let calib = ctrl.start_streams_preamble()?;
        ctrl.mark_streaming();
        assert_eq!(ctrl.state(), DeviceState::Streaming);
        assert_eq!(calib.firmware_version, "4.3.3912.0");
        assert_eq!(calib.protocol_serial, "0987654321");
        assert_eq!(calib.ir_params.fx.to_bits(), 365.0_f32.to_bits());
        assert_eq!(calib.color_params.fx.to_bits(), 1081.0_f32.to_bits());
        // Verify 2 failed Status0x090000 polls + 1 ready poll + 1 post-alt-setting poll = 4 READ_STATUS.
        let status_reads = ctrl
            .transport()
            .written_commands
            .iter()
            .filter(|c| c.command == opcode::READ_STATUS)
            .count();
        assert_eq!(status_reads, 4);

        // Color & LED settings while open/streaming.
        ctrl.set_color_auto_exposure(-0.5)?;
        ctrl.set_color_semi_auto_exposure(16.0)?;
        ctrl.set_color_manual_exposure(12.5, 2.0)?;
        ctrl.set_color_setting_u32(ColorSettingCommandType::SetWhiteBalanceMode, 1)?;
        assert_eq!(
            ctrl.get_color_setting(ColorSettingCommandType::GetAnalogGain)?,
            2.75_f32.to_bits()
        );
        assert_eq!(
            ctrl.get_color_setting_float(ColorSettingCommandType::GetAnalogGain)?
                .to_bits(),
            2.75_f32.to_bits()
        );
        ctrl.set_led_status(LedSettings {
            led_id: 0,
            mode: 0,
            start_level: 1000,
            stop_level: 0,
            interval_in_ms: 0,
            reserved: 0,
        })?;

        ctrl.stop_streams_epilogue()?;
        assert_eq!(ctrl.state(), DeviceState::Open);
        assert!(matches!(
            ctrl.stop_streams_epilogue(),
            Err(Freenect2Error::InvalidDeviceState {
                expected: "Streaming",
                actual: "Open"
            })
        ));
        assert_eq!(
            ctrl.transport().alt_history,
            vec![
                (IR_INTERFACE_ID, IR_ALT_SETTING_DISABLED),
                (IR_INTERFACE_ID, IR_ALT_SETTING_ENABLED),
                (IR_INTERFACE_ID, IR_ALT_SETTING_DISABLED),
            ]
        );

        ctrl.close()?;
        assert_eq!(ctrl.state(), DeviceState::Closed);
        assert_eq!(
            ctrl.transport().released,
            vec![CONTROL_AND_RGB_INTERFACE_ID, IR_INTERFACE_ID]
        );
        // Second close() is idempotent.
        ctrl.close()?;
        Ok(())
    }

    #[test]
    fn device_controller_rejects_small_iso_packet_size_and_handles_status_timeout() -> TestResult {
        let mut ctrl = DeviceController::new(MockUsbBackend::new(0x4000, 0), "serial".to_owned());
        assert_eq!(
            ctrl.open(),
            Err(Freenect2Error::IsoPacketSizeTooSmall {
                expected: MIN_IR_MAX_ISO_PACKET_SIZE,
                actual: 0x4000,
            })
        );
        // Post-claim open failure must roll back claimed interfaces cleanly.
        assert_eq!(
            ctrl.transport().released,
            vec![CONTROL_AND_RGB_INTERFACE_ID, IR_INTERFACE_ID]
        );

        // Even if all 50 Status0x090000 polls stay 0, libfreenect2 proceeds to InitStreams.
        let mut timeout_ctrl =
            DeviceController::new(MockUsbBackend::new(0x8400, 100), "serial".to_owned());
        timeout_ctrl.set_status_poll_delay(Duration::ZERO);
        timeout_ctrl.open()?;
        let _calib = timeout_ctrl.start_streams_preamble()?;
        timeout_ctrl.mark_streaming();
        let status_reads = timeout_ctrl
            .transport()
            .written_commands
            .iter()
            .filter(|c| c.command == opcode::READ_STATUS)
            .count();
        assert_eq!(status_reads, STATUS_POLL_ATTEMPTS + 1);
        Ok(())
    }

    #[cfg(feature = "rusb")]
    #[test]
    fn context_creates_and_errors_cleanly_without_device() -> TestResult {
        let ctx = Freenect2Context::with_backend(UsbBackend::Rusb)?;
        assert_eq!(ctx.backend(), UsbBackend::Rusb);
        ctx.process_events(Some(Duration::from_millis(1)))?;
        assert!(matches!(
            ctx.open_device(999),
            Err(Freenect2Error::DeviceNotFound(_))
        ));
        assert!(matches!(
            ctx.open_device_by_serial("NO_SUCH_KINECT2_SERIAL"),
            Err(Freenect2Error::DeviceNotFound(_))
        ));
        Ok(())
    }

    #[cfg(feature = "nusb")]
    #[test]
    fn nusb_context_creates_and_errors_cleanly_without_device() -> TestResult {
        let ctx = Freenect2Context::with_backend(UsbBackend::Nusb)?;
        assert_eq!(ctx.backend(), UsbBackend::Nusb);
        ctx.process_events(Some(Duration::from_millis(1)))?;
        assert!(matches!(
            ctx.open_device(999),
            Err(Freenect2Error::DeviceNotFound(_))
        ));
        assert!(matches!(
            ctx.open_device_by_serial("NO_SUCH_KINECT2_SERIAL"),
            Err(Freenect2Error::DeviceNotFound(_))
        ));
        Ok(())
    }

    #[cfg(any(feature = "rusb", feature = "nusb"))]
    #[test]
    fn async_handoffs_gate_readiness_and_swap_cleanly() {
        let depth = DepthHandoff::new();
        assert!(!depth.is_ready());
        depth.set_has_callback(true);
        assert!(depth.is_ready());

        let mut payload = vec![0x5A_u8; DEPTH_PACKET_BYTES];
        payload[0] = 0x11;
        payload[DEPTH_PACKET_BYTES - 1] = 0x22;
        depth.submit((42, 999), &payload);
        assert!(!depth.is_ready());

        let mut work = vec![0_u8; DEPTH_PACKET_BYTES].into_boxed_slice();
        assert_eq!(depth.take_into(&mut work), Some((42, 999)));
        assert_eq!(work[0], 0x11);
        assert_eq!(work[DEPTH_PACKET_BYTES - 1], 0x22);
        assert!(!depth.is_ready());
        depth.mark_idle();
        assert!(depth.is_ready());

        depth.request_stop();
        assert_eq!(depth.take_into(&mut work), None);
        depth.reset_for_start();
        assert!(depth.is_ready());

        let rgb = RgbHandoff::new();
        assert!(!rgb.is_ready());
        rgb.set_has_callback(true);
        assert!(rgb.is_ready());
        let meta = RgbPacketMeta {
            sequence: 7,
            timestamp: 1234,
            exposure: 1.5,
            gain: 1.0,
            gamma: 2.2,
        };
        rgb.submit(meta, &[0xFF, 0xD8, 0xFF, 0xD9]);
        assert!(!rgb.is_ready());

        let mut rgb_work = RgbHandoffBuf::alloc();
        let taken = rgb.take_into(&mut rgb_work);
        assert!(taken.is_some());
        assert_eq!(rgb_work.as_ref(), [0xFF, 0xD8, 0xFF, 0xD9]);
        rgb.mark_idle();
        assert!(rgb.is_ready());

        // Verify O(1) zero-copy pointer-swap handoff for both Depth and RGB.
        let mut depth_parser_buf = vec![0x3C_u8; DEPTH_PACKET_BYTES].into_boxed_slice();
        let depth_ptr_before = depth_parser_buf.as_ptr();
        depth.submit_swap((43, 1000), &mut depth_parser_buf);
        assert_ne!(depth_parser_buf.as_ptr(), depth_ptr_before);
        assert_eq!(depth.take_into(&mut work), Some((43, 1000)));
        assert_eq!(work.as_ptr(), depth_ptr_before);
        depth.mark_idle();

        let mut rgb_parser_buf = vec![0_u8; RGB_STREAM_BUFFER_CAPACITY].into_boxed_slice();
        rgb_parser_buf[8..12].copy_from_slice(&[0xFF, 0xD8, 0xFF, 0xD9]);
        let rgb_ptr_before = rgb_parser_buf.as_ptr();
        rgb.submit_swap(meta, &mut rgb_parser_buf, 8..12);
        assert_ne!(rgb_parser_buf.as_ptr(), rgb_ptr_before);
        assert!(rgb.take_into(&mut rgb_work).is_some());
        assert_eq!(rgb_work.buf.as_ptr(), rgb_ptr_before);
        assert_eq!(rgb_work.as_ref(), [0xFF, 0xD8, 0xFF, 0xD9]);
        rgb.mark_idle();

        rgb.request_stop();
        assert!(rgb.take_into(&mut rgb_work).is_none());
    }

    #[test]
    fn device_controller_rollback_sends_stop_and_stream_disabled() -> TestResult {
        let mut ctrl = DeviceController::new(MockUsbBackend::new(0x8400, 0), "serial".to_owned());
        ctrl.set_status_poll_delay(Duration::ZERO);
        ctrl.open()?;
        let _ = ctrl.start_streams_preamble()?;
        ctrl.rollback_start_on_pool_error();

        assert_eq!(ctrl.state(), DeviceState::Open);
        assert_eq!(
            ctrl.transport().alt_history.last().copied(),
            Some((IR_INTERFACE_ID, IR_ALT_SETTING_DISABLED))
        );
        let cmds: Vec<(u32, u32)> = ctrl
            .transport()
            .written_commands
            .iter()
            .map(|c| (c.command, c.params[0]))
            .collect();
        let enable_pos = cmds
            .iter()
            .rposition(|&(op, p0)| op == opcode::SET_STREAMING && p0 == 0x01)
            .ok_or("missing SetStreamEnabled")?;
        let stop_pos = cmds
            .iter()
            .rposition(|&(op, _)| op == opcode::STOP)
            .ok_or("missing Stop")?;
        let disable_pos = cmds
            .iter()
            .rposition(|&(op, p0)| op == opcode::SET_STREAMING && p0 == 0x00)
            .ok_or("missing SetStreamDisabled")?;
        assert!(enable_pos < stop_pos && stop_pos < disable_pos);
        Ok(())
    }

    #[test]
    fn device_controller_stop_transitions_to_open_on_disconnect_and_closes() -> TestResult {
        let mock = MockUsbBackend::new(0x8400, 0);
        let disconnected = Arc::clone(&mock.disconnected);
        let mut ctrl = DeviceController::new(mock, "serial".to_owned());
        ctrl.set_status_poll_delay(Duration::ZERO);
        ctrl.open()?;
        let _ = ctrl.start_streams_preamble()?;
        ctrl.mark_streaming();

        disconnected.store(true, Ordering::Release);
        let err = ctrl.stop_streams_epilogue();
        assert_eq!(err, Err(Freenect2Error::Usb(UsbError::NoDevice)));
        assert_eq!(ctrl.state(), DeviceState::Open);
        assert!(matches!(
            ctrl.stop_streams_epilogue(),
            Err(Freenect2Error::InvalidDeviceState {
                expected: "Streaming",
                actual: "Open"
            })
        ));
        let _ = ctrl.close();
        assert_eq!(ctrl.state(), DeviceState::Closed);
        Ok(())
    }

    #[cfg(feature = "rusb")]
    #[test]
    fn rusb_event_loop_stays_alive_after_context_drop() -> TestResult {
        let ctx = Freenect2Context::with_backend(UsbBackend::Rusb)?;
        let held_by_device = ctx
            .event_loop_arc()
            .ok_or("expected rusb context to hold an EventLoop")?;
        assert!(held_by_device.is_running());
        drop(ctx);
        assert!(held_by_device.is_running());
        drop(held_by_device);
        Ok(())
    }

    #[cfg(any(feature = "rusb", feature = "nusb"))]
    #[test]
    fn open_registry_prevents_duplicate_reservation() -> TestResult {
        let backend = UsbBackend::default();
        let ctx = Freenect2Context::with_backend(backend)?;
        let guard1 = ctx.reserve_open_guard(3, 7, "serial-a".to_owned())?;
        assert_eq!(
            ctx.reserve_open_guard(3, 7, "serial-a".to_owned()).err(),
            Some(Freenect2Error::DeviceAlreadyOpen { bus: 3, address: 7 })
        );
        let guard2 = ctx.reserve_open_guard(3, 8, "serial-b".to_owned())?;
        drop(guard1);
        let guard3 = ctx.reserve_open_guard(3, 7, "serial-a".to_owned())?;
        drop(guard2);
        drop(guard3);
        Ok(())
    }

    #[cfg(any(feature = "rusb", feature = "nusb"))]
    fn build_minimal_1080p_luma_jpeg() -> Vec<u8> {
        let mut jpg = Vec::with_capacity(8300);
        jpg.extend_from_slice(&[0xFF, 0xD8]); // SOI
        // DQT table 0
        jpg.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
        jpg.extend_from_slice(&[1_u8; 64]);
        // SOF0 1920x1080, 1 component
        jpg.extend_from_slice(&[0xFF, 0xC0, 0x00, 11, 8]);
        jpg.extend_from_slice(&1080_u16.to_be_bytes());
        jpg.extend_from_slice(&1920_u16.to_be_bytes());
        jpg.extend_from_slice(&[1, 1, 0x11, 0]);
        // DHT DC table 0: 1 code of length 1 (symbol 0 -> bit `0`)
        jpg.extend_from_slice(&[0xFF, 0xC4, 0x00, 20, 0x00]);
        jpg.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        jpg.push(0x00);
        // DHT AC table 0: 1 code of length 1 (symbol 0x00 EOB -> bit `0`)
        jpg.extend_from_slice(&[0xFF, 0xC4, 0x00, 20, 0x10]);
        jpg.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        jpg.push(0x00);
        // SOS
        jpg.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0x00, 0x3F, 0x00]);
        // 240 * 135 = 32_400 MCUs * 2 zero bits = 64_800 bits = 8_100 zero bytes.
        jpg.resize(jpg.len() + 8_100, 0x00);
        jpg.extend_from_slice(&[0xFF, 0xD9]); // EOI
        jpg
    }

    #[cfg(any(feature = "rusb", feature = "nusb"))]
    #[test]
    fn freenect2_device_accessors_callbacks_and_rollback() -> TestResult {
        use crate::tof_cpu::DepthProcessorParams;

        let mut failing_dev =
            Freenect2Device::new_mock_for_test(MockUsbBackend::new(0x8400, 0), false, true);
        assert_eq!(failing_dev.state(), DeviceState::Open);
        assert!(failing_dev.p0_tables().is_none());
        let custom_cfg = DepthProcessorConfig {
            min_depth: 0.75,
            max_depth: 3.5,
            enable_bilateral_filter: false,
            enable_edge_aware_filter: true,
        };
        failing_dev.set_depth_configuration(custom_cfg);
        assert_eq!(failing_dev.depth_configuration(), custom_cfg);
        failing_dev.set_depth_parameters(DepthProcessorParams::default());
        failing_dev.set_rgb_strict_mode(false);
        assert!(matches!(
            failing_dev.start(),
            Err(Freenect2Error::TransferPoolSubmitFailed { .. })
        ));
        assert_eq!(failing_dev.state(), DeviceState::Open);
        failing_dev.close()?;

        let mock = MockUsbBackend::new(0x8400, 0);
        let disconnected = Arc::clone(&mock.disconnected);
        let mut dev = Freenect2Device::new_mock_for_test(mock, false, false);
        dev.set_depth_callback(|_| {});
        dev.set_color_callback(|_| {});
        dev.start()?;
        assert_eq!(dev.state(), DeviceState::Streaming);
        assert!(dev.p0_tables().is_some());

        dev.clear_depth_callback();
        dev.clear_color_callback();
        disconnected.store(true, Ordering::Release);
        assert_eq!(dev.stop(), Err(Freenect2Error::Usb(UsbError::NoDevice)));
        assert_eq!(dev.state(), DeviceState::Open);
        let _ = dev.close();
        Ok(())
    }

    #[cfg(any(feature = "rusb", feature = "nusb"))]
    #[test]
    fn depth_worker_recovers_from_callback_panic() -> TestResult {
        let depth_handoff = Arc::new(DepthHandoff::new());
        let mut depth_proc_state = DepthProcessorState::new(DepthProcessorConfig {
            enable_bilateral_filter: false,
            enable_edge_aware_filter: false,
            ..DepthProcessorConfig::default()
        });
        let ir = IrCameraParams {
            fx: 365.0,
            fy: 365.0,
            cx: 255.5,
            cy: 211.5,
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
        };
        depth_proc_state.processor.load_ir_camera_params(ir)?;
        depth_proc_state
            .processor
            .load_p0_tables(&P0Tables::allocated());
        let d_count = Arc::new(AtomicUsize::new(0));
        let d_count_cb = Arc::clone(&d_count);
        depth_proc_state.callback = Some(Box::new(move |frame| {
            assert_eq!(frame.depth.len(), DEPTH_PIXELS);
            assert!(
                d_count_cb.fetch_add(1, Ordering::AcqRel) != 0,
                "depth panic"
            );
        }));
        depth_handoff.set_has_callback(true);
        let depth_proc = Arc::new(Mutex::new(depth_proc_state));
        let depth_errors = Arc::new(AtomicU64::new(0));

        let dh = Arc::clone(&depth_handoff);
        let dp = Arc::clone(&depth_proc);
        let de = Arc::clone(&depth_errors);
        let mut d_work = vec![0_u8; DEPTH_PACKET_BYTES].into_boxed_slice();
        let d_thread = std::thread::spawn(move || {
            run_depth_worker(&dh, &dp, &de, &mut d_work);
            d_work
        });

        let pkt = vec![0_u8; DEPTH_PACKET_BYTES];
        depth_handoff.submit((1, 100), &pkt);
        for _ in 0..1000 {
            if depth_handoff.is_ready() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(depth_handoff.is_ready());
        assert_eq!(depth_errors.load(Ordering::Relaxed), 1);

        depth_handoff.submit((2, 200), &pkt);
        for _ in 0..1000 {
            if depth_handoff.is_ready() && d_count.load(Ordering::Acquire) >= 2 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(d_count.load(Ordering::Acquire), 2);
        assert_eq!(depth_errors.load(Ordering::Relaxed), 1);
        depth_handoff.request_stop();
        assert_eq!(
            d_thread.join().ok().map(|b| b.len()),
            Some(DEPTH_PACKET_BYTES)
        );
        Ok(())
    }

    #[cfg(any(feature = "rusb", feature = "nusb"))]
    #[test]
    fn rgb_worker_recovers_from_callback_panic() {
        let rgb_handoff = Arc::new(RgbHandoff::new());
        let mut rgb_proc_state = RgbProcessorState::new();
        let r_count = Arc::new(AtomicUsize::new(0));
        let r_count_cb = Arc::clone(&r_count);
        rgb_proc_state.callback = Some(Box::new(move |frame| {
            assert_eq!(frame.bgrx.len(), crate::types::COLOR_FRAME_BYTES);
            assert!(r_count_cb.fetch_add(1, Ordering::AcqRel) != 0, "rgb panic");
        }));
        rgb_handoff.set_has_callback(true);
        let rgb_proc = Arc::new(Mutex::new(rgb_proc_state));
        let rgb_errors = Arc::new(AtomicU64::new(0));

        let rh = Arc::clone(&rgb_handoff);
        let rp = Arc::clone(&rgb_proc);
        let re = Arc::clone(&rgb_errors);
        let mut r_work = RgbHandoffBuf::alloc();
        let r_thread = std::thread::spawn(move || {
            run_rgb_worker(&rh, &rp, &re, &mut r_work);
            r_work
        });

        let jpeg = build_minimal_1080p_luma_jpeg();
        let meta1 = RgbPacketMeta {
            sequence: 1,
            timestamp: 10,
            exposure: 1.0,
            gain: 1.0,
            gamma: 2.2,
        };
        rgb_handoff.submit(meta1, &jpeg);
        for _ in 0..1000 {
            if rgb_handoff.is_ready() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(rgb_handoff.is_ready());
        assert_eq!(rgb_errors.load(Ordering::Relaxed), 1);

        let meta2 = RgbPacketMeta {
            sequence: 2,
            ..meta1
        };
        rgb_handoff.submit(meta2, &jpeg);
        for _ in 0..1000 {
            if rgb_handoff.is_ready() && r_count.load(Ordering::Acquire) >= 2 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(r_count.load(Ordering::Acquire), 2);
        assert_eq!(rgb_errors.load(Ordering::Relaxed), 1);
        rgb_handoff.request_stop();
        assert!(r_thread.join().is_ok());
    }
}
