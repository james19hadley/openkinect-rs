use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
#[cfg(test)]
use std::time::Duration;

use crate::calibration::P0Tables;
use crate::error::{Freenect2Error, UsbError};
use crate::rgb_packet_stream_parser::RgbPacketStats;
use crate::tof_cpu::{DEPTH_PACKET_BYTES, DepthProcessorConfig};
use crate::usb::control::EP_RGB_IN;
#[cfg(feature = "rusb")]
use crate::usb::event_loop::EventLoop;
#[cfg(feature = "nusb")]
use crate::usb::nusb_backend::NusbBulkPool;
#[cfg(feature = "rusb")]
use crate::usb::transfer_pool::{TransferKind, TransferPool};

use super::controller::DeviceController;
use super::handoff::{
    DepthHandoff, DepthStreamState, HandoffBuffer, RgbHandoff, RgbHandoffBuf, RgbStreamState,
    run_depth_worker, run_rgb_worker,
};
use super::processors::{DepthProcessorState, RgbProcessorState};
use super::transport::{LiveTransferPool, LiveTransport, OpenRegistrationGuard, RgbPoolFactory};
use super::{DeviceState, StreamStats};

/// An opened live Kinect v2 USB 3.0 device (`libfreenect2::Freenect2Device`).
///
/// Field drop order ensures transfer pools and worker threads are always torn down before
/// `controller` releases USB interfaces and before `_event_loop` stops. RGB stream buffers
/// and bulk transfer pools (`~16.3 MiB`) are allocated lazily on the first
/// `start_streams(true, _)` call so depth-only sessions do not pay for unused RGB memory.
pub struct Freenect2Device {
    rgb_pool: Option<LiveTransferPool>,
    rgb_pool_factory: Option<RgbPoolFactory>,
    ir_pool: Option<LiveTransferPool>,
    depth_worker: Option<JoinHandle<Box<[u8]>>>,
    rgb_worker: Option<JoinHandle<RgbHandoffBuf>>,
    pub(super) controller: DeviceController<LiveTransport>,
    depth_state: Arc<Mutex<DepthStreamState>>,
    rgb_state: Arc<Mutex<Option<RgbStreamState>>>,
    pub(super) depth_handoff: Arc<DepthHandoff>,
    pub(super) rgb_handoff: Arc<RgbHandoff>,
    pub(super) depth_proc: Arc<Mutex<DepthProcessorState>>,
    pub(super) rgb_proc: Arc<Mutex<RgbProcessorState>>,
    depth_process_errors: Arc<AtomicU64>,
    rgb_decode_errors: Arc<AtomicU64>,
    depth_work_buf: Option<Box<[u8]>>,
    rgb_work_buf: Option<RgbHandoffBuf>,
    pub(super) p0_tables: Option<P0Tables>,
    _registry_guard: OpenRegistrationGuard,
    #[cfg(feature = "rusb")]
    _event_loop: Option<Arc<EventLoop>>,
}

impl Freenect2Device {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_parts(
        controller: DeviceController<LiveTransport>,
        rgb_pool_factory: RgbPoolFactory,
        ir_pool: LiveTransferPool,
        depth_state: Arc<Mutex<DepthStreamState>>,
        depth_handoff: Arc<DepthHandoff>,
        rgb_handoff: Arc<RgbHandoff>,
        registry_guard: OpenRegistrationGuard,
        #[cfg(feature = "rusb")] event_loop: Option<Arc<EventLoop>>,
    ) -> Self {
        Self {
            rgb_pool: None,
            rgb_pool_factory: Some(rgb_pool_factory),
            ir_pool: Some(ir_pool),
            depth_worker: None,
            rgb_worker: None,
            controller,
            depth_state,
            rgb_state: Arc::new(Mutex::new(None)),
            depth_handoff,
            rgb_handoff,
            depth_proc: Arc::new(Mutex::new(DepthProcessorState::new(
                DepthProcessorConfig::default(),
            ))),
            rgb_proc: Arc::new(Mutex::new(RgbProcessorState::new_lazy())),
            depth_process_errors: Arc::new(AtomicU64::new(0)),
            rgb_decode_errors: Arc::new(AtomicU64::new(0)),
            depth_work_buf: Some(vec![0_u8; DEPTH_PACKET_BYTES].into_boxed_slice()),
            rgb_work_buf: None,
            p0_tables: None,
            _registry_guard: registry_guard,
            #[cfg(feature = "rusb")]
            _event_loop: event_loop,
        }
    }

    fn ensure_rgb_resources(&mut self) -> Result<(), Freenect2Error> {
        self.rgb_handoff.ensure_allocated();
        {
            let mut proc_guard = self.rgb_proc.lock().unwrap_or_else(PoisonError::into_inner);
            proc_guard.processor.ensure_allocated();
        }
        {
            let mut state_guard = self
                .rgb_state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if state_guard.is_none() {
                *state_guard = Some(RgbStreamState::new(Arc::clone(&self.rgb_handoff)));
            }
        }
        if self.rgb_work_buf.is_none() && self.rgb_worker.is_none() {
            self.rgb_work_buf = Some(RgbHandoffBuf::alloc());
        }
        if self.rgb_pool.is_none()
            && let Some(factory) = self.rgb_pool_factory.as_ref()
        {
            let rgb_state = Arc::clone(&self.rgb_state);
            let pool = match factory {
                #[cfg(feature = "rusb")]
                RgbPoolFactory::Rusb {
                    usb,
                    handle,
                    num_xfers,
                    xfer_size,
                } => LiveTransferPool::Rusb(TransferPool::allocate(
                    usb.clone(),
                    Arc::clone(handle),
                    EP_RGB_IN,
                    *num_xfers,
                    TransferKind::Bulk {
                        transfer_size: *xfer_size,
                    },
                    move |chunk| {
                        if let Some(state) = rgb_state
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .as_mut()
                        {
                            state.on_data(chunk);
                        }
                    },
                )?),
                #[cfg(feature = "nusb")]
                RgbPoolFactory::Nusb {
                    num_xfers,
                    xfer_size,
                } => {
                    let Some(nusb_transport) = self.controller.transport().as_nusb() else {
                        return Err(Freenect2Error::Usb(UsbError::InvalidParam));
                    };
                    let iface0 = nusb_transport.interface0_clone()?;
                    LiveTransferPool::NusbBulk(NusbBulkPool::allocate(
                        &iface0,
                        EP_RGB_IN,
                        *num_xfers,
                        *xfer_size,
                        move |chunk| {
                            if let Some(state) = rgb_state
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .as_mut()
                            {
                                state.on_data(chunk);
                            }
                        },
                    )?)
                }
                #[cfg(test)]
                RgbPoolFactory::Mock { fail_enable } => LiveTransferPool::Mock {
                    enabled: false,
                    fail_enable: *fail_enable,
                },
            };
            self.rgb_pool = Some(pool);
        }
        Ok(())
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
        let calib_res: Result<(), Freenect2Error> = {
            let mut guard = self
                .depth_proc
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            match guard.processor.load_ir_camera_params(calib.ir_params) {
                Ok(_) => {
                    guard.processor.load_p0_tables(&calib.p0_tables);
                    #[cfg(feature = "wgpu")]
                    {
                        guard.ensure_wgpu_registration(calib.ir_params, calib.color_params)
                    }
                    #[cfg(not(feature = "wgpu"))]
                    {
                        Ok(())
                    }
                }
                Err(err) => Err(err),
            }
        };
        if let Err(err) = calib_res {
            self.controller.rollback_start_on_pool_error();
            return Err(err);
        }
        self.p0_tables = Some(calib.p0_tables);
        if enable_rgb && let Err(err) = self.ensure_rgb_resources() {
            self.controller.rollback_start_on_pool_error();
            return Err(err);
        }
        {
            let mut guard = self
                .rgb_state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(state) = guard.as_mut() {
                state.parser.reset();
            }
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
        self.rgb_pool_factory = None;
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
            .as_ref()
            .map_or_else(RgbPacketStats::default, |s| s.parser.stats());
        StreamStats {
            depth,
            rgb,
            depth_process_errors: self.depth_process_errors.load(Ordering::Relaxed),
            rgb_decode_errors: self.rgb_decode_errors.load(Ordering::Relaxed),
        }
    }

    #[cfg(test)]
    pub(super) fn new_mock_for_test(
        mock: super::tests::MockUsbBackend,
        fail_rgb_submit: bool,
        fail_ir_submit: bool,
    ) -> Self {
        let depth_handoff = Arc::new(DepthHandoff::new());
        let rgb_handoff = Arc::new(RgbHandoff::new_lazy());
        let depth_state = Arc::new(Mutex::new(DepthStreamState::new(Arc::clone(
            &depth_handoff,
        ))));
        let registry = Arc::new(Mutex::new(Vec::new()));
        let guard = OpenRegistrationGuard {
            bus: 1,
            address: 1,
            registry,
        };
        let mut controller = DeviceController::new(LiveTransport::Mock(mock), "mock".to_owned());
        controller.set_status_poll_delay(Duration::ZERO);
        let _ = controller.open();
        Self::from_parts(
            controller,
            RgbPoolFactory::Mock {
                fail_enable: fail_rgb_submit,
            },
            LiveTransferPool::Mock {
                enabled: false,
                fail_enable: fail_ir_submit,
            },
            depth_state,
            depth_handoff,
            rgb_handoff,
            guard,
            #[cfg(feature = "rusb")]
            None,
        )
    }

    #[cfg(test)]
    pub(super) fn has_allocated_rgb_resources(&self) -> bool {
        let proc_allocated = self
            .rgb_proc
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .processor
            .frame_buffer()
            .len()
            == crate::types::COLOR_FRAME_BYTES;
        let state_allocated = self
            .rgb_state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some();
        self.rgb_pool.is_some()
            && (self.rgb_work_buf.is_some() || self.rgb_worker.is_some())
            && state_allocated
            && proc_allocated
    }

    #[cfg(all(test, feature = "wgpu"))]
    pub(super) fn has_wgpu_reg_for_test(&self) -> bool {
        self.depth_proc
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .wgpu_reg
            .is_some()
    }

    #[cfg(all(test, feature = "wgpu"))]
    pub(super) fn process_depth_packet_for_test(&self, seq: u32, ts: u32, pkt: &[u8]) -> bool {
        self.depth_proc
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .process_packet(seq, ts, pkt)
    }
}

impl Drop for Freenect2Device {
    fn drop(&mut self) {
        let _ = self.shutdown_internal();
    }
}
