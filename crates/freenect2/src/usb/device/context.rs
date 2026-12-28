use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

#[cfg(feature = "rusb")]
use rusb::{Context, Device, UsbContext};

use crate::error::{Freenect2Error, UsbError};
#[cfg(any(feature = "rusb", all(feature = "nusb", target_os = "linux")))]
use crate::usb::control::EP_IR_IN;
use crate::usb::discovery::Kinect2DeviceInfo;
#[cfg(feature = "rusb")]
use crate::usb::discovery::{check_libusb_version, enumerate_kinect2_devices, is_kinect2_ids};
#[cfg(feature = "rusb")]
use crate::usb::event_loop::EventLoop;
#[cfg(feature = "nusb")]
use crate::usb::nusb_backend::{
    NusbHandleTransport, device_bus_number, enumerate_nusb_kinect2_devices, find_nusb_device_info,
    nusb_device_serial,
};
#[cfg(all(feature = "nusb", target_os = "linux"))]
use crate::usb::nusb_iso::NusbIsoPool;
use crate::usb::transfer_pool::TransferPoolConfig;
#[cfg(feature = "rusb")]
use crate::usb::transfer_pool::{TransferKind, TransferPool};

use super::controller::DeviceController;
use super::handoff::{DepthHandoff, DepthStreamState, RgbHandoff};
use super::streams::Freenect2Device;
#[cfg(feature = "rusb")]
use super::transport::RusbHandleTransport;
use super::transport::{
    LiveTransferPool, LiveTransport, OpenDeviceRegistry, OpenRegistrationGuard, RgbPoolFactory,
    UsbBackend,
};

const OPEN_RETRY_ATTEMPTS: usize = 10;
const OPEN_RETRY_DELAY: Duration = Duration::from_millis(100);
const RESET_REENUMERATE_DELAY: Duration = Duration::from_secs(1);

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
            .ok_or_else(|| Freenect2Error::DeviceNotFound(format!("no Kinect v2 at index {index}")))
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
    pub fn open_device_by_serial(&self, serial: &str) -> Result<Freenect2Device, Freenect2Error> {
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
        let guard =
            self.reserve_open_guard(bus, address, expected_serial.unwrap_or_default().to_owned())?;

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
            |_t, cfg, depth_state| {
                let rgb_factory = RgbPoolFactory::Rusb {
                    usb: usb.clone(),
                    handle: Arc::clone(&handle_arc),
                    num_xfers: cfg.rgb_num_xfers,
                    xfer_size: cfg.rgb_xfer_size,
                };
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
                        let mut guard = depth_state.lock().unwrap_or_else(PoisonError::into_inner);
                        for &chunk in batch {
                            guard.on_data(chunk);
                        }
                    },
                )?);
                Ok((rgb_factory, ir_pool))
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

        let transport = LiveTransport::Nusb(NusbHandleTransport::new(dev, actual_bus, actual_addr));
        build_freenect2_device(
            transport,
            serial,
            guard,
            #[cfg(feature = "rusb")]
            None,
            |t, cfg, depth_state| {
                let Some(nusb_transport) = t.as_nusb() else {
                    return Err(Freenect2Error::Usb(UsbError::InvalidParam));
                };
                let rgb_factory = RgbPoolFactory::Nusb {
                    num_xfers: cfg.rgb_num_xfers,
                    xfer_size: cfg.rgb_xfer_size,
                };
                #[cfg(target_os = "linux")]
                let ir_pool = LiveTransferPool::NusbIso(NusbIsoPool::allocate(
                    nusb_transport.ir_fd_clone()?,
                    EP_IR_IN,
                    cfg.ir_num_xfers,
                    cfg.ir_pkts_per_xfer,
                    cfg.ir_pkt_size,
                    move |batch| {
                        let mut guard = depth_state.lock().unwrap_or_else(PoisonError::into_inner);
                        for &chunk in batch {
                            guard.on_data(chunk);
                        }
                    },
                )?);
                #[cfg(not(target_os = "linux"))]
                let ir_pool = {
                    let _ = (nusb_transport, depth_state);
                    LiveTransferPool::Unsupported
                };
                Ok((rgb_factory, ir_pool))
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
        Arc<Mutex<DepthStreamState>>,
    ) -> Result<(RgbPoolFactory, LiveTransferPool), Freenect2Error>,
) -> Result<Freenect2Device, Freenect2Error> {
    let mut controller = DeviceController::new(transport, serial);
    let max_iso_pkt = controller.open()?;
    let pool_cfg = TransferPoolConfig::from_env(max_iso_pkt);

    let depth_handoff = Arc::new(DepthHandoff::new());
    let rgb_handoff = Arc::new(RgbHandoff::new_lazy());
    let depth_state = Arc::new(Mutex::new(DepthStreamState::new(Arc::clone(
        &depth_handoff,
    ))));
    let (rgb_pool_factory, ir_pool) =
        make_pools(controller.transport(), pool_cfg, Arc::clone(&depth_state))?;

    Ok(Freenect2Device::from_parts(
        controller,
        rgb_pool_factory,
        ir_pool,
        depth_state,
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
