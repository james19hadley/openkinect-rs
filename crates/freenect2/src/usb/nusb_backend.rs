#![forbid(unsafe_code)]

//! Pure-Rust `nusb` USB 3.0 transport for Kinect v2 discovery, control transfers, firmware
//! command transactions, and asynchronous bulk RGB streaming (`0x83`).

#[cfg(target_os = "linux")]
use std::os::fd::OwnedFd;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use nusb::descriptors::TransferType;
use nusb::transfer::{Bulk, ControlOut, ControlType, In, Out, Recipient};
use nusb::{Device, DeviceInfo, Endpoint, Interface, MaybeFuture};

use crate::error::{Freenect2Error, UsbError};
use crate::usb::command_transaction::BulkTransport;
use crate::usb::control::{
    CONTROL_AND_RGB_INTERFACE_ID, ControlTransport, EP_CMD_IN, EP_CMD_OUT, EP_IR_IN,
    IR_ALT_SETTING_ENABLED, IR_INTERFACE_ID, KINECT2_CONFIG_ID,
    parse_ss_endpoint_companion_wbytes_per_interval,
};
use crate::usb::discovery::{Kinect2DeviceInfo, is_kinect2_ids};

#[cfg(target_os = "linux")]
use crate::usb::nusb_iso;

const NUSB_POLL_TIMEOUT: Duration = Duration::from_millis(20);
const MAX_CONSECUTIVE_BULK_ERRORS: u32 = 32;
const BULK_ERROR_BACKOFF: Duration = Duration::from_millis(5);

type DataCallback = Box<dyn FnMut(&[u8]) + Send>;

/// Decode standard USB `bmRequestType` into `nusb` [`ControlType`] and [`Recipient`] for outbound
/// control transfers (`direction == HostToDevice`).
///
/// # Errors
///
/// Returns [`UsbError::InvalidParam`] if direction is IN (`0x80`) or control type / recipient
/// fields contain reserved values.
pub(crate) const fn decode_control_request_type(
    request_type: u8,
) -> Result<(ControlType, Recipient), UsbError> {
    if (request_type & 0x80) != 0 {
        return Err(UsbError::InvalidParam);
    }
    let ctrl = match (request_type >> 5) & 0x03 {
        0 => ControlType::Standard,
        1 => ControlType::Class,
        2 => ControlType::Vendor,
        _ => return Err(UsbError::InvalidParam),
    };
    let recipient = match request_type & 0x1F {
        0 => Recipient::Device,
        1 => Recipient::Interface,
        2 => Recipient::Endpoint,
        3 => Recipient::Other,
        _ => return Err(UsbError::InvalidParam),
    };
    Ok((ctrl, recipient))
}

#[cfg_attr(target_os = "linux", allow(dead_code))]
fn hash_bus_id(bus_id: &str) -> u8 {
    let trimmed = bus_id.trim();
    if let Ok(num) = trimmed.parse::<u8>() {
        return num;
    }
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        && let Ok(val) = u64::from_str_radix(hex, 16)
    {
        let mut folded = 0_u8;
        for byte in val.to_le_bytes() {
            folded = folded.wrapping_mul(31).wrapping_add(byte);
        }
        return if folded == 0 { 1 } else { folded };
    }
    // Deterministic 32-bit FNV-1a folded into a non-zero `u8` for non-numeric OS bus IDs
    // (e.g. Windows PCI paths like `PCIROOT(0)#PCI(1400)#USBROOT(0)`).
    let mut hash: u32 = 0x811C_9DC5;
    for &byte in trimmed.as_bytes() {
        hash ^= u32::from(byte);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    #[allow(clippy::cast_possible_truncation)]
    let folded = ((hash >> 24) ^ (hash >> 16) ^ (hash >> 8) ^ hash) as u8;
    if folded == 0 { 1 } else { folded }
}

pub(crate) fn device_bus_number(info: &DeviceInfo) -> u8 {
    #[cfg(target_os = "linux")]
    {
        info.busnum()
    }
    #[cfg(not(target_os = "linux"))]
    {
        hash_bus_id(info.bus_id())
    }
}

/// Read the cached USB serial string from `info`, falling back to querying the string descriptor.
pub(crate) fn nusb_device_serial(info: &DeviceInfo) -> Option<String> {
    if let Some(cached) = info.serial_number() {
        return Some(cached.to_owned());
    }
    info.get_serial_number_string().wait().ok().flatten()
}

/// Enumerate connected Kinect v2 USB devices via `nusb`.
///
/// Reuses cached serials for already-opened handles in `open_devices`.
///
/// # Errors
///
/// Returns [`Freenect2Error::Usb`] if `nusb` device enumeration fails.
pub(crate) fn enumerate_nusb_kinect2_devices(
    open_devices: &[(u8, u8, String)],
) -> Result<Vec<Kinect2DeviceInfo>, Freenect2Error> {
    let devices = nusb::list_devices().wait()?;
    let mut found = Vec::new();

    for dev in devices {
        if !is_kinect2_ids(dev.vendor_id(), dev.product_id()) {
            continue;
        }
        let bus_number = device_bus_number(&dev);
        let device_address = dev.device_address();

        if let Some((_, _, serial)) = open_devices
            .iter()
            .find(|(bus, addr, _)| *bus == bus_number && *addr == device_address)
        {
            found.push(Kinect2DeviceInfo {
                bus_number,
                device_address,
                vendor_id: dev.vendor_id(),
                product_id: dev.product_id(),
                serial: serial.clone(),
            });
            continue;
        }

        let Some(serial) = nusb_device_serial(&dev) else {
            continue;
        };

        found.push(Kinect2DeviceInfo {
            bus_number,
            device_address,
            vendor_id: dev.vendor_id(),
            product_id: dev.product_id(),
            serial,
        });
    }

    Ok(found)
}

/// Find a matching `nusb::DeviceInfo` by exact `(bus, address)`.
pub(crate) fn find_nusb_device_info(bus: u8, address: u8) -> Result<DeviceInfo, Freenect2Error> {
    let devices = nusb::list_devices().wait()?;
    for dev in devices {
        if !is_kinect2_ids(dev.vendor_id(), dev.product_id()) {
            continue;
        }
        if device_bus_number(&dev) == bus && dev.device_address() == address {
            return Ok(dev);
        }
    }
    Err(Freenect2Error::DeviceNotFound(format!(
        "no Kinect v2 at @{bus}:{address}"
    )))
}

/// Inspect `device`'s configuration `1` -> interface `1` alt-setting `1` -> endpoint `0x84`
/// `SuperSpeed` Endpoint Companion descriptor (`0x30`) and return `wBytesPerInterval`.
pub(crate) fn find_nusb_ir_max_iso_packet_size(device: &Device) -> Result<usize, Freenect2Error> {
    for cfg in device.configurations() {
        if cfg.configuration_value() != KINECT2_CONFIG_ID {
            continue;
        }
        for iface in cfg.interfaces() {
            for iface_desc in iface.alt_settings() {
                if iface_desc.alternate_setting() != IR_ALT_SETTING_ENABLED {
                    continue;
                }
                if let Some(bytes_per_interval) = iface_desc
                    .endpoints()
                    .filter(|ep| {
                        ep.address() == EP_IR_IN && ep.transfer_type() == TransferType::Isochronous
                    })
                    .find_map(|ep| {
                        ep.descriptors().find_map(|d| {
                            parse_ss_endpoint_companion_wbytes_per_interval(d.as_bytes())
                        })
                    })
                {
                    return Ok(usize::from(bytes_per_interval));
                }
            }
        }
    }
    Err(Freenect2Error::Usb(UsbError::NotFound))
}

/// Wrapper around `nusb::Device` (+ Interface `0` & optional Linux `usbfs` Interface `1` fd)
/// implementing [`ControlTransport`] and [`BulkTransport`].
pub(crate) struct NusbHandleTransport {
    device: Arc<Device>,
    #[cfg(target_os = "linux")]
    bus_number: u8,
    #[cfg(target_os = "linux")]
    device_address: u8,
    iface0: Mutex<Option<Interface>>,
    cmd_out: Mutex<Option<Endpoint<Bulk, Out>>>,
    cmd_in: Mutex<Option<Endpoint<Bulk, In>>>,
    #[cfg(target_os = "linux")]
    ir_fd: Mutex<Option<Arc<OwnedFd>>>,
    #[cfg(not(target_os = "linux"))]
    ir_iface: Mutex<Option<Interface>>,
}

impl NusbHandleTransport {
    pub(crate) fn new(device: Device, bus_number: u8, device_address: u8) -> Self {
        #[cfg(not(target_os = "linux"))]
        let _ = (bus_number, device_address);
        Self {
            device: Arc::new(device),
            #[cfg(target_os = "linux")]
            bus_number,
            #[cfg(target_os = "linux")]
            device_address,
            iface0: Mutex::new(None),
            cmd_out: Mutex::new(None),
            cmd_in: Mutex::new(None),
            #[cfg(target_os = "linux")]
            ir_fd: Mutex::new(None),
            #[cfg(not(target_os = "linux"))]
            ir_iface: Mutex::new(None),
        }
    }

    pub(crate) fn interface0_clone(&self) -> Result<Interface, Freenect2Error> {
        let guard = self
            .iface0
            .lock()
            .map_err(|_| Freenect2Error::Usb(UsbError::Other("mutex poisoned".to_owned())))?;
        guard
            .as_ref()
            .cloned()
            .ok_or_else(|| Freenect2Error::Usb(UsbError::Other("interface 0 not claimed".into())))
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn ir_fd_clone(&self) -> Result<Arc<OwnedFd>, Freenect2Error> {
        let guard = self
            .ir_fd
            .lock()
            .map_err(|_| Freenect2Error::Usb(UsbError::Other("mutex poisoned".to_owned())))?;
        guard
            .as_ref()
            .map(Arc::clone)
            .ok_or_else(|| Freenect2Error::Usb(UsbError::Other("interface 1 not claimed".into())))
    }
}

impl ControlTransport for NusbHandleTransport {
    fn active_configuration(&self) -> Result<u8, Freenect2Error> {
        match self.device.active_configuration() {
            Ok(cfg) => Ok(cfg.configuration_value()),
            Err(_) => Ok(0),
        }
    }

    fn set_active_configuration(&mut self, config: u8) -> Result<(), Freenect2Error> {
        #[cfg(not(target_os = "windows"))]
        {
            self.device.set_configuration(config).wait()?;
            Ok(())
        }
        #[cfg(target_os = "windows")]
        {
            if self.active_configuration()? == config {
                Ok(())
            } else {
                Err(Freenect2Error::Usb(UsbError::NotSupported))
            }
        }
    }

    fn claim_interface(&mut self, iface: u8) -> Result<(), Freenect2Error> {
        if iface == CONTROL_AND_RGB_INTERFACE_ID {
            let mut guard = self
                .iface0
                .lock()
                .map_err(|_| Freenect2Error::Usb(UsbError::Other("mutex poisoned".to_owned())))?;
            if guard.is_none() {
                let claimed = self.device.detach_and_claim_interface(iface).wait()?;
                *guard = Some(claimed);
            }
            return Ok(());
        }

        if iface == IR_INTERFACE_ID {
            #[cfg(target_os = "linux")]
            {
                let mut guard = self.ir_fd.lock().map_err(|_| {
                    Freenect2Error::Usb(UsbError::Other("mutex poisoned".to_owned()))
                })?;
                if guard.is_none() {
                    let fd = nusb_iso::open_usbfs_device(self.bus_number, self.device_address)?;
                    nusb_iso::claim_interface(&fd, IR_INTERFACE_ID)?;
                    *guard = Some(Arc::new(fd));
                }
                return Ok(());
            }
            #[cfg(not(target_os = "linux"))]
            {
                let mut guard = self.ir_iface.lock().map_err(|_| {
                    Freenect2Error::Usb(UsbError::Other("mutex poisoned".to_owned()))
                })?;
                if guard.is_none() {
                    let claimed = self.device.detach_and_claim_interface(iface).wait()?;
                    *guard = Some(claimed);
                }
                return Ok(());
            }
        }

        Err(Freenect2Error::Usb(UsbError::InvalidParam))
    }

    fn release_interface(&mut self, iface: u8) -> Result<(), Freenect2Error> {
        if iface == CONTROL_AND_RGB_INTERFACE_ID {
            if let Ok(mut out) = self.cmd_out.lock() {
                let _ = out.take();
            }
            if let Ok(mut inp) = self.cmd_in.lock() {
                let _ = inp.take();
            }
            if let Ok(mut guard) = self.iface0.lock()
                && let Some(claimed) = guard.take()
            {
                claimed.release().wait()?;
            }
            return Ok(());
        }

        if iface == IR_INTERFACE_ID {
            #[cfg(target_os = "linux")]
            {
                if let Ok(mut guard) = self.ir_fd.lock()
                    && let Some(fd) = guard.take()
                {
                    nusb_iso::release_interface(&*fd, IR_INTERFACE_ID)?;
                }
                return Ok(());
            }
            #[cfg(not(target_os = "linux"))]
            {
                if let Ok(mut guard) = self.ir_iface.lock()
                    && let Some(claimed) = guard.take()
                {
                    claimed.release().wait()?;
                }
                return Ok(());
            }
        }

        Err(Freenect2Error::Usb(UsbError::InvalidParam))
    }

    fn set_alternate_setting(&mut self, iface: u8, alt_setting: u8) -> Result<(), Freenect2Error> {
        if iface == IR_INTERFACE_ID {
            #[cfg(target_os = "linux")]
            {
                let fd = self.ir_fd_clone()?;
                return nusb_iso::set_interface(&*fd, iface, alt_setting);
            }
            #[cfg(not(target_os = "linux"))]
            {
                let guard = self.ir_iface.lock().map_err(|_| {
                    Freenect2Error::Usb(UsbError::Other("mutex poisoned".to_owned()))
                })?;
                let claimed = guard.as_ref().ok_or_else(|| {
                    Freenect2Error::Usb(UsbError::Other("interface 1 not claimed".into()))
                })?;
                claimed.set_alt_setting(alt_setting).wait()?;
                return Ok(());
            }
        }

        if iface == CONTROL_AND_RGB_INTERFACE_ID {
            let iface0 = self.interface0_clone()?;
            iface0.set_alt_setting(alt_setting).wait()?;
            return Ok(());
        }

        Err(Freenect2Error::Usb(UsbError::InvalidParam))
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
        let (control_type, recipient) = decode_control_request_type(request_type)?;
        let ctrl = ControlOut {
            control_type,
            recipient,
            request,
            value,
            index,
            data,
        };
        let iface_opt = self.iface0.lock().ok().and_then(|g| g.as_ref().cloned());
        if let Some(iface0) = iface_opt {
            iface0.control_out(ctrl, timeout).wait()?;
            return Ok(data.len());
        }

        #[cfg(not(target_os = "windows"))]
        {
            self.device.control_out(ctrl, timeout).wait()?;
            Ok(data.len())
        }
        #[cfg(target_os = "windows")]
        {
            Err(Freenect2Error::Usb(UsbError::NotSupported))
        }
    }

    fn ir_max_iso_packet_size(&self) -> Result<usize, Freenect2Error> {
        find_nusb_ir_max_iso_packet_size(&self.device)
    }
}

impl BulkTransport for NusbHandleTransport {
    fn write_bulk(
        &mut self,
        endpoint: u8,
        data: &[u8],
        timeout: Duration,
    ) -> Result<usize, Freenect2Error> {
        if endpoint != EP_CMD_OUT {
            return Err(Freenect2Error::Usb(UsbError::InvalidParam));
        }
        let mut guard = self
            .cmd_out
            .lock()
            .map_err(|_| Freenect2Error::Usb(UsbError::Other("mutex poisoned".to_owned())))?;
        if guard.is_none() {
            let iface0 = self.interface0_clone()?;
            *guard = Some(iface0.endpoint::<Bulk, Out>(endpoint)?);
        }
        let ep = guard
            .as_mut()
            .ok_or(Freenect2Error::Usb(UsbError::NotFound))?;
        let mut buf = ep.allocate(data.len());
        buf.extend_from_slice(data);
        let completion = ep.transfer_blocking(buf, timeout);
        completion.status?;
        Ok(completion.actual_len)
    }

    fn read_bulk(
        &mut self,
        endpoint: u8,
        out_buf: &mut [u8],
        timeout: Duration,
    ) -> Result<usize, Freenect2Error> {
        if endpoint != EP_CMD_IN {
            return Err(Freenect2Error::Usb(UsbError::InvalidParam));
        }
        let mut guard = self
            .cmd_in
            .lock()
            .map_err(|_| Freenect2Error::Usb(UsbError::Other("mutex poisoned".to_owned())))?;
        if guard.is_none() {
            let iface0 = self.interface0_clone()?;
            *guard = Some(iface0.endpoint::<Bulk, In>(endpoint)?);
        }
        let ep = guard
            .as_mut()
            .ok_or(Freenect2Error::Usb(UsbError::NotFound))?;

        if out_buf.is_empty() {
            return Ok(0);
        }
        // `nusb` requires IN `requested_len` to be a nonzero multiple of `ep.max_packet_size()`.
        let max_pkt = ep.max_packet_size().max(1);
        let req_len = out_buf
            .len()
            .div_ceil(max_pkt)
            .checked_mul(max_pkt)
            .ok_or(Freenect2Error::Usb(UsbError::InvalidParam))?;
        let mut buf = ep.allocate(req_len);
        buf.set_requested_len(req_len);

        let completion = ep.transfer_blocking(buf, timeout);
        completion.status?;
        let n = completion
            .actual_len
            .min(completion.buffer.len())
            .min(out_buf.len());
        out_buf[..n].copy_from_slice(&completion.buffer[..n]);
        Ok(n)
    }
}

/// Safe wake signal bridging `nusb::Endpoint::poll_next_complete` notifications and explicit
/// shutdown wakeups from `NusbBulkPool::disable_and_cancel`.
struct BulkWakeSignal {
    notified: Mutex<bool>,
    cv: Condvar,
}

impl BulkWakeSignal {
    const fn new() -> Self {
        Self {
            notified: Mutex::new(false),
            cv: Condvar::new(),
        }
    }

    fn signal(&self) {
        let mut notified = self.notified.lock().unwrap_or_else(PoisonError::into_inner);
        if !*notified {
            *notified = true;
            self.cv.notify_one();
        }
    }

    fn wait_timeout(&self, timeout: Duration) {
        let mut notified = self.notified.lock().unwrap_or_else(PoisonError::into_inner);
        if !*notified {
            let (next, _) = self
                .cv
                .wait_timeout(notified, timeout)
                .unwrap_or_else(PoisonError::into_inner);
            notified = next;
        }
        *notified = false;
    }
}

impl Wake for BulkWakeSignal {
    fn wake(self: Arc<Self>) {
        self.signal();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.signal();
    }
}

struct BulkWorkerState {
    ep: Arc<Mutex<Endpoint<Bulk, In>>>,
    wake: Arc<BulkWakeSignal>,
    req_len: usize,
    buffers: Vec<nusb::transfer::Buffer>,
    enable_submit: Arc<AtomicBool>,
    device_dead: Arc<AtomicBool>,
    on_data: DataCallback,
}

impl BulkWorkerState {
    fn run_until_stopped(&mut self) {
        let waker = Waker::from(Arc::clone(&self.wake));
        let mut cx = Context::from_waker(&waker);
        let mut consecutive_errors = 0_u32;

        while self.enable_submit.load(Ordering::Acquire)
            && !self.device_dead.load(Ordering::Acquire)
        {
            let poll_res = {
                let mut ep = self.ep.lock().unwrap_or_else(PoisonError::into_inner);
                if ep.pending() == 0 {
                    break;
                }
                ep.poll_next_complete(&mut cx)
            };
            let Poll::Ready(mut completion) = poll_res else {
                self.wake.wait_timeout(NUSB_POLL_TIMEOUT);
                continue;
            };

            let status = completion.status;
            let actual = completion.actual_len.min(completion.buffer.len());
            if let Err(err) = status {
                if matches!(err, nusb::transfer::TransferError::Disconnected)
                    || (matches!(err, nusb::transfer::TransferError::Cancelled)
                        && self.enable_submit.load(Ordering::Acquire))
                {
                    self.device_dead.store(true, Ordering::Release);
                    self.recycle_buffer(completion.buffer);
                    break;
                }
                consecutive_errors = consecutive_errors.saturating_add(1);
                if consecutive_errors >= MAX_CONSECUTIVE_BULK_ERRORS {
                    self.device_dead.store(true, Ordering::Release);
                    self.recycle_buffer(completion.buffer);
                    break;
                }
                if self.enable_submit.load(Ordering::Acquire) {
                    thread::sleep(BULK_ERROR_BACKOFF);
                }
            } else {
                consecutive_errors = 0;
                if self.enable_submit.load(Ordering::Acquire) {
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        (self.on_data)(&completion.buffer[..actual]);
                    }));
                }
            }

            if self.enable_submit.load(Ordering::Acquire)
                && !self.device_dead.load(Ordering::Acquire)
            {
                completion.buffer.clear();
                completion.buffer.set_requested_len(self.req_len);
                let mut ep = self.ep.lock().unwrap_or_else(PoisonError::into_inner);
                if self.enable_submit.load(Ordering::Acquire)
                    && !self.device_dead.load(Ordering::Acquire)
                {
                    ep.submit(completion.buffer);
                } else {
                    drop(ep);
                    self.recycle_buffer(completion.buffer);
                }
            } else {
                self.recycle_buffer(completion.buffer);
            }
        }
    }

    fn cancel_and_drain(&mut self) {
        let mut ep = self.ep.lock().unwrap_or_else(PoisonError::into_inner);
        if ep.pending() > 0 {
            ep.cancel_all();
        }
        while ep.pending() > 0 {
            if let Some(mut completion) = ep.wait_next_complete(Duration::from_secs(1)) {
                completion.buffer.clear();
                completion.buffer.set_requested_len(self.req_len);
                self.buffers.push(completion.buffer);
            } else {
                break;
            }
        }
    }

    fn recycle_buffer(&mut self, mut buf: nusb::transfer::Buffer) {
        buf.clear();
        buf.set_requested_len(self.req_len);
        self.buffers.push(buf);
    }
}

/// Pre-allocated pure-Rust `nusb` bulk IN pool for Kinect v2 RGB frames (`0x83`).
pub(crate) struct NusbBulkPool {
    enable_submit: Arc<AtomicBool>,
    device_dead: Arc<AtomicBool>,
    ep: Arc<Mutex<Endpoint<Bulk, In>>>,
    wake: Arc<BulkWakeSignal>,
    state: Arc<Mutex<Option<BulkWorkerState>>>,
    worker: Option<JoinHandle<()>>,
}

impl NusbBulkPool {
    pub(crate) fn allocate(
        iface0: &Interface,
        endpoint: u8,
        num_transfers: usize,
        transfer_size: usize,
        on_data: impl FnMut(&[u8]) + Send + 'static,
    ) -> Result<Self, Freenect2Error> {
        if num_transfers == 0 || transfer_size == 0 {
            return Err(Freenect2Error::Usb(UsbError::InvalidParam));
        }
        let ep = iface0.endpoint::<Bulk, In>(endpoint)?;
        let max_pkt = ep.max_packet_size().max(1);
        let req_len = transfer_size
            .div_ceil(max_pkt)
            .checked_mul(max_pkt)
            .ok_or(Freenect2Error::Usb(UsbError::InvalidParam))?;

        let mut buffers = Vec::with_capacity(num_transfers);
        for _ in 0..num_transfers {
            let mut b = ep.allocate(req_len);
            b.set_requested_len(req_len);
            buffers.push(b);
        }

        let enable_submit = Arc::new(AtomicBool::new(false));
        let device_dead = Arc::new(AtomicBool::new(false));
        let ep_arc = Arc::new(Mutex::new(ep));
        let wake = Arc::new(BulkWakeSignal::new());
        let worker_state = BulkWorkerState {
            ep: Arc::clone(&ep_arc),
            wake: Arc::clone(&wake),
            req_len,
            buffers,
            enable_submit: Arc::clone(&enable_submit),
            device_dead: Arc::clone(&device_dead),
            on_data: Box::new(on_data),
        };

        Ok(Self {
            enable_submit,
            device_dead,
            ep: ep_arc,
            wake,
            state: Arc::new(Mutex::new(Some(worker_state))),
            worker: None,
        })
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.enable_submit.load(Ordering::Acquire)
    }

    pub(crate) fn is_device_dead(&self) -> bool {
        self.device_dead.load(Ordering::Acquire)
    }

    pub(crate) fn enable_and_submit(&mut self) -> Result<(), Freenect2Error> {
        if self.is_enabled() {
            return Ok(());
        }
        self.device_dead.store(false, Ordering::Release);

        {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| Freenect2Error::Usb(UsbError::Other("mutex poisoned".to_owned())))?;
            let Some(ws) = guard.as_mut() else {
                return Err(Freenect2Error::Usb(UsbError::InvalidParam));
            };
            let mut ep = self
                .ep
                .lock()
                .map_err(|_| Freenect2Error::Usb(UsbError::Other("mutex poisoned".to_owned())))?;
            self.enable_submit.store(true, Ordering::Release);
            let req_len = ws.req_len;
            for mut buf in ws.buffers.drain(..) {
                buf.clear();
                buf.set_requested_len(req_len);
                ep.submit(buf);
            }
            if ep.pending() == 0 {
                self.enable_submit.store(false, Ordering::Release);
                return Err(Freenect2Error::Usb(UsbError::InvalidParam));
            }
        }

        let state_arc = Arc::clone(&self.state);
        match thread::Builder::new()
            .name("freenect2-nusb-rgb".to_owned())
            .spawn(move || {
                let mut guard = state_arc.lock().unwrap_or_else(PoisonError::into_inner);
                if let Some(ws) = guard.as_mut() {
                    ws.run_until_stopped();
                }
            }) {
            Ok(handle) => {
                self.worker = Some(handle);
                Ok(())
            }
            Err(err) => {
                self.disable_and_cancel();
                Err(Freenect2Error::Usb(UsbError::from_io_error(&err)))
            }
        }
    }

    pub(crate) fn disable_and_cancel(&mut self) {
        if !self.is_enabled() && self.worker.is_none() {
            return;
        }
        // Cancel pending URBs and wake the worker BEFORE joining so stop never stalls for
        // `NUSB_POLL_TIMEOUT` (20 ms) when the bulk stream is paused or idle.
        {
            let mut ep = self.ep.lock().unwrap_or_else(PoisonError::into_inner);
            self.enable_submit.store(false, Ordering::Release);
            if ep.pending() > 0 {
                ep.cancel_all();
            }
        }
        self.wake.signal();
        if let Some(join) = self.worker.take() {
            let _ = join.join();
        }
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(ws) = guard.as_mut() {
            ws.cancel_and_drain();
        }
    }
}

impl Drop for NusbBulkPool {
    fn drop(&mut self) {
        self.disable_and_cancel();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_outbound_control_request_types_and_rejects_invalid() {
        assert_eq!(
            decode_control_request_type(0x00),
            Ok((ControlType::Standard, Recipient::Device))
        );
        assert_eq!(
            decode_control_request_type(0x01),
            Ok((ControlType::Standard, Recipient::Interface))
        );
        assert_eq!(
            decode_control_request_type(0x40),
            Ok((ControlType::Vendor, Recipient::Device))
        );
        assert_eq!(
            decode_control_request_type(0x22),
            Ok((ControlType::Class, Recipient::Endpoint))
        );
        assert_eq!(
            decode_control_request_type(0x80),
            Err(UsbError::InvalidParam)
        );
        assert_eq!(
            decode_control_request_type(0x60),
            Err(UsbError::InvalidParam)
        );
        assert_eq!(
            decode_control_request_type(0x04),
            Err(UsbError::InvalidParam)
        );
    }

    #[test]
    fn nusb_kinect2_enumeration_runs_cleanly_without_device() {
        let _ = enumerate_nusb_kinect2_devices(&[]);
    }

    #[test]
    fn non_linux_bus_id_hash_distinguishes_controllers_without_zero_collision() {
        assert_eq!(hash_bus_id("3"), 3);
        assert_eq!(hash_bus_id("0"), 0);
        let mac_a = hash_bus_id("0x14000000");
        let mac_b = hash_bus_id("0x01000000");
        assert_ne!(mac_a, 0);
        assert_ne!(mac_b, 0);
        assert_ne!(mac_a, mac_b);

        let win_a = hash_bus_id("PCIROOT(0)#PCI(1400)#USBROOT(0)");
        let win_b = hash_bus_id("PCIROOT(0)#PCI(1D00)#USBROOT(0)");
        assert_ne!(win_a, 0);
        assert_ne!(win_b, 0);
        assert_ne!(win_a, win_b);
    }

    #[test]
    fn bulk_wake_signal_wakes_promptly_and_preserves_pre_signal() {
        let sig = Arc::new(BulkWakeSignal::new());
        // Pre-signaled wakeup must return immediately without sleeping.
        sig.signal();
        let t0 = std::time::Instant::now();
        sig.wait_timeout(Duration::from_secs(2));
        assert!(t0.elapsed() < Duration::from_millis(200));

        // Cross-thread wakeup via `Waker` interrupts a long wait promptly.
        let sig_c = Arc::clone(&sig);
        let waker = Waker::from(Arc::clone(&sig));
        let handle = thread::spawn(move || {
            let start = std::time::Instant::now();
            sig_c.wait_timeout(Duration::from_secs(2));
            start.elapsed()
        });
        thread::sleep(Duration::from_millis(5));
        waker.wake_by_ref();
        let elapsed = handle.join().ok().unwrap_or(Duration::from_secs(2));
        assert!(elapsed < Duration::from_millis(500));
    }
}
