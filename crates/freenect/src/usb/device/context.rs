use std::sync::Arc;
#[cfg(any(feature = "rusb", all(feature = "nusb", target_os = "linux")))]
use std::sync::Weak;
#[cfg(any(feature = "rusb", test))]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(any(feature = "rusb", all(feature = "nusb", target_os = "linux")))]
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

#[cfg(feature = "rusb")]
use rusb::{Context, DeviceHandle, UsbContext};

use crate::error::FreenectError;
use crate::types::{DeviceAttributes, DeviceFlags};
use crate::usb::control::UsbControlIo;
#[cfg(feature = "rusb")]
use crate::usb::discovery::{
    count_devices, find_sibling_device, is_audio, is_camera, list_device_attributes,
};
#[cfg(feature = "nusb")]
use crate::usb::discovery::{is_audio_ids, is_camera_ids};
#[cfg(feature = "rusb")]
use crate::usb::iso::IsoStream;
#[cfg(feature = "nusb")]
use crate::usb::nusb_backend::{
    NusbSubdeviceHandle, count_nusb_devices, find_nusb_sibling, list_nusb_device_attributes,
    list_nusb_devices_vec,
};
#[cfg(all(feature = "nusb", target_os = "linux"))]
use crate::usb::nusb_iso::UsbfsCameraHandle;

use super::KinectDevice;
#[cfg(feature = "nusb")]
use super::open::open_nusb_kinect_device;
#[cfg(feature = "rusb")]
use super::open::open_rusb_kinect_device;
use super::open::resolve_k4w_serial;

/// USB transport backend used by [`FreenectContext`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum UsbBackend {
    /// `libusb` via `rusb` (default backend supporting async bulk + cross-platform iso).
    #[cfg(feature = "rusb")]
    #[default]
    Rusb,
    /// Pure-Rust `nusb` backend (with pure-Rust Linux `usbdevfs` camera control & isochronous I/O).
    #[cfg(feature = "nusb")]
    #[cfg_attr(not(feature = "rusb"), default)]
    Nusb,
}

#[derive(Clone)]
pub(super) enum LiveControl {
    #[cfg(feature = "rusb")]
    Rusb(Arc<DeviceHandle<Context>>),
    #[cfg(all(feature = "nusb", target_os = "linux"))]
    NusbCamera(Arc<UsbfsCameraHandle>),
    #[cfg(feature = "nusb")]
    NusbSubdevice(Arc<NusbSubdeviceHandle>),
    #[cfg(test)]
    Mock(Arc<dyn UsbControlIo + Send + Sync>),
}

impl UsbControlIo for LiveControl {
    fn write_control(
        &self,
        request_type: u8,
        request: u8,
        value: u16,
        index: u16,
        data: &[u8],
        timeout: Duration,
    ) -> Result<usize, FreenectError> {
        match self {
            #[cfg(feature = "rusb")]
            Self::Rusb(h) => UsbControlIo::write_control(
                &**h,
                request_type,
                request,
                value,
                index,
                data,
                timeout,
            ),
            #[cfg(all(feature = "nusb", target_os = "linux"))]
            Self::NusbCamera(h) => {
                h.write_control(request_type, request, value, index, data, timeout)
            }
            #[cfg(feature = "nusb")]
            Self::NusbSubdevice(h) => {
                h.write_control(request_type, request, value, index, data, timeout)
            }
            #[cfg(test)]
            Self::Mock(h) => h.write_control(request_type, request, value, index, data, timeout),
        }
    }

    fn read_control(
        &self,
        request_type: u8,
        request: u8,
        value: u16,
        index: u16,
        buf: &mut [u8],
        timeout: Duration,
    ) -> Result<usize, FreenectError> {
        match self {
            #[cfg(feature = "rusb")]
            Self::Rusb(h) => {
                UsbControlIo::read_control(&**h, request_type, request, value, index, buf, timeout)
            }
            #[cfg(all(feature = "nusb", target_os = "linux"))]
            Self::NusbCamera(h) => {
                h.read_control(request_type, request, value, index, buf, timeout)
            }
            #[cfg(feature = "nusb")]
            Self::NusbSubdevice(h) => {
                h.read_control(request_type, request, value, index, buf, timeout)
            }
            #[cfg(test)]
            Self::Mock(h) => h.read_control(request_type, request, value, index, buf, timeout),
        }
    }

    fn write_bulk(
        &self,
        endpoint: u8,
        data: &[u8],
        timeout: Duration,
    ) -> Result<usize, FreenectError> {
        match self {
            #[cfg(feature = "rusb")]
            Self::Rusb(h) => UsbControlIo::write_bulk(&**h, endpoint, data, timeout),
            #[cfg(all(feature = "nusb", target_os = "linux"))]
            Self::NusbCamera(h) => h.write_bulk(endpoint, data, timeout),
            #[cfg(feature = "nusb")]
            Self::NusbSubdevice(h) => h.write_bulk(endpoint, data, timeout),
            #[cfg(test)]
            Self::Mock(h) => h.write_bulk(endpoint, data, timeout),
        }
    }

    fn read_bulk(
        &self,
        endpoint: u8,
        buf: &mut [u8],
        timeout: Duration,
    ) -> Result<usize, FreenectError> {
        match self {
            #[cfg(feature = "rusb")]
            Self::Rusb(h) => UsbControlIo::read_bulk(&**h, endpoint, buf, timeout),
            #[cfg(all(feature = "nusb", target_os = "linux"))]
            Self::NusbCamera(h) => h.read_bulk(endpoint, buf, timeout),
            #[cfg(feature = "nusb")]
            Self::NusbSubdevice(h) => h.read_bulk(endpoint, buf, timeout),
            #[cfg(test)]
            Self::Mock(h) => h.read_bulk(endpoint, buf, timeout),
        }
    }
}

impl LiveControl {
    pub(super) fn release_subdevice(self) {
        match self {
            #[cfg(feature = "rusb")]
            Self::Rusb(handle) => {
                let _ = handle.release_interface(0);
            }
            #[cfg(all(feature = "nusb", target_os = "linux"))]
            Self::NusbCamera(handle) => handle.release_and_reattach(),
            #[cfg(feature = "nusb")]
            Self::NusbSubdevice(_) => {}
            #[cfg(test)]
            Self::Mock(_) => {}
        }
    }
}

/// RAII guard for a Linux `usbdevfs` isochronous stream slot so dropping `LiveIso::NusbCamera`
/// (for example during error rollback in `start_depth`/`start_video`) always stops and drains
/// kernel URBs rather than leaking them in flight.
#[cfg(all(feature = "nusb", target_os = "linux"))]
pub(super) struct NusbIsoGuard {
    pub(super) cam: Arc<UsbfsCameraHandle>,
    pub(super) slot: usize,
    pub(super) stopped: bool,
}

#[cfg(all(feature = "nusb", target_os = "linux"))]
impl NusbIsoGuard {
    pub(super) fn is_device_dead(&self) -> bool {
        self.cam.is_device_dead()
    }

    pub(super) fn stop(&mut self) {
        if !self.stopped {
            self.stopped = true;
            self.cam.stop_stream(self.slot);
        }
    }
}

#[cfg(all(feature = "nusb", target_os = "linux"))]
impl Drop for NusbIsoGuard {
    fn drop(&mut self) {
        self.stop();
    }
}

pub(super) enum LiveIso {
    #[cfg(feature = "rusb")]
    Rusb(IsoStream),
    #[cfg(all(feature = "nusb", target_os = "linux"))]
    NusbCamera(NusbIsoGuard),
    #[cfg(test)]
    Mock {
        dead: Arc<AtomicBool>,
        stopped: Arc<AtomicBool>,
    },
}

impl LiveIso {
    pub(super) fn is_device_dead(&self) -> bool {
        #[cfg(any(feature = "rusb", all(feature = "nusb", target_os = "linux"), test))]
        {
            match self {
                #[cfg(feature = "rusb")]
                Self::Rusb(stream) => stream.is_device_dead(),
                #[cfg(all(feature = "nusb", target_os = "linux"))]
                Self::NusbCamera(guard) => guard.is_device_dead(),
                #[cfg(test)]
                Self::Mock { dead, .. } => dead.load(Ordering::Acquire),
            }
        }
        #[cfg(not(any(feature = "rusb", all(feature = "nusb", target_os = "linux"), test)))]
        {
            match *self {}
        }
    }

    pub(super) fn stop(self) {
        #[cfg(any(feature = "rusb", all(feature = "nusb", target_os = "linux"), test))]
        {
            match self {
                #[cfg(feature = "rusb")]
                Self::Rusb(mut stream) => stream.stop(),
                #[cfg(all(feature = "nusb", target_os = "linux"))]
                Self::NusbCamera(mut guard) => guard.stop(),
                #[cfg(test)]
                Self::Mock { stopped, .. } => {
                    stopped.store(true, Ordering::Release);
                }
            }
        }
        #[cfg(not(any(feature = "rusb", all(feature = "nusb", target_os = "linux"), test)))]
        {
            match self {}
        }
    }
}

#[derive(Clone)]
pub(super) enum ContextBackend {
    #[cfg(feature = "rusb")]
    Rusb {
        ctx: Context,
        dead_flags: Arc<Mutex<Vec<Weak<AtomicBool>>>>,
    },
    #[cfg(feature = "nusb")]
    Nusb {
        #[cfg(target_os = "linux")]
        cameras: Arc<Mutex<Vec<Weak<UsbfsCameraHandle>>>>,
    },
}

impl ContextBackend {
    #[cfg(feature = "rusb")]
    pub(super) fn register_rusb_dead_flag(&self, weak: Weak<AtomicBool>) {
        match self {
            Self::Rusb { dead_flags, .. } => {
                let mut guard = dead_flags.lock().unwrap_or_else(PoisonError::into_inner);
                guard.retain(|w| w.strong_count() > 0);
                guard.push(weak);
            }
            #[cfg(feature = "nusb")]
            Self::Nusb { .. } => {}
        }
    }

    #[cfg(all(feature = "nusb", target_os = "linux"))]
    pub(super) fn register_nusb_camera(&self, cam: &Arc<UsbfsCameraHandle>) {
        match self {
            Self::Nusb { cameras } => {
                let mut guard = cameras.lock().unwrap_or_else(PoisonError::into_inner);
                guard.retain(|w| w.strong_count() > 0);
                guard.push(Arc::downgrade(cam));
            }
            #[cfg(feature = "rusb")]
            Self::Rusb { .. } => {}
        }
    }

    pub(super) fn process_events(&self, timeout: Option<Duration>) -> Result<(), FreenectError> {
        match self {
            #[cfg(feature = "rusb")]
            Self::Rusb { ctx, dead_flags } => {
                ctx.handle_events(timeout)?;
                let mut guard = dead_flags.lock().unwrap_or_else(PoisonError::into_inner);
                let mut disconnected = false;
                guard.retain(|w| {
                    if let Some(flag) = w.upgrade() {
                        if flag.load(Ordering::Acquire) {
                            disconnected = true;
                        }
                        true
                    } else {
                        false
                    }
                });
                drop(guard);
                if disconnected {
                    return Err(FreenectError::DeviceDisconnected);
                }
                Ok(())
            }
            #[cfg(feature = "nusb")]
            Self::Nusb {
                #[cfg(target_os = "linux")]
                cameras,
            } => {
                #[cfg(target_os = "linux")]
                {
                    const INLINE_CAMS: usize = 4;
                    let mut inline: [Option<Arc<UsbfsCameraHandle>>; INLINE_CAMS] =
                        [None, None, None, None];
                    let mut inline_len = 0_usize;
                    let mut multi: Option<Vec<Arc<UsbfsCameraHandle>>> = None;
                    {
                        let mut guard = cameras.lock().unwrap_or_else(PoisonError::into_inner);
                        guard.retain(|w| {
                            if let Some(cam) = w.upgrade() {
                                if let Some(vec) = multi.as_mut() {
                                    vec.push(cam);
                                } else if inline_len < INLINE_CAMS {
                                    inline[inline_len] = Some(cam);
                                    inline_len += 1;
                                } else {
                                    let mut vec = Vec::with_capacity(INLINE_CAMS + 2);
                                    for slot in &mut inline {
                                        if let Some(c) = slot.take() {
                                            vec.push(c);
                                        }
                                    }
                                    vec.push(cam);
                                    multi = Some(vec);
                                }
                                true
                            } else {
                                false
                            }
                        });
                    }
                    if let Some(live) = multi {
                        UsbfsCameraHandle::pump_multiple(&live, timeout)
                    } else if inline_len == 0 {
                        Ok(())
                    } else if inline_len == 1 {
                        if let Some(cam) = inline[0].as_ref() {
                            UsbfsCameraHandle::pump_multiple(std::slice::from_ref(cam), timeout)
                        } else {
                            Ok(())
                        }
                    } else {
                        // `2..=INLINE_CAMS` cameras: materialize compact stack slice without heap alloc.
                        let Some(first) = inline[0].take() else {
                            return Ok(());
                        };
                        let mut arr = [
                            Arc::clone(&first),
                            inline[1].take().unwrap_or_else(|| Arc::clone(&first)),
                            inline[2].take().unwrap_or_else(|| Arc::clone(&first)),
                            inline[3].take().unwrap_or_else(|| Arc::clone(&first)),
                        ];
                        arr[0] = first;
                        UsbfsCameraHandle::pump_multiple(&arr[..inline_len], timeout)
                    }
                }
                #[cfg(not(target_os = "linux"))]
                {
                    let _ = timeout;
                    Ok(())
                }
            }
        }
    }
}

#[cfg(test)]
impl ContextBackend {
    #[cfg_attr(not(feature = "rusb"), allow(clippy::unnecessary_wraps))]
    pub(super) fn test_backend() -> Result<Self, FreenectError> {
        #[cfg(feature = "rusb")]
        {
            Ok(Self::Rusb {
                ctx: Context::new()?,
                dead_flags: Arc::new(Mutex::new(Vec::new())),
            })
        }
        #[cfg(all(not(feature = "rusb"), feature = "nusb"))]
        {
            Ok(Self::Nusb {
                #[cfg(target_os = "linux")]
                cameras: Arc::new(Mutex::new(Vec::new())),
            })
        }
    }
}

/// USB driver context for discovering and opening Kinect v1 devices (`freenect_context`).
pub struct FreenectContext {
    backend: ContextBackend,
    enabled_subdevices: DeviceFlags,
    fw_nui: Option<Vec<u8>>,
    fw_k4w: Option<Vec<u8>>,
}

impl FreenectContext {
    /// Initialize a USB context using the crate's default [`UsbBackend`] (`MOTOR | CAMERA`).
    ///
    /// # Errors
    ///
    /// Returns [`FreenectError::Usb`] if context initialization fails.
    pub fn new() -> Result<Self, FreenectError> {
        Self::with_backend(UsbBackend::default())
    }

    /// Initialize a USB context using a specific [`UsbBackend`].
    ///
    /// # Errors
    ///
    /// Returns [`FreenectError::Usb`] if context initialization fails.
    pub fn with_backend(backend: UsbBackend) -> Result<Self, FreenectError> {
        let inner = match backend {
            #[cfg(feature = "rusb")]
            UsbBackend::Rusb => ContextBackend::Rusb {
                ctx: Context::new()?,
                dead_flags: Arc::new(Mutex::new(Vec::new())),
            },
            #[cfg(feature = "nusb")]
            UsbBackend::Nusb => ContextBackend::Nusb {
                #[cfg(target_os = "linux")]
                cameras: Arc::new(Mutex::new(Vec::new())),
            },
        };
        Ok(Self {
            backend: inner,
            enabled_subdevices: DeviceFlags::default(),
            fw_nui: None,
            fw_k4w: None,
        })
    }

    /// Active [`UsbBackend`] configured for this context.
    #[must_use]
    pub const fn backend(&self) -> UsbBackend {
        match &self.backend {
            #[cfg(feature = "rusb")]
            ContextBackend::Rusb { .. } => UsbBackend::Rusb,
            #[cfg(feature = "nusb")]
            ContextBackend::Nusb { .. } => UsbBackend::Nusb,
        }
    }

    /// Count connected Kinect v1 camera devices (`freenect_num_devices`).
    ///
    /// # Errors
    ///
    /// Returns [`FreenectError::Usb`] if enumeration fails.
    pub fn num_devices(&self) -> Result<usize, FreenectError> {
        match &self.backend {
            #[cfg(feature = "rusb")]
            ContextBackend::Rusb { ctx: usb, .. } => count_devices(usb),
            #[cfg(feature = "nusb")]
            ContextBackend::Nusb { .. } => count_nusb_devices(),
        }
    }

    /// Enumerate connected Kinect v1 serial attributes (`freenect_list_device_attributes`).
    ///
    /// # Errors
    ///
    /// Returns [`FreenectError::Usb`] if enumeration fails.
    pub fn list_devices(&self) -> Result<Vec<DeviceAttributes>, FreenectError> {
        match &self.backend {
            #[cfg(feature = "rusb")]
            ContextBackend::Rusb { ctx: usb, .. } => list_device_attributes(usb),
            #[cfg(feature = "nusb")]
            ContextBackend::Nusb { .. } => list_nusb_device_attributes(),
        }
    }

    /// Select which subdevices future [`Self::open_device`] calls should claim.
    pub const fn select_subdevices(&mut self, subdevs: DeviceFlags) {
        self.enabled_subdevices = subdevs;
    }

    /// Currently configured subdevice flags.
    #[must_use]
    pub const fn enabled_subdevices(&self) -> DeviceFlags {
        self.enabled_subdevices
    }

    /// Provide in-memory audio firmware bytes for Xbox 360 Kinect (`freenect_set_fw_address_nui`).
    pub fn set_fw_nui(&mut self, bytes: Vec<u8>) {
        self.fw_nui = Some(bytes);
    }

    /// Provide in-memory audio firmware bytes for K4W Kinect (`freenect_set_fw_address_k4w`).
    pub fn set_fw_k4w(&mut self, bytes: Vec<u8>) {
        self.fw_k4w = Some(bytes);
    }

    /// Pump pending USB events across all open streams belonging to this context
    /// (`freenect_process_events_timeout`).
    ///
    /// Under [`UsbBackend::Rusb`], handles `libusb` events and reports
    /// [`FreenectError::DeviceDisconnected`] if any active stream observed a disconnect.
    /// Under [`UsbBackend::Nusb`], polls all open Linux `usbdevfs` camera handles created from
    /// this context (on non-Linux platforms, `nusb` camera isochronous streaming is unsupported
    /// and this returns `Ok(())`).
    ///
    /// # Errors
    ///
    /// Returns [`FreenectError::DeviceDisconnected`] if a streaming device vanished, or
    /// [`FreenectError::Usb`] on USB event error.
    pub fn process_events(&self, timeout: Option<Duration>) -> Result<(), FreenectError> {
        self.backend.process_events(timeout)
    }

    /// Open a Kinect v1 device by bus index (`freenect_open_device`).
    ///
    /// # Errors
    ///
    /// Returns [`FreenectError::DeviceNotFound`] if `index` is out of range, or a USB/protocol
    /// error if subdevice opening, claiming, or calibration fetching fails.
    pub fn open_device(&self, index: usize) -> Result<KinectDevice, FreenectError> {
        match &self.backend {
            #[cfg(feature = "rusb")]
            ContextBackend::Rusb { ctx: usb, .. } => open_rusb_kinect_device(
                &self.backend,
                usb,
                index,
                self.enabled_subdevices,
                self.fw_nui.as_deref(),
                self.fw_k4w.as_deref(),
            ),
            #[cfg(feature = "nusb")]
            ContextBackend::Nusb { .. } => open_nusb_kinect_device(
                &self.backend,
                index,
                self.enabled_subdevices,
                self.fw_nui.as_deref(),
                self.fw_k4w.as_deref(),
            ),
        }
    }

    /// Open a Kinect v1 device matching `camera_serial` (`freenect_open_device_by_camera_serial`).
    ///
    /// # Errors
    ///
    /// Returns [`FreenectError::DeviceNotFound`] if no device matches `camera_serial`, or a USB/init error.
    pub fn open_device_by_serial(
        &self,
        camera_serial: &str,
    ) -> Result<KinectDevice, FreenectError> {
        match &self.backend {
            #[cfg(feature = "rusb")]
            ContextBackend::Rusb { ctx: usb, .. } => {
                let devices = usb.devices()?;
                let mut cam_idx = 0_usize;
                for cam in devices.iter() {
                    let Ok(desc) = cam.device_descriptor() else {
                        continue;
                    };
                    if !is_camera(&desc) {
                        continue;
                    }
                    let this_idx = cam_idx;
                    cam_idx += 1;
                    if desc.serial_number_string_index().is_none() {
                        continue;
                    }
                    let Ok(handle) = cam.open() else {
                        continue;
                    };
                    let Ok(raw) = handle.read_serial_number_string_ascii(&desc) else {
                        continue;
                    };
                    let serial = resolve_k4w_serial(raw, || {
                        let audio = find_sibling_device(&cam, &devices, is_audio)?;
                        let adesc = audio.device_descriptor().ok()?;
                        audio
                            .open()
                            .ok()?
                            .read_serial_number_string_ascii(&adesc)
                            .ok()
                    });
                    if serial == camera_serial {
                        drop(handle);
                        return self.open_device(this_idx);
                    }
                }
            }
            #[cfg(feature = "nusb")]
            ContextBackend::Nusb { .. } => {
                use nusb::MaybeFuture;

                let devices = list_nusb_devices_vec()?;
                let mut cam_idx = 0_usize;
                for cam in &devices {
                    if !is_camera_ids(cam.vendor_id(), cam.product_id()) {
                        continue;
                    }
                    let this_idx = cam_idx;
                    cam_idx += 1;
                    let Ok(Some(raw)) = cam.get_serial_number_string().wait() else {
                        continue;
                    };
                    let serial = resolve_k4w_serial(raw, || {
                        let idx = find_nusb_sibling(cam, &devices, is_audio_ids)?;
                        devices[idx]
                            .get_serial_number_string()
                            .wait()
                            .ok()
                            .flatten()
                    });
                    if serial == camera_serial {
                        return self.open_device(this_idx);
                    }
                }
            }
        }
        Err(FreenectError::DeviceNotFound(format!(
            "no Kinect v1 with serial {camera_serial}"
        )))
    }

    #[cfg(all(test, feature = "rusb"))]
    pub(super) fn register_test_dead_flag(&self, weak: Weak<AtomicBool>) {
        self.backend.register_rusb_dead_flag(weak);
    }
}
