#![forbid(unsafe_code)]

//! High-level Kinect v1 context, device handle, and zero-allocation streaming pipelines.

/// Typed view over a completed depth frame passed to the depth stream callback.
#[derive(Debug, Clone, Copy)]
pub enum DepthFrame<'a> {
    /// Unpacked `u16` samples (`Depth11Bit`, `Depth10Bit`, `Mm`, `Registered`), `307_200` pixels.
    U16(&'a [u16]),
    /// Packed raw bytes (`Depth11BitPacked`, `Depth10BitPacked`).
    Packed(&'a [u8]),
}

impl<'a> DepthFrame<'a> {
    /// Returns the `u16` pixel slice if this frame is an unpacked or millimeter format.
    #[must_use]
    pub const fn as_u16(self) -> Option<&'a [u16]> {
        match self {
            Self::U16(slice) => Some(slice),
            Self::Packed(_) => None,
        }
    }

    /// Returns the raw byte slice if this frame is a packed format.
    #[must_use]
    pub const fn as_packed(self) -> Option<&'a [u8]> {
        match self {
            Self::Packed(slice) => Some(slice),
            Self::U16(_) => None,
        }
    }
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
mod live {
    #[cfg(any(feature = "rusb", all(feature = "nusb", target_os = "linux")))]
    use std::sync::Weak;
    #[cfg(any(feature = "rusb", test))]
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex, PoisonError};
    use std::time::Duration;

    #[cfg(feature = "rusb")]
    use rusb::{Context, Device, DeviceHandle, UsbContext};

    use crate::error::{FreenectError, UsbError};
    use crate::lut::{DepthLut, ZeroPlaneInfo};
    use crate::protocol::PacketAssembler;
    use crate::registration::{RegInfo, RegPadInfo, Registration};
    use crate::types::{
        DEPTH_PIXELS, DEPTH_PKTDSIZE, DepthFormat, DeviceAttributes, DeviceFlags, Flag, FrameMode,
        LedOption, PID_K4W_AUDIO, PID_K4W_CAMERA, PID_NUI_AUDIO, RawTiltState, Resolution,
        VIDEO_PKTDSIZE, VideoFormat, find_depth_mode, find_video_mode,
    };
    use crate::unpack::{unpack_10bit_to_16bit, unpack_11bit_to_16bit};
    use crate::usb::control::{
        UsbControlIo, fetch_reg_const_shift, fetch_reg_info, fetch_reg_pad_info,
        fetch_zero_plane_info, get_exposure, get_ir_brightness, set_exposure, set_flag,
        set_ir_brightness, set_led_alt, set_led_motor, set_tilt_alt, set_tilt_motor,
        update_tilt_alt, update_tilt_motor, upload_firmware_from_disk, upload_firmware_from_memory,
        write_register,
    };
    #[cfg(feature = "rusb")]
    use crate::usb::discovery::{
        count_devices, find_sibling_device, is_audio, is_camera, is_motor, list_device_attributes,
    };
    #[cfg(feature = "nusb")]
    use crate::usb::discovery::{is_audio_ids, is_camera_ids, is_motor_ids};
    #[cfg(feature = "rusb")]
    use crate::usb::iso::{IsoStream, max_iso_packet_size};
    #[cfg(all(feature = "nusb", target_os = "linux"))]
    use crate::usb::nusb_backend::nusb_max_iso_packet_size;
    #[cfg(feature = "nusb")]
    use crate::usb::nusb_backend::{
        NusbSubdeviceHandle, count_nusb_devices, find_nusb_camera_by_index, find_nusb_sibling,
        list_nusb_device_attributes, list_nusb_devices_vec,
    };
    #[cfg(all(feature = "nusb", target_os = "linux"))]
    use crate::usb::nusb_iso::{DEPTH_STREAM_SLOT, UsbfsCameraHandle, VIDEO_STREAM_SLOT};
    use crate::video::decode_video_frame;

    use super::DepthFrame;

    const DEPTH_PKTBUF: usize = 1920;
    const VIDEO_PKTBUF: usize = 1920;
    #[cfg(any(feature = "rusb", all(feature = "nusb", target_os = "linux")))]
    const PKTS_PER_XFER: usize = 32;
    #[cfg(any(feature = "rusb", all(feature = "nusb", target_os = "linux")))]
    const NUM_XFERS: usize = 8;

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
    enum LiveControl {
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
                Self::Mock(h) => {
                    h.write_control(request_type, request, value, index, data, timeout)
                }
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
                Self::Rusb(h) => UsbControlIo::read_control(
                    &**h,
                    request_type,
                    request,
                    value,
                    index,
                    buf,
                    timeout,
                ),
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
        fn release_subdevice(self) {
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
    struct NusbIsoGuard {
        cam: Arc<UsbfsCameraHandle>,
        slot: usize,
        stopped: bool,
    }

    #[cfg(all(feature = "nusb", target_os = "linux"))]
    impl NusbIsoGuard {
        fn is_device_dead(&self) -> bool {
            self.cam.is_device_dead()
        }

        fn stop(&mut self) {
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

    enum LiveIso {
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
        fn is_device_dead(&self) -> bool {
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

        fn stop(self) {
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
        fn register_rusb_dead_flag(&self, weak: Weak<AtomicBool>) {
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
        fn register_nusb_camera(&self, cam: &Arc<UsbfsCameraHandle>) {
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

        fn process_events(&self, timeout: Option<Duration>) -> Result<(), FreenectError> {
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

    type DepthCallback = Box<dyn FnMut(DepthFrame<'_>, u32) + Send>;
    type VideoCallback = Box<dyn FnMut(&[u8], u32) + Send>;

    struct DepthPipeline {
        assembler: PacketAssembler,
        format: DepthFormat,
        raw_buf: Vec<u8>,
        proc_buf: Vec<u16>,
        lut: Option<DepthLut>,
        registration: Option<Registration>,
        callback: Option<DepthCallback>,
    }

    impl DepthPipeline {
        fn on_packet(&mut self, pkt: &[u8]) {
            let Some(done) = self.assembler.process_packet(pkt, &mut self.raw_buf) else {
                return;
            };
            let ts = done.timestamp;
            let raw_slice = &self.raw_buf[..done.bytes.min(self.raw_buf.len())];

            if matches!(
                self.format,
                DepthFormat::Depth11BitPacked | DepthFormat::Depth10BitPacked
            ) {
                if let Some(cb) = self.callback.as_mut() {
                    cb(DepthFrame::Packed(raw_slice), ts);
                }
                return;
            }

            let ok = match self.format {
                DepthFormat::Depth11Bit => {
                    unpack_11bit_to_16bit(raw_slice, &mut self.proc_buf).is_ok()
                }
                DepthFormat::Depth10Bit => {
                    unpack_10bit_to_16bit(raw_slice, &mut self.proc_buf).is_ok()
                }
                DepthFormat::Mm => self
                    .lut
                    .as_ref()
                    .is_some_and(|l| l.apply_packed_to_mm(raw_slice, &mut self.proc_buf).is_ok()),
                DepthFormat::Registered => self
                    .registration
                    .as_ref()
                    .is_some_and(|r| r.apply_packed(raw_slice, &mut self.proc_buf).is_ok()),
                DepthFormat::Depth11BitPacked | DepthFormat::Depth10BitPacked => false,
            };
            if ok && let Some(cb) = self.callback.as_mut() {
                cb(DepthFrame::U16(&self.proc_buf), ts);
            }
        }
    }

    struct VideoPipeline {
        assembler: PacketAssembler,
        mode: FrameMode<VideoFormat>,
        split_bufs: bool,
        raw_buf: Vec<u8>,
        proc_buf: Vec<u8>,
        callback: Option<VideoCallback>,
    }

    impl VideoPipeline {
        fn on_packet(&mut self, pkt: &[u8]) {
            let target = if self.split_bufs {
                &mut self.raw_buf
            } else {
                &mut self.proc_buf
            };
            let Some(done) = self.assembler.process_packet(pkt, target) else {
                return;
            };

            if self.split_bufs {
                let raw_len = done.bytes.min(self.raw_buf.len());
                if decode_video_frame(self.mode, &self.raw_buf[..raw_len], &mut self.proc_buf)
                    .is_err()
                {
                    return;
                }
            }

            if let Some(cb) = self.callback.as_mut() {
                cb(&self.proc_buf[..self.mode.bytes], done.timestamp);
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

    fn resolve_k4w_serial(serial: String, audio_serial: impl FnOnce() -> Option<String>) -> String {
        if serial.starts_with("0000000000000000")
            && let Some(alt) = audio_serial()
            && !alt.is_empty()
        {
            return alt;
        }
        serial
    }

    fn select_audio_fw<'a>(
        pid: u16,
        fw_nui: Option<&'a [u8]>,
        fw_k4w: Option<&'a [u8]>,
    ) -> Option<&'a [u8]> {
        match pid {
            PID_NUI_AUDIO => fw_nui,
            PID_K4W_AUDIO => fw_k4w,
            _ => None,
        }
    }

    fn upload_and_wait_audio<H: UsbControlIo>(
        handle: H,
        serial: &str,
        audio_tag: &mut u32,
        mem_fw: Option<&[u8]>,
        release: impl FnOnce(H),
        mut find_reenumerated: impl FnMut(&str) -> Option<H>,
    ) -> Result<(H, bool), FreenectError> {
        if let Some(fw) = mem_fw {
            upload_firmware_from_memory(&handle, audio_tag, fw)?;
        } else {
            upload_firmware_from_disk(&handle, audio_tag, "audios.bin")?;
        }
        release(handle);

        for _ in 0..10 {
            if let Some(handle) = find_reenumerated(serial) {
                return Ok((handle, true));
            }
            std::thread::sleep(Duration::from_secs(1));
        }

        Err(FreenectError::SubdeviceMissing(
            "audio device did not reenumerate after firmware upload",
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_open_device(
        ctx: ContextBackend,
        cam: Option<LiveControl>,
        cam_pid: u16,
        #[cfg_attr(not(feature = "rusb"), allow(dead_code))] detached_cam_kernel_driver: bool,
        motor: Option<LiveControl>,
        audio: Option<LiveControl>,
        motor_control_with_audio_enabled: bool,
        alt_motor_tag: u32,
        active_subdevs: DeviceFlags,
        zero_plane_res: usize,
        #[cfg(all(feature = "nusb", target_os = "linux"))] nusb_cam_sysfs: Option<
            std::path::PathBuf,
        >,
    ) -> Result<KinectDevice, FreenectError> {
        let default_video =
            find_video_mode(Resolution::Medium, VideoFormat::Rgb).ok_or_else(|| {
                FreenectError::InvalidMode {
                    kind: "video",
                    message: "default Medium/Rgb mode missing".into(),
                }
            })?;
        let default_depth = find_depth_mode(Resolution::Medium, DepthFormat::Depth11Bit)
            .ok_or_else(|| FreenectError::InvalidMode {
                kind: "depth",
                message: "default Medium/Depth11Bit mode missing".into(),
            })?;

        let mut device = KinectDevice {
            ctx,
            cam,
            cam_pid,
            cam_tag: 0,
            detached_cam_kernel_driver,
            #[cfg(all(feature = "nusb", target_os = "linux"))]
            nusb_cam_sysfs,
            motor,
            audio,
            motor_control_with_audio_enabled,
            alt_motor_tag,
            enabled_subdevices: active_subdevs,
            depth_mode: default_depth,
            video_mode: default_video,
            reg_info: RegInfo::default(),
            reg_pad_info: RegPadInfo::default(),
            zero_plane_info: ZeroPlaneInfo {
                dcmos_emitter_dist: 7.5,
                dcmos_rcmos_dist: 2.4,
                reference_distance: 120.0,
                reference_pixel_size: 0.1042,
            },
            const_shift: 272.0,
            raw_state: RawTiltState {
                accelerometer_x: 0,
                accelerometer_y: 0,
                accelerometer_z: 0,
                tilt_angle: 0,
                tilt_status: crate::types::TiltStatusCode::Stopped,
            },
            depth_cb: None,
            video_cb: None,
            depth_iso: None,
            video_iso: None,
            depth_pipeline: None,
            video_pipeline: None,
            #[cfg(test)]
            mock_iso_next: Mutex::new(None),
        };

        if device.cam.is_some() {
            device.camera_init(zero_plane_res)?;
        }

        Ok(device)
    }

    #[cfg(feature = "rusb")]
    struct RusbCamRollback {
        handle: Option<Arc<DeviceHandle<Context>>>,
        detached_kernel_driver: bool,
    }

    #[cfg(feature = "rusb")]
    impl RusbCamRollback {
        fn into_handle(mut self) -> Option<Arc<DeviceHandle<Context>>> {
            self.handle.take()
        }
    }

    #[cfg(feature = "rusb")]
    impl Drop for RusbCamRollback {
        fn drop(&mut self) {
            if let Some(handle) = self.handle.take() {
                let _ = handle.release_interface(0);
                if self.detached_kernel_driver {
                    let _ = handle.attach_kernel_driver(0);
                }
            }
        }
    }

    #[cfg(feature = "rusb")]
    fn open_rusb_kinect_device(
        ctx_backend: &ContextBackend,
        usb: &Context,
        index: usize,
        requested_subdevs: DeviceFlags,
        fw_nui: Option<&[u8]>,
        fw_k4w: Option<&[u8]>,
    ) -> Result<KinectDevice, FreenectError> {
        let devices = usb.devices()?;
        let camera = find_camera_by_index(&devices, index)?;
        let (
            cam_handle,
            cam_pid,
            detached_cam_kernel_driver,
            active_subdevs,
            zero_plane_res,
            device_does_motor_with_audio,
        ) = open_camera_subdevice(&camera, &devices, requested_subdevs)?;
        let cam_guard = RusbCamRollback {
            handle: cam_handle,
            detached_kernel_driver: detached_cam_kernel_driver,
        };

        let motor_handle = if active_subdevs.contains(DeviceFlags::MOTOR) {
            let motor_dev = find_sibling_device(&camera, &devices, is_motor)
                .ok_or(FreenectError::SubdeviceMissing("motor"))?;
            let handle = motor_dev.open()?;
            handle.claim_interface(0)?;
            Some(LiveControl::Rusb(Arc::new(handle)))
        } else {
            None
        };

        let mut audio_tag = 0_u32;
        let mut motor_control_with_audio_enabled = false;
        let audio_handle = if active_subdevs.contains(DeviceFlags::AUDIO) {
            let audio_dev = find_sibling_device(&camera, &devices, is_audio)
                .ok_or(FreenectError::SubdeviceMissing("audio"))?;
            let (handle, has_two_ifaces) =
                open_and_maybe_upload_audio(usb, &audio_dev, &mut audio_tag, fw_nui, fw_k4w)?;
            if has_two_ifaces && device_does_motor_with_audio {
                motor_control_with_audio_enabled = true;
            }
            Some(LiveControl::Rusb(Arc::new(handle)))
        } else {
            None
        };

        finish_open_device(
            ctx_backend.clone(),
            cam_guard.into_handle().map(LiveControl::Rusb),
            cam_pid,
            detached_cam_kernel_driver,
            motor_handle,
            audio_handle,
            motor_control_with_audio_enabled,
            audio_tag,
            active_subdevs,
            zero_plane_res,
            #[cfg(all(feature = "nusb", target_os = "linux"))]
            None,
        )
    }

    #[cfg(feature = "rusb")]
    type OpenedCameraSubdevice = (
        Option<Arc<DeviceHandle<Context>>>,
        u16,
        bool,
        DeviceFlags,
        usize,
        bool,
    );

    #[cfg(feature = "rusb")]
    fn find_camera_by_index(
        devices: &rusb::DeviceList<Context>,
        index: usize,
    ) -> Result<Device<Context>, FreenectError> {
        let mut cam_idx = 0_usize;
        for dev in devices.iter() {
            let Ok(desc) = dev.device_descriptor() else {
                continue;
            };
            if !is_camera(&desc) {
                continue;
            }
            if cam_idx == index {
                return Ok(dev);
            }
            cam_idx += 1;
        }
        Err(FreenectError::DeviceNotFound(format!(
            "no Kinect v1 camera at index {index}"
        )))
    }

    #[cfg(feature = "rusb")]
    fn open_camera_subdevice(
        camera: &Device<Context>,
        devices: &rusb::DeviceList<Context>,
        requested_subdevs: DeviceFlags,
    ) -> Result<OpenedCameraSubdevice, FreenectError> {
        let mut active_subdevs = requested_subdevs;
        let mut zero_plane_res = 322_usize;
        let mut device_does_motor_with_audio = false;

        if !active_subdevs.contains(DeviceFlags::CAMERA) {
            return Ok((
                None,
                0,
                false,
                active_subdevs,
                zero_plane_res,
                device_does_motor_with_audio,
            ));
        }

        let desc = camera.device_descriptor()?;
        let cam_pid = desc.product_id();
        let handle = camera.open()?;

        // `bcdDevice` `0x010b` (267 decimal) identifies classic model 1414.
        let bcd_raw = desc.device_version();
        let is_classic_1414 = u16::from(bcd_raw.major()) == 1
            && u16::from(bcd_raw.minor()) == 0
            && u16::from(bcd_raw.sub_minor()) == 11;
        if cam_pid == PID_K4W_CAMERA || !is_classic_1414 {
            let requested = active_subdevs;
            active_subdevs.remove(DeviceFlags::MOTOR);
            zero_plane_res = 334;
            device_does_motor_with_audio = true;

            if let Some(audio_dev) = find_sibling_device(camera, devices, is_audio) {
                keep_alive_led(&audio_dev);
            }
            if requested.contains(DeviceFlags::MOTOR) && !requested.contains(DeviceFlags::AUDIO) {
                active_subdevs.insert(DeviceFlags::AUDIO);
            }
        }

        let mut detached_kernel_driver = false;
        if handle.kernel_driver_active(0).unwrap_or(false) {
            handle.detach_kernel_driver(0)?;
            detached_kernel_driver = true;
        }
        handle.claim_interface(0)?;
        if cam_pid == PID_K4W_CAMERA {
            handle.set_alternate_setting(0, 1)?;
        }

        Ok((
            Some(Arc::new(handle)),
            cam_pid,
            detached_kernel_driver,
            active_subdevs,
            zero_plane_res,
            device_does_motor_with_audio,
        ))
    }

    #[cfg(feature = "rusb")]
    fn keep_alive_led(audio: &Device<Context>) {
        let Ok(handle) = audio.open() else {
            return;
        };
        let _ = handle.reset();
        drop(handle);

        let Ok(handle) = audio.open() else {
            return;
        };
        if handle.claim_interface(0).is_ok() {
            let mut tag = 0_u32;
            let _ = set_led_alt(&handle, &mut tag, LedOption::Green);
            let _ = handle.release_interface(0);
        }
    }

    #[cfg(feature = "rusb")]
    fn open_and_maybe_upload_audio(
        usb: &Context,
        audio_dev: &Device<Context>,
        audio_tag: &mut u32,
        fw_nui: Option<&[u8]>,
        fw_k4w: Option<&[u8]>,
    ) -> Result<(DeviceHandle<Context>, bool), FreenectError> {
        let desc = audio_dev.device_descriptor()?;
        let handle = audio_dev.open()?;
        handle.claim_interface(0)?;

        let num_ifaces = audio_dev
            .active_config_descriptor()
            .map_or(0, |cfg| cfg.num_interfaces());
        if num_ifaces >= 2 {
            return Ok((handle, true));
        }

        let serial = handle.read_serial_number_string_ascii(&desc)?;
        let mem_fw = select_audio_fw(desc.product_id(), fw_nui, fw_k4w);
        upload_and_wait_audio(
            handle,
            &serial,
            audio_tag,
            mem_fw,
            |h| {
                let _ = h.release_interface(0);
            },
            |ser| {
                let new_devs = usb.devices().ok()?;
                for cand in new_devs.iter() {
                    let cand_desc = cand.device_descriptor().ok()?;
                    if !is_audio(&cand_desc) {
                        continue;
                    }
                    let cand_handle = cand.open().ok()?;
                    let cand_serial = cand_handle
                        .read_serial_number_string_ascii(&cand_desc)
                        .ok()?;
                    if cand_serial == ser && cand_handle.claim_interface(0).is_ok() {
                        let iface_count = cand
                            .active_config_descriptor()
                            .map_or(0, |cfg| cfg.num_interfaces());
                        if iface_count >= 2 {
                            return Some(cand_handle);
                        }
                        let _ = cand_handle.release_interface(0);
                    }
                }
                None
            },
        )
    }

    #[cfg(feature = "nusb")]
    fn open_nusb_kinect_device(
        ctx_backend: &ContextBackend,
        index: usize,
        requested_subdevs: DeviceFlags,
        fw_nui: Option<&[u8]>,
        fw_k4w: Option<&[u8]>,
    ) -> Result<KinectDevice, FreenectError> {
        let devices = list_nusb_devices_vec()?;
        let cam_idx = find_nusb_camera_by_index(&devices, index)?;
        let camera_info = &devices[cam_idx];
        let cam_pid = camera_info.product_id();
        let is_classic_1414 = camera_info.device_version() == 0x010B;

        let mut active_subdevs = requested_subdevs;
        let mut zero_plane_res = 322_usize;
        let mut device_does_motor_with_audio = false;
        let mut refreshed_audio: Option<nusb::DeviceInfo> = None;

        if active_subdevs.contains(DeviceFlags::CAMERA)
            && (cam_pid == PID_K4W_CAMERA || !is_classic_1414)
        {
            let requested = active_subdevs;
            active_subdevs.remove(DeviceFlags::MOTOR);
            zero_plane_res = 334;
            device_does_motor_with_audio = true;

            if let Some(audio_idx) = find_nusb_sibling(camera_info, &devices, is_audio_ids) {
                refreshed_audio = keep_alive_led_nusb(camera_info, &devices[audio_idx]);
            }
            if requested.contains(DeviceFlags::MOTOR) && !requested.contains(DeviceFlags::AUDIO) {
                active_subdevs.insert(DeviceFlags::AUDIO);
            }
        }

        #[cfg(target_os = "linux")]
        let (cam_handle, detached_cam_kernel_driver, nusb_cam_sysfs) =
            if active_subdevs.contains(DeviceFlags::CAMERA) {
                let handle = UsbfsCameraHandle::open_and_claim(
                    camera_info.busnum(),
                    camera_info.device_address(),
                )?;
                if cam_pid == PID_K4W_CAMERA {
                    handle.set_alternate_setting(1)?;
                }
                let detached = handle.detached_kernel_driver();
                ctx_backend.register_nusb_camera(&handle);
                (
                    Some(LiveControl::NusbCamera(handle)),
                    detached,
                    Some(camera_info.sysfs_path().to_path_buf()),
                )
            } else {
                (None, false, None)
            };

        #[cfg(not(target_os = "linux"))]
        let (cam_handle, detached_cam_kernel_driver) =
            if active_subdevs.contains(DeviceFlags::CAMERA) {
                return Err(FreenectError::Usb(UsbError::NotSupported));
            } else {
                (None, false)
            };

        let motor_handle = if active_subdevs.contains(DeviceFlags::MOTOR) {
            let motor_idx = find_nusb_sibling(camera_info, &devices, is_motor_ids)
                .ok_or(FreenectError::SubdeviceMissing("motor"))?;
            let handle = NusbSubdeviceHandle::open_and_claim(&devices[motor_idx])?;
            Some(LiveControl::NusbSubdevice(Arc::new(handle)))
        } else {
            None
        };

        let mut audio_tag = 0_u32;
        let mut motor_control_with_audio_enabled = false;
        let audio_handle = if active_subdevs.contains(DeviceFlags::AUDIO) {
            let audio_info = if let Some(fresh) = refreshed_audio.as_ref() {
                fresh
            } else {
                let audio_idx = find_nusb_sibling(camera_info, &devices, is_audio_ids)
                    .ok_or(FreenectError::SubdeviceMissing("audio"))?;
                &devices[audio_idx]
            };
            let (handle, has_two_ifaces) =
                open_and_maybe_upload_audio_nusb(audio_info, &mut audio_tag, fw_nui, fw_k4w)?;
            if has_two_ifaces && device_does_motor_with_audio {
                motor_control_with_audio_enabled = true;
            }
            Some(LiveControl::NusbSubdevice(Arc::new(handle)))
        } else {
            None
        };

        finish_open_device(
            ctx_backend.clone(),
            cam_handle,
            cam_pid,
            detached_cam_kernel_driver,
            motor_handle,
            audio_handle,
            motor_control_with_audio_enabled,
            audio_tag,
            active_subdevs,
            zero_plane_res,
            #[cfg(all(feature = "nusb", target_os = "linux"))]
            nusb_cam_sysfs,
        )
    }

    #[cfg(feature = "nusb")]
    fn find_refreshed_nusb_audio(
        camera_info: &nusb::DeviceInfo,
        old_audio_serial: Option<&str>,
    ) -> Option<nusb::DeviceInfo> {
        use nusb::MaybeFuture;

        for attempt in 0..10 {
            if attempt > 0 {
                std::thread::sleep(Duration::from_millis(50));
            }
            let Ok(fresh_devs) = list_nusb_devices_vec() else {
                continue;
            };
            if let Some(idx) = find_nusb_sibling(camera_info, &fresh_devs, is_audio_ids) {
                return fresh_devs.into_iter().nth(idx);
            }
            if let Some(serial) = old_audio_serial {
                for cand in fresh_devs {
                    if is_audio_ids(cand.vendor_id(), cand.product_id())
                        && let Ok(Some(cand_serial)) = cand.get_serial_number_string().wait()
                        && cand_serial == serial
                    {
                        return Some(cand);
                    }
                }
            }
        }
        None
    }

    #[cfg(feature = "nusb")]
    fn keep_alive_led_nusb(
        camera_info: &nusb::DeviceInfo,
        audio_info: &nusb::DeviceInfo,
    ) -> Option<nusb::DeviceInfo> {
        use nusb::MaybeFuture;

        let old_serial = audio_info.get_serial_number_string().wait().ok().flatten();
        let Ok(dev) = audio_info.open().wait() else {
            return None;
        };
        let _ = dev.reset().wait();
        drop(dev);

        // Re-enumerate fresh `DeviceInfo` after `dev.reset()` because a USB bus reset may assign
        // a new device address / `devnum`, making the pre-reset snapshot stale.
        let fresh_audio = find_refreshed_nusb_audio(camera_info, old_serial.as_deref())?;
        if let Ok(handle) = NusbSubdeviceHandle::open_and_claim(&fresh_audio) {
            let mut tag = 0_u32;
            let _ = set_led_alt(&handle, &mut tag, LedOption::Green);
            handle.release();
        }
        Some(fresh_audio)
    }

    #[cfg(feature = "nusb")]
    fn open_and_maybe_upload_audio_nusb(
        audio_info: &nusb::DeviceInfo,
        audio_tag: &mut u32,
        fw_nui: Option<&[u8]>,
        fw_k4w: Option<&[u8]>,
    ) -> Result<(NusbSubdeviceHandle, bool), FreenectError> {
        use nusb::MaybeFuture;

        let handle = NusbSubdeviceHandle::open_and_claim(audio_info)?;
        if handle.interface_count() >= 2 {
            return Ok((handle, true));
        }

        let serial = audio_info
            .get_serial_number_string()
            .wait()?
            .unwrap_or_default();
        let mem_fw = select_audio_fw(audio_info.product_id(), fw_nui, fw_k4w);
        upload_and_wait_audio(
            handle,
            &serial,
            audio_tag,
            mem_fw,
            NusbSubdeviceHandle::release,
            |ser| {
                for cand in list_nusb_devices_vec().ok()? {
                    if !is_audio_ids(cand.vendor_id(), cand.product_id()) {
                        continue;
                    }
                    if cand
                        .get_serial_number_string()
                        .wait()
                        .ok()
                        .flatten()
                        .as_deref()
                        == Some(ser)
                        && let Ok(cand_handle) = NusbSubdeviceHandle::open_and_claim(&cand)
                    {
                        if cand_handle.interface_count() >= 2 {
                            return Some(cand_handle);
                        }
                        cand_handle.release();
                    }
                }
                None
            },
        )
    }

    /// An opened Kinect v1 device supporting streaming, motor tilt, LED, and accelerometer control.
    pub struct KinectDevice {
        ctx: ContextBackend,
        cam: Option<LiveControl>,
        cam_pid: u16,
        cam_tag: u16,
        #[cfg_attr(not(feature = "rusb"), allow(dead_code))]
        detached_cam_kernel_driver: bool,
        #[cfg(all(feature = "nusb", target_os = "linux"))]
        nusb_cam_sysfs: Option<std::path::PathBuf>,
        motor: Option<LiveControl>,
        audio: Option<LiveControl>,
        motor_control_with_audio_enabled: bool,
        alt_motor_tag: u32,
        enabled_subdevices: DeviceFlags,
        depth_mode: FrameMode<DepthFormat>,
        video_mode: FrameMode<VideoFormat>,
        reg_info: RegInfo,
        reg_pad_info: RegPadInfo,
        zero_plane_info: ZeroPlaneInfo,
        const_shift: f64,
        raw_state: RawTiltState,
        depth_cb: Option<DepthCallback>,
        video_cb: Option<VideoCallback>,
        depth_iso: Option<LiveIso>,
        video_iso: Option<LiveIso>,
        depth_pipeline: Option<Arc<Mutex<DepthPipeline>>>,
        video_pipeline: Option<Arc<Mutex<VideoPipeline>>>,
        #[cfg(test)]
        mock_iso_next: Mutex<Option<LiveIso>>,
    }

    impl KinectDevice {
        fn camera_init(&mut self, zero_plane_res: usize) -> Result<(), FreenectError> {
            let cam = self
                .cam
                .as_ref()
                .ok_or(FreenectError::SubdeviceMissing("camera"))?
                .clone();
            self.reg_pad_info = fetch_reg_pad_info(&cam, &mut self.cam_tag, self.video_mode)?;
            self.zero_plane_info = fetch_zero_plane_info(&cam, &mut self.cam_tag, zero_plane_res)?;
            let default_video = self.video_mode;
            self.set_video_mode(default_video)?;
            self.const_shift = fetch_reg_const_shift(&cam, &mut self.cam_tag, self.video_mode)?;
            Ok(())
        }

        /// Subdevices successfully opened for this device (`freenect_enabled_subdevices`).
        #[must_use]
        pub const fn enabled_subdevices(&self) -> DeviceFlags {
            self.enabled_subdevices
        }

        /// Active depth stream mode.
        #[must_use]
        pub const fn depth_mode(&self) -> FrameMode<DepthFormat> {
            self.depth_mode
        }

        /// Active video stream mode.
        #[must_use]
        pub const fn video_mode(&self) -> FrameMode<VideoFormat> {
            self.video_mode
        }

        /// Build a standalone [`Registration`] instance from the device's fetched calibration.
        #[must_use]
        pub fn registration(&self) -> Registration {
            Registration::new(
                self.reg_info,
                self.reg_pad_info,
                self.zero_plane_info,
                self.const_shift,
            )
        }

        /// Set the depth frame mode (`freenect_set_depth_mode`).
        ///
        /// # Errors
        ///
        /// Returns [`FreenectError::StreamAlreadyRunning`] if the depth stream is active, or
        /// [`FreenectError::InvalidMode`] if `mode` is not in [`crate::SUPPORTED_DEPTH_MODES`].
        pub fn set_depth_mode(
            &mut self,
            mode: FrameMode<DepthFormat>,
        ) -> Result<(), FreenectError> {
            if self.depth_iso.is_some() {
                return Err(FreenectError::StreamAlreadyRunning("depth"));
            }
            let canonical = find_depth_mode(mode.resolution, mode.format).ok_or_else(|| {
                FreenectError::InvalidMode {
                    kind: "depth",
                    message: format!("{:?} / {:?}", mode.resolution, mode.format),
                }
            })?;
            self.depth_mode = canonical;
            Ok(())
        }

        /// Set the video frame mode and refresh registration parameters (`freenect_set_video_mode`).
        ///
        /// # Errors
        ///
        /// Returns [`FreenectError::StreamAlreadyRunning`] if the video stream is active, or
        /// [`FreenectError::InvalidMode`] if `mode` is unsupported.
        pub fn set_video_mode(
            &mut self,
            mode: FrameMode<VideoFormat>,
        ) -> Result<(), FreenectError> {
            if self.video_iso.is_some() {
                return Err(FreenectError::StreamAlreadyRunning("video"));
            }
            let canonical = find_video_mode(mode.resolution, mode.format).ok_or_else(|| {
                FreenectError::InvalidMode {
                    kind: "video",
                    message: format!("{:?} / {:?}", mode.resolution, mode.format),
                }
            })?;
            if let Some(cam) = self.cam.as_ref() {
                self.reg_info = fetch_reg_info(cam, &mut self.cam_tag, canonical)?;
            }
            self.video_mode = canonical;
            Ok(())
        }

        /// Register a callback invoked synchronously during [`Self::process_events`] for each depth frame.
        pub fn set_depth_callback(&mut self, cb: impl FnMut(DepthFrame<'_>, u32) + Send + 'static) {
            let boxed: DepthCallback = Box::new(cb);
            if let Some(pipeline) = self.depth_pipeline.as_ref() {
                let mut guard = pipeline.lock().unwrap_or_else(PoisonError::into_inner);
                guard.callback = Some(boxed);
                return;
            }
            self.depth_cb = Some(boxed);
        }

        /// Register a callback invoked synchronously during [`Self::process_events`] for each video frame.
        pub fn set_video_callback(&mut self, cb: impl FnMut(&[u8], u32) + Send + 'static) {
            let boxed: VideoCallback = Box::new(cb);
            if let Some(pipeline) = self.video_pipeline.as_ref() {
                let mut guard = pipeline.lock().unwrap_or_else(PoisonError::into_inner);
                guard.callback = Some(boxed);
                return;
            }
            self.video_cb = Some(boxed);
        }

        fn write_depth_start_registers(&mut self, cam: &LiveControl) -> Result<(), FreenectError> {
            write_register(cam, &mut self.cam_tag, 0x105, 0x00)?;
            write_register(cam, &mut self.cam_tag, 0x06, 0x00)?;
            let depth_fmt_reg = match self.depth_mode.format {
                DepthFormat::Depth11Bit
                | DepthFormat::Depth11BitPacked
                | DepthFormat::Registered
                | DepthFormat::Mm => 0x03,
                DepthFormat::Depth10Bit | DepthFormat::Depth10BitPacked => 0x02,
            };
            write_register(cam, &mut self.cam_tag, 0x12, depth_fmt_reg)?;
            write_register(cam, &mut self.cam_tag, 0x13, 0x01)?;
            write_register(cam, &mut self.cam_tag, 0x14, 0x1e)?;
            write_register(cam, &mut self.cam_tag, 0x06, 0x02)?;
            write_register(cam, &mut self.cam_tag, 0x17, 0x00)?;
            Ok(())
        }

        /// Start the depth isochronous stream (`freenect_start_depth`).
        ///
        /// Allocates raw and output buffers once here; frame delivery performs zero heap allocations.
        ///
        /// # Errors
        ///
        /// Returns an error if the stream is already running, camera subdevice is missing, or USB fails.
        pub fn start_depth(&mut self) -> Result<(), FreenectError> {
            if self.depth_iso.is_some() {
                return Err(FreenectError::StreamAlreadyRunning("depth"));
            }
            let cam = self
                .cam
                .as_ref()
                .ok_or(FreenectError::SubdeviceMissing("camera"))?
                .clone();

            let pipeline = self.init_depth_pipeline()?;

            let depth_endpoint = 0x82_u8;
            let cb_pipeline = Arc::clone(&pipeline);
            let iso = match self.start_camera_iso(
                &cam,
                #[cfg(all(feature = "nusb", target_os = "linux"))]
                DEPTH_STREAM_SLOT,
                depth_endpoint,
                DEPTH_PKTBUF,
                move |pkts| {
                    if let Ok(mut guard) = cb_pipeline.lock() {
                        for pkt in pkts {
                            guard.on_packet(pkt);
                        }
                    }
                },
            ) {
                Ok(iso) => iso,
                Err(err) => {
                    let mut guard = pipeline.lock().unwrap_or_else(PoisonError::into_inner);
                    self.depth_cb = guard.callback.take();
                    return Err(err);
                }
            };

            if let Err(err) = self.write_depth_start_registers(&cam) {
                let _ = write_register(&cam, &mut self.cam_tag, 0x06, 0x00);
                iso.stop();
                let mut guard = pipeline.lock().unwrap_or_else(PoisonError::into_inner);
                self.depth_cb = guard.callback.take();
                return Err(err);
            }

            self.depth_pipeline = Some(pipeline);
            self.depth_iso = Some(iso);
            Ok(())
        }

        fn init_depth_pipeline(&mut self) -> Result<Arc<Mutex<DepthPipeline>>, FreenectError> {
            let res = self.depth_mode.resolution;
            let raw_bytes = |fmt, label: &'static str| {
                find_depth_mode(res, fmt).map(|m| m.bytes).ok_or_else(|| {
                    FreenectError::InvalidMode {
                        kind: "depth",
                        message: label.into(),
                    }
                })
            };
            let (raw_len, proc_len, lut, registration) = match self.depth_mode.format {
                DepthFormat::Registered => (
                    raw_bytes(DepthFormat::Depth11BitPacked, "missing Depth11BitPacked")?,
                    DEPTH_PIXELS,
                    None,
                    Some(self.registration()),
                ),
                DepthFormat::Mm => (
                    raw_bytes(DepthFormat::Depth11BitPacked, "missing Depth11BitPacked")?,
                    DEPTH_PIXELS,
                    Some(DepthLut::new(&self.zero_plane_info, self.const_shift)),
                    None,
                ),
                DepthFormat::Depth11Bit => (
                    raw_bytes(DepthFormat::Depth11BitPacked, "missing Depth11BitPacked")?,
                    DEPTH_PIXELS,
                    None,
                    None,
                ),
                DepthFormat::Depth10Bit => (
                    raw_bytes(DepthFormat::Depth10BitPacked, "missing Depth10BitPacked")?,
                    DEPTH_PIXELS,
                    None,
                    None,
                ),
                DepthFormat::Depth11BitPacked | DepthFormat::Depth10BitPacked => {
                    (self.depth_mode.bytes, 0, None, None)
                }
            };

            Ok(Arc::new(Mutex::new(DepthPipeline {
                assembler: PacketAssembler::new(0x70, DEPTH_PKTDSIZE, raw_len, false),
                format: self.depth_mode.format,
                raw_buf: vec![0_u8; raw_len],
                proc_buf: vec![0_u16; proc_len],
                lut,
                registration,
                callback: self.depth_cb.take(),
            })))
        }

        /// Stop the depth isochronous stream (`freenect_stop_depth`).
        ///
        /// # Errors
        ///
        /// Returns [`FreenectError::StreamNotRunning`] if depth streaming is not active.
        pub fn stop_depth(&mut self) -> Result<(), FreenectError> {
            let iso = self
                .depth_iso
                .take()
                .ok_or(FreenectError::StreamNotRunning("depth"))?;
            if let Some(cam) = self.cam.as_ref() {
                let _ = write_register(cam, &mut self.cam_tag, 0x06, 0x00);
            }
            iso.stop();
            if let Some(pipeline) = self.depth_pipeline.take() {
                let mut guard = pipeline.lock().unwrap_or_else(PoisonError::into_inner);
                self.depth_cb = guard.callback.take();
            }
            Ok(())
        }

        fn write_video_start_registers(
            &mut self,
            cam: &LiveControl,
            cfg: &VideoRegConfig,
        ) -> Result<(), FreenectError> {
            write_register(cam, &mut self.cam_tag, cfg.mode_reg, cfg.mode_val)?;
            write_register(cam, &mut self.cam_tag, cfg.res_reg, cfg.res_val)?;
            write_register(cam, &mut self.cam_tag, cfg.fps_reg, cfg.fps_val)?;

            match self.video_mode.format {
                VideoFormat::Rgb
                | VideoFormat::Bayer
                | VideoFormat::YuvRgb
                | VideoFormat::YuvRaw => {
                    write_register(cam, &mut self.cam_tag, 0x05, 0x01)?;
                }
                VideoFormat::Ir8Bit | VideoFormat::Ir10Bit | VideoFormat::Ir10BitPacked => {
                    write_register(cam, &mut self.cam_tag, 0x105, 0x00)?;
                    write_register(cam, &mut self.cam_tag, 0x05, 0x03)?;
                }
            }
            write_register(cam, &mut self.cam_tag, cfg.hflip_reg, 0x00)?;
            Ok(())
        }

        /// Start the video isochronous stream (`freenect_start_video`).
        ///
        /// # Errors
        ///
        /// Returns an error if the stream is already running, mode combination is invalid, or USB fails.
        pub fn start_video(&mut self) -> Result<(), FreenectError> {
            if self.video_iso.is_some() {
                return Err(FreenectError::StreamAlreadyRunning("video"));
            }
            let cam = self
                .cam
                .as_ref()
                .ok_or(FreenectError::SubdeviceMissing("camera"))?
                .clone();

            let cfg = video_register_config(
                &cam,
                &mut self.cam_tag,
                self.video_mode,
                self.depth_iso.is_some(),
            )?;

            let res = self.video_mode.resolution;
            let raw_bytes = |fmt, msg: &'static str| {
                find_video_mode(res, fmt)
                    .map(|m| (true, m.bytes))
                    .ok_or_else(|| FreenectError::InvalidMode {
                        kind: "video",
                        message: msg.into(),
                    })
            };
            let (split_bufs, raw_len) = match self.video_mode.format {
                VideoFormat::Rgb => raw_bytes(VideoFormat::Bayer, "missing Bayer raw mode")?,
                VideoFormat::Ir8Bit | VideoFormat::Ir10Bit => {
                    raw_bytes(VideoFormat::Ir10BitPacked, "missing Ir10BitPacked raw mode")?
                }
                VideoFormat::YuvRgb => raw_bytes(VideoFormat::YuvRaw, "missing YuvRaw mode")?,
                VideoFormat::Bayer | VideoFormat::Ir10BitPacked | VideoFormat::YuvRaw => {
                    (false, self.video_mode.bytes)
                }
            };

            let pipeline = Arc::new(Mutex::new(VideoPipeline {
                assembler: PacketAssembler::new(0x80, VIDEO_PKTDSIZE, raw_len, false),
                mode: self.video_mode,
                split_bufs,
                raw_buf: if split_bufs {
                    vec![0_u8; raw_len]
                } else {
                    Vec::new()
                },
                proc_buf: vec![0_u8; self.video_mode.bytes],
                callback: self.video_cb.take(),
            }));

            let video_endpoint = 0x81_u8;
            let cb_pipeline = Arc::clone(&pipeline);
            let iso = match self.start_camera_iso(
                &cam,
                #[cfg(all(feature = "nusb", target_os = "linux"))]
                VIDEO_STREAM_SLOT,
                video_endpoint,
                VIDEO_PKTBUF,
                move |pkts| {
                    if let Ok(mut guard) = cb_pipeline.lock() {
                        for pkt in pkts {
                            guard.on_packet(pkt);
                        }
                    }
                },
            ) {
                Ok(iso) => iso,
                Err(err) => {
                    let mut guard = pipeline.lock().unwrap_or_else(PoisonError::into_inner);
                    self.video_cb = guard.callback.take();
                    return Err(err);
                }
            };

            if let Err(err) = self.write_video_start_registers(&cam, &cfg) {
                let _ = write_register(&cam, &mut self.cam_tag, 0x05, 0x00);
                iso.stop();
                let mut guard = pipeline.lock().unwrap_or_else(PoisonError::into_inner);
                self.video_cb = guard.callback.take();
                return Err(err);
            }

            self.video_pipeline = Some(pipeline);
            self.video_iso = Some(iso);
            Ok(())
        }

        /// Stop the video isochronous stream (`freenect_stop_video`).
        ///
        /// # Errors
        ///
        /// Returns [`FreenectError::StreamNotRunning`] if video streaming is not active.
        pub fn stop_video(&mut self) -> Result<(), FreenectError> {
            let iso = self
                .video_iso
                .take()
                .ok_or(FreenectError::StreamNotRunning("video"))?;
            if let Some(cam) = self.cam.as_ref() {
                let _ = write_register(cam, &mut self.cam_tag, 0x05, 0x00);
            }
            iso.stop();
            if let Some(pipeline) = self.video_pipeline.take() {
                let mut guard = pipeline.lock().unwrap_or_else(PoisonError::into_inner);
                self.video_cb = guard.callback.take();
            }
            Ok(())
        }

        /// Process pending USB events and check for device disconnection (`freenect_process_events_timeout`).
        ///
        /// # Errors
        ///
        /// Returns [`FreenectError::DeviceDisconnected`] if the device vanished, or [`FreenectError::Usb`].
        pub fn process_events(&mut self, timeout: Option<Duration>) -> Result<(), FreenectError> {
            let disconnected = match &self.ctx {
                #[cfg(feature = "rusb")]
                ContextBackend::Rusb { ctx: usb, .. } => {
                    usb.handle_events(timeout)?;
                    false
                }
                #[cfg(feature = "nusb")]
                ContextBackend::Nusb { .. } => {
                    #[cfg(target_os = "linux")]
                    {
                        let mut nusb_dead = false;
                        if let Some(LiveControl::NusbCamera(cam)) = &self.cam
                            && let Err(err) = cam.pump_events(timeout)
                        {
                            if matches!(err, FreenectError::DeviceDisconnected) {
                                nusb_dead = true;
                            } else {
                                return Err(err);
                            }
                        }
                        nusb_dead
                    }
                    #[cfg(not(target_os = "linux"))]
                    {
                        let _ = timeout;
                        false
                    }
                }
            };
            let depth_dead = self.depth_iso.as_ref().is_some_and(LiveIso::is_device_dead);
            let video_dead = self.video_iso.as_ref().is_some_and(LiveIso::is_device_dead);
            if disconnected || depth_dead || video_dead {
                let _ = self.stop_video();
                let _ = self.stop_depth();
                return Err(FreenectError::DeviceDisconnected);
            }
            Ok(())
        }

        fn with_motor_or_audio<T>(
            &mut self,
            default_val: T,
            alt_op: impl FnOnce(&LiveControl, &mut u32) -> Result<T, FreenectError>,
            motor_op: impl FnOnce(&LiveControl) -> Result<T, FreenectError>,
        ) -> Result<T, FreenectError> {
            if self.motor_control_with_audio_enabled {
                let audio = self
                    .audio
                    .as_ref()
                    .ok_or(FreenectError::SubdeviceMissing("audio"))?;
                alt_op(audio, &mut self.alt_motor_tag)
            } else if !self.enabled_subdevices.contains(DeviceFlags::MOTOR) {
                Ok(default_val)
            } else {
                let motor = self
                    .motor
                    .as_ref()
                    .ok_or(FreenectError::SubdeviceMissing("motor"))?;
                motor_op(motor)
            }
        }

        /// Set the status LED (`freenect_set_led`).
        ///
        /// # Errors
        ///
        /// Returns an error if the motor/audio subdevice is unavailable or transfer fails.
        pub fn set_led(&mut self, option: LedOption) -> Result<(), FreenectError> {
            self.with_motor_or_audio(
                (),
                |audio, tag| set_led_alt(audio, tag, option),
                |motor| set_led_motor(motor, option),
            )
        }

        /// Command the tilt motor to `angle_deg` degrees (`freenect_set_tilt_degs`).
        ///
        /// # Errors
        ///
        /// Returns an error if the motor/audio subdevice is unavailable or transfer fails.
        pub fn set_tilt_degs(&mut self, angle_deg: f64) -> Result<(), FreenectError> {
            self.with_motor_or_audio(
                (),
                |audio, tag| set_tilt_alt(audio, tag, angle_deg),
                |motor| set_tilt_motor(motor, angle_deg),
            )
        }

        /// Poll fresh accelerometer and tilt motor status via USB control/bulk transfer (`freenect_update_tilt_state`).
        ///
        /// # Errors
        ///
        /// Returns an error if the motor/audio subdevice is unavailable or transfer fails.
        pub fn update_tilt_state(&mut self) -> Result<RawTiltState, FreenectError> {
            let cached = self.raw_state;
            let state = self.with_motor_or_audio(cached, update_tilt_alt, update_tilt_motor)?;
            self.raw_state = state;
            Ok(state)
        }

        /// Last cached tilt and accelerometer reading (`freenect_get_tilt_state`).
        #[must_use]
        pub const fn tilt_state(&self) -> RawTiltState {
            self.raw_state
        }

        /// Toggle a camera hardware feature flag (`freenect_set_flag`).
        ///
        /// # Errors
        ///
        /// Returns [`FreenectError::SubdeviceMissing`] or [`FreenectError::UnsupportedOperation`].
        pub fn set_flag(&mut self, flag: Flag, enabled: bool) -> Result<(), FreenectError> {
            let cam = self
                .cam
                .as_ref()
                .ok_or(FreenectError::SubdeviceMissing("camera"))?;
            set_flag(cam, &mut self.cam_tag, self.cam_pid, flag, enabled)
        }

        /// Query current color camera exposure time in microseconds (`freenect_get_exposure`).
        ///
        /// # Errors
        ///
        /// Returns an error if camera is unavailable or format is IR.
        pub fn get_exposure(&mut self) -> Result<u32, FreenectError> {
            let cam = self
                .cam
                .as_ref()
                .ok_or(FreenectError::SubdeviceMissing("camera"))?;
            get_exposure(cam, &mut self.cam_tag, self.video_mode.format)
        }

        /// Set manual color camera exposure time in microseconds (`freenect_set_exposure`).
        ///
        /// # Errors
        ///
        /// Returns an error if camera is unavailable or format is IR.
        pub fn set_exposure(&mut self, time_us: u32) -> Result<(), FreenectError> {
            let cam = self
                .cam
                .as_ref()
                .ok_or(FreenectError::SubdeviceMissing("camera"))?;
            set_exposure(cam, &mut self.cam_tag, self.video_mode.format, time_us)
        }

        /// Query IR sensor brightness (`1..=50`, `freenect_get_ir_brightness`).
        ///
        /// # Errors
        ///
        /// Returns an error if camera is unavailable or control transfer fails.
        pub fn get_ir_brightness(&mut self) -> Result<u16, FreenectError> {
            let cam = self
                .cam
                .as_ref()
                .ok_or(FreenectError::SubdeviceMissing("camera"))?;
            get_ir_brightness(cam, &mut self.cam_tag)
        }

        /// Set IR sensor brightness clamped to `1..=50` (`freenect_set_ir_brightness`).
        ///
        /// # Errors
        ///
        /// Returns an error if camera is unavailable or control transfer fails.
        pub fn set_ir_brightness(&mut self, brightness: u16) -> Result<(), FreenectError> {
            let cam = self
                .cam
                .as_ref()
                .ok_or(FreenectError::SubdeviceMissing("camera"))?;
            set_ir_brightness(cam, &mut self.cam_tag, brightness)
        }

        /// Stop streams and release all USB interfaces cleanly (`freenect_close_device`).
        pub fn close(mut self) {
            self.shutdown_internal();
        }

        fn start_camera_iso(
            &self,
            cam: &LiveControl,
            #[cfg(all(feature = "nusb", target_os = "linux"))] slot_idx: usize,
            endpoint: u8,
            default_pkt: usize,
            on_packets: impl FnMut(&[&[u8]]) + Send + 'static,
        ) -> Result<LiveIso, FreenectError> {
            #[cfg(test)]
            if let Some(mock_iso) = self
                .mock_iso_next
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take()
            {
                let _ = (cam, endpoint, default_pkt, on_packets);
                #[cfg(all(feature = "nusb", target_os = "linux"))]
                let _ = slot_idx;
                return Ok(mock_iso);
            }

            #[cfg(not(any(feature = "rusb", all(feature = "nusb", target_os = "linux"))))]
            let _ = (cam, endpoint, default_pkt, on_packets);

            #[allow(unreachable_patterns)]
            match (&self.ctx, cam) {
                #[cfg(feature = "rusb")]
                (ContextBackend::Rusb { ctx: usb_ctx, .. }, LiveControl::Rusb(handle)) => {
                    let pkt_size = max_iso_packet_size(&handle.device(), endpoint, default_pkt);
                    let stream = IsoStream::start(
                        usb_ctx.clone(),
                        Arc::clone(handle),
                        endpoint,
                        NUM_XFERS,
                        PKTS_PER_XFER,
                        pkt_size,
                        on_packets,
                    )?;
                    if let Some(weak) = stream.device_dead_weak() {
                        self.ctx.register_rusb_dead_flag(weak);
                    }
                    Ok(LiveIso::Rusb(stream))
                }
                #[cfg(all(feature = "nusb", target_os = "linux"))]
                (ContextBackend::Nusb { .. }, LiveControl::NusbCamera(usbfs_cam)) => {
                    let alt = u8::from(self.cam_pid == PID_K4W_CAMERA);
                    let pkt_size = self.nusb_cam_sysfs.as_deref().map_or(default_pkt, |p| {
                        nusb_max_iso_packet_size(p, alt, endpoint, default_pkt)
                    });
                    let slot = slot_idx;
                    let _ = usbfs_cam.start_stream(
                        slot,
                        endpoint,
                        NUM_XFERS,
                        PKTS_PER_XFER,
                        pkt_size,
                        on_packets,
                    )?;
                    Ok(LiveIso::NusbCamera(NusbIsoGuard {
                        cam: Arc::clone(usbfs_cam),
                        slot,
                        stopped: false,
                    }))
                }
                _ => Err(FreenectError::Usb(UsbError::NotSupported)),
            }
        }

        fn shutdown_internal(&mut self) {
            let _ = self.stop_depth();
            let _ = self.stop_video();

            if let Some(cam) = self.cam.take() {
                match cam {
                    #[cfg(feature = "rusb")]
                    LiveControl::Rusb(handle) => {
                        let _ = handle.release_interface(0);
                        if self.detached_cam_kernel_driver {
                            let _ = handle.attach_kernel_driver(0);
                        }
                    }
                    #[cfg(all(feature = "nusb", target_os = "linux"))]
                    LiveControl::NusbCamera(handle) => {
                        handle.release_and_reattach();
                    }
                    #[cfg(feature = "nusb")]
                    LiveControl::NusbSubdevice(_) => {}
                    #[cfg(test)]
                    LiveControl::Mock(_) => {}
                }
            }
            if let Some(motor) = self.motor.take() {
                motor.release_subdevice();
            }
            if let Some(audio) = self.audio.take() {
                audio.release_subdevice();
            }
        }
    }

    impl Drop for KinectDevice {
        fn drop(&mut self) {
            self.shutdown_internal();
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

    #[cfg(test)]
    impl KinectDevice {
        pub(super) fn from_mock_cam(
            ctx: ContextBackend,
            mock: Arc<dyn UsbControlIo + Send + Sync>,
        ) -> Result<Self, FreenectError> {
            let default_video = find_video_mode(Resolution::Medium, VideoFormat::Rgb)
                .ok_or(FreenectError::SubdeviceMissing("video_mode"))?;
            let default_depth = find_depth_mode(Resolution::Medium, DepthFormat::Depth11Bit)
                .ok_or(FreenectError::SubdeviceMissing("depth_mode"))?;
            Ok(Self {
                ctx,
                cam: Some(LiveControl::Mock(mock)),
                cam_pid: crate::types::PID_NUI_CAMERA,
                cam_tag: 0,
                detached_cam_kernel_driver: false,
                #[cfg(all(feature = "nusb", target_os = "linux"))]
                nusb_cam_sysfs: None,
                motor: None,
                audio: None,
                motor_control_with_audio_enabled: false,
                alt_motor_tag: 0,
                enabled_subdevices: DeviceFlags::CAMERA,
                depth_mode: default_depth,
                video_mode: default_video,
                reg_info: RegInfo::default(),
                reg_pad_info: RegPadInfo::default(),
                zero_plane_info: ZeroPlaneInfo {
                    dcmos_emitter_dist: 7.5,
                    dcmos_rcmos_dist: 2.4,
                    reference_distance: 120.0,
                    reference_pixel_size: 0.1042,
                },
                const_shift: 272.0,
                raw_state: RawTiltState {
                    accelerometer_x: 0,
                    accelerometer_y: 0,
                    accelerometer_z: 0,
                    tilt_angle: 0,
                    tilt_status: crate::types::TiltStatusCode::Stopped,
                },
                depth_cb: None,
                video_cb: None,
                depth_iso: None,
                video_iso: None,
                depth_pipeline: None,
                video_pipeline: None,
                mock_iso_next: Mutex::new(None),
            })
        }

        pub(super) fn queue_mock_iso(&self, dead: Arc<AtomicBool>, stopped: Arc<AtomicBool>) {
            *self
                .mock_iso_next
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(LiveIso::Mock { dead, stopped });
        }

        pub(super) fn has_depth_cb(&self) -> bool {
            self.depth_cb.is_some()
        }

        pub(super) fn has_video_cb(&self) -> bool {
            self.video_cb.is_some()
        }

        pub(super) fn is_depth_running(&self) -> bool {
            self.depth_iso.is_some()
        }

        pub(super) fn is_video_running(&self) -> bool {
            self.video_iso.is_some()
        }
    }

    struct VideoRegConfig {
        mode_reg: u16,
        mode_val: u16,
        res_reg: u16,
        res_val: u16,
        fps_reg: u16,
        fps_val: u16,
        hflip_reg: u16,
    }

    fn video_register_config(
        cam: &LiveControl,
        cam_tag: &mut u16,
        mode: FrameMode<VideoFormat>,
        depth_running: bool,
    ) -> Result<VideoRegConfig, FreenectError> {
        match mode.format {
            VideoFormat::Rgb | VideoFormat::Bayer => {
                let (res_val, fps_val) = match mode.resolution {
                    Resolution::High => (0x02, 0x0f),
                    Resolution::Medium => (0x01, 0x1e),
                    Resolution::Low => {
                        return Err(FreenectError::InvalidMode {
                            kind: "video",
                            message: "Low resolution unsupported for RGB/Bayer".into(),
                        });
                    }
                };
                Ok(VideoRegConfig {
                    mode_reg: 0x0c,
                    mode_val: 0x00,
                    res_reg: 0x0d,
                    res_val,
                    fps_reg: 0x0e,
                    fps_val,
                    hflip_reg: 0x47,
                })
            }
            VideoFormat::Ir8Bit | VideoFormat::Ir10Bit | VideoFormat::Ir10BitPacked => {
                let (res_val, fps_val) = match mode.resolution {
                    Resolution::High => {
                        if depth_running {
                            return Err(FreenectError::UnsupportedOperation(
                                "cannot stream high-resolution IR while depth stream is running"
                                    .into(),
                            ));
                        }
                        // Firmware workaround from `cameras.c:950-956`.
                        write_register(cam, cam_tag, 0x13, 0x01)?;
                        write_register(cam, cam_tag, 0x14, 0x1e)?;
                        write_register(cam, cam_tag, 0x06, 0x02)?;
                        write_register(cam, cam_tag, 0x06, 0x00)?;
                        (0x02, 0x0f)
                    }
                    Resolution::Medium => (0x01, 0x1e),
                    Resolution::Low => {
                        return Err(FreenectError::InvalidMode {
                            kind: "video",
                            message: "Low resolution unsupported for IR".into(),
                        });
                    }
                };
                Ok(VideoRegConfig {
                    mode_reg: 0x19,
                    mode_val: 0x00,
                    res_reg: 0x1a,
                    res_val,
                    fps_reg: 0x1b,
                    fps_val,
                    hflip_reg: 0x48,
                })
            }
            VideoFormat::YuvRgb | VideoFormat::YuvRaw => {
                if mode.resolution != Resolution::Medium {
                    return Err(FreenectError::InvalidMode {
                        kind: "video",
                        message: "YUV requires Medium resolution".into(),
                    });
                }
                Ok(VideoRegConfig {
                    mode_reg: 0x0c,
                    mode_val: 0x05,
                    res_reg: 0x0d,
                    res_val: 0x01,
                    fps_reg: 0x0e,
                    fps_val: 0x0f,
                    hflip_reg: 0x47,
                })
            }
        }
    }
}

#[cfg(any(feature = "rusb", feature = "nusb"))]
pub use live::{FreenectContext, KinectDevice, UsbBackend};

#[cfg(all(test, any(feature = "rusb", feature = "nusb")))]
mod tests {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex, PoisonError};
    use std::time::Duration;

    use super::live::ContextBackend;
    use super::*;
    use crate::error::{FreenectError, UsbError};
    use crate::types::{
        DepthFormat, FrameMode, Resolution, VideoFormat, find_depth_mode, find_video_mode,
    };
    use crate::usb::control::UsbControlIo;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[derive(Default)]
    struct MockCamControl {
        writes: Mutex<Vec<Vec<u8>>>,
        reads: Mutex<VecDeque<Result<Vec<u8>, UsbError>>>,
        fail_write_after: Mutex<Option<usize>>,
    }

    impl UsbControlIo for MockCamControl {
        fn write_control(
            &self,
            _request_type: u8,
            _request: u8,
            _value: u16,
            _index: u16,
            data: &[u8],
            _timeout: Duration,
        ) -> Result<usize, FreenectError> {
            let mut writes = self.writes.lock().unwrap_or_else(PoisonError::into_inner);
            let count = writes.len();
            if let Some(limit) = *self
                .fail_write_after
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                && count >= limit
            {
                return Err(FreenectError::Usb(UsbError::Io));
            }
            writes.push(data.to_vec());
            Ok(data.len())
        }

        fn read_control(
            &self,
            _request_type: u8,
            _request: u8,
            _value: u16,
            _index: u16,
            buf: &mut [u8],
            _timeout: Duration,
        ) -> Result<usize, FreenectError> {
            let next = self
                .reads
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .pop_front()
                .unwrap_or(Err(UsbError::Timeout))?;
            let n = next.len().min(buf.len());
            buf[..n].copy_from_slice(&next[..n]);
            Ok(n)
        }

        fn write_bulk(
            &self,
            _endpoint: u8,
            _data: &[u8],
            _timeout: Duration,
        ) -> Result<usize, FreenectError> {
            Err(FreenectError::Usb(UsbError::NotSupported))
        }

        fn read_bulk(
            &self,
            _endpoint: u8,
            _buf: &mut [u8],
            _timeout: Duration,
        ) -> Result<usize, FreenectError> {
            Err(FreenectError::Usb(UsbError::NotSupported))
        }
    }

    fn make_cam_reply(
        cmd: u16,
        tag: u16,
        payload: &[u8],
    ) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let mut out = Vec::with_capacity(8 + payload.len());
        out.extend_from_slice(b"RB");
        let words = u16::try_from(payload.len() / 2)?;
        out.extend_from_slice(&words.to_le_bytes());
        out.extend_from_slice(&cmd.to_le_bytes());
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(payload);
        Ok(out)
    }

    #[cfg(feature = "rusb")]
    #[test]
    fn rusb_context_initializes_and_errors_without_device() -> TestResult {
        let ctx = FreenectContext::with_backend(UsbBackend::Rusb)?;
        assert_eq!(ctx.backend(), UsbBackend::Rusb);
        let _ = ctx.num_devices();
        assert!(matches!(
            ctx.open_device(999),
            Err(FreenectError::DeviceNotFound(_))
        ));
        Ok(())
    }

    #[cfg(feature = "rusb")]
    #[test]
    fn rusb_context_process_events_reports_registered_disconnect() -> TestResult {
        let ctx = FreenectContext::with_backend(UsbBackend::Rusb)?;
        let dead = Arc::new(AtomicBool::new(true));
        ctx.register_test_dead_flag(Arc::downgrade(&dead));
        assert!(matches!(
            ctx.process_events(Some(Duration::ZERO)),
            Err(FreenectError::DeviceDisconnected)
        ));
        Ok(())
    }

    #[cfg(feature = "nusb")]
    #[test]
    fn nusb_context_initializes_and_errors_without_device() -> TestResult {
        let ctx = FreenectContext::with_backend(UsbBackend::Nusb)?;
        assert_eq!(ctx.backend(), UsbBackend::Nusb);
        let _ = ctx.num_devices();
        ctx.process_events(Some(Duration::ZERO))?;
        assert!(matches!(
            ctx.open_device(999),
            Err(FreenectError::DeviceNotFound(_))
        ));
        Ok(())
    }

    #[test]
    fn set_modes_store_canonical_fields_and_preserve_video_mode_on_error() -> TestResult {
        let cam = Arc::new(MockCamControl::default());
        let mut dev = KinectDevice::from_mock_cam(ContextBackend::test_backend()?, cam.clone())?;

        // Forge invalid bytes/dimensions on an otherwise valid (Resolution, Format) pair.
        let forged_depth = FrameMode {
            resolution: Resolution::Medium,
            format: DepthFormat::Mm,
            bytes: 1,
            width: 3,
            height: 7,
            data_bits_per_pixel: 1,
            padding_bits_per_pixel: 0,
            framerate: 99,
        };
        dev.set_depth_mode(forged_depth)?;
        let expected_depth = find_depth_mode(Resolution::Medium, DepthFormat::Mm)
            .ok_or("missing canonical Mm mode")?;
        assert_eq!(dev.depth_mode(), expected_depth);

        // Fail `fetch_reg_info`: video_mode must stay untouched (Medium/Rgb).
        let forged_video = FrameMode {
            resolution: Resolution::Medium,
            format: VideoFormat::Ir8Bit,
            bytes: 0,
            width: 1,
            height: 1,
            data_bits_per_pixel: 8,
            padding_bits_per_pixel: 0,
            framerate: 1,
        };
        assert!(dev.set_video_mode(forged_video).is_err());
        let initial_video = find_video_mode(Resolution::Medium, VideoFormat::Rgb)
            .ok_or("missing canonical Rgb mode")?;
        assert_eq!(dev.video_mode(), initial_video);

        // Provide a valid 118-byte `fetch_reg_info` reply (`2 byte status + 116 byte payload`).
        cam.reads
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push_back(Ok(make_cam_reply(0x16, 0, &[0_u8; 118])?));
        dev.set_video_mode(forged_video)?;
        let expected_video = find_video_mode(Resolution::Medium, VideoFormat::Ir8Bit)
            .ok_or("missing canonical Ir8Bit mode")?;
        assert_eq!(dev.video_mode(), expected_video);
        Ok(())
    }

    #[test]
    fn start_depth_and_video_roll_back_iso_and_restore_callbacks_on_error() -> TestResult {
        let cam = Arc::new(MockCamControl::default());
        let mut dev = KinectDevice::from_mock_cam(ContextBackend::test_backend()?, cam.clone())?;

        dev.set_depth_callback(|_, _| {});
        dev.set_video_callback(|_, _| {});

        // 1. Failure inside `start_camera_iso` restores callbacks.
        assert!(dev.start_depth().is_err());
        assert!(dev.has_depth_cb());
        assert!(!dev.is_depth_running());

        assert!(dev.start_video().is_err());
        assert!(dev.has_video_cb());
        assert!(!dev.is_video_running());

        // 2. Failure during `write_register` AFTER `start_camera_iso` stops the ISO stream and restores callbacks.
        {
            let mut reads = cam.reads.lock().unwrap_or_else(PoisonError::into_inner);
            // First write_register (`0x105 = 0x00`) succeeds (`tag = 0`), second fails on write_control.
            reads.push_back(Ok(make_cam_reply(0x03, 0, &[0_u8; 4])?));
        }
        *cam.fail_write_after
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(1);

        let depth_dead = Arc::new(AtomicBool::new(false));
        let depth_stopped = Arc::new(AtomicBool::new(false));
        dev.queue_mock_iso(depth_dead, Arc::clone(&depth_stopped));
        assert!(dev.start_depth().is_err());
        assert!(depth_stopped.load(Ordering::Acquire));
        assert!(dev.has_depth_cb());
        assert!(!dev.is_depth_running());

        // Same for `start_video`.
        *cam.writes.lock().unwrap_or_else(PoisonError::into_inner) = Vec::new();
        *cam.fail_write_after
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(1);
        {
            let mut reads = cam.reads.lock().unwrap_or_else(PoisonError::into_inner);
            reads.clear();
            reads.push_back(Ok(make_cam_reply(0x03, 1, &[0_u8; 4])?));
        }
        let video_dead = Arc::new(AtomicBool::new(false));
        let video_stopped = Arc::new(AtomicBool::new(false));
        dev.queue_mock_iso(video_dead, Arc::clone(&video_stopped));
        assert!(dev.start_video().is_err());
        assert!(video_stopped.load(Ordering::Acquire));
        assert!(dev.has_video_cb());
        assert!(!dev.is_video_running());

        Ok(())
    }

    #[test]
    fn device_process_events_stops_streams_on_disconnect() -> TestResult {
        let cam = Arc::new(MockCamControl::default());
        {
            let mut reads = cam.reads.lock().unwrap_or_else(PoisonError::into_inner);
            for tag in 0_u16..7 {
                reads.push_back(Ok(make_cam_reply(0x03, tag, &[0_u8; 4])?));
            }
        }
        let mut dev = KinectDevice::from_mock_cam(ContextBackend::test_backend()?, cam)?;
        let depth_dead = Arc::new(AtomicBool::new(false));
        let depth_stopped = Arc::new(AtomicBool::new(false));
        dev.queue_mock_iso(Arc::clone(&depth_dead), Arc::clone(&depth_stopped));
        dev.start_depth()?;
        assert!(dev.is_depth_running());

        depth_dead.store(true, Ordering::Release);
        assert!(matches!(
            dev.process_events(Some(Duration::ZERO)),
            Err(FreenectError::DeviceDisconnected)
        ));
        assert!(depth_stopped.load(Ordering::Acquire));
        assert!(!dev.is_depth_running());
        Ok(())
    }
}
