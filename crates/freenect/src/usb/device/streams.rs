use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

#[cfg(feature = "rusb")]
use rusb::UsbContext;

use crate::error::{FreenectError, UsbError};
use crate::lut::DepthLut;
use crate::protocol::PacketAssembler;
use crate::registration::Registration;
#[cfg(all(feature = "nusb", target_os = "linux"))]
use crate::types::PID_K4W_CAMERA;
use crate::types::{
    DEPTH_PIXELS, DEPTH_PKTDSIZE, DepthFormat, FrameMode, Resolution, VIDEO_PKTDSIZE, VideoFormat,
    find_depth_mode, find_video_mode,
};
use crate::unpack::{unpack_10bit_to_16bit, unpack_11bit_to_16bit};
use crate::usb::control::{fetch_reg_info, write_register};
#[cfg(feature = "rusb")]
use crate::usb::iso::{IsoStream, max_iso_packet_size};
#[cfg(all(feature = "nusb", target_os = "linux"))]
use crate::usb::nusb_backend::nusb_max_iso_packet_size;
#[cfg(all(feature = "nusb", target_os = "linux"))]
use crate::usb::nusb_iso::{DEPTH_STREAM_SLOT, VIDEO_STREAM_SLOT};
use crate::video::decode_video_frame;

#[cfg(all(feature = "nusb", target_os = "linux"))]
use super::context::NusbIsoGuard;
use super::context::{ContextBackend, LiveControl, LiveIso};
use super::{DepthFrame, KinectDevice};

const DEPTH_PKTBUF: usize = 1920;
const VIDEO_PKTBUF: usize = 1920;
#[cfg(any(feature = "rusb", all(feature = "nusb", target_os = "linux")))]
const PKTS_PER_XFER: usize = 32;
#[cfg(any(feature = "rusb", all(feature = "nusb", target_os = "linux")))]
const NUM_XFERS: usize = 12;

pub(super) type DepthCallback = Box<dyn FnMut(DepthFrame<'_>, u32) + Send>;
pub(super) type VideoCallback = Box<dyn FnMut(&[u8], u32) + Send>;

pub(super) struct DepthPipeline {
    pub(super) assembler: PacketAssembler,
    format: DepthFormat,
    raw_buf: Vec<u8>,
    pub(super) proc_buf: Vec<u16>,
    lut: Option<DepthLut>,
    registration: Option<Registration>,
    callback: Option<DepthCallback>,
}

impl DepthPipeline {
    pub(super) fn on_packet(&mut self, pkt: &[u8]) {
        let Some(done) = self.assembler.process_packet(pkt, &mut self.raw_buf) else {
            return;
        };
        if self.callback.is_none() {
            return;
        }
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
            DepthFormat::Depth11Bit => unpack_11bit_to_16bit(raw_slice, &mut self.proc_buf).is_ok(),
            DepthFormat::Depth10Bit => unpack_10bit_to_16bit(raw_slice, &mut self.proc_buf).is_ok(),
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

pub(super) struct VideoPipeline {
    pub(super) assembler: PacketAssembler,
    mode: FrameMode<VideoFormat>,
    split_bufs: bool,
    raw_buf: Vec<u8>,
    pub(super) proc_buf: Vec<u8>,
    callback: Option<VideoCallback>,
}

impl VideoPipeline {
    pub(super) fn on_packet(&mut self, pkt: &[u8]) {
        let target = if self.split_bufs {
            &mut self.raw_buf
        } else {
            &mut self.proc_buf
        };
        let Some(done) = self.assembler.process_packet(pkt, target) else {
            return;
        };
        if self.callback.is_none() {
            return;
        }

        if self.split_bufs {
            let raw_len = done.bytes.min(self.raw_buf.len());
            if decode_video_frame(self.mode, &self.raw_buf[..raw_len], &mut self.proc_buf).is_err()
            {
                return;
            }
        }

        if let Some(cb) = self.callback.as_mut() {
            cb(&self.proc_buf[..self.mode.bytes], done.timestamp);
        }
    }
}

impl KinectDevice {
    /// Set the depth frame mode (`freenect_set_depth_mode`).
    ///
    /// # Errors
    ///
    /// Returns [`FreenectError::StreamAlreadyRunning`] if the depth stream is active, or
    /// [`FreenectError::InvalidMode`] if `mode` is not in [`crate::SUPPORTED_DEPTH_MODES`].
    pub fn set_depth_mode(&mut self, mode: FrameMode<DepthFormat>) -> Result<(), FreenectError> {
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
    pub fn set_video_mode(&mut self, mode: FrameMode<VideoFormat>) -> Result<(), FreenectError> {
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

    /// Remove any registered depth frame callback.
    ///
    /// While cleared, incoming depth packets still keep [`PacketAssembler`] synchronized, but
    /// per-frame unpacking, millimeter LUT conversion, and registration are skipped.
    pub fn clear_depth_callback(&mut self) {
        if let Some(pipeline) = self.depth_pipeline.as_ref() {
            let mut guard = pipeline.lock().unwrap_or_else(PoisonError::into_inner);
            guard.callback = None;
        }
        self.depth_cb = None;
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

    /// Remove any registered video frame callback.
    ///
    /// While cleared, incoming video packets still keep [`PacketAssembler`] synchronized, but
    /// per-frame Bayer/UYVY/IR decoding is skipped.
    pub fn clear_video_callback(&mut self) {
        if let Some(pipeline) = self.video_pipeline.as_ref() {
            let mut guard = pipeline.lock().unwrap_or_else(PoisonError::into_inner);
            guard.callback = None;
        }
        self.video_cb = None;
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
            find_depth_mode(res, fmt)
                .map(|m| m.bytes)
                .ok_or_else(|| FreenectError::InvalidMode {
                    kind: "depth",
                    message: label.into(),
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
            VideoFormat::Rgb | VideoFormat::Bayer | VideoFormat::YuvRgb | VideoFormat::YuvRaw => {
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
                            "cannot stream high-resolution IR while depth stream is running".into(),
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
