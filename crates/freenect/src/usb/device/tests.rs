use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use super::context::ContextBackend;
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
    let expected_depth =
        find_depth_mode(Resolution::Medium, DepthFormat::Mm).ok_or("missing canonical Mm mode")?;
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

fn build_stream_packets(
    base_flag: u8,
    pkt_size: usize,
    frame: &[u8],
    seq_start: &mut u8,
    timestamp: u32,
) -> Vec<Vec<u8>> {
    let count = frame.len().div_ceil(pkt_size);
    frame
        .chunks(pkt_size)
        .enumerate()
        .map(|(i, payload)| {
            let flag = if i == 0 {
                base_flag | 1
            } else if i + 1 == count {
                base_flag | 5
            } else {
                base_flag | 2
            };
            let mut pkt = Vec::with_capacity(12 + payload.len());
            pkt.extend_from_slice(b"RB");
            pkt.push(0);
            pkt.push(flag);
            pkt.push(0);
            pkt.push(*seq_start);
            *seq_start = seq_start.wrapping_add(1);
            pkt.push(0);
            pkt.push(0);
            pkt.extend_from_slice(&timestamp.to_le_bytes());
            pkt.extend_from_slice(payload);
            pkt
        })
        .collect()
}

#[test]
#[allow(clippy::too_many_lines)]
fn cleared_depth_and_video_callbacks_keep_sync_and_skip_decode() -> TestResult {
    use std::sync::atomic::AtomicUsize;

    let cam = Arc::new(MockCamControl::default());
    {
        let mut reads = cam.reads.lock().unwrap_or_else(PoisonError::into_inner);
        // `start_depth` writes 7 registers (`tags 0..7`); `start_video` writes 5 (`tags 7..12`).
        for tag in 0_u16..12 {
            reads.push_back(Ok(make_cam_reply(0x03, tag, &[0_u8; 4])?));
        }
    }
    let mut dev = KinectDevice::from_mock_cam(ContextBackend::test_backend()?, cam)?;
    let depth_mode =
        find_depth_mode(Resolution::Medium, DepthFormat::Mm).ok_or("missing Medium/Mm mode")?;
    dev.set_depth_mode(depth_mode)?;

    // Idle clear before start removes pending callbacks.
    dev.set_depth_callback(|_, _| {});
    dev.set_video_callback(|_, _| {});
    assert!(dev.has_depth_cb() && dev.has_video_cb());
    dev.clear_depth_callback();
    dev.clear_video_callback();
    assert!(!dev.has_depth_cb() && !dev.has_video_cb());

    let depth_hits = Arc::new(AtomicUsize::new(0));
    let depth_hits_cb = Arc::clone(&depth_hits);
    dev.set_depth_callback(move |_, _| {
        depth_hits_cb.fetch_add(1, Ordering::Relaxed);
    });
    let video_hits = Arc::new(AtomicUsize::new(0));
    let video_hits_cb = Arc::clone(&video_hits);
    dev.set_video_callback(move |_, _| {
        video_hits_cb.fetch_add(1, Ordering::Relaxed);
    });

    dev.queue_mock_iso(
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicBool::new(false)),
    );
    dev.start_depth()?;
    dev.queue_mock_iso(
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicBool::new(false)),
    );
    dev.start_video()?;

    // Mute both active pipelines and overwrite proc buffers with known sentinels.
    dev.clear_depth_callback();
    dev.clear_video_callback();
    dev.fill_depth_proc_sentinel_for_test(0xBEEF);
    dev.fill_video_proc_sentinel_for_test(0xCD);

    let raw_depth = vec![0x55_u8; crate::types::DEPTH_PIXELS * 11 / 8];
    let raw_bayer = vec![0x42_u8; crate::types::DEPTH_PIXELS];
    let mut depth_seq = 0_u8;
    let mut video_seq = 0_u8;

    // Frame 1 while muted: assembler must complete frame 1, callbacks do not run, and proc_buf
    // stays untouched (`0xBEEF` / `0xCD`), proving unpack/LUT/Bayer decode were skipped.
    let mut depth_state = (0_u32, 0_u16);
    for pkt in build_stream_packets(
        0x70,
        crate::types::DEPTH_PKTDSIZE,
        &raw_depth,
        &mut depth_seq,
        100,
    ) {
        depth_state = dev
            .feed_depth_packet_for_test(&pkt)
            .ok_or("missing active depth pipeline")?;
    }
    assert_eq!(depth_state, (1, 0xBEEF));
    assert_eq!(depth_hits.load(Ordering::Relaxed), 0);

    let mut video_state = (0_u32, 0_u8);
    for pkt in build_stream_packets(
        0x80,
        crate::types::VIDEO_PKTDSIZE,
        &raw_bayer,
        &mut video_seq,
        200,
    ) {
        video_state = dev
            .feed_video_packet_for_test(&pkt)
            .ok_or("missing active video pipeline")?;
    }
    assert_eq!(video_state, (1, 0xCD));
    assert_eq!(video_hits.load(Ordering::Relaxed), 0);

    // Re-arm callbacks while streaming: Frame 2 continues seamlessly in sync and decodes.
    let resumed_depth = Arc::new(AtomicUsize::new(0));
    let resumed_depth_cb = Arc::clone(&resumed_depth);
    dev.set_depth_callback(move |_, _| {
        resumed_depth_cb.fetch_add(1, Ordering::Relaxed);
    });
    let resumed_video = Arc::new(AtomicUsize::new(0));
    let resumed_video_cb = Arc::clone(&resumed_video);
    dev.set_video_callback(move |_, _| {
        resumed_video_cb.fetch_add(1, Ordering::Relaxed);
    });

    for pkt in build_stream_packets(
        0x70,
        crate::types::DEPTH_PKTDSIZE,
        &raw_depth,
        &mut depth_seq,
        101,
    ) {
        depth_state = dev
            .feed_depth_packet_for_test(&pkt)
            .ok_or("missing active depth pipeline")?;
    }
    assert_eq!(depth_state.0, 2);
    assert_ne!(depth_state.1, 0xBEEF);
    assert_eq!(resumed_depth.load(Ordering::Relaxed), 1);

    for pkt in build_stream_packets(
        0x80,
        crate::types::VIDEO_PKTDSIZE,
        &raw_bayer,
        &mut video_seq,
        201,
    ) {
        video_state = dev
            .feed_video_packet_for_test(&pkt)
            .ok_or("missing active video pipeline")?;
    }
    assert_eq!(video_state.0, 2);
    assert_eq!(video_state.1, 0x42);
    assert_eq!(resumed_video.load(Ordering::Relaxed), 1);

    Ok(())
}
