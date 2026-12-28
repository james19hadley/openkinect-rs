use std::collections::VecDeque;
use std::sync::Arc;
#[cfg(any(feature = "rusb", feature = "nusb"))]
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(any(feature = "rusb", feature = "nusb"))]
use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::time::Duration;

use super::controller::STATUS_POLL_ATTEMPTS;
#[cfg(any(feature = "rusb", feature = "nusb"))]
use super::handoff::{
    DepthHandoff, HandoffBuffer, RgbHandoff, RgbHandoffBuf, RgbPacketMeta, run_depth_worker,
    run_rgb_worker,
};
#[cfg(any(feature = "rusb", feature = "nusb"))]
use super::processors::{
    ColorCallbackKind, DepthCallbackKind, DepthProcessorState, RgbProcessorState,
};
use super::*;
use crate::calibration::{
    DEPTH_CAMERA_PARAMS_RESPONSE_SIZE, P0_TABLES_RESPONSE_SIZE, RGB_CAMERA_PARAMS_RESPONSE_SIZE,
};
use crate::error::{Freenect2Error, UsbError};
use crate::protocol::{RESPONSE_COMPLETE_LENGTH, RESPONSE_COMPLETE_MAGIC, RawCommand, opcode};
#[cfg(any(feature = "rusb", feature = "nusb"))]
use crate::rgb_packet_stream_parser::RGB_STREAM_BUFFER_CAPACITY;
#[cfg(any(feature = "rusb", feature = "nusb"))]
use crate::tof_cpu::{DEPTH_PACKET_BYTES, DepthProcessorConfig};
#[cfg(any(feature = "rusb", feature = "nusb"))]
use crate::types::DEPTH_PIXELS;
use crate::types::{ColorSettingCommandType, LedSettings};
use crate::usb::command_transaction::BulkTransport;
use crate::usb::control::{
    CONTROL_AND_RGB_INTERFACE_ID, ControlTransport, DEFAULT_USB_CONTROL_TIMEOUT, EP_CMD_IN,
    EP_CMD_OUT, IR_ALT_SETTING_DISABLED, IR_ALT_SETTING_ENABLED, IR_INTERFACE_ID,
    KINECT2_CONFIG_ID, MIN_IR_MAX_ISO_PACKET_SIZE,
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

    fn set_alternate_setting(&mut self, iface: u8, alt_setting: u8) -> Result<(), Freenect2Error> {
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
    let mut ctrl = DeviceController::new(MockUsbBackend::new(0x8400, 2), "0987654321".to_owned());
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
    assert_eq!(depth.drop_policy(), PacketDropPolicy::OverwriteLatest);
    assert!(!depth.is_ready());
    depth.set_has_callback(true);
    assert!(depth.is_ready());

    // 1. Legacy DropWhenBusy mode: busy worker gates `is_ready()` false until `mark_idle()`.
    depth.set_drop_policy(PacketDropPolicy::DropWhenBusy);
    assert_eq!(depth.drop_policy(), PacketDropPolicy::DropWhenBusy);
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

    // 2. Default OverwriteLatest mailbox mode: while worker holds frame 10, frame 11 stages
    //    in `slot.payload` without dropping, and frame 12 overwrites frame 11 in O(1).
    depth.set_drop_policy(PacketDropPolicy::OverwriteLatest);
    let mut buf_a = vec![0x10_u8; DEPTH_PACKET_BYTES].into_boxed_slice();
    let mut buf_b = vec![0x20_u8; DEPTH_PACKET_BYTES].into_boxed_slice();
    let mut buf_c = vec![0x30_u8; DEPTH_PACKET_BYTES].into_boxed_slice();
    let ptr_c = buf_c.as_ptr();
    depth.submit_swap((10, 100), &mut buf_a);
    assert!(depth.is_ready());
    assert_eq!(depth.take_into(&mut work), Some((10, 100)));
    assert_eq!(work[0], 0x10);
    // Worker is still busy (`mark_idle` not yet called), yet handoff accepts frames 11 & 12.
    assert!(depth.is_busy());
    assert!(depth.is_ready());
    depth.submit_swap((11, 110), &mut buf_b);
    depth.submit_swap((12, 120), &mut buf_c);
    depth.mark_idle();
    assert_eq!(depth.take_into(&mut work), Some((12, 120)));
    assert_eq!(work.as_ptr(), ptr_c);
    assert_eq!(work[0], 0x30);
    assert!(depth.is_busy());
    depth.mark_idle();

    depth.request_stop();
    assert_eq!(depth.take_into(&mut work), None);
    depth.reset_for_start();
    assert!(depth.is_ready());

    let rgb = RgbHandoff::new();
    rgb.set_drop_policy(PacketDropPolicy::DropWhenBusy);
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

    // Verify O(1) zero-copy pointer-swap handoff for both Depth and RGB, plus OverwriteLatest.
    let mut depth_parser_buf = vec![0x3C_u8; DEPTH_PACKET_BYTES].into_boxed_slice();
    let depth_ptr_before = depth_parser_buf.as_ptr();
    depth.submit_swap((43, 1000), &mut depth_parser_buf);
    assert_ne!(depth_parser_buf.as_ptr(), depth_ptr_before);
    assert_eq!(depth.take_into(&mut work), Some((43, 1000)));
    assert_eq!(work.as_ptr(), depth_ptr_before);
    depth.mark_idle();

    rgb.set_drop_policy(PacketDropPolicy::OverwriteLatest);
    let mut rgb_parser_buf = vec![0_u8; RGB_STREAM_BUFFER_CAPACITY].into_boxed_slice();
    rgb_parser_buf[8..12].copy_from_slice(&[0xFF, 0xD8, 0xFF, 0xD9]);
    let rgb_ptr_before = rgb_parser_buf.as_ptr();
    rgb.submit_swap(meta, &mut rgb_parser_buf, 8..12);
    assert_ne!(rgb_parser_buf.as_ptr(), rgb_ptr_before);
    assert!(rgb.is_ready());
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
fn freenect2_device_lazy_rgb_alloc_formats_and_swap_callbacks() -> TestResult {
    use crate::sync::SyncMultiFrameReceiver;

    let mut dev = Freenect2Device::new_mock_for_test(MockUsbBackend::new(0x8400, 0), false, false);
    assert!(!dev.has_allocated_rgb_resources());
    assert_eq!(dev.rgb_output_format(), RgbOutputFormat::Bgrx);
    assert_eq!(dev.packet_drop_policy(), PacketDropPolicy::OverwriteLatest);

    dev.set_rgb_output_format(RgbOutputFormat::Rgba);
    assert_eq!(dev.rgb_output_format(), RgbOutputFormat::Rgba);
    dev.set_packet_drop_policy(PacketDropPolicy::DropWhenBusy);
    assert_eq!(dev.packet_drop_policy(), PacketDropPolicy::DropWhenBusy);
    dev.set_packet_drop_policy(PacketDropPolicy::OverwriteLatest);

    // Depth-only stream MUST keep all ~16.3 MiB RGB resources unallocated.
    dev.set_depth_swap_callback(|_| {});
    dev.start_streams(false, true)?;
    assert!(!dev.has_allocated_rgb_resources());
    assert_eq!(dev.stats().rgb.completed_frames, 0);
    dev.stop()?;
    assert!(!dev.has_allocated_rgb_resources());

    // Enabling RGB lazily allocates the RGB pool/parser/handoff/frame buffer once.
    let sync_rx = SyncMultiFrameReceiver::new();
    sync_rx.attach(&mut dev);
    dev.start_streams(true, true)?;
    assert!(dev.has_allocated_rgb_resources());
    dev.stop()?;
    dev.close()?;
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
    depth_proc_state.callback = Some(DepthCallbackKind::Borrow(Box::new(move |frame| {
        assert_eq!(frame.depth.len(), DEPTH_PIXELS);
        assert!(
            d_count_cb.fetch_add(1, Ordering::AcqRel) != 0,
            "depth panic"
        );
    })));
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
        if !depth_handoff.is_busy() && depth_errors.load(Ordering::Relaxed) >= 1 {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(!depth_handoff.is_busy());
    assert_eq!(depth_errors.load(Ordering::Relaxed), 1);

    depth_handoff.submit((2, 200), &pkt);
    for _ in 0..1000 {
        if !depth_handoff.is_busy() && d_count.load(Ordering::Acquire) >= 2 {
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
    rgb_proc_state.callback = Some(ColorCallbackKind::Borrow(Box::new(move |frame| {
        assert_eq!(frame.bgrx.len(), crate::types::COLOR_FRAME_BYTES);
        assert!(r_count_cb.fetch_add(1, Ordering::AcqRel) != 0, "rgb panic");
    })));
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
        if !rgb_handoff.is_busy() && rgb_errors.load(Ordering::Relaxed) >= 1 {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(!rgb_handoff.is_busy());
    assert_eq!(rgb_errors.load(Ordering::Relaxed), 1);

    let meta2 = RgbPacketMeta {
        sequence: 2,
        ..meta1
    };
    rgb_handoff.submit(meta2, &jpeg);
    for _ in 0..1000 {
        if !rgb_handoff.is_busy() && r_count.load(Ordering::Acquire) >= 2 {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(r_count.load(Ordering::Acquire), 2);
    assert_eq!(rgb_errors.load(Ordering::Relaxed), 1);
    rgb_handoff.request_stop();
    assert!(r_thread.join().is_ok());
}

#[cfg(all(feature = "wgpu", any(feature = "rusb", feature = "nusb")))]
#[test]
fn wgpu_device_fused_output_modes_and_ir_opt_out() -> TestResult {
    use crate::tof_wgpu::WgpuBackendOptions;

    let _gpu_lock = crate::tof_wgpu::lock_gpu_test();
    let mut dev = Freenect2Device::new_mock_for_test(MockUsbBackend::new(0x8400, 0), false, false);
    match dev.set_depth_backend(DepthProcessorBackend::Wgpu(WgpuBackendOptions::default())) {
        Ok(()) => {}
        Err(Freenect2Error::GpuAdapterUnavailable(reason)) => {
            if std::env::var("OPENKINECT_REQUIRE_GPU").as_deref() == Ok("1") {
                return Err(format!("GPU required: {reason}").into());
            }
            eprintln!("SKIP wgpu_device_fused_output_modes_and_ir_opt_out: {reason}");
            return Ok(());
        }
        Err(err) => return Err(err.into()),
    }

    assert!(dev.depth_ir_enabled());
    assert_eq!(dev.wgpu_depth_output_mode(), WgpuDepthOutputMode::Raw);

    dev.set_depth_ir_enabled(false);
    assert!(!dev.depth_ir_enabled());
    dev.set_wgpu_depth_output_mode(WgpuDepthOutputMode::UndistortAndColorDepthMap)?;
    assert_eq!(
        dev.wgpu_depth_output_mode(),
        WgpuDepthOutputMode::UndistortAndColorDepthMap
    );

    let saw_cdm = Arc::new(AtomicBool::new(false));
    let saw_cdm_cb = Arc::clone(&saw_cdm);
    let mut swap_cdm = vec![0_i32; DEPTH_PIXELS];
    let mut swap_depth = vec![0.0_f32; DEPTH_PIXELS];
    dev.set_depth_swap_callback(move |frame| {
        std::mem::swap(frame.depth, &mut swap_depth);
        if let Some(cdm) = frame.color_depth_map {
            assert_eq!(cdm.len(), DEPTH_PIXELS);
            std::mem::swap(cdm, &mut swap_cdm);
            saw_cdm_cb.store(true, Ordering::Release);
        }
    });

    dev.start_streams(false, true)?;
    let pkt = vec![0_u8; DEPTH_PACKET_BYTES];
    assert!(dev.has_wgpu_reg_for_test());
    assert!(dev.process_depth_packet_for_test(1, 100, &pkt));
    assert!(saw_cdm.load(Ordering::Acquire));

    // Switch dynamically while streaming to Undistort (no CDM) and back to Raw.
    dev.set_wgpu_depth_output_mode(WgpuDepthOutputMode::Undistort)?;
    saw_cdm.store(false, Ordering::Release);
    assert!(dev.process_depth_packet_for_test(2, 200, &pkt));
    assert!(!saw_cdm.load(Ordering::Acquire));

    dev.set_wgpu_depth_output_mode(WgpuDepthOutputMode::Raw)?;
    assert!(dev.process_depth_packet_for_test(3, 300, &pkt));
    assert!(!saw_cdm.load(Ordering::Acquire));

    dev.stop()?;
    dev.close()?;
    Ok(())
}
