#![forbid(unsafe_code)]

use std::time::Duration;

#[cfg(feature = "rusb")]
use rusb::{Context, DeviceHandle};

#[cfg(test)]
use crate::error::UsbError;
use crate::error::{Freenect2Error, ProtocolError};
use crate::protocol::{FirmwareCommand, RESPONSE_COMPLETE_LENGTH, ResponseComplete};
use crate::usb::control::{EP_CMD_IN, EP_CMD_OUT};

/// Default bulk transfer timeout for firmware commands (`1000 ms`, matching `CommandTransaction::timeout_`).
pub const DEFAULT_COMMAND_TIMEOUT: Duration = Duration::from_secs(1);

/// Bulk I/O transport abstracted for offline `CommandTransaction` testing without live USB hardware.
pub trait BulkTransport {
    /// Write `data` to bulk OUT `endpoint`, returning transferred byte count.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Usb`] on USB transfer failure or timeout.
    fn write_bulk(
        &mut self,
        endpoint: u8,
        data: &[u8],
        timeout: Duration,
    ) -> Result<usize, Freenect2Error>;

    /// Read up to `buf.len()` bytes from bulk IN `endpoint`, returning received byte count.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Usb`] on USB transfer failure or timeout.
    fn read_bulk(
        &mut self,
        endpoint: u8,
        buf: &mut [u8],
        timeout: Duration,
    ) -> Result<usize, Freenect2Error>;
}

#[cfg(feature = "rusb")]
impl BulkTransport for DeviceHandle<Context> {
    fn write_bulk(
        &mut self,
        endpoint: u8,
        data: &[u8],
        timeout: Duration,
    ) -> Result<usize, Freenect2Error> {
        Ok(DeviceHandle::write_bulk(self, endpoint, data, timeout)?)
    }

    fn read_bulk(
        &mut self,
        endpoint: u8,
        buf: &mut [u8],
        timeout: Duration,
    ) -> Result<usize, Freenect2Error> {
        Ok(DeviceHandle::read_bulk(self, endpoint, buf, timeout)?)
    }
}

/// Execute one Kinect v2 firmware command transaction over bulk endpoints into reusable `out`.
///
/// Matches `CommandTransaction::execute` (`command_transaction.cpp`):
/// 1. Sends serialized command (`20`, `24`, or `36` bytes) over `outbound_endpoint` (`0x02`).
/// 2. When `max_response_length > 0`, reads payload over `inbound_endpoint` (`0x81`), rejects
///    premature 16-byte `ResponseComplete` trailers, and verifies `actual >= min_response_length`.
/// 3. Reads the 16-byte `ResponseComplete` trailer and validates `magic == 0x0A6F_E000` and
///    `sequence == command.sequence`.
///
/// Reuses `out` capacity across invocations.
///
/// # Errors
///
/// Returns [`Freenect2Error::Usb`] on USB I/O or timeout failure, or [`Freenect2Error::Protocol`]
/// on write length mismatch, short response, premature completion, bad magic, or sequence mismatch.
pub fn execute_command_transaction<T: BulkTransport>(
    transport: &mut T,
    inbound_endpoint: u8,
    outbound_endpoint: u8,
    timeout: Duration,
    command: FirmwareCommand,
    out: &mut Vec<u8>,
) -> Result<(), Freenect2Error> {
    let spec = command.wire_spec();
    let (encoded, encoded_len) = command.encode_fixed();
    let written = transport.write_bulk(outbound_endpoint, &encoded[..encoded_len], timeout)?;
    if written != encoded_len {
        return Err(ProtocolError::CommandWriteMismatch {
            expected: encoded_len,
            actual: written,
        }
        .into());
    }

    out.clear();
    if spec.max_response_length > 0 {
        let max_len = spec.max_response_length as usize;
        out.resize(max_len, 0);
        let actual = transport.read_bulk(inbound_endpoint, out, timeout)?;
        out.truncate(actual);

        if let Ok(premature) = ResponseComplete::parse(out) {
            return Err(ProtocolError::PrematureResponseComplete {
                expected_sequence: spec.sequence,
                actual_sequence: premature.sequence,
            }
            .into());
        }

        let min_len = spec.min_response_length as usize;
        if actual < min_len {
            return Err(ProtocolError::PacketTooShort {
                min: min_len,
                actual,
            }
            .into());
        }
    }

    let mut comp_buf = [0_u8; RESPONSE_COMPLETE_LENGTH];
    let comp_len = transport.read_bulk(inbound_endpoint, &mut comp_buf, timeout)?;
    let complete = ResponseComplete::parse(&comp_buf[..comp_len])?;
    complete.validate_sequence(spec.sequence)?;
    Ok(())
}

/// Stateful USB firmware command executor matching `libfreenect2::protocol::CommandTransaction`.
#[derive(Debug)]
pub struct CommandTransaction<T> {
    transport: T,
    inbound_endpoint: u8,
    outbound_endpoint: u8,
    timeout: Duration,
    scratch: Vec<u8>,
}

impl<T> CommandTransaction<T> {
    /// Construct a `CommandTransaction` on the standard Kinect v2 endpoints (`0x81` IN, `0x02` OUT)
    /// and `1000 ms` timeout.
    #[must_use]
    pub const fn new(transport: T) -> Self {
        Self::with_endpoints(transport, EP_CMD_IN, EP_CMD_OUT)
    }

    /// Construct a `CommandTransaction` with explicit bulk IN/OUT endpoints and `1000 ms` timeout.
    #[must_use]
    pub const fn with_endpoints(transport: T, inbound_endpoint: u8, outbound_endpoint: u8) -> Self {
        Self {
            transport,
            inbound_endpoint,
            outbound_endpoint,
            timeout: DEFAULT_COMMAND_TIMEOUT,
            scratch: Vec::new(),
        }
    }

    /// Override the USB bulk transfer timeout.
    pub const fn set_timeout(&mut self, timeout: Duration) {
        self.timeout = timeout;
    }

    /// Borrow the underlying bulk transport.
    #[must_use]
    pub const fn transport(&self) -> &T {
        &self.transport
    }

    /// Mutably borrow the underlying bulk transport.
    pub const fn transport_mut(&mut self) -> &mut T {
        &mut self.transport
    }

    /// Consume `self` and return the underlying transport.
    #[must_use]
    pub fn into_inner(self) -> T {
        self.transport
    }
}

impl<T: BulkTransport> CommandTransaction<T> {
    /// Execute `command` and fill caller-supplied `out` buffer, reusing its capacity.
    ///
    /// # Errors
    ///
    /// Propagates USB or [`ProtocolError`] failures from [`execute_command_transaction`].
    pub fn execute_into(
        &mut self,
        command: FirmwareCommand,
        out: &mut Vec<u8>,
    ) -> Result<(), Freenect2Error> {
        execute_command_transaction(
            &mut self.transport,
            self.inbound_endpoint,
            self.outbound_endpoint,
            self.timeout,
            command,
            out,
        )
    }

    /// Execute `command` using the internal reusable scratch buffer and return a borrowed slice
    /// of the response payload (empty for zero-response commands).
    ///
    /// # Errors
    ///
    /// Propagates USB or [`ProtocolError`] failures from [`execute_command_transaction`].
    pub fn execute(&mut self, command: FirmwareCommand) -> Result<&[u8], Freenect2Error> {
        execute_command_transaction(
            &mut self.transport,
            self.inbound_endpoint,
            self.outbound_endpoint,
            self.timeout,
            command,
            &mut self.scratch,
        )?;
        Ok(&self.scratch)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::*;
    use crate::protocol::{RESPONSE_COMPLETE_MAGIC, parse_serial_number, parse_status_0x090000};
    use crate::types::ColorSettingCommandType;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[derive(Default)]
    struct MockBulkTransport {
        writes: Vec<(u8, Vec<u8>, Duration)>,
        write_override: Option<Result<usize, Freenect2Error>>,
        reads: VecDeque<(u8, usize, Result<Vec<u8>, Freenect2Error>)>,
    }

    impl BulkTransport for MockBulkTransport {
        fn write_bulk(
            &mut self,
            endpoint: u8,
            data: &[u8],
            timeout: Duration,
        ) -> Result<usize, Freenect2Error> {
            self.writes.push((endpoint, data.to_vec(), timeout));
            if let Some(res) = self.write_override.take() {
                return res;
            }
            Ok(data.len())
        }

        fn read_bulk(
            &mut self,
            endpoint: u8,
            buf: &mut [u8],
            timeout: Duration,
        ) -> Result<usize, Freenect2Error> {
            assert_eq!(timeout, DEFAULT_COMMAND_TIMEOUT);
            let Some((expected_ep, expected_buf_len, next)) = self.reads.pop_front() else {
                return Err(Freenect2Error::Usb(UsbError::Timeout));
            };
            assert_eq!(endpoint, expected_ep);
            assert_eq!(buf.len(), expected_buf_len);
            let bytes = next?;
            let n = bytes.len().min(buf.len());
            buf[..n].copy_from_slice(&bytes[..n]);
            Ok(n)
        }
    }

    fn make_response_complete(seq: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(RESPONSE_COMPLETE_LENGTH);
        out.extend_from_slice(&RESPONSE_COMPLETE_MAGIC.to_le_bytes());
        out.extend_from_slice(&seq.to_le_bytes());
        out.extend_from_slice(&0_u32.to_le_bytes());
        out.extend_from_slice(&0_u32.to_le_bytes());
        out
    }

    #[test]
    fn executes_payload_and_zero_length_commands() -> TestResult {
        let mut mock = MockBulkTransport::default();
        // 1. ReadSerialNumber(seq=7): max=0x80, min=0x80
        let mut serial_wire = vec![0_u8; 0x80];
        for (idx, ch) in b"0123456789\0".iter().enumerate() {
            serial_wire[idx * 2] = *ch;
        }
        mock.reads.push_back((EP_CMD_IN, 0x80, Ok(serial_wire)));
        mock.reads.push_back((
            EP_CMD_IN,
            RESPONSE_COMPLETE_LENGTH,
            Ok(make_response_complete(7)),
        ));

        // 2. InitStreams(seq=8): max=0 -> only completion packet read
        mock.reads.push_back((
            EP_CMD_IN,
            RESPONSE_COMPLETE_LENGTH,
            Ok(make_response_complete(8)),
        ));

        let mut tx = CommandTransaction::new(mock);
        let resp = tx.execute(FirmwareCommand::ReadSerialNumber { sequence: 7 })?;
        assert_eq!(parse_serial_number(resp)?, "0123456789");

        let empty_resp = tx.execute(FirmwareCommand::InitStreams { sequence: 8 })?;
        assert_eq!(empty_resp.len(), 0);
        assert_eq!(tx.transport().writes.len(), 2);
        assert_eq!(tx.transport().writes[0].0, EP_CMD_OUT);
        assert_eq!(tx.transport().writes[0].1.len(), 24);
        assert_eq!(tx.transport().writes[1].1.len(), 20);
        Ok(())
    }

    #[test]
    fn rejects_premature_response_complete_and_sequence_mismatch() -> TestResult {
        // Case 1: ColorSetting (max=16, min=16) gets ResponseComplete instead of ColorSettingResponse.
        let mut mock = MockBulkTransport::default();
        mock.reads
            .push_back((EP_CMD_IN, 16, Ok(make_response_complete(0))));
        let mut tx = CommandTransaction::new(mock);
        let err = tx.execute(FirmwareCommand::color_setting_u32(
            ColorSettingCommandType::GetExposureMode,
            0,
        ));
        assert_eq!(
            err,
            Err(Freenect2Error::Protocol(
                ProtocolError::PrematureResponseComplete {
                    expected_sequence: 0,
                    actual_sequence: 0,
                }
            ))
        );

        // Case 2: ReadDepthCameraParameters (max=0x1C0000, min=92) gets premature ResponseComplete.
        let mut mock2 = MockBulkTransport::default();
        mock2
            .reads
            .push_back((EP_CMD_IN, 0x001C_0000, Ok(make_response_complete(3))));
        let mut tx2 = CommandTransaction::new(mock2);
        assert_eq!(
            tx2.execute(FirmwareCommand::ReadDepthCameraParameters { sequence: 4 }),
            Err(Freenect2Error::Protocol(
                ProtocolError::PrematureResponseComplete {
                    expected_sequence: 4,
                    actual_sequence: 3,
                }
            ))
        );

        // Case 3: Valid status payload, but ResponseComplete has wrong sequence.
        let mut mock3 = MockBulkTransport::default();
        mock3
            .reads
            .push_back((EP_CMD_IN, 4, Ok(1_u32.to_le_bytes().to_vec())));
        mock3.reads.push_back((
            EP_CMD_IN,
            RESPONSE_COMPLETE_LENGTH,
            Ok(make_response_complete(10)),
        ));
        let mut tx3 = CommandTransaction::new(mock3);
        let mut out = Vec::new();
        assert_eq!(
            tx3.execute_into(
                FirmwareCommand::ReadStatus0x090000 { sequence: 9 },
                &mut out
            ),
            Err(Freenect2Error::Protocol(
                ProtocolError::ResponseSequenceMismatch {
                    expected: 9,
                    actual: 10,
                }
            ))
        );
        // Payload was read before failing on ResponseComplete validation.
        assert_eq!(parse_status_0x090000(&out)?, 1);

        // Case 4: Missing ResponseComplete (bad magic)
        let mut mock4 = MockBulkTransport::default();
        mock4.reads.push_back((
            EP_CMD_IN,
            RESPONSE_COMPLETE_LENGTH,
            Ok(vec![
                0xDE, 0xAD, 0xBE, 0xEF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            ]),
        ));
        let mut tx4 = CommandTransaction::new(mock4);
        assert!(matches!(
            tx4.execute(FirmwareCommand::Stop { sequence: 1 }),
            Err(Freenect2Error::Protocol(
                ProtocolError::BadResponseCompleteMagic { .. }
            ))
        ));
        Ok(())
    }

    #[test]
    fn rejects_short_writes_short_payloads_and_usb_timeouts() {
        let mut short_write = MockBulkTransport {
            write_override: Some(Ok(10)),
            ..Default::default()
        };
        let mut tx = CommandTransaction::new(&mut short_write);
        assert_eq!(
            tx.execute(FirmwareCommand::InitStreams { sequence: 1 }),
            Err(Freenect2Error::Protocol(
                ProtocolError::CommandWriteMismatch {
                    expected: 20,
                    actual: 10,
                }
            ))
        );

        let mut short_payload = MockBulkTransport::default();
        short_payload
            .reads
            .push_back((EP_CMD_IN, 0x5C, Ok(vec![0_u8; 20])));
        let mut tx2 = CommandTransaction::new(short_payload);
        assert_eq!(
            tx2.execute(FirmwareCommand::ReadHardwareInfo { sequence: 2 }),
            Err(Freenect2Error::Protocol(ProtocolError::PacketTooShort {
                min: 0x5C,
                actual: 20,
            }))
        );

        // No queued read triggers timeout error cleanly.
        let mut tx3 = CommandTransaction::new(MockBulkTransport::default());
        assert_eq!(
            tx3.execute(FirmwareCommand::Stop { sequence: 3 }),
            Err(Freenect2Error::Usb(UsbError::Timeout))
        );
    }

    impl<T: BulkTransport + ?Sized> BulkTransport for &mut T {
        fn write_bulk(
            &mut self,
            endpoint: u8,
            data: &[u8],
            timeout: Duration,
        ) -> Result<usize, Freenect2Error> {
            (**self).write_bulk(endpoint, data, timeout)
        }

        fn read_bulk(
            &mut self,
            endpoint: u8,
            buf: &mut [u8],
            timeout: Duration,
        ) -> Result<usize, Freenect2Error> {
            (**self).read_bulk(endpoint, buf, timeout)
        }
    }
}
