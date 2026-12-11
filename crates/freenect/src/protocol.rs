#![forbid(unsafe_code)]

//! USB packet framing, camera control message codecs, calibration parsers, and tilt decoders.

use crate::error::ProtocolError;
use crate::lut::ZeroPlaneInfo;
use crate::registration::{RegInfo, RegPadInfo};
use crate::types::{LedOption, MAX_TILT_ANGLE, MIN_TILT_ANGLE, RawTiltState, TiltStatusCode};

/// Magic bytes on Kinect v1 stream packets and camera control replies (`"RB"`).
pub const STREAM_MAGIC: [u8; 2] = *b"RB";

/// Magic bytes on outgoing Kinect v1 camera control commands (`"GM"`).
pub const CAM_CMD_MAGIC: [u8; 2] = *b"GM";

/// Header size on camera control commands and replies (`sizeof(cam_hdr)`).
pub const CAM_HDR_SIZE: usize = 8;

/// Maximum camera control output transfer buffer size (`0x400`).
pub const CAM_CMD_MAX_BUF: usize = 0x400;

/// Maximum camera control reply buffer size (`0x200`).
pub const CAM_REPLY_MAX_BUF: usize = 0x200;

/// Magic word for 1473 / K4W alt-motor commands (`0x0602_2009`).
pub const ALT_MOTOR_CMD_MAGIC: u32 = 0x0602_2009;

/// Magic word for 1473 / K4W alt-motor replies (`0x0a6f_e000`).
pub const ALT_MOTOR_REPLY_MAGIC: u32 = 0x0a6f_e000;

/// Parsed 12-byte header of an isochronous depth/video packet (`struct pkt_hdr`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamPacketHeader {
    /// Two-byte magic (`"RB"`).
    pub magic: [u8; 2],
    /// Padding byte.
    pub pad: u8,
    /// Packet flag (`stream_flag | 1` = SOF, `| 2` = MOF, `| 5` = EOF).
    pub flag: u8,
    /// Unknown header byte 1.
    pub unk1: u8,
    /// Wrapping 8-bit packet sequence number.
    pub seq: u8,
    /// Unknown header byte 2.
    pub unk2: u8,
    /// Unknown header byte 3.
    pub unk3: u8,
    /// Little-endian hardware frame timestamp.
    pub timestamp: u32,
}

impl StreamPacketHeader {
    /// Parse a 12-byte packet header from `pkt` and return `(header, payload_slice)`.
    ///
    /// # Errors
    ///
    /// Returns [`ProtocolError::PacketTooShort`] if `pkt.len() < 12`, or
    /// [`ProtocolError::BadStreamMagic`] if the first two bytes are not `"RB"`.
    pub fn parse(pkt: &[u8]) -> Result<(Self, &[u8]), ProtocolError> {
        if pkt.len() < 12 {
            return Err(ProtocolError::PacketTooShort {
                min: 12,
                actual: pkt.len(),
            });
        }
        let magic = [pkt[0], pkt[1]];
        if magic != STREAM_MAGIC {
            return Err(ProtocolError::BadStreamMagic {
                expected: STREAM_MAGIC,
                actual: magic,
            });
        }
        let timestamp = u32::from_le_bytes([pkt[8], pkt[9], pkt[10], pkt[11]]);
        Ok((
            Self {
                magic,
                pad: pkt[2],
                flag: pkt[3],
                unk1: pkt[4],
                seq: pkt[5],
                unk2: pkt[6],
                unk3: pkt[7],
                timestamp,
            },
            &pkt[12..],
        ))
    }
}

/// Metadata emitted when [`PacketAssembler`] finishes assembling a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompletedFrame {
    /// Total valid byte length assembled in the caller-provided frame buffer.
    pub bytes: usize,
    /// Hardware timestamp associated with the completed frame.
    pub timestamp: u32,
}

/// Reassembles fragmented isochronous depth/video packets into a caller-provided buffer.
///
/// Mirrors `packet_stream` + `stream_process` in `reference/libfreenect/src/cameras.c`.
/// Performs zero heap allocations.
///
/// # Examples
///
/// ```
/// use freenect::PacketAssembler;
///
/// let mut asm = PacketAssembler::new(0x70, 4, 8, false);
/// let mut frame = [0_u8; 8];
/// let sof = [b'R', b'B', 0, 0x71, 0, 1, 0, 0, 10, 0, 0, 0, 1, 2, 3, 4];
/// let eof = [b'R', b'B', 0, 0x75, 0, 2, 0, 0, 10, 0, 0, 0, 5, 6, 7, 8];
/// assert!(asm.process_packet(&sof, &mut frame).is_none());
/// let completed = asm.process_packet(&eof, &mut frame);
/// assert_eq!(completed.map(|c| c.bytes), Some(8));
/// assert_eq!(frame, [1, 2, 3, 4, 5, 6, 7, 8]);
/// ```
#[derive(Debug, Clone)]
pub struct PacketAssembler {
    flag: u8,
    synced: bool,
    seq: u8,
    got_pkts: usize,
    pkt_num: usize,
    pkts_per_frame: usize,
    pkt_size: usize,
    frame_size: usize,
    last_pkt_size: usize,
    valid_pkts: usize,
    lost_pkts: u32,
    valid_frames: u32,
    variable_length: bool,
    last_timestamp: u32,
    timestamp: u32,
}

impl PacketAssembler {
    /// Construct an assembler for a stream with base flag (`0x70` depth, `0x80` video),
    /// per-packet payload capacity (`1748` or `1908`), expected frame byte length, and
    /// fixed/variable length mode.
    #[must_use]
    pub const fn new(flag: u8, pkt_size: usize, frame_size: usize, variable_length: bool) -> Self {
        let mut last_pkt_size = if pkt_size == 0 {
            0
        } else {
            frame_size % pkt_size
        };
        if last_pkt_size == 0 {
            last_pkt_size = pkt_size;
        }
        let pkts_per_frame = if pkt_size == 0 {
            0
        } else {
            frame_size.div_ceil(pkt_size)
        };
        Self {
            flag,
            synced: false,
            seq: 0,
            got_pkts: 0,
            pkt_num: 0,
            pkts_per_frame,
            pkt_size,
            frame_size,
            last_pkt_size,
            valid_pkts: 0,
            lost_pkts: 0,
            valid_frames: 0,
            variable_length,
            last_timestamp: 0,
            timestamp: 0,
        }
    }

    /// Reinitialize stream geometry and sync counters for a new frame size.
    pub fn reset(&mut self, pkt_size: usize, frame_size: usize, variable_length: bool) {
        *self = Self::new(self.flag, pkt_size, frame_size, variable_length);
    }

    /// Whether the assembler is currently synchronized to frame boundaries.
    #[must_use]
    pub const fn is_synced(&self) -> bool {
        self.synced
    }

    /// Expected assembled raw frame size in bytes.
    #[must_use]
    pub const fn frame_size(&self) -> usize {
        self.frame_size
    }

    /// Total lost packets observed across the stream lifetime.
    #[must_use]
    pub const fn lost_packets(&self) -> u32 {
        self.lost_pkts
    }

    /// Total completed frames observed across the stream lifetime.
    #[must_use]
    pub const fn valid_frames(&self) -> u32 {
        self.valid_frames
    }

    /// Valid packet count received in the most recently completed frame.
    #[must_use]
    pub const fn valid_packets_last_frame(&self) -> usize {
        self.valid_pkts
    }

    /// Timestamp of the most recently completed frame.
    #[must_use]
    pub const fn last_completed_timestamp(&self) -> u32 {
        self.timestamp
    }

    /// Process a single raw USB isochronous packet into `frame_buf`, returning `Some(CompletedFrame)`
    /// whenever a frame finishes.
    ///
    /// Preserves the exact sync, packet-loss tolerance (`<= 5` packets in fixed-length mode),
    /// boundary transition, and timestamp tracking of `stream_process` in `cameras.c`.
    pub fn process_packet(&mut self, pkt: &[u8], frame_buf: &mut [u8]) -> Option<CompletedFrame> {
        self.process_packet_with(pkt, frame_buf, None::<&mut fn(&mut [u8], &[u8], usize)>)
    }

    /// Process a single raw USB packet, optionally invoking a custom chunk handler instead of
    /// copying into `frame_buf`.
    pub fn process_packet_with<F>(
        &mut self,
        pkt: &[u8],
        frame_buf: &mut [u8],
        mut chunk_cb: Option<&mut F>,
    ) -> Option<CompletedFrame>
    where
        F: FnMut(&mut [u8], &[u8], usize),
    {
        let Ok((hdr, data)) = StreamPacketHeader::parse(pkt) else {
            return None;
        };

        let sof = self.flag | 1;
        let mof = self.flag | 2;
        let eof = self.flag | 5;

        if !self.synced {
            if hdr.flag != sof {
                return None;
            }
            self.synced = true;
            self.seq = hdr.seq;
            self.pkt_num = 0;
            self.valid_pkts = 0;
            self.got_pkts = 0;
        }

        let (completed, ok) = self.handle_seq_gap(hdr.seq);
        if !ok {
            return None;
        }

        if !self.validate_packet_header(hdr.flag, data.len(), sof, mof, eof) {
            return completed;
        }

        let Some(offset) = self.pkt_num.checked_mul(self.pkt_size) else {
            self.synced = false;
            return completed;
        };
        if let Some(cb) = chunk_cb.as_mut() {
            cb(frame_buf, data, self.pkt_num);
        } else if offset
            .checked_add(data.len())
            .is_some_and(|end| end <= frame_buf.len())
        {
            frame_buf[offset..offset + data.len()].copy_from_slice(data);
        } else {
            self.synced = false;
            return completed;
        }

        self.pkt_num += 1;
        self.seq = self.seq.wrapping_add(1);
        self.got_pkts += 1;
        self.last_timestamp = hdr.timestamp;

        if hdr.flag == eof {
            let got_frame_size = if self.variable_length {
                offset.saturating_add(data.len())
            } else {
                offset.saturating_add(self.last_pkt_size)
            };
            self.pkt_num = 0;
            self.valid_pkts = self.got_pkts;
            self.got_pkts = 0;
            self.timestamp = self.last_timestamp;
            self.valid_frames = self.valid_frames.wrapping_add(1);
            return Some(CompletedFrame {
                bytes: got_frame_size,
                timestamp: self.timestamp,
            });
        }

        completed
    }

    fn handle_seq_gap(&mut self, hdr_seq: u8) -> (Option<CompletedFrame>, bool) {
        if self.seq == hdr_seq {
            return (None, true);
        }

        let lost = usize::from(hdr_seq.wrapping_sub(self.seq));
        #[allow(clippy::cast_possible_truncation)]
        {
            self.lost_pkts = self.lost_pkts.wrapping_add(lost as u32);
        }

        if lost > 5 || self.variable_length {
            self.synced = false;
            return (None, false);
        }

        self.seq = hdr_seq;
        let left = self.pkts_per_frame.saturating_sub(self.pkt_num);
        if left <= lost {
            self.pkt_num = lost - left;
            self.valid_pkts = self.got_pkts;
            self.got_pkts = 0;
            self.timestamp = self.last_timestamp;
            self.valid_frames = self.valid_frames.wrapping_add(1);
            (
                Some(CompletedFrame {
                    bytes: self.frame_size,
                    timestamp: self.timestamp,
                }),
                true,
            )
        } else {
            self.pkt_num += lost;
            (None, true)
        }
    }

    fn validate_packet_header(
        &mut self,
        hdr_flag: u8,
        datalen: usize,
        sof: u8,
        mof: u8,
        eof: u8,
    ) -> bool {
        let last_idx = self.pkts_per_frame.saturating_sub(1);
        let expected_pkt_size = if self.pkt_num == last_idx {
            self.last_pkt_size
        } else {
            self.pkt_size
        };

        if self.variable_length {
            let valid_flag = (self.pkt_num == 0 && hdr_flag == sof)
                || (self.pkt_num < self.pkts_per_frame && (hdr_flag == eof || hdr_flag == mof));
            if !valid_flag
                || datalen > expected_pkt_size
                || (datalen < expected_pkt_size && hdr_flag != eof)
            {
                self.synced = false;
                return false;
            }
            return true;
        }

        let valid_flag = (self.pkt_num == 0 && hdr_flag == sof)
            || (self.pkt_num == last_idx && hdr_flag == eof)
            || (self.pkt_num > 0 && self.pkt_num < last_idx && hdr_flag == mof);
        if !valid_flag {
            self.synced = false;
            return false;
        }
        datalen <= expected_pkt_size
    }
}

/// Encode a camera control command (`"GM"` header + little-endian 16-bit payload words) into `out`.
///
/// Mirrors `send_cmd` packet formatting in `reference/libfreenect/src/flags.c`.
///
/// # Errors
///
/// Returns [`ProtocolError::CommandLengthInvalid`] if `payload.len()` is odd or exceeds
/// `0x400 - 8`, or if `out` is too small.
pub fn encode_cam_cmd(
    cmd: u16,
    tag: u16,
    payload: &[u8],
    out: &mut [u8],
) -> Result<usize, ProtocolError> {
    if !payload.len().is_multiple_of(2) || payload.len() > (CAM_CMD_MAX_BUF - CAM_HDR_SIZE) {
        return Err(ProtocolError::CommandLengthInvalid(payload.len()));
    }
    let total = CAM_HDR_SIZE + payload.len();
    if out.len() < total {
        return Err(ProtocolError::CommandLengthInvalid(out.len()));
    }

    #[allow(clippy::cast_possible_truncation)]
    let words = (payload.len() / 2) as u16;
    out[0..2].copy_from_slice(&CAM_CMD_MAGIC);
    out[2..4].copy_from_slice(&words.to_le_bytes());
    out[4..6].copy_from_slice(&cmd.to_le_bytes());
    out[6..8].copy_from_slice(&tag.to_le_bytes());
    out[8..total].copy_from_slice(payload);
    Ok(total)
}

/// Validate and unwrap a camera control reply (`"RB"` header), returning the payload bytes after
/// the 8-byte header.
///
/// # Errors
///
/// Returns a [`ProtocolError`] if the header is truncated, magic/cmd/tag mismatch, or word length
/// disagrees with `buf.len()`.
pub fn decode_cam_reply(
    buf: &[u8],
    expected_cmd: u16,
    expected_tag: u16,
) -> Result<&[u8], ProtocolError> {
    if buf.len() < CAM_HDR_SIZE {
        return Err(ProtocolError::PacketTooShort {
            min: CAM_HDR_SIZE,
            actual: buf.len(),
        });
    }
    let magic = [buf[0], buf[1]];
    if magic != STREAM_MAGIC {
        return Err(ProtocolError::BadCommandMagic {
            expected: STREAM_MAGIC,
            actual: magic,
        });
    }
    let len_words = u16::from_le_bytes([buf[2], buf[3]]);
    let cmd = u16::from_le_bytes([buf[4], buf[5]]);
    let tag = u16::from_le_bytes([buf[6], buf[7]]);

    if cmd != expected_cmd {
        return Err(ProtocolError::ReplyCommandMismatch {
            expected: expected_cmd,
            actual: cmd,
        });
    }
    if tag != expected_tag {
        return Err(ProtocolError::ReplyTagMismatch {
            expected: expected_tag,
            actual: tag,
        });
    }
    let payload = &buf[CAM_HDR_SIZE..];
    if !payload.len().is_multiple_of(2) || usize::from(len_words) != payload.len() / 2 {
        return Err(ProtocolError::ReplyLengthMismatch {
            header_words: len_words,
            actual_bytes: payload.len(),
        });
    }
    Ok(payload)
}

#[inline]
fn read_i32_le(bytes: &[u8], offset: usize) -> i32 {
    i32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

#[inline]
fn read_u16_le(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

#[inline]
fn read_f32_le(bytes: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

/// Parse the 118-byte algorithm parameter `0x40` reply into [`RegInfo`].
///
/// Mirrors `freenect_fetch_reg_info` (`cameras.c:664-740`), skipping the 2-byte status prefix.
///
/// # Errors
///
/// Returns [`ProtocolError::PacketTooShort`] if `reply.len() < 118`.
pub fn parse_reg_info_reply(reply: &[u8]) -> Result<RegInfo, ProtocolError> {
    if reply.len() < 118 {
        return Err(ProtocolError::PacketTooShort {
            min: 118,
            actual: reply.len(),
        });
    }
    let p = &reply[2..118];
    Ok(RegInfo {
        dx_center: read_i32_le(p, 0),
        ax: read_i32_le(p, 4),
        bx: read_i32_le(p, 8),
        cx: read_i32_le(p, 12),
        dx: read_i32_le(p, 16),
        dx_start: read_i32_le(p, 20),
        ay: read_i32_le(p, 24),
        by: read_i32_le(p, 28),
        cy: read_i32_le(p, 32),
        dy: read_i32_le(p, 36),
        dy_start: read_i32_le(p, 40),
        dx_beta_start: read_i32_le(p, 44),
        dy_beta_start: read_i32_le(p, 48),
        rollout_blank: read_i32_le(p, 52),
        rollout_size: read_i32_le(p, 56),
        dx_beta_inc: read_i32_le(p, 60),
        dy_beta_inc: read_i32_le(p, 64),
        dxdx_start: read_i32_le(p, 68),
        dxdy_start: read_i32_le(p, 72),
        dydx_start: read_i32_le(p, 76),
        dydy_start: read_i32_le(p, 80),
        dxdxdx_start: read_i32_le(p, 84),
        dydxdx_start: read_i32_le(p, 88),
        dxdxdy_start: read_i32_le(p, 92),
        dydxdy_start: read_i32_le(p, 96),
        back_comp1: read_i32_le(p, 100),
        dydydx_start: read_i32_le(p, 104),
        back_comp2: read_i32_le(p, 108),
        dydydy_start: read_i32_le(p, 112),
    })
}

/// Parse the 8-byte algorithm parameter `0x41` reply into [`RegPadInfo`].
///
/// Mirrors `freenect_fetch_reg_pad_info` (`cameras.c:742-767`).
///
/// # Errors
///
/// Returns [`ProtocolError::PacketTooShort`] if `reply.len() < 8`.
pub fn parse_reg_pad_info_reply(reply: &[u8]) -> Result<RegPadInfo, ProtocolError> {
    if reply.len() < 8 {
        return Err(ProtocolError::PacketTooShort {
            min: 8,
            actual: reply.len(),
        });
    }
    let p = &reply[2..8];
    Ok(RegPadInfo {
        start_lines: read_u16_le(p, 0),
        end_lines: read_u16_le(p, 2),
        cropping_lines: read_u16_le(p, 4),
    })
}

/// Parse the 4-byte algorithm parameter `0x00` reply into `const_shift` (`f64`).
///
/// Mirrors `freenect_fetch_reg_const_shift` (`cameras.c:769-792`).
///
/// # Errors
///
/// Returns [`ProtocolError::PacketTooShort`] if `reply.len() < 4`.
pub fn parse_reg_const_shift_reply(reply: &[u8]) -> Result<f64, ProtocolError> {
    if reply.len() < 4 {
        return Err(ProtocolError::PacketTooShort {
            min: 4,
            actual: reply.len(),
        });
    }
    Ok(f64::from(read_u16_le(reply, 2)))
}

/// Parse [`ZeroPlaneInfo`] from an `OPCODE_GET_FIXED_PARAMS` (`0x04`) reply (`322` or `334` bytes).
///
/// Note: `libfreenect` additionally overrides `dcmos_rcmos_dist` to `2.4f` via
/// [`ZeroPlaneInfo::with_kinect_rcmos_override`] before building registration tables.
///
/// # Errors
///
/// Returns [`ProtocolError::PacketTooShort`] if `reply.len() < 110`.
pub fn parse_fixed_params_zero_plane(reply: &[u8]) -> Result<ZeroPlaneInfo, ProtocolError> {
    if reply.len() < 110 {
        return Err(ProtocolError::PacketTooShort {
            min: 110,
            actual: reply.len(),
        });
    }
    Ok(ZeroPlaneInfo {
        dcmos_emitter_dist: read_f32_le(reply, 94),
        dcmos_rcmos_dist: read_f32_le(reply, 98),
        reference_distance: read_f32_le(reply, 102),
        reference_pixel_size: read_f32_le(reply, 106),
    })
}

/// Decode the 10-byte control IN reply (`bmRequestType=0xC0, bRequest=0x32`) from the NUI motor (`0x02b0`).
///
/// Mirrors `freenect_update_tilt_state` in `reference/libfreenect/src/tilt.c:168-186`.
///
/// # Errors
///
/// Returns [`ProtocolError::PacketTooShort`] if `buf.len() < 10`.
pub fn decode_tilt_state(buf: &[u8]) -> Result<RawTiltState, ProtocolError> {
    if buf.len() < 10 {
        return Err(ProtocolError::PacketTooShort {
            min: 10,
            actual: buf.len(),
        });
    }

    let accelerometer_x = i16::from_be_bytes([buf[2], buf[3]]);
    let accelerometer_y = i16::from_be_bytes([buf[4], buf[5]]);
    let accelerometer_z = i16::from_be_bytes([buf[6], buf[7]]);
    #[allow(clippy::cast_possible_wrap)]
    let tilt_angle = buf[8] as i8;
    let tilt_status = TiltStatusCode::from(buf[9]);

    Ok(RawTiltState {
        accelerometer_x,
        accelerometer_y,
        accelerometer_z,
        tilt_angle,
        tilt_status,
    })
}

/// Clamp desired tilt angle in degrees (`[-31, 31]`) and encode the half-degree `wValue` for motor control.
///
/// Mirrors `freenect_set_tilt_degs` in `tilt.c:239-242`.
#[must_use]
pub fn encode_tilt_wvalue(angle_deg: f64) -> u16 {
    let clamped = angle_deg.clamp(MIN_TILT_ANGLE, MAX_TILT_ANGLE);
    let half_degs = clamped * 2.0;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        (half_degs as i16) as u16
    }
}

/// Encode a 20-byte bulk command for 1473 / K4W alt-motor control (`fn_alt_motor_command`).
#[must_use]
pub fn encode_alt_motor_cmd(tag: u32, arg1: u32, cmd: u32, arg2: u32) -> [u8; 20] {
    let mut out = [0_u8; 20];
    out[0..4].copy_from_slice(&ALT_MOTOR_CMD_MAGIC.to_le_bytes());
    out[4..8].copy_from_slice(&tag.to_le_bytes());
    out[8..12].copy_from_slice(&arg1.to_le_bytes());
    out[12..16].copy_from_slice(&cmd.to_le_bytes());
    out[16..20].copy_from_slice(&arg2.to_le_bytes());
    out
}

/// Decode a 12-byte bulk reply (`fn_alt_motor_reply`) from 1473 / K4W audio endpoint `0x81`.
///
/// # Errors
///
/// Returns [`ProtocolError`] if the reply is truncated, has bad magic, or reports non-zero status.
pub fn decode_alt_motor_reply(buf: &[u8]) -> Result<u32, ProtocolError> {
    if buf.len() < 12 {
        return Err(ProtocolError::PacketTooShort {
            min: 12,
            actual: buf.len(),
        });
    }
    let magic = read_u32_le(buf, 0);
    if magic != ALT_MOTOR_REPLY_MAGIC {
        return Err(ProtocolError::BadAltMotorMagic {
            expected: ALT_MOTOR_REPLY_MAGIC,
            actual: magic,
        });
    }
    let tag = read_u32_le(buf, 4);
    let status = read_u32_le(buf, 8);
    if status != 0 {
        return Err(ProtocolError::AltMotorStatus(status));
    }
    Ok(tag)
}

/// Decode the 104-byte alt-motor accelerometer/tilt response (`update_tilt_state_alt`, `tilt.c:133-149`).
///
/// # Errors
///
/// Returns [`ProtocolError::PacketTooShort`] if `buf.len() < 32`.
pub fn decode_alt_tilt_reply(buf: &[u8]) -> Result<RawTiltState, ProtocolError> {
    if buf.len() < 32 {
        return Err(ProtocolError::PacketTooShort {
            min: 32,
            actual: buf.len(),
        });
    }
    let x = read_i32_le(buf, 16);
    let y = read_i32_le(buf, 20);
    let z = read_i32_le(buf, 24);
    let tilt = read_i32_le(buf, 28);

    #[allow(clippy::cast_possible_truncation)]
    Ok(RawTiltState {
        accelerometer_x: x as i16,
        accelerometer_y: y as i16,
        accelerometer_z: z as i16,
        tilt_angle: (tilt as i8).wrapping_mul(2),
        tilt_status: TiltStatusCode::Stopped,
    })
}

/// Map [`LedOption`] to the 1473 / K4W alt-motor LED command argument (`fnusb_set_led_alt`).
#[must_use]
pub const fn map_led_for_alt(option: LedOption) -> u32 {
    match option {
        LedOption::Off => 1,
        LedOption::BlinkGreen => 2,
        LedOption::Green | LedOption::Yellow | LedOption::BlinkRedYellow => 3,
        LedOption::Red => 4,
    }
}

/// Parsed audio bootloader firmware image header (`firmware_header` in `loader.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FirmwareHeader {
    /// Magic (`0xF00BACCA` for 2BL, `0xCA77F00D` for audio).
    pub magic: u32,
    /// Firmware minor version.
    pub ver_minor: u16,
    /// Firmware major version.
    pub ver_major: u16,
    /// Firmware release version.
    pub ver_release: u16,
    /// Firmware patch version.
    pub ver_patch: u16,
    /// Target memory base address.
    pub base_addr: u32,
    /// Declared firmware byte length.
    pub size: u32,
    /// Execution entry point address.
    pub entry_addr: u32,
}

impl FirmwareHeader {
    /// Serialized header size in bytes.
    pub const SIZE: usize = 24;

    /// Parse a little-endian 24-byte firmware header.
    ///
    /// # Errors
    ///
    /// Returns [`ProtocolError::PacketTooShort`] if `buf.len() < 24`.
    pub fn parse(buf: &[u8]) -> Result<Self, ProtocolError> {
        if buf.len() < Self::SIZE {
            return Err(ProtocolError::PacketTooShort {
                min: Self::SIZE,
                actual: buf.len(),
            });
        }
        Ok(Self {
            magic: read_u32_le(buf, 0),
            ver_minor: read_u16_le(buf, 4),
            ver_major: read_u16_le(buf, 6),
            ver_release: read_u16_le(buf, 8),
            ver_patch: read_u16_le(buf, 10),
            base_addr: read_u32_le(buf, 12),
            size: read_u32_le(buf, 16),
            entry_addr: read_u32_le(buf, 20),
        })
    }
}

/// Encode a 24-byte `bootloader_command` (`loader.h`).
#[must_use]
pub fn encode_bootloader_cmd(tag: u32, bytes: u32, cmd: u32, addr: u32) -> [u8; 24] {
    let mut out = [0_u8; 24];
    out[0..4].copy_from_slice(&ALT_MOTOR_CMD_MAGIC.to_le_bytes());
    out[4..8].copy_from_slice(&tag.to_le_bytes());
    out[8..12].copy_from_slice(&bytes.to_le_bytes());
    out[12..16].copy_from_slice(&cmd.to_le_bytes());
    out[16..20].copy_from_slice(&addr.to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{COUNTS_PER_G, GRAVITY};

    fn make_pkt(flag: u8, seq: u8, ts: u32, payload: &[u8]) -> Vec<u8> {
        let mut pkt = Vec::with_capacity(12 + payload.len());
        pkt.extend_from_slice(b"RB");
        pkt.push(0);
        pkt.push(flag);
        pkt.push(0);
        pkt.push(seq);
        pkt.push(0);
        pkt.push(0);
        pkt.extend_from_slice(&ts.to_le_bytes());
        pkt.extend_from_slice(payload);
        pkt
    }

    #[test]
    fn assembler_syncs_and_completes_frame_with_packet_loss_recovery() {
        // 3 packets per frame: pkt_size=4, frame_size=10 => pkt 0: 4B, pkt 1: 4B, pkt 2: 2B
        let mut asm = PacketAssembler::new(0x70, 4, 10, false);
        let mut frame = vec![0_u8; 10];

        // Drop MOF packet before sync
        assert_eq!(
            asm.process_packet(&make_pkt(0x72, 10, 100, &[1, 2, 3, 4]), &mut frame),
            None
        );
        assert!(!asm.is_synced());

        // Frame 1: SOF(seq=11), MOF(seq=12), EOF(seq=13)
        assert_eq!(
            asm.process_packet(&make_pkt(0x71, 11, 200, &[1, 2, 3, 4]), &mut frame),
            None
        );
        assert!(asm.is_synced());
        assert_eq!(
            asm.process_packet(&make_pkt(0x72, 12, 200, &[5, 6, 7, 8]), &mut frame),
            None
        );
        let done = asm.process_packet(&make_pkt(0x75, 13, 200, &[9, 10]), &mut frame);
        assert_eq!(
            done,
            Some(CompletedFrame {
                bytes: 10,
                timestamp: 200
            })
        );
        assert_eq!(&frame, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);

        // Frame 2: drop 1 packet across frame boundary (SOF seq=14, lose MOF seq=15, get EOF seq=16)
        assert_eq!(
            asm.process_packet(&make_pkt(0x71, 14, 300, &[11, 12, 13, 14]), &mut frame),
            None
        );
        let done2 = asm.process_packet(&make_pkt(0x75, 16, 300, &[19, 20]), &mut frame);
        assert_eq!(
            done2,
            Some(CompletedFrame {
                bytes: 10,
                timestamp: 300
            })
        );
        assert_eq!(asm.lost_packets(), 1);
        assert_eq!(asm.valid_frames(), 2);
        assert_eq!(asm.valid_packets_last_frame(), 2);
    }

    #[test]
    fn assembler_resyncs_when_more_than_five_packets_lost() {
        let mut asm = PacketAssembler::new(0x80, 4, 8, false);
        let mut frame = vec![0_u8; 8];
        assert_eq!(
            asm.process_packet(&make_pkt(0x81, 0, 10, &[1, 2, 3, 4]), &mut frame),
            None
        );
        assert!(asm.is_synced());
        assert_eq!(
            asm.process_packet(&make_pkt(0x85, 7, 10, &[5, 6, 7, 8]), &mut frame),
            None
        );
        assert!(!asm.is_synced());
        assert_eq!(asm.lost_packets(), 6);
    }

    #[test]
    fn decode_tilt_and_mks_accel() -> Result<(), ProtocolError> {
        let mut buf = [0_u8; 10];
        buf[2..4].copy_from_slice(&(-819_i16).to_be_bytes());
        buf[4..6].copy_from_slice(&(0_i16).to_be_bytes());
        buf[6..8].copy_from_slice(&(819_i16).to_be_bytes());
        buf[8] = (-20_i8).cast_unsigned();
        buf[9] = 0x04;

        let state = decode_tilt_state(&buf)?;
        assert_eq!(state.accelerometer_x, -819);
        assert_eq!(state.accelerometer_y, 0);
        assert_eq!(state.accelerometer_z, 819);
        assert_eq!(state.tilt_angle, -20);
        assert_eq!(state.tilt_status, TiltStatusCode::Moving);
        assert!((state.tilt_degs() - (-10.0)).abs() < 1e-12);

        let mks = state.mks_accel();
        assert!((mks[0] + GRAVITY).abs() < 1e-12);
        assert!(mks[1].abs() < 1e-12);
        assert!((mks[2] - GRAVITY).abs() < 1e-12);
        let _ = COUNTS_PER_G;
        Ok(())
    }

    #[test]
    fn command_roundtrip() -> Result<(), ProtocolError> {
        let mut buf = [0_u8; 16];
        let n = encode_cam_cmd(0x0016, 0x0007, &[0x40, 0x00], &mut buf)?;
        assert_eq!(n, 10);
        assert_eq!(&buf[0..2], b"GM");

        let reply = [b'R', b'B', 2, 0, 0x16, 0x00, 0x07, 0x00, 1, 2, 3, 4];
        let payload = decode_cam_reply(&reply, 0x0016, 0x0007)?;
        assert_eq!(payload, &[1, 2, 3, 4]);
        Ok(())
    }

    #[test]
    fn parse_calibration_and_alt_motor_payloads() -> Result<(), ProtocolError> {
        let mut reg_reply = [0_u8; 118];
        for i in 0..29_usize {
            let off = 2 + i * 4;
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let val = (i as i32) * 10 - 50;
            reg_reply[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        let reg = parse_reg_info_reply(&reg_reply)?;
        assert_eq!(reg.dx_center, -50);
        assert_eq!(reg.ax, -40);
        assert_eq!(reg.dydydy_start, 230);

        let pad_reply = [0, 0, 1, 0, 2, 0, 3, 0];
        let pad = parse_reg_pad_info_reply(&pad_reply)?;
        assert_eq!(
            pad,
            RegPadInfo {
                start_lines: 1,
                end_lines: 2,
                cropping_lines: 3,
            }
        );

        assert!((parse_reg_const_shift_reply(&[0, 0, 0x10, 0x01])? - 272.0).abs() < 1e-12);

        let mut fixed = [0_u8; 322];
        fixed[94..98].copy_from_slice(&7.5_f32.to_le_bytes());
        fixed[98..102].copy_from_slice(&2.3_f32.to_le_bytes());
        fixed[102..106].copy_from_slice(&120.0_f32.to_le_bytes());
        fixed[106..110].copy_from_slice(&0.1042_f32.to_le_bytes());
        let zpi = parse_fixed_params_zero_plane(&fixed)?;
        assert!((zpi.dcmos_rcmos_dist - 2.3).abs() < 1e-6);
        assert!((zpi.with_kinect_rcmos_override().dcmos_rcmos_dist - 2.4).abs() < 1e-6);

        let alt_cmd = encode_alt_motor_cmd(7, 0x68, 0x8032, 0);
        assert_eq!(&alt_cmd[0..4], &ALT_MOTOR_CMD_MAGIC.to_le_bytes());
        let mut alt_reply = [0_u8; 12];
        alt_reply[0..4].copy_from_slice(&ALT_MOTOR_REPLY_MAGIC.to_le_bytes());
        alt_reply[4..8].copy_from_slice(&7_u32.to_le_bytes());
        assert_eq!(decode_alt_motor_reply(&alt_reply)?, 7);

        let mut alt_tilt = [0_u8; 104];
        alt_tilt[16..20].copy_from_slice(&(-100_i32).to_le_bytes());
        alt_tilt[20..24].copy_from_slice(&200_i32.to_le_bytes());
        alt_tilt[24..28].copy_from_slice(&819_i32.to_le_bytes());
        alt_tilt[28..32].copy_from_slice(&(-15_i32).to_le_bytes());
        let state = decode_alt_tilt_reply(&alt_tilt)?;
        assert_eq!(state.accelerometer_x, -100);
        assert_eq!(state.tilt_angle, -30);

        assert_eq!(encode_tilt_wvalue(40.0), 62);
        assert_eq!(encode_tilt_wvalue(-40.0).cast_signed(), -62);
        assert_eq!(map_led_for_alt(LedOption::Off), 1);
        assert_eq!(map_led_for_alt(LedOption::BlinkGreen), 2);
        assert_eq!(map_led_for_alt(LedOption::Green), 3);
        assert_eq!(map_led_for_alt(LedOption::Red), 4);
        Ok(())
    }

    #[test]
    fn protocol_error_paths() {
        assert!(matches!(
            StreamPacketHeader::parse(&[0; 11]),
            Err(ProtocolError::PacketTooShort {
                min: 12,
                actual: 11
            })
        ));
        assert!(matches!(
            StreamPacketHeader::parse(&[0; 12]),
            Err(ProtocolError::BadStreamMagic { .. })
        ));
        assert!(matches!(
            decode_cam_reply(&[b'X', b'B', 0, 0, 0, 0, 0, 0], 0, 0),
            Err(ProtocolError::BadCommandMagic { .. })
        ));
        assert!(matches!(
            decode_cam_reply(&[b'R', b'B', 0, 0, 1, 0, 0, 0], 2, 0),
            Err(ProtocolError::ReplyCommandMismatch {
                expected: 2,
                actual: 1
            })
        ));
        assert!(matches!(
            decode_cam_reply(&[b'R', b'B', 0, 0, 2, 0, 3, 0], 2, 4),
            Err(ProtocolError::ReplyTagMismatch {
                expected: 4,
                actual: 3
            })
        ));
        assert!(matches!(
            decode_cam_reply(&[b'R', b'B', 5, 0, 2, 0, 4, 0, 0, 0], 2, 4),
            Err(ProtocolError::ReplyLengthMismatch {
                header_words: 5,
                actual_bytes: 2
            })
        ));
        // Odd payload byte count must also be rejected as length mismatch.
        assert!(matches!(
            decode_cam_reply(&[b'R', b'B', 1, 0, 2, 0, 4, 0, 1, 2, 3], 2, 4),
            Err(ProtocolError::ReplyLengthMismatch {
                header_words: 1,
                actual_bytes: 3
            })
        ));
        let mut bad_alt = [0_u8; 12];
        bad_alt[0..4].copy_from_slice(&ALT_MOTOR_REPLY_MAGIC.to_le_bytes());
        bad_alt[8..12].copy_from_slice(&2_u32.to_le_bytes());
        assert!(matches!(
            decode_alt_motor_reply(&bad_alt),
            Err(ProtocolError::AltMotorStatus(2))
        ));
    }

    #[test]
    fn protocol_calibration_and_tilt_short_error_paths() {
        assert!(matches!(
            decode_cam_reply(&[0; 7], 0, 0),
            Err(ProtocolError::PacketTooShort { min: 8, actual: 7 })
        ));
        assert!(matches!(
            encode_cam_cmd(1, 0, &[1, 2, 3], &mut [0; 32]),
            Err(ProtocolError::CommandLengthInvalid(3))
        ));
        assert!(matches!(
            encode_cam_cmd(1, 0, &[1, 2, 3, 4], &mut [0; 10]),
            Err(ProtocolError::CommandLengthInvalid(10))
        ));
        assert!(matches!(
            parse_reg_info_reply(&[0; 117]),
            Err(ProtocolError::PacketTooShort {
                min: 118,
                actual: 117
            })
        ));
        assert!(matches!(
            parse_reg_pad_info_reply(&[0; 7]),
            Err(ProtocolError::PacketTooShort { min: 8, actual: 7 })
        ));
        assert!(matches!(
            parse_reg_const_shift_reply(&[0; 3]),
            Err(ProtocolError::PacketTooShort { min: 4, actual: 3 })
        ));
        assert!(matches!(
            parse_fixed_params_zero_plane(&[0; 109]),
            Err(ProtocolError::PacketTooShort {
                min: 110,
                actual: 109
            })
        ));
        assert!(matches!(
            decode_tilt_state(&[0; 9]),
            Err(ProtocolError::PacketTooShort { min: 10, actual: 9 })
        ));
        assert!(matches!(
            decode_alt_tilt_reply(&[0; 31]),
            Err(ProtocolError::PacketTooShort {
                min: 32,
                actual: 31
            })
        ));
        assert!(matches!(
            decode_alt_motor_reply(&[0; 11]),
            Err(ProtocolError::PacketTooShort {
                min: 12,
                actual: 11
            })
        ));
        assert!(matches!(
            decode_alt_motor_reply(&[0; 12]),
            Err(ProtocolError::BadAltMotorMagic { .. })
        ));
        assert!(matches!(
            FirmwareHeader::parse(&[0; 23]),
            Err(ProtocolError::PacketTooShort {
                min: 24,
                actual: 23
            })
        ));
    }

    #[test]
    fn assembler_variable_length_chunk_callback_and_reset() {
        let mut asm = PacketAssembler::new(0x80, 4, 10, true);
        let mut frame = vec![0_u8; 10];
        let mut chunks = Vec::new();
        let mut cb = |_buf: &mut [u8], data: &[u8], pkt_num: usize| {
            chunks.push((pkt_num, data.to_vec()));
        };

        assert_eq!(
            asm.process_packet_with(
                &make_pkt(0x81, 0, 10, &[1, 2, 3, 4]),
                &mut frame,
                Some(&mut cb)
            ),
            None
        );
        let done =
            asm.process_packet_with(&make_pkt(0x85, 1, 10, &[5, 6]), &mut frame, Some(&mut cb));
        assert_eq!(
            done,
            Some(CompletedFrame {
                bytes: 6,
                timestamp: 10
            })
        );
        assert_eq!(chunks, vec![(0, vec![1, 2, 3, 4]), (1, vec![5, 6])]);

        // Any sequence gap in variable-length mode drops sync instead of skipping packets.
        assert_eq!(
            asm.process_packet(&make_pkt(0x81, 2, 20, &[7, 8, 9, 10]), &mut frame),
            None
        );
        assert!(asm.is_synced());
        assert_eq!(
            asm.process_packet(&make_pkt(0x85, 4, 20, &[11, 12]), &mut frame),
            None
        );
        assert!(!asm.is_synced());

        asm.reset(4, 8, false);
        assert!(!asm.is_synced());
        assert_eq!(asm.frame_size(), 8);
    }
}
